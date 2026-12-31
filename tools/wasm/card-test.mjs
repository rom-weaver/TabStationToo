#!/usr/bin/env node
// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Tests that no save is lost where a memory card goes wrong (docs/web-port/UI-SPEC.md §14). The cases:
// - a linked .ps2 file that cannot be written, or that changed on disk;
// - a page left before the file was written;
// - a browser that cannot store the card;
// - a ?card= card for a slot that already holds one.
// A host page's card (?embed=1) reaches the host page, also while another tab keeps the cards.
// It leaves the remembered cards as they were.
// Also tests that a disc dropped on the page changes the disc of a running game (§10).
// Boots a BIOS in
// headless Chrome; the "game" writes the card through the emulator's file system (Module.FS), and the linked file is
// one in the origin private file system, handed over by a mocked showOpenFilePicker(). No dependencies: Node 22+
// (global WebSocket), Python 3 (tools/wasm/serve.py) and Chrome. A BIOS comes from you.
//
//   node tools/wasm/card-test.mjs --root build-wasm/bin --bios-dir DIR --bios FILE
//        [--port 8172] [--timeout 120] [--chrome PATH]
//
// Passes (exit 0) when every check holds. Chrome runs muted with a throwaway profile, removed at exit.

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, "../..");

function parseArgs(argv) {
	const guess = ["/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
	const opts = { root: path.join(REPO, "build-wasm/bin"), biosDir: null, bios: null, port: 8172, timeout: 120,
		chrome: process.env.CHROME || guess || "google-chrome" };
	for (let i = 0; i < argv.length; i++) {
		const a = argv[i];
		if (a === "--root") opts.root = path.resolve(argv[++i]);
		else if (a === "--bios-dir") opts.biosDir = path.resolve(argv[++i]);
		else if (a === "--bios") opts.bios = argv[++i];
		else if (a === "--port") opts.port = Number(argv[++i]);
		else if (a === "--timeout") opts.timeout = Number(argv[++i]);
		else if (a === "--chrome") opts.chrome = argv[++i];
		else throw new Error(`unknown argument ${a}`);
	}
	if (!opts.biosDir || !opts.bios) throw new Error("--bios-dir and --bios are required");
	if (!existsSync(path.join(opts.root, "index.html"))) throw new Error("--root must hold a build (index.html)");
	return opts;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Page source: an 8 MB card image with a mark at MARK_AT.
const MARKED_CARD = `
	const MARK_AT = 4096;
	const markedCard = (text) => {
		const bytes = new Uint8Array(8650752).fill(0xff);
		bytes.set(new TextEncoder().encode(text), MARK_AT);
		return bytes;
	};
`;

// Shared by both parts of the test, in the page once the PS2 runs.
const HELPERS = `${MARKED_CARD}
	const wait = (ms) => new Promise((r) => setTimeout(r, ms));
	const until = async (fn, ms = 8000) => {
		for (const end = performance.now() + ms; performance.now() < end; await wait(50))
			if (await fn())
				return true;
		return false;
	};
	const FS = window.Module?.FS; // a host page has none
	const cards = () => PCSX2WebDisc.stats().memcards;
	const cardIn = (slot) => cards().slots[slot];
	const linked = (name) => cards().library.find((c) => c.name === name);
	const files = () => FS.readdir('/memcards').filter((f) => f.endsWith('.ps2'));
	const mark = (bytes) => String.fromCharCode(...bytes.subarray(MARK_AT, MARK_AT + 4)).replace(/\\xff/g, '');
	// The mark in the one card plugged in, as the game reads it; and a game's save.
	const played = () => (files().length === 1 ? mark(FS.readFile('/memcards/' + files()[0])) : '(' + files().length + ' cards)');
	const save = (text) => {
		const stream = FS.open('/memcards/' + files()[0], 'r+');
		FS.write(stream, new TextEncoder().encode(text), 0, 4, MARK_AT);
		FS.close(stream);
	};
	const disk = async () => (await navigator.storage.getDirectory()).getFileHandle('linked.ps2', { create: true });
	// The page may replace the file mid-read, and the read then fails. Read it again.
	const onDisk = async () => {
		for (const end = performance.now() + 8000; ; await wait(50)) {
			try {
				return mark(new Uint8Array(await (await (await disk()).getFile()).arrayBuffer()));
			} catch (err) {
				if (!['NotReadableError', 'NotFoundError'].includes(err.name) || performance.now() > end)
					throw err;
			}
		}
	};
	const writeDisk = async (text) => {
		const w = await (await disk()).createWritable();
		await w.write(markedCard(text));
		await w.close();
	};
	const stored = () => new Promise((resolve) => {
		const open = indexedDB.open('pcsx2-web-cards');
		open.onsuccess = () => {
			const tx = open.result.transaction(['cards', 'bytes']);
			const list = tx.objectStore('cards').getAll();
			const bytes = tx.objectStore('bytes').getAll();
			const keys = tx.objectStore('bytes').getAllKeys();
			tx.oncomplete = () => {
				open.result.close();
				resolve(Object.fromEntries(list.result.map((c) => [c.name, keys.result.includes(c.id) ? mark(bytes.result[keys.result.indexOf(c.id)]) : null])));
			};
		};
	});
	const act = (slot, name) => document.querySelector('#card-menu-' + (slot + 1) + ' [data-act="' + name + '"]').click();
	const menu = async (slot) => { document.getElementById('card-menu-' + (slot + 1)).showPopover(); await wait(100); };
	const unplug = async (slot = 0) => { await menu(slot); act(slot, 'unplug'); return until(() => !cardIn(slot)); };
	const plug = async (name, slot = 0) => {
		await menu(slot);
		[...document.querySelectorAll('#card-menu-' + (slot + 1) + ' .card-pick')]
			.find((b) => b.querySelector('.card-pick-name').textContent === name).click();
		return until(() => cardIn(slot) === name);
	};
	const remembered = () => new Promise((resolve) => {
		const open = indexedDB.open('pcsx2-web-cards');
		open.onsuccess = () => {
			const get = open.result.transaction('meta').objectStore('meta').getAll();
			get.onsuccess = () => { open.result.close(); resolve(JSON.stringify(get.result)); };
		};
	});
	const r = {};
`;

// A host page with the player in a frame and its own card (README "Embedding"). The frame takes this page's
// address parameters.
const HOST = `
	const events = [];
	addEventListener('message', (e) => events.push(e.data));
	const card = URL.createObjectURL(new Blob([new Uint8Array(8650752).fill(0xff)]));
	const frame = document.body.appendChild(document.createElement('iframe'));
	frame.style.cssText = 'width:640px;height:480px';
	frame.src = '/index.html' + location.search + '&embed=1&cardname=host&card=' + encodeURIComponent(card);
	const player = () => frame.contentWindow;
	await until(() => events.some((e) => e.type === 'tabstationtoo:card-loaded') &&
		player().document.body.dataset.state === 'running', 60000);
	const hostSave = (text) => {
		const fs = player().Module.FS;
		const stream = fs.open('/memcards/' + fs.readdir('/memcards').find((f) => f.endsWith('.ps2')), 'r+');
		fs.write(stream, new TextEncoder().encode(text), 0, 4, MARK_AT);
		fs.close(stream);
	};
	const received = (text, ms) => until(() => events.some((e) => e.type === 'tabstationtoo:card-saved' && mark(e.bytes) === text), ms);
`;

// The linked file and a browser that cannot store. Ends with a save whose file is never written, for PART_2.
const PART_1 = `(async () => {${HELPERS}
	await until(() => cards().loaded);
	// The file system the handles come from; writeMode: how the linked file takes a write.
	let writeMode = 'ok';
	const create = FileSystemFileHandle.prototype.createWritable;
	FileSystemFileHandle.prototype.createWritable = function (...args) {
		return writeMode === 'fail' ? Promise.reject(new DOMException('test', 'NoModificationAllowedError')) :
			writeMode === 'hang' ? new Promise(() => {}) : create.apply(this, args);
	};
	window.showOpenFilePicker = async () => [await disk()];
	await writeDisk('AAAA');
	await menu(0);
	act(0, 'open');
	r['a card file opens and is plugged in'] = await until(() => cardIn(0) === 'linked') && played() === 'AAAA';
	save('BBBB');
	r['a save reaches the browser and the file'] = await until(async () => (await stored()).linked === 'BBBB' && await onDisk() === 'BBBB');

	writeMode = 'fail';
	save('CCCC');
	r['a file that cannot be written unlinks the card'] = await until(() => linked('linked').unlinked) && (await stored()).linked === 'CCCC';
	writeMode = 'ok';
	await unplug();
	await plug('linked');
	r['plugged in again, the card has the save the file missed'] = played() === 'CCCC' && (await stored()).linked === 'CCCC';
	r['and the file gets it'] = await until(async () => await onDisk() === 'CCCC') && !linked('linked').unlinked;

	writeMode = 'fail';
	save('DDDD');
	await until(() => linked('linked').unlinked);
	writeMode = 'ok';
	await wait(20);
	await writeDisk('XXXX');
	await unplug();
	await plug('linked');
	r['a file that changed on disk wins'] = played() === 'XXXX';
	r['and the save it did not have is kept as a card of its own'] = Object.values(await stored()).includes('DDDD');

	await unplug();
	await writeDisk('YYYY');
	await plug('linked');
	r['with nothing unwritten, the file is read as it is'] = played() === 'YYYY' && cards().library.length === 2;
	await unplug();

	// A card kept in the browser only, unplugged while the browser stores nothing.
	await menu(0);
	act(0, 'new');
	document.querySelector('#card-menu-1 .card-name').value = 'browser';
	act(0, 'name-ok');
	await until(() => cardIn(0) === 'browser');
	const put = IDBObjectStore.prototype.put;
	IDBObjectStore.prototype.put = function (...args) {
		if (this.name === 'bytes')
			throw new DOMException('test', 'QuotaExceededError');
		return put.apply(this, args);
	};
	save('EEEE');
	await unplug();
	await plug('browser');
	r['a card that could not be stored keeps its save for the visit'] = played() === 'EEEE';
	await unplug();
	IDBObjectStore.prototype.put = put;
	r['and is stored once the browser can'] = await until(async () => (await stored()).browser === 'EEEE', 25000);

	await plug('browser');

	// A disc dropped on the running console: an empty ISO 9660 image is enough for the swap to start.
	const iso = new Uint8Array(2048 * 64);
	iso.set([1, 0x43, 0x44, 0x30, 0x30, 0x31, 1], 16 * 2048);
	const dt = new DataTransfer();
	dt.items.add(new File([iso], 'Dropped Disc.iso'));
	const drag = (type) => {
		const e = new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: dt });
		document.getElementById('screen').dispatchEvent(e);
		return e;
	};
	drag('dragenter');
	r['a disc over the running console may be dropped'] = document.body.dataset.drag === 'ok';
	drag('dragover');
	drag('drop');
	r['a dropped disc goes into the running console'] = await until(() => /Disc swap: Dropped Disc\.iso/.test(PCSX2Web.logText())) &&
		await until(() => !PCSX2WebDisc.swapping(), 15000) && document.body.dataset.state === 'running';
	await unplug();

	await plug('linked');
	writeMode = 'hang';
	save('FFFF');
	r['the last save reached the browser'] = await until(async () => (await stored()).linked === 'FFFF');
	r['and not the file'] = await onDisk() === 'YYYY';
	return r;
})()`;

// After a reload: the page went away before the file had the last save.
const PART_2 = `(async () => {${HELPERS}
	await until(() => cards().loaded);
	r['after a reload, the card has the save its file missed'] = cardIn(0) === 'linked' && played() === 'FFFF';
	r['and the file gets it (reload)'] = await until(async () => await onDisk() === 'FFFF');
	r['no card was added for it'] = cards().library.length === 3;
	return r;
})()`;

// One tab: it keeps the cards, and has slot 1's card plugged in.
const EMBED_VISIT = `(async () => {${HELPERS}
	const before = await remembered();${HOST}
	r['the frame keeps the cards'] = player().PCSX2WebDisc.stats().memcards.owner === true;
	hostSave('H111');
	r['a host page gets the save'] = await received('H111');
	r['a visit for a host page leaves the remembered cards as they were'] = await remembered() === before;
	hostSave('H444');
	frame.remove();
	r['a save right before the frame is removed reaches the host page'] = await received('H444', 500);
	return r;
})()`;

const AFTER_EMBED_VISIT = `(async () => {${HELPERS}
	await until(() => cards().loaded);
	r['after a visit for a host page, slot 1 has its card again'] = cardIn(0) === 'linked';
	return r;
})()`;

// A second tab, while the first one keeps the cards.
const SECOND_TAB = `(async () => {${HELPERS}${HOST}
	r['the second tab does not keep the cards'] = player().PCSX2WebDisc.stats().memcards.owner === false;
	const guarded = () => player().PCSX2WebDisc.stats().memcards.unloadGuard;
	hostSave('H222');
	r['a save the host page does not have yet asks before the page is left'] = guarded();
	r['its host page gets the save'] = await received('H222');
	r['and then nothing asks'] = !guarded();
	hostSave('H333');
	player().dispatchEvent(new Event('pagehide'));
	r['and at once when the page is left'] = await received('H333', 500);
	// A disc put into the stopped console: the ready slate says where saves go.
	player().document.getElementById('btn-stop').click();
	await until(() => player().document.body.dataset.state === 'stopped', 15000);
	const iso = new Uint8Array(2048 * 64);
	iso.set([1, 0x43, 0x44, 0x30, 0x30, 0x31, 1], 16 * 2048);
	player().PCSX2WebDisc.load(URL.createObjectURL(new Blob([iso])));
	await until(() => player().document.body.dataset.state === 'ready', 15000);
	const slate = player().document.querySelector('.slate .fine').textContent;
	r['its ready slate does not say the host card lasts for this visit only'] =
		slate.includes('Saves go to host in Card 1.') && !slate.includes('this visit');
	return r;
})()`;

// A top-level page with a ?card= blob URL and cardname=other. Slot 1 holds another card.
// Each visit follows the one before.
const URL_CARD = (checks) => `(async () => {${HELPERS}
	await until(() => cards().loaded);
	const others = () => cards().library.map((c) => c.name).filter((n) => n.startsWith('other')).join();
	${checks}
	return r;
})()`;

const URL_CARD_FIRST = URL_CARD(`
	r['?card= takes slot 1 from the card there'] = cardIn(0) === 'other' && played() === 'OOOO';
	r['the card that was there stays in the library with its save'] = (await stored()).linked === 'FFFF';
	save('PPPP');
	await until(async () => (await stored()).other === 'PPPP');
	await unplug();
	await plug('linked');
`);

const URL_CARD_AGAIN = URL_CARD(`
	r['a repeat ?card= visit plugs in the same card with its save'] = cardIn(0) === 'other' && played() === 'PPPP';
	r['and adds no card'] = others() === 'other';
	await unplug();
	await plug('other', 1);
`);

const URL_CARD_FROM_SLOT_2 = URL_CARD(`
	r['?card= moves its card from slot 2 to slot 1'] = cardIn(0) === 'other' && !cardIn(1) && played() === 'PPPP';
`);

const URL_CARD_CHANGED = URL_CARD(`
	r['a changed ?card= file is a new card'] = cardIn(0) === 'other (2)' && played() === 'QQQQ';
	r['and the earlier one keeps its save'] = (await stored()).other === 'PPPP';
	// The browser loses the earlier card's bytes, for URL_CARD_UNREADABLE.
	await new Promise((resolve) => {
		const open = indexedDB.open('pcsx2-web-cards');
		open.onsuccess = () => {
			const tx = open.result.transaction(['cards', 'bytes'], 'readwrite');
			const list = tx.objectStore('cards').getAll();
			list.onsuccess = () => tx.objectStore('bytes').delete(list.result.find((c) => c.name === 'other').id);
			tx.oncomplete = () => { open.result.close(); resolve(); };
		};
	});
`);

// A second tab, while the first one keeps the cards: its new ?card= card is not stored.
const URL_CARD_SECOND_TAB = URL_CARD(`
	r['in a second tab, ?card= plugs its new card into slot 1'] = cards().owner === false &&
		cardIn(0) === 'other (3)' && played() === 'RRRR';
`);

const URL_CARD_UNREADABLE = URL_CARD(`
	r['a ?card= card that cannot be loaded leaves slot 1 as it was'] = cardIn(0) === 'other (2)' && played() === 'QQQQ';
`);

// A blob URL for a card image with a mark. It works while the page that made it is open.
const CARD_URL = (text) => `(() => {${MARKED_CARD}
	return URL.createObjectURL(new Blob([markedCard('${text}')]));
})()`;

async function main() {
	const opts = parseArgs(process.argv.slice(2));
	const work = mkdtempSync(path.join(tmpdir(), "tabstationtoo-card-"));
	const children = [];
	const cleanup = () => {
		for (const c of children) if (c.exitCode === null && c.signalCode === null) c.kill("SIGKILL");
		rmSync(work, { recursive: true, force: true });
	};
	process.on("SIGINT", () => { cleanup(); process.exit(130); });
	let status = 1;
	try {
		const origin = `http://127.0.0.1:${opts.port}`;
		const server = spawn("python3", [path.join(REPO, "tools/wasm/serve.py"), "--port", String(opts.port), "--quiet",
			"--bios-dir", opts.biosDir, opts.root], { stdio: ["ignore", "ignore", "inherit"] });
		children.push(server);
		const chrome = spawn(opts.chrome, ["--headless=new", `--user-data-dir=${path.join(work, "profile")}`, "--remote-debugging-port=0",
			"--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-background-networking",
			"--mute-audio", "--autoplay-policy=no-user-gesture-required", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
		children.push(chrome);
		let stderr = "";
		const wsUrl = await new Promise((resolve, reject) => {
			const timer = setTimeout(() => reject(new Error("Chrome did not print its DevTools URL")), 15000);
			chrome.stderr.on("data", (d) => {
				stderr += d.toString();
				const m = stderr.match(/DevTools listening on (ws:\/\/\S+)/);
				if (m) { clearTimeout(timer); resolve(m[1]); }
			});
			chrome.on("exit", (code) => reject(new Error(`Chrome exited early (${code}): ${stderr}`)));
		});
		const ws = new WebSocket(wsUrl);
		await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
		let nextId = 1;
		const pending = new Map();
		const errors = [];
		ws.addEventListener("message", (ev) => {
			const msg = JSON.parse(ev.data);
			if (msg.id && pending.has(msg.id)) {
				const { resolve, reject } = pending.get(msg.id);
				pending.delete(msg.id);
				if (msg.error) reject(new Error(msg.error.message)); else resolve(msg.result);
			} else if (msg.method === "Runtime.exceptionThrown") {
				const p = msg.params;
				errors.push(`uncaught: ${p.exceptionDetails.exception?.description ?? p.exceptionDetails.text}`);
			}
		});
		const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
			const id = nextId++;
			pending.set(id, { resolve, reject });
			ws.send(JSON.stringify({ id, method, params, sessionId }));
		});
		for (let i = 0; i < 100; i++) {
			try { if ((await fetch(`${origin}/index.html`)).ok) break; } catch { /* not up yet */ }
			await sleep(100);
		}
		const openTab = async () => {
			const { targetId } = await send("Target.createTarget", { url: "about:blank" });
			const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
			await send("Runtime.enable", {}, sessionId);
			return sessionId;
		};
		const query = `?bios=dev-bios/${encodeURIComponent(opts.bios)}&renderer=sw&mute=1`;
		const player = `${origin}/index.html${query}`;
		// Any page of the site works as the host page. Chrome shows a style sheet as a document.
		const host = `${origin}/style.css${query}`;
		const first = await openTab();
		const results = [];
		const run = async (sessionId, url, part) => {
			await send("Page.navigate", { url }, sessionId);
			const deadline = Date.now() + opts.timeout * 1000;
			const ready = url === host ? "location.pathname === '/style.css' && document.readyState === 'complete'" :
				"document.body && document.body.dataset.state === 'running'";
			let isReady = false;
			while (Date.now() < deadline && !isReady) {
				await sleep(500);
				let state = "";
				try {
					isReady = (await send("Runtime.evaluate", { expression: ready, returnByValue: true }, sessionId)).result.value;
					state = (await send("Runtime.evaluate", { expression: "document.body && document.body.dataset.state", returnByValue: true }, sessionId)).result.value;
				} catch { /* the page is being replaced */ }
				if (state === "failed" || state === "dead" || state === "unsupported") throw new Error(`the page went to ${state}`);
			}
			if (!isReady) throw new Error("the PS2 did not start in time");
			const r = await send("Runtime.evaluate", { expression: part, awaitPromise: true, returnByValue: true }, sessionId);
			if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
			results.push(...Object.entries(r.result.value));
		};
		await run(first, player, PART_1);
		await run(first, player, PART_2);
		await run(first, host, EMBED_VISIT);
		await run(first, player, AFTER_EMBED_VISIT);
		await run(await openTab(), host, SECOND_TAB);
		const maker = await openTab();
		await send("Page.navigate", { url: host }, maker);
		await sleep(1000);
		const cardPage = async (text) => {
			const { result } = await send("Runtime.evaluate", { expression: CARD_URL(text), returnByValue: true }, maker);
			return `${player}&cardname=other&card=${encodeURIComponent(result.value)}`;
		};
		const other = await cardPage("OOOO");
		await run(first, other, URL_CARD_FIRST);
		await run(first, other, URL_CARD_AGAIN);
		await run(first, other, URL_CARD_FROM_SLOT_2);
		await run(first, await cardPage("QQQQ"), URL_CARD_CHANGED);
		await run(await openTab(), await cardPage("RRRR"), URL_CARD_SECOND_TAB);
		await run(first, other, URL_CARD_UNREADABLE);
		results.push(["no uncaught exceptions", errors.length === 0]);
		for (const [name, ok] of results) console.log(`  ${ok ? "pass" : "FAIL"}  ${name}`);
		for (const e of errors) console.log(`  error: ${e}`);
		status = results.every(([, ok]) => ok) ? 0 : 1;
		await send("Browser.close").catch(() => {});
		ws.close();
		await Promise.race([new Promise((res) => chrome.on("exit", res)), sleep(5000)]);
	} finally {
		cleanup();
	}
	process.exit(status);
}

main().catch((e) => { console.error(e); process.exit(2); });
