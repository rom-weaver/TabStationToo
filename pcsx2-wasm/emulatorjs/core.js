// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Runs pcsx2-wasm as an EmulatorJS core. EmulatorJS expects a RetroArch build: a global EJS_Runtime(options)
// that resolves to an Emscripten module whose cwrap() finds RetroArch's exports. This file is that function. It
// starts pcsx2-wasm and answers those names with the pcsx2web_* exports.
//
// pack.mjs puts `const TST_FILES = { main, discWorker }` (source text) in front of this file and packs the
// result, the .wasm and core.json as cores/tabstationtoo-thread-wasm.data. pcsx2-wasm.data goes next to it as
// cores/tabstationtoo-system.data.
//
// A page can set window.EJS_tabStationToo before EmulatorJS starts:
//   disc: a Blob to read the disc from in pieces. EJS_gameUrl then only has to answer with a placeholder.
//   waitForCard: true when the page writes a memory card to getSaveFilePath() and calls loadSaveFiles() after
//     the "start" event. The game then boots once, with that card, instead of being reset for it.
//   logLevel: 'info', 'dev' (the default) or 'debug': how much the emulator prints. PCSX2 prints most of its warnings
//     and errors as information, so 'info' is the least that still says why a game fails.

(function () {
	'use strict';

	const STATE = { WAITING: 0, STARTING: 1, RUNNING: 2, STOPPED: 3, FAILED: 4 };
	const BIOS_NAME = 'bios.bin';
	const CARD_NAME = 'card.ps2';
	const CARD_PATH = `/memcards/${CARD_NAME}`;
	const CARD_BYTES = 8650752; // 8 MB with the spare area, as PCSX2 writes it
	const FD_SEQ = 0, FD_WIDTH = 1, FD_HEIGHT = 2, FD_PIXELS = 3;
	const AXIS_MAX = 0x7fff;
	const CARD_WAIT_MS = 5000;
	const CARD_QUIET_MS = 1000; // a game writes a save in many small pieces
	const PAD_RETRY_MS = 8;

	// Core options in RetroArch's text form; the first value is the default.
	const OPTIONS = {
		'tabstationtoo-internal_resolution': { '1x': 1, '2x': 2 },
		'tabstationtoo-cpu_speed': { '100%': 0, '75%': -1, '60%': -2, '50%': -3 },
	};
	const LOG_LEVELS = { info: 3, dev: 4, debug: 5 }; // PCSX2's LOGLEVEL numbers
	// EmulatorJS settings that need RetroArch features this core does not have.
	const HIDDEN_SETTINGS = ['fastForward', 'ff-ratio', 'slowMotion', 'sm-ratio', 'rewindEnabled', 'rewind-granularity',
		'vsync', 'videoRotation', 'shader', 'save-state-slot', 'save-state-location'];

	// EmulatorJS input numbers (RetroPad order, then the stick halves) to pcsx2web_pad_input() names.
	const INPUTS = ['Cross', 'Square', 'Select', 'Start', 'Up', 'Down', 'Left', 'Right', 'Circle', 'Triangle',
		'L1', 'R1', 'L2', 'R2', 'L3', 'R3', 'LRight', 'LLeft', 'LDown', 'LUp', 'RRight', 'RLeft', 'RDown', 'RUp'];
	const FIRST_AXIS = 16;

	const log = (text) => console.log(`[tabstationtoo] ${text}`);
	const PERF_MS = 5000;
	const FPS_MS = 1000;
	// pcsx2web_perf_ring() in Main.cpp: records of doubles, one per vsync. The busy and compile times are cumulative.
	const PERF_RECORDS = 8192, PERF_FIELDS = 24;
	const PERF = { WALL: 1, EE: 2, GS: 3, VU1: 4, COMPILE: 5, PIPELINES: 7, RATE: 8,
		EE_GS: 12, EE_QUEUE: 13, EE_VU1: 14, EE_LIMITER: 15, GS_GPU: 16, READBACKS: 17, GS_VU1: 18,
		HAND_OVER: 19, WAKES: 20, WAKE_MS: 21, GS_WAKES: 22, GS_WAKE_MS: 23 };
	const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

	window.EJS_Runtime = (options) => new Promise((resolve, reject) => {
		const canvas = options.canvas;
		const frame = { ctx: null, image: null, seq: 0, count: 0, late: 0 };
		const audio = { ctx: null, gain: null };
		const disc = { worker: null, calls: new Map(), next: 1, path: '' };
		const card = { request: 0, timer: 0, dirty: false, loading: false, delivered: null };
		const pad = { waiting: new Map(), timer: 0 };
		const fpsCounter = { label: null, timer: 0 };
		const host = window.EJS_tabStationToo || {};
		const cardDelivered = new Promise((done) => (card.delivered = done));
		let memory = null;
		let M = null;
		let inputs = [];
		let paused = false;
		let closed = false;
		let booted = false;
		let renderer = 'unknown';

		const draw2d = () => (frame.ctx = frame.ctx || canvas.getContext('2d', { alpha: false }));

		function sizeCanvas(width, height) {
			if (canvas.width !== width || canvas.height !== height) {
				canvas.width = width;
				canvas.height = height;
			}
		}

		// The renderer the GS opened, for the performance line.
		function showRenderer({ hw, reason }) {
			renderer = `${hw ? 'hardware' : 'software'}${reason ? ` (${reason})` : ''}`;
		}

		// WebGPU frames: ImageBitmaps the GS thread posts.
		function onFramePort(port) {
			port.onmessage = ({ data }) => {
				if (data && data.type === 'mode') {
					showRenderer(data);
					log(`graphics: hw=${!!data.hw} webgpu=${!!data.webgpu} ${data.reason || ''}`);
				}
				if (!data || data.type !== 'frame' || !data.bitmap)
					return;
				sizeCanvas(data.bitmap.width, data.bitmap.height);
				draw2d().drawImage(data.bitmap, 0, 0);
				data.bitmap.close();
				frame.count++;
				frame.late += performance.timeOrigin + performance.now() - data.postedAt;
			};
		}

		// Software renderer frames: read from the wasm memory (app.js, drawFrame).
		function drawLoop() {
			if (closed)
				return;
			requestAnimationFrame(drawLoop);
			const at = M._pcsx2web_frame() >>> 0;
			const words = new Uint32Array(memory.buffer, at, 5);
			const seq = Atomics.load(words, FD_SEQ);
			const width = words[FD_WIDTH], height = words[FD_HEIGHT], pixels = words[FD_PIXELS];
			if (seq === frame.seq || !width || !height || !pixels || pixels + width * height * 4 > memory.buffer.byteLength)
				return;
			if (!frame.image || frame.image.width !== width || frame.image.height !== height)
				frame.image = new ImageData(width, height);
			frame.image.data.set(new Uint8Array(memory.buffer, pixels, width * height * 4));
			if (((Atomics.load(words, FD_SEQ) - seq) >>> 0) > 1)
				return; // the buffer was rewritten meanwhile
			frame.seq = seq;
			sizeCanvas(width, height);
			draw2d().putImageData(frame.image, 0, 0);
			frame.count++;
		}

		function perfRecord(index) {
			const at = (M._pcsx2web_perf_ring() >>> 0) + (index % PERF_RECORDS) * PERF_FIELDS * 8;
			return Array.from(new Float64Array(memory.buffer, at, PERF_FIELDS));
		}

		const fpsBetween = (from, to, frames) => frames * 1000 / (to[PERF.WALL] - from[PERF.WALL]);

		function hideFps() {
			clearInterval(fpsCounter.timer);
			if (fpsCounter.label)
				fpsCounter.label.remove();
			fpsCounter.label = null;
		}

		// EmulatorJS leaves its FPS setting to RetroArch, which draws the number in the picture's corner.
		function showFps() {
			hideFps();
			const label = document.createElement('div');
			label.style.cssText = 'position:absolute;top:4px;left:4px;z-index:2;padding:0 4px;pointer-events:none;'
				+ 'font:14px/1.4 monospace;color:#fff;background:rgba(0,0,0,.6)';
			label.textContent = 'FPS: --';
			// EmulatorJS applies a saved FPS setting before it puts the canvas in the page.
			const place = () => {
				if (!label.parentElement && canvas.parentElement)
					canvas.parentElement.appendChild(label);
			};
			place();
			fpsCounter.label = label;
			let last = M._pcsx2web_perf_written() >>> 0;
			fpsCounter.timer = setInterval(() => {
				place();
				const written = M._pcsx2web_perf_written() >>> 0;
				const frames = written - last;
				if (last > 0 && frames >= 0 && frames < PERF_RECORDS)
					label.textContent = `FPS: ${(frames && fpsBetween(perfRecord(last - 1), perfRecord(written - 1), frames)).toFixed(1)}`;
				last = written;
			}, FPS_MS);
		}

		// Prints a speed line every few seconds of play. rom-weaver's app log records it.
		function reportPerf() {
			let last = M._pcsx2web_perf_written() >>> 0, shown = frame.count, late = frame.late;
			const timer = setInterval(() => {
				if (closed)
					return clearInterval(timer);
				const written = M._pcsx2web_perf_written() >>> 0;
				const frames = written - last;
				if (last > 0 && frames > 0 && frames < PERF_RECORDS) {
					const from = perfRecord(last - 1), to = perfRecord(written - 1);
					const change = (field) => to[field] - from[field];
					const perFrame = (field) => (change(field) / frames).toFixed(1);
					const fps = fpsBetween(from, to, frames);
					console.log(`[tabstationtoo-perf] speed ${Math.round(fps / to[PERF.RATE] * 100)}% `
						+ `(${fps.toFixed(1)} of ${to[PERF.RATE].toFixed(1)} fps), busy ms/frame EE ${perFrame(PERF.EE)} `
						+ `GS ${perFrame(PERF.GS)} VU1 ${perFrame(PERF.VU1)}, waits EE for GS ${perFrame(PERF.EE_GS)} `
						+ `queue ${perFrame(PERF.EE_QUEUE)} VU1 ${perFrame(PERF.EE_VU1)} limiter ${perFrame(PERF.EE_LIMITER)}, `
						+ `GS for GPU ${perFrame(PERF.GS_GPU)} (${perFrame(PERF.READBACKS)} read-backs) VU1 ${perFrame(PERF.GS_VU1)}, `
						+ `wake-ups ${perFrame(PERF.WAKES)} (${perFrame(PERF.WAKE_MS)} ms) GS ${perFrame(PERF.GS_WAKES)} (${perFrame(PERF.GS_WAKE_MS)} ms), `
						+ `hand-over ${perFrame(PERF.HAND_OVER)} ms, shown ${frame.count - shown} of ${frames} `
						+ `${((frame.late - late) / Math.max(frame.count - shown, 1)).toFixed(1)} ms late, compiled ${Math.round(change(PERF.COMPILE))} ms, `
						+ `${change(PERF.PIPELINES)} pipelines, renderer ${renderer}, picture ${canvas.width}x${canvas.height}, `
						+ `webgpu ${navigator.gpu ? 'yes' : 'no'}, jspi ${globalThis.tstNoJSPI ? 'no' : 'yes'}, `
						+ `cores ${navigator.hardwareConcurrency}`);
				}
				last = written;
				shown = frame.count;
				late = frame.late;
			}, PERF_MS);
		}

		// With WebGPU the picture is drawn at its size on the screen. Its shape is 4:3 to 16:9; the bars around
		// it in a taller or wider canvas come from object-fit, so they are not drawn or handed over.
		function followCanvasSize() {
			const send = () => {
				const scale = window.devicePixelRatio || 1;
				const box = canvas.getBoundingClientRect();
				const width = Math.min(box.width, box.height * 16 / 9);
				const height = Math.min(box.height, box.width * 3 / 4);
				if (width && height)
					M._pcsx2web_surface_size(Math.round(width * scale), Math.round(height * scale), scale);
			};
			new ResizeObserver(send).observe(canvas);
			send();
		}

		function startAudio() {
			for (const options of [{ sampleRate: 48000, latencyHint: 'interactive' }, { latencyHint: 'interactive' }]) {
				try {
					audio.ctx = new AudioContext(options);
					break;
				} catch (err) {
					log(`no sound with ${JSON.stringify(options)}: ${err}`);
				}
			}
			if (!audio.ctx)
				return;
			audio.gain = audio.ctx.createGain();
			audio.gain.connect(audio.ctx.destination);
			// EmulatorJS sets the volume and resumes the sound through OpenAL's context.
			M.AL = { currentCtx: { audioCtx: audio.ctx, sources: [{ gain: audio.gain }] } };
			M._pcsx2web_audio();
			M.pcsx2webAudioContext = audio.ctx;
			M.pcsx2webAudioReady = (node) => {
				if (node)
					node.connect(audio.gain);
				log(node ? 'sound ready' : 'the audio worklet did not start');
			};
			M._pcsx2web_audio_start();
			audio.ctx.resume().catch(() => {});
		}

		function discCall(message) {
			return new Promise((done) => {
				const id = disc.next++;
				disc.calls.set(id, done);
				disc.worker.postMessage({ ...message, id });
			});
		}

		async function openDisc(file, name) {
			if (!disc.worker) {
				disc.worker = new Worker(URL.createObjectURL(new Blob([TST_FILES.discWorker], { type: 'text/javascript' })));
				disc.worker.onmessage = ({ data }) => {
					const done = data && disc.calls.get(data.id);
					if (done) {
						disc.calls.delete(data.id);
						done(data);
					}
				};
				disc.worker.onerror = (e) => fail(new Error(`The disc reader stopped: ${e.message}`));
				const attached = await discCall({ type: 'attach', memory, block: M._pcsx2web_disc_block() >>> 0 });
				if (!attached.ok)
					throw new Error(`disc reader: ${attached.error && attached.error.message}`);
			}
			const opened = await discCall({ type: 'open', file, name });
			if (!opened.ok)
				throw new Error(`disc: ${opened.error && opened.error.message}`);
			if (!M.FS.analyzePath('/disc').exists)
				M.FS.mkdir('/disc');
			disc.path = `/disc/${name}`;
			M.FS.writeFile(disc.path, new Uint8Array(0));
		}

		// The card file's writes reach this thread (Emscripten proxies file calls), so a save is seen as it happens.
		function watchCard() {
			const write = M.FS.write;
			M.FS.write = function (stream) {
				const result = write.apply(this, arguments);
				if (!card.loading && stream && stream.path === CARD_PATH) {
					card.dirty = true;
					clearTimeout(card.timer);
					card.timer = setTimeout(saveCard, CARD_QUIET_MS);
				}
				return result;
			};
		}

		// EmulatorJS's own saveSaveFiles() hands out the card even when the game never wrote to it.
		function saveCard() {
			clearTimeout(card.timer);
			if (!card.dirty)
				return;
			card.dirty = false;
			window.EJS_emulator.callEvent('saveSaveFiles', M.FS.readFile(CARD_PATH));
		}

		function plugCard() {
			// 1 means that the emulator is reading the last request: ask again.
			if (M.ccall('pcsx2web_memcard', 'number', ['number', 'string', 'number'], [0, CARD_NAME, ++card.request]) === 1)
				setTimeout(plugCard, PAD_RETRY_MS);
		}

		function eraseMissingCard() {
			if (M.FS.analyzePath(CARD_PATH).exists)
				return;
			card.loading = true;
			M.FS.writeFile(CARD_PATH, new Uint8Array(CARD_BYTES).fill(0xff)); // the game offers to format it
			card.loading = false;
		}

		function bootDisc() {
			if (closed)
				return;
			eraseMissingCard();
			plugCard();
			const result = M.ccall('pcsx2web_boot_disc', 'number', ['string', 'string', 'number'], [BIOS_NAME, disc.path, 0]);
			if (result !== 0)
				throw new Error(`pcsx2web_boot_disc returned ${result}`);
			booted = true;
			applyPauseWhenRunning();
		}

		// PCSX2 pauses only a running game, and a page can hide the player before the game runs.
		async function applyPauseWhenRunning() {
			while (!closed && M._pcsx2web_state() === STATE.STARTING)
				await sleep(20);
			if (M._pcsx2web_state() === STATE.FAILED)
				fail(new Error('The PlayStation 2 game could not start.'));
			else if (paused)
				applyPause();
		}

		function applyPause() {
			if (M._pcsx2web_state() === STATE.RUNNING)
				M._pcsx2web_set_paused(paused ? 1 : 0);
		}

		async function start(args) {
			const FS = M.FS;
			const game = args[args.length - 1];
			const ejs = window.EJS_emulator;
			const bios = decodeURIComponent(new URL(ejs.config.biosUrl, document.baseURI).pathname.split('/').pop());
			if (!FS.analyzePath('/bios').exists)
				FS.mkdir('/bios');
			FS.writeFile(`/bios/${BIOS_NAME}`, FS.readFile(`/${bios}`));
			const name = game.split('/').pop();
			await openDisc(new File([host.disc || FS.readFile(game)], name), name);
			FS.unlink(game);
			if (host.waitForCard)
				await Promise.race([cardDelivered, sleep(CARD_WAIT_MS)]);
			bootDisc();
		}

		async function restart() {
			if (!booted)
				return; // the first boot is still to come
			saveCard();
			booted = false;
			M._pcsx2web_stop();
			while ([STATE.STARTING, STATE.RUNNING].includes(M._pcsx2web_state()))
				await sleep(20);
			bootDisc();
		}

		const fail = (err) => {
			console.error('[tabstationtoo]', err);
			if (window.EJS_emulator)
				window.EJS_emulator.startGameError(String(err.message || err));
		};

		// Keeps only the latest value of each input while the emulator's queue is full.
		function sendPad(port, input, value) {
			const key = `${port}:${input}`;
			pad.waiting.delete(key);
			if (M._pcsx2web_pad(port, input, value) !== 1)
				pad.waiting.set(key, [port, input, value]);
			if (pad.waiting.size && !pad.timer) {
				pad.timer = setTimeout(() => {
					pad.timer = 0;
					for (const entry of [...pad.waiting.values()])
						sendPad(...entry);
				}, PAD_RETRY_MS);
			}
		}

		function setOption(name, value) {
			if (name === 'fps')
				return value === 'show' ? showFps() : hideFps();
			const number = OPTIONS[name] && OPTIONS[name][value];
			if (number === undefined)
				return;
			if (name === 'tabstationtoo-internal_resolution')
				M._pcsx2web_set_upscale(number);
			else
				M._pcsx2web_set_ee_cycle_rate(number);
		}

		function hideUnsupported() {
			const ejs = window.EJS_emulator;
			ejs.config.hideSettings = [...(ejs.config.hideSettings || []), ...HIDDEN_SETTINGS];
			const cheat = ejs.elements.bottomBar && ejs.elements.bottomBar.cheat;
			if (cheat)
				cheat[0].style.display = 'none';
			ejs.gameManager.saveSaveFiles = saveCard;
		}

		const nothing = () => 0;
		const shims = {
			system_restart: () => void restart().catch(fail),
			simulate_input: (port, index, value) => {
				if (inputs[index] === undefined || port > 1)
					return;
				sendPad(port, inputs[index], index < FIRST_AXIS ? (value ? 1 : 0) : Math.min(1, Math.abs(value) / AXIS_MAX));
			},
			toggleMainLoop: (running) => {
				paused = !running;
				applyPause();
			},
			supports_states: nothing,
			save_state_info: () => 'Save states are not supported|0|0',
			get_core_options: () => Object.entries(OPTIONS)
				.map(([name, values]) => `${name}; ${Object.keys(values).join('|')}`).join('\n'),
			ejs_set_variable: setOption,
			get_disk_count: () => 1,
			save_file_path: () => CARD_PATH,
			refresh_save_files: () => {
				card.dirty = false;
				card.delivered();
				if (booted)
					plugCard();
			},
			get_current_frame_count: () => frame.count,
			get_video_dimensions: (what) => (what === 'width' ? canvas.width : what === 'height' ? canvas.height : 4 / 3),
			cmd_take_screenshot: () => canvas.toBlob(async (blob) => {
				M.FS.writeFile('/screenshot.png', new Uint8Array(await blob.arrayBuffer()));
			}),
		};

		const mainUrl = URL.createObjectURL(new Blob([TST_FILES.main], { type: 'text/javascript' }));
		const systemUrl = new URL(`${window.EJS_pathtodata}cores/tabstationtoo-system.data`, document.baseURI).href;
		M = window.Module = {
			...options,
			// PCSX2's main() starts its threads and waits for a boot; EmulatorJS's callMain() is that boot.
			noInitialRun: false,
			arguments: LOG_LEVELS[host.logLevel] ? ['-log-level', String(LOG_LEVELS[host.logLevel])] : [],
			canvas: undefined,
			callbacks: options.callbacks,
			tstFramePort: onFramePort,
			tstGpuMode: (mode) => {
				showRenderer(mode);
				log(`Renderer: ${renderer}`);
			},
			tstGpuFallback: (reason) => {
				renderer = `software (${reason})`;
				log(`WebGPU fallback: ${reason}`);
			},
			print: (text) => log(text),
			printErr: (text) => log(text),
			locateFile: (file) => (file.endsWith('.js') ? mainUrl : file.endsWith('.data') ? systemUrl : options.locateFile(file)),
			onAbort: (what) => (fail(new Error(`The emulator stopped: ${what}`)), reject(new Error(String(what)))),
			postRun: [() => {
				memory = M.wasmMemory;
				inputs = INPUTS.map((name) => M.ccall('pcsx2web_pad_input', 'number', ['string'], [name]));
				M.cwrap = (name) => shims[name] || nothing;
				M.callMain = (args) => {
					hideUnsupported();
					canvas.style.objectFit = 'contain'; // a phone's player is taller than the picture
					startAudio();
					drawLoop();
					followCanvasSize();
					reportPerf();
					start(args).catch(fail);
				};
				M.resumeMainLoop = nothing;
				M.abort = () => {
					closed = true;
					hideFps();
					M._pcsx2web_stop();
					if (disc.worker)
						disc.worker.terminate();
					if (audio.ctx)
						audio.ctx.close().catch(() => {});
				};
				watchCard();
				M.FS.filesystems = M.FS.filesystems || {};
				if (!M.FS.filesystems.IDBFS)
					M.FS.filesystems.IDBFS = M.FS.filesystems.MEMFS || M.MEMFS;
				if (!M.FS.analyzePath('/memcards').exists)
					M.FS.mkdir('/memcards');
				resolve(M);
			}],
		};
		const script = document.createElement('script');
		script.src = mainUrl;
		script.onerror = () => reject(new Error('pcsx2-wasm.js did not load'));
		document.head.appendChild(script);
	});
})();
