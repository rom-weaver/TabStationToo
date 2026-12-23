// Packs a pcsx2-wasm build as an EmulatorJS core.
// node pack.mjs --build <dir with pcsx2-wasm.js/.wasm/.data> --web <pcsx2-wasm/web> --out <cores dir>
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: { build: { type: "string" }, web: { type: "string" }, out: { type: "string" } } });
const here = import.meta.dirname;
const text = (...parts) => readFileSync(path.join(...parts), "utf8");
const out = path.resolve(values.out);
const stage = mkdtempSync(path.join(tmpdir(), "tst-core-"));
const files = { main: text(values.build, "pcsx2-wasm.js"), discWorker: text(values.web, "disc-worker.js") };
writeFileSync(path.join(stage, "tabstationtoo.js"), `const TST_FILES = ${JSON.stringify(files)};\n${text(here, "core.js")}`);
copyFileSync(path.join(values.build, "pcsx2-wasm.wasm"), path.join(stage, "tabstationtoo.wasm"));
copyFileSync(path.join(here, "core.json"), path.join(stage, "core.json"));
writeFileSync(path.join(stage, "build.json"), JSON.stringify({ minimumEJSVersion: "4.2.3" }));
copyFileSync(path.join(here, "../../COPYING.GPLv3"), path.join(stage, "license.txt"));
mkdirSync(path.join(out, "reports"), { recursive: true });
const archive = path.join(out, "tabstationtoo-thread-wasm.data");
rmSync(archive, { force: true });
const packed = spawnSync("7z", ["a", "-t7z", "-mx=9", "-ms=off", archive, "."], { cwd: stage, stdio: ["ignore", "ignore", "inherit"] });
rmSync(stage, { recursive: true });
if (packed.status !== 0) throw new Error("7z failed");
copyFileSync(path.join(values.build, "pcsx2-wasm.data"), path.join(out, "tabstationtoo-system.data"));
writeFileSync(path.join(out, "reports", "tabstationtoo.json"), JSON.stringify({ core: "tabstationtoo", buildStart: `${Date.now()}`, options: { defaultWebGL2: true } }));
