# TabStationToo as an EmulatorJS core

`pack.mjs` packs a `pcsx2-wasm` build so that EmulatorJS 4.2.3 can start it as the core `tabstationtoo`.
`core.js` answers the RetroArch functions EmulatorJS calls with the `pcsx2web_*` exports.

```sh
node pcsx2-wasm/emulatorjs/pack.mjs --build build-wasm/bin --web pcsx2-wasm/web --out <EmulatorJS data>/cores
```

It needs `7z` and writes three files: `tabstationtoo-thread-wasm.data` (the core),
`tabstationtoo-system.data` (PCSX2's resources) and `reports/tabstationtoo.json`.

The page sets `EJS_core = "tabstationtoo"`, `EJS_threads = true` and `EJS_biosUrl`, and must be cross-origin
isolated. The comment at the top of `core.js` lists the optional `EJS_tabStationToo` settings.

Save states, cheats, shaders, rewind, fast forward and slow motion are not available. The save file EmulatorJS
sees is the memory card in slot 1, a raw 8,650,752-byte `.ps2` image.
