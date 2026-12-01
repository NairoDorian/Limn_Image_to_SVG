# The window (Tauri 3 + SolidJS 2 + Bun, Sift's shell)

A desktop app, like Sift: the Rust core (`crates/limn-core`) does the work, llama.cpp runs
the model on this computer, the window shows it. Nothing goes online while tracing.

Pages: **Trace** (image | live drawing | SVG code; Exact / Drawing / Photo; pen or pointer;
Cancel; the result with Open, Show in folder, Report), **Engine** (llama.cpp builds in the engine
folder: our fork's for now, PR ggml-org/llama.cpp#33456), **Models** (the GGUF files, checked by
sha256), **Settings** (decoder size, KV cache, loop guard, canvas, idle stop), **Logs**, **About**.
Decode speed is never shown: it depends on the machine.

Run it (development):

```sh
cd app
bun install
LIMN_SETTINGS=<repo>/runtime/limn-dev/settings.toml bunx tauri dev
```

The commands and events are typed: `src/lib/bindings.ts` is generated from
`src-tauri/src/main.rs` and `ipc.rs` (`limn-app --write-bindings`, or any debug start).

The live drawing: `src/lib/svgstream.ts` (the streamed SVG rebuilt with whitelisted elements and
attributes only, never inserted as markup), `src/lib/pendraw.ts` (the pen or pointer traces each
shape's outline, then the fill appears; the pace follows the stream; reduced motion respected),
`src/lib/codestream.ts` (the code panel). `demo/` replays recorded traces without the engine.
