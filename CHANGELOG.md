# Changelog

Limn's releases follow **Semantic Versioning 2.0.0 (`MAJOR.MINOR.PATCH`)**:
- **MAJOR**: breaking changes to the command line, settings, or output
- **MINOR**: new backward-compatible features
- **PATCH**: bug fixes, accuracy and interface polish
- **Dev builds lane** (`X.Y.Z-dev.N`, e.g. `0.1.0-dev.1`): preview builds ahead of the next
  numbered release (the **Dev builds** lane of the updater; numbered releases are the **Releases** lane)

The release workflow (`.github/workflows/release.yml`) takes a release's notes from its section here.

## 0.1.1 (2026-12-12)

SVG quality & compatibility, faster Trace workflows, and updated dependencies and engine builds.

- **Cleaner, more compatible SVGs.** Limn now renames body `id` attributes that collide with `<defs>` IDs (so gradients and patterns no longer turn black in Figma, Adobe Illustrator, or `resvg`), writes a clearly marked `<name>.partial.svg` copy if a trace stops early (cap, loop guard, or Cancel) instead of losing drawn work, and adds one-click **Illustrator SVG** export (and `limn dev illustrator`) with `(0, 0)` artboard origin, `xlink:href`, single `font-family`, and explicit `<text>` styles.
- **Better Trace studio.** Drag-and-drop images or folders onto the window or paste from the clipboard (`Ctrl+V` / `Cmd+V`), switch between **Panels**, **Compare** (draggable A/B overlay slider with zoom), and **Layers** (toggle semantic `<g>` groups), switch canvas backdrops (**Paper** / **Dark** / **Grid**) for white or transparent artwork, pick seeds for **Drawing** and **Photo** variations, copy the SVG with one click, see live `tok/s` and token-cap progress, and use keyboard shortcuts (`Ctrl/Cmd+O`, `Ctrl/Cmd+Enter`, `Escape`).
- **Appearance, Logs, and CLI diagnostics.** Added **Settings → Appearance → Theme** (`System` / `Light` / `Dark`), **Copy** and **Clear** buttons on Logs, and `limn doctor` to inspect GPU, memory plan, engine, and models in one command.
- **Updated dependencies and engine.** Updated Rust crates, SolidJS 2.0.5 / Vite 8.4.2, PyTorch nightly (`2.17.0.dev20261212+cu135` in the worker lock), and rebased our `llama.cpp` fork onto latest upstream `master` (+323 commits).

## 0.1.0 (2026-12-12)

First stable release of Limn: Baidu's Unlimited-SVG running locally on Windows, Linux and macOS (Apple Silicon).

Since 0.1.0-dev.4:
- **macOS GPU memory detection (#1).** Limn now reads Apple Silicon's Metal working-set limit (`hw.memsize` / `iogpu.wired_limit_mb`) instead of querying `nvidia-smi`, which previously read as 0.0 GB and stopped every Mac trace at 816 tokens. 8 GB Macs now run Q4_K_M with an 8-bit KV cache up to the full 30,000 tokens; 16 GB and 24 GB+ Macs run Q8_0 with an exact f16 KV cache at 30,000 tokens.
- **Manual token cap in Settings and the CLI.** **Settings → Model size → Token cap** lets you switch from Auto to Manual (4k / 8k / 16k / 30k presets or any cap from 512 to 30,000 tokens), and `limn trace --max-tokens` honors the requested cap directly.
- **Reliable status clock, error display, and engine shutdown.** The Trace page clock now stops when a trace ends or fails (instead of counting forever), per-file trace errors are shown on the Trace page instead of a green "done" indicator, changing settings while the engine is warm no longer misreads free VRAM, and `llama-server` now stops cleanly when quitting Limn on macOS.

## 0.1.0-dev.4 (2026-12-02)

- **The engine now installs and runs on every Windows PC.** The first engine builds for 0.1.0-dev.3
  needed OpenSSL, which they did not include: **Engine → Download and use** failed with
  "the downloaded build does not start" unless another program had put OpenSSL on the PATH. The
  new builds need nothing beyond Windows and the NVIDIA driver (they include Microsoft's Visual
  C++ runtime), and 0.1.0-dev.3 installs them too.
- When an engine build cannot start, Limn now says why (for example "a DLL it needs is
  missing") instead of only that it failed.

## 0.1.0-dev.3 (2026-12-01)

- **Engine → Download and use** now picks one package per NVIDIA GPU family, with finished
  machine code for exactly those GPUs: Maxwell (GTX 900) to Blackwell (RTX 50), workstation and
  data-center cards included. No GPU compiles the engine's kernels when it starts, and each
  download holds only its own GPUs' code. The Engine page names the GPUs a package is for.
- The engine is built with CUDA 12.9 (every family; runs on any driver for CUDA 12) and CUDA 13.5
  (GTX 16 / RTX 20 and newer, with a driver for 13.5), replacing CUDA 12.4 and 12.8. Older Limn
  versions look for the earlier single-package names: update to download the engine.
- The first release with the macOS app (Apple Silicon): earlier builds were published without
  it because GitHub assigned no Mac to build it.

## 0.1.0-dev.2 (2026-12-01)

- **Models → Download** now works: the model files are published at
  [Nairod785/Unlimited-SVG-GGUF](https://huggingface.co/Nairod785/Unlimited-SVG-GGUF) and pinned
  to that exact upload (each file's size and sha256 checked against Hugging Face's own record).
  0.1.0-dev.1 shipped before they were published and named no download source.
- The first update through the Dev builds lane: 0.1.0-dev.1 offers this version in
  Settings → App updates.

## 0.1.0-dev.1 (2026-12-01)

The first preview of Limn: Baidu's Unlimited-SVG on your own computer. An image in, an editable,
structured SVG out, drawn live by a pen as the model writes each element.

- Desktop app (Windows, Linux, macOS on Apple Silicon) and the `limn` command line.
- Runs on llama.cpp: a build with Unlimited-SVG's single 2048 view (ggml-org/llama.cpp#33456),
  downloaded by the app for this computer's NVIDIA GPU (CUDA 13.5 for GTX 16 / RTX 20 and newer,
  CUDA 12 for GTX 900 and GTX 10) or Apple Silicon, checked by sha256.
- The model downloads from Hugging Face (Nairod785/Unlimited-SVG-GGUF), resumable and checked
  by sha256: 8-bit on 8 GB cards, 4-bit on 6 GB cards, chosen from the free video memory.
- The image is prepared exactly as Baidu's reference code does it (bit for bit on PNG inputs).
- The model's SVG is only ever shown as an image, never run as page code; the live drawing
  rebuilds it from an allow-list of SVG elements and attributes.
- Footer meters for the CPU, memory, GPU and video memory.
- Updates in two lanes, Releases and Dev builds, signed with Limn's own Minisign key.
