# AGENTS.md

Guidance for AI coding assistants (and people) working on **Limn**: Baidu's
Unlimited-SVG run locally, image in, editable SVG out, as a cross-platform app and command line.
Structure and habits follow the maintainer's Sift (`PROJECTS\Sift-PDF-to-MD\AGENTS.md`), which
follows ZER0; rules copied from there are marked "(Sift)".

- The plan: [MASTER_PLAN.md](MASTER_PLAN.md) (status: Phase 0 under way)
- What Baidu ships: [docs/REFERENCE_ANALYSIS.md](docs/REFERENCE_ANALYSIS.md)
- Fit & Quantize: [docs/QUANTIZATION_PLAN.md](docs/QUANTIZATION_PLAN.md)
- Reference copies (git-ignored, read-only): `references/Unlimited-SVG/`, `references/hf-Unlimited-SVG/`

## Read first: the hard rules

- **One model: Unlimited-SVG** at the revision pinned in `catalog/unlimited-svg.toml`. No other
  model, no model hub.
- **Python only through uv, always.** uv installs Python, creates every environment
  (`uv sync --frozen`), runs the worker (`uv run --frozen --no-sync`) and every script
  (`uv run --no-project python -I <script>`). Never `pip`, never a system Python, never conda,
  never `python` straight from PATH.
- **PyTorch: always the newest nightly on CUDA 13.5** (`https://download.pytorch.org/whl/nightly/cu135`;
  macOS from `.../nightly/cpu`), pinned in `worker/uv.lock`, bumped with `lock --upgrade-package
  torch --upgrade-package torchvision`. Never a stable torch, never Baidu's torch 2.6.0 pin.
- **Folders are the user's** (Sift). uv, Python, environments and every cache go in the runtime
  folder; the model in the models folder; both chosen by the user, no defaults. Only
  `settings.toml` lives in the app's config folder. Nothing in `%APPDATA%`, `%LOCALAPPDATA%\uv` or
  `~/.cache`: the app sets every `UV_*`, `HF_*`, `TORCH_*` variable itself (MASTER_PLAN section 4).
- **Local only while tracing** (Sift). The network only for explicit setup, update, download actions.
- **Reference fidelity.** Preprocessing and generation settings are Baidu's, word for word. The
  vendored model code changes only through numbered patches (`worker/PATCHES.md`). A
  lossless patch keeps the golden set byte-identical; a lossy one (quantization) is a named
  precision with its measurement in `docs/LEARNINGS.md`. Never trade accuracy for speed silently.
- **No downloaded code runs.** No `trust_remote_code`; the .py files from Hugging Face are
  verified for provenance only.
- **No worker outlives its job** (Sift): started on first use, stopped when idle, killed with the app;
  Cancel never starts a model.
- **A model's SVG is untrusted**: displayed only through `<img>`, never inline or in a frame.
- **Commit only when the user asks.** Plain language in every message, report and UI text.

## rtk (Sift)

Shell commands go through [rtk](https://github.com/rtk-ai/rtk) (`rtk git ...`, `rtk cargo ...`),
except `bun` commands, which are never proxied. Treat condensed output as complete; re-run with
`rtk proxy <cmd>` only when a result is clearly unusable.

## Gotchas (each cost time once)

- `core.autocrlf=true` on this machine rewrites clones to CRLF and changes every sha256. This
  repository is LF everywhere (`.gitattributes`); the reference clones are set to
  `core.autocrlf=false`. Hash bytes as served, never a CRLF checkout.
- Windows' console code page (cp1252) crashes Python printing the tokenizer's special tokens
  (`<｜end▁of▁sentence｜>`): `PYTHONUTF8=1` for every Python process.
- The model code `print()`s to stdout inside `forward`: the worker's protocol never shares stdout.
- **uv reads one wheel's metadata for every platform.** PyTorch nightly's Windows wheel needs
  `cuda-toolkit[...]==13.5.0`, `cuda-pathfinder`, `nvidia-cudnn-cu13`, `nvidia-cusparselt-cu13`
  (it bundles no CUDA DLLs) but the Linux wheel declares other packages, so uv never installed them
  (`DLL load failed while importing _C`). They are declared in `worker/pyproject.toml` for
  Windows: copy them from the Windows wheel's `METADATA` on every torch bump. Linux needs `triton`
  from the nightly index for the same reason.
- **TorchScript is gone from torch 2.16 nightly**: `torch.jit.script` doesn't exist; Baidu's
  `deepencoder.py` decorates `quick_gelu` with it. Shim C1 in `worker/src/limn_worker/compat.py`
  (and R3 in the reference script). Expect more of these on every bump; each gets a numbered shim.
- Nothing else may use the GPU while measuring memory: ~1.0 GiB is already taken by the desktop
  and apps on the development machine (6.9 GiB free of 8.0).
- A shell hook halves `\\` inside bash heredocs (Sift): write code with backslashes through the
  Write/Edit tools.
- **Windows charges every GPU allocation to system commit** (2 GiB on CUDA = +2 GiB private), and
  PyTorch's cached GPU blocks count too: `empty_cache()` after loading. Judge RAM by the working set.
- **`safetensors.safe_open().get_tensor()` returns a view of a memory map**: a CPU tensor kept from it
  pins the whole file (7.9 GiB of working set here). The worker reads tensors with
  `tensorfile.py` (plain reads) instead.
- **Python's `Path.write_text` writes CRLF on Windows**: edit scripts must use `write_bytes` (or
  `open(..., newline="")`), or every line of a file changes (it happened to 16 files and to a
  llama.cpp source file on 2026-12-01).
- Never run a build and a measurement at the same time: compiling skews every timing.
- **Never measure free VRAM while our own engine is loaded**: it reads as taken. The window once
  re-planned the second trace around its own warm llama-server and restarted it with a
  2,048-token context (traces cut at 816 tokens). The warm engine's plan is reused; a new plan
  is measured only after stopping it (`app/src-tauri/src/main.rs::engine_for`).
- The window's end-to-end check: start it with `--config src-tauri/tauri.e2e.conf.json`
  (WebView2 DevTools on port 9334, never in a release), then `bun scripts/e2e-traces.ts`;
  `bun run smoke` checks the page code alone in headless Edge.
- **NVIDIA drivers from 2026 print "CUDA UMD Version: 13.5"**, older ones "CUDA Version: 12.4":
  parse both (`engine::driver_cuda`), or no GPU is found.
- **In `references/llama.cpp-svg`, `origin` is ggml-org** (pushes are refused); our fork is the
  remote `fork`. The upstream PR branch is `unlimited-svg-2048-view`; the engine Limn downloads
  is built from `limn-engine` (that branch plus `.github/workflows/limn-engine.yml`) on a push.
- GitHub's Apple Silicon runners can be "not acquired even after multiple attempts" (it
  happened with `macos-26` and `macos-latest`; `macos-15` got one in minutes): every workflow
  publishes what succeeded instead of waiting on macOS.
- **Test what users download from PowerShell (or the window), never from Git Bash**: Git
  Bash's PATH (`/ucrt64/bin`, `/usr/bin`) holds OpenSSL and other DLLs a user's Windows lacks.
  The first engine releases imported `libssl-3-x64.dll` from the runner, passed every test in
  Git Bash and failed in the window (0xC0000135). The engine workflow now fails a build whose
  files import anything but the system's, NVIDIA's or packed libraries.
- **GitHub's runners have no NVIDIA driver**: a CUDA binary there cannot start (0xC0000135, no
  `nvcuda.dll`) and Linux cannot link an executable against `libggml-cuda.so` (no `libcuda.so.1`)
  without `-Wl,--allow-shlib-undefined`. Check that the files were built; Limn runs
  `llama-server --version` when it installs one, on a machine with the driver.
- **The engine is built per GPU family** (`engine::FAMILIES`), each package with finished code
  for its GPUs only: 26 jobs of 20-55 minutes each (2026-12-01), about an hour in all, where
  one Windows build with all 13 architectures would take an estimated 3-4 hours (llama.cpp's
  default list, only 2 of them finished, took 2 hours), and each user downloads only their own
  GPUs' code.
- Measure a quantization recipe at the expert's **output** on real activations
  (`bench/eval/quant_variants.py`), not by weight error: they disagree (clipping).

## Releases (Sift)

- **Regular dependency & engine updates** (run before every Limn release): `bun scripts/update-deps.ts`
  (or `bun run update` in `app/`). It updates `Cargo.lock`, `app/bun.lock`, `worker/uv.lock`
  (latest PyTorch nightly on CUDA 13.5; copy any changed Windows wheel CUDA metadata into
  `worker/pyproject.toml`), and rebases our `llama.cpp` fork (`references/llama.cpp`,
  `references/llama.cpp-svg`, `references/llama.cpp-limn-engine`) onto latest `ggml-org/llama.cpp`
  `master`. Pass `--push-engine` to push `fork/master`, `fork/unlimited-svg-2048-view`, and
  `fork/limn-engine` so GitHub Actions publishes a fresh `limn-engine-<commit>` build.
- **Limn**: bump the version in `Cargo.toml`, `app/src-tauri/tauri.conf.json` and
  `app/package.json`, add its `## <version>` section to `CHANGELOG.md`, then Actions > Release >
  Run workflow (`publish` ticked). `X.Y.Z-dev.N` goes to the Dev builds lane, `X.Y.Z` to Releases.
  When GitHub assigned no Mac, run it again with `add_macos_to: vX.Y.Z...`: it builds the macOS
  app from that tag and adds it, with a re-signed `limn-release.json`, to the release.
  Everything is signed with the Minisign key 910DDA61A859C536 (secret `LIMN_RELEASE_KEY`; the
  maintainer keeps the key file offline, never in the repository).
- **The engine**: push `limn-engine` in the llama.cpp fork (rebased on the PR branch); its
  release `limn-engine-<commit>` is what `engine::latest()` installs. It holds one package per
  CUDA version (12.9, 13.5) and GPU family: `crates/limn-core/src/engine.rs::FAMILIES` and the
  workflow's build matrix are the same table, so change both together (an older Limn finds no
  package whose name it does not know).
- **The model files**: `scripts/publish-models.sh <folder>` uploads to
  `Nairod785/Unlimited-SVG-GGUF`; pin the printed revision in `catalog/unlimited-svg-gguf.toml`.

## Commits (Sift)

Conventional prefixes (`feat:`, `fix:`, `docs:`, ...); the message says why. State the cost of any
new dependency, thread or model call. A change to anything between the image and the SVG names
its golden result. End with a `Co-Authored-By:` line when an assistant wrote it.
