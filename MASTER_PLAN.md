# Limn: Master Plan

*Limn*: to draw the outline of; to depict in clear lines. A cross-platform desktop app and command line that run
Baidu's **Unlimited-SVG** locally: drop in an image, watch it redraw itself as an editable SVG.
Structure, rules and habits follow **Sift** (`PROJECTS\Sift-PDF-to-MD`).

## Start here

- **Status (2026-12-01): Phase 0 nearly done.** The worker (`worker/`, uv, PyTorch nightly CUDA
  13.5) runs Unlimited-SVG on the 8 GB laptop GPU **byte-identical to Baidu's script in bf16**
  (lossless patches L1-L9: 6.70 GiB peak instead of 12.66, ~2-3 GiB RAM instead of ~8-12, VRAM
  checked before every trace, never a spill) and **~3x faster than at the start: bf16 95-100
  tok/s, int8 75-78 (the 8 GB default, inside bf16's noise band), int4 123-128 (1.9 GiB)**. Every
  number: [docs/LEARNINGS.md](docs/LEARNINGS.md), with what others did with the model. In progress:
  track G (llama.cpp, bench/llamacpp/). Next: Phase 1 (docs/APP_PLAN.md).
- **The app, step by step (Phases 1-4, each step with its gate): [docs/APP_PLAN.md](docs/APP_PLAN.md)**
- What Baidu ships, with line references and the memory math: [docs/REFERENCE_ANALYSIS.md](docs/REFERENCE_ANALYSIS.md)
- Phase 0, Fit & Quantize, in detail: [docs/QUANTIZATION_PLAN.md](docs/QUANTIZATION_PLAN.md)
- The pinned model files: [catalog/unlimited-svg.toml](catalog/unlimited-svg.toml)
- Working rules for agents and people: [AGENTS.md](AGENTS.md)
- `references/` (git-ignored): `Unlimited-SVG/` (GitHub, full clone) and `hf-Unlimited-SVG/`
  (Hugging Face code and tokenizer, weights left as a pointer).

## 1. The idea in one page

Unlimited-SVG (Baidu, MIT, 2026-12-01) is DeepSeek-OCR retrained to write SVG: a 2048 x 2048 image
goes in as 1,024 vision tokens, a mixture-of-experts decoder (3.34B params, ~0.5B active) writes
the SVG token by token, often more than 10,000 tokens. Baidu ships two Linux-only scripts. This
project turns that into an app anyone can run on Windows, Linux or a Mac:

```
 first run   choose a runtime folder and a models folder -> GPU detected -> Install:
             uv -> Python 3.12 -> locked packages -> model (6.7 GB, verified) -> quantized copy
 every run   drop an image (or a folder) -> pick Exact / Drawing / Photo -> Trace
             the right pane draws the SVG live as tokens stream in, with tokens/s and VRAM
 result      <name>.svg next to the image + a short report; overlay slider to compare;
             Open, Copy, Reveal, Re-trace with another preset
```

The Trace page, as I imagine it:

```
+-------------+----------------------------------------------------------------+
| LIMN   | TRACE                                                          |
|             | +---------------------------+  +---------------------------+   |
| > Trace     | |                           |  |  ...the SVG drawing       |   |
|   Runtime   | |  input, as the model      |  |  itself as the tokens     |   |
|   Models    | |  sees it (2048, grey bars)|  |  arrive (throttled ~10/s) |   |
|   Settings  | |                           |  |                           |   |
|   Logs      | +---------------------------+  +---------------------------+   |
|   About     | [ Exact | Drawing | Photo ]   precision: int8-experts  [Cancel]|
|             | 12,408 / 30,000 tokens  .  38 tok/s  .  0:05:26                |
+-------------+----------------------------------------------------------------+
| CPU 12%   RAM 9.1 GB   GPU 97%   VRAM 4.9 / 8.0 GB                           |
+------------------------------------------------------------------------------+
```

Live drawing works because the browser can render a partial SVG once the open tags are closed:
the window keeps the longest prefix that ends at a tag boundary, closes what's open, and shows it.

## 2. Decisions

| Id | Decision | Why |
|---|---|---|
| D1 | **One model**: Unlimited-SVG at a pinned revision (`catalog/unlimited-svg.toml`) | Sift's rule: one job, done well; no model hub |
| D2 | **Python only through uv, always**: uv installs Python, creates the environment (`uv sync --frozen` from a shipped `uv.lock`), runs the worker (`uv run --frozen --no-sync`), runs bench scripts (`uv run --no-project python -I`). Never pip, never a system Python, never conda | one reproducible path on every OS |
| D3 | **Folders are the user's**: a runtime folder (uv, Python, environments, every cache) and a models folder, chosen in Setup or with the CLI; no defaults, nothing in `%APPDATA%`/`~/.cache` but `settings.toml`; portable mode with `Data/` | Sift's section 5, word for word in spirit |
| D4 | Python runs in a **worker child process**, not inside the app (no PyO3) | a crash or an out-of-memory kills the worker, not the window; stopping it frees the VRAM; the environment can be swapped without restarting |
| D5 | The worker runs **vendored model code** (Baidu's files at the pinned revision + numbered patches in `worker/vendor/PATCHES.md`), never `trust_remote_code` | no downloaded code is ever executed; every patch is reviewable |
| D6 | **Reference fidelity**: preprocessing and generation settings exactly as Baidu's README; a lossless change keeps the golden set byte-identical | Sift's "accuracy first, never traded for speed" |
| D7 | **Fit first, then quantize, measured** (Phase 0) | the shipped code needs ~12 GiB at its peak; your GPU has 8 |
| D8 | Backends: **Transformers** (the worker: exact, built), **llama.cpp** (track G measured: 3-4x faster, at least as faithful with Baidu's 2048 view, but that view is not in official llama.cpp yet: docs/APP_PLAN.md section 2), vLLM dropped for now |
| D9 | **Sift's stack and look**: Rust core + CLI, Tauri 3 + SolidJS 2 + Bun, tauri-specta typed commands, ZER0's design | most of the plumbing already exists in Sift (section 9) |
| D10 | **A model's SVG is untrusted**: shown only through `<img>` (no scripts, no external loads, ever); the report flags `<script>`, `on*=` handlers and external references | an SVG is a document that can carry code |
| D11 | **Local only while tracing**: `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `UV_OFFLINE` set by the app | the network only on explicit Setup/Update/Download actions |
| D12 | Platforms in order: **Windows x64 + NVIDIA** (this machine), Linux x64 + NVIDIA, macOS Apple Silicon (MPS); CPU allowed with an honest time estimate | where it can be measured first |
| D13 | **PyTorch: always the newest nightly, CUDA 13.5** (`whl/nightly/cu135`; macOS: `whl/nightly/cpu`), pinned exactly in `uv.lock` and bumped on purpose; the rest at Baidu's pins (Python 3.12, transformers 4.46.3) | the maintainer's rule (2026-12-01); covers RTX 50; transformers is held by the model code's old APIs. Nightlies get pruned from the index: a stale lock is re-locked, never replaced by a stable torch |

## 3. Architecture

### 3.1 Processes

```
limn.exe / limn-app.exe        one Rust core (crates/limn-core), two front ends
 |                                     (command line, Tauri 3 window); same options, same settings
 +-- uv (official astral-sh build, pinned + sha256, in the runtime folder)
 +-- worker child: uv run -> Python 3.12 -> limn_worker          started on the first job,
     |   JSON lines in on stdin, out on its own channel              kept warm across a folder,
     |   (the model code prints to stdout: fd 1 goes to stderr)     stopped when idle, killed with
     |                                                               the app (Job Object / process
     +-- backend "transformers": vendored code + patches             group + stdin EOF)
     +-- backend "vllm" (Linux): `vllm serve` child + streaming client
```

### 3.2 One image

```
 image
  1 check ........ Rust: decodable? size, alpha, EXIF, sha256 (the job id)
  2 prepare ...... worker, Pillow, Baidu's code word for word: exif_transpose, flatten alpha
  |                onto white, pad to 2048 (BICUBIC, grey 127)
  3 read image ... vision encoder -> 1,024 tokens (SAM attention in row blocks: L2), then the
  |                encoder is parked in RAM (L4)
  4 trace ........ greedy (Exact), or the README's temperatures (Drawing 0.3, Photo 0.6, seeded);
  |                up to 30,000 tokens; batched token events every ~50 ms; Cancel stops at the
  |                next token and keeps the partial output
  5 extract ...... first <svg ...>...</svg> + XML parse (Baidu's rule); stop reason
  |                (end / token cap / loop / cancel); safety checks (D10)
  6 write ........ <name>.svg; <name>.raw.txt only when incomplete or --keep-raw;
                   <name>.limn.txt report: tokens, time, precision, preset, warnings
```

To check in Phase 0: whether the SVG's coordinates cover the whole 2048 canvas, grey bars
included. If so, the written file gets a viewBox cropped to the image (paths untouched;
`--keep-canvas` to opt out).

### 3.3 The worker protocol

Requests: `load {precision, device}`, `trace {id, image, preset|temperature, max_tokens, seed}`,
`cancel {id}`, `shutdown`. Events: `ready {device, torch, vram_total, vram_free}`,
`loaded {seconds, vram}`, `stage {id, prepare|read|trace}`, `tokens {id, text, n}`,
`done {id, svg, raw, n_tokens, stop, seconds, peak_vram}`, `error {id, kind: oom|bad_image|..., message}`.
Typed on both sides; one JSON object per line; `docs/protocol.md` once it exists.

## 4. Folders and settings

| Folder | Holds | Set by |
|---|---|---|
| **Runtime folder** | `uv/<version>/uv(.exe)`; `python/` (uv-managed CPython); `envs/<backend>-<lock sha12>/`; `cache/uv`, `cache/hf`, `cache/torch`, `cache/triton`; `current.txt`, `previous.txt` (environment rollback, like Sift's engine) | Setup, Runtime page, `limn runtime folder <path>` |
| **Models folder** | `Unlimited-SVG/` (pinned files, `.part` while downloading), `Unlimited-SVG/quant/` (locally made quantized copies) | Setup, Models page, `limn models folder <path>` |
| Output | `<name>.svg` + report next to the input, or `-o` | per job |
| Settings | `settings.toml` in the app's config folder, or `Data/` beside the executable with a `portable` file | |

The worker gets every variable from the app, never from the user's shell:

| Variable | Value | Why |
|---|---|---|
| `UV_PYTHON_INSTALL_DIR` | `<runtime>/python` | Python lives in the chosen folder |
| `UV_PROJECT_ENVIRONMENT` | `<runtime>/envs/<backend>-<lock sha12>` | a new lock makes a new environment; the old one is the rollback |
| `UV_CACHE_DIR` | `<runtime>/cache/uv` | same disk as the environments, so uv hard-links instead of copying (no double space) |
| `UV_PYTHON_PREFERENCE=only-managed`, `UV_NO_CONFIG=1` | | never a system Python, never the user's uv config |
| `UV_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1` | while tracing | D11 |
| `HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `XDG_CACHE_HOME` | under `<runtime>/cache/` | nothing lands in the home folder |
| `PYTHONUTF8=1`, `PYTHONNOUSERSITE=1` | | cp1252 crashed on the tokenizer's tokens; no user site-packages |

Disk: model 6.7 GB, Python environment ~5 GB, quantized copy 2.5-3.7 GB: Setup says "about 15 GB".

## 5. The worker project (`worker/`)

`pyproject.toml` + `uv.lock` + `.python-version` (3.12), package `limn_worker/` (protocol,
prepare, generate, quantize, backends) and `vendor/unlimited_svg/` (Baidu's four Python files at
revision `b75458ab`, MIT notice kept, patches L1-L6 and the quantized linear as numbered, separate
changes). One lock for all platforms: torch comes from the PyTorch CUDA index on Windows/Linux
(`cuda` extra) or the CPU index (`cpu` extra, declared conflicting with `cuda`), and from PyPI on
macOS (MPS). The app copies `worker/` into the runtime folder per version, so the installed app's
own folder stays read-only.

## 6. The window

Setup (first run: the two folders, GPU check, Install with one progress line per step), **Trace**
(the page above; single image or folder queue), Runtime (uv, Python, environment: status, repair,
roll back, remove), Models (download, verify, quantized copies, delete), Settings (precision:
auto / bf16 / int8-experts / 4bit-experts with each one's measured numbers; presets; updates),
Logs, About (licences: Baidu MIT, DeepSeek-OCR MIT). Footer meters as Sift's.

## 7. Command line

```bash
limn setup --runtime-dir <dir> --models-dir <dir> [--backend auto|cuda|mps|cpu|vllm]
limn trace <image|folder> [-o <out>] [--preset exact|drawing|photo] [--temperature T]
               [--max-tokens N] [--precision auto|bf16|int8-experts|4bit-experts] [--keep-raw] [--json]
limn <image>                                  # same as limn trace <image>
limn runtime status | install | verify | rollback | remove <env> | folder [<dir>]
limn models  status | download | verify | quantize [<rung>] | delete | folder [<dir>]
limn doctor                                   # GPU, driver, VRAM, uv, Python, env, hashes
limn config  show | path | set <section.key> <value>
limn dev prepare <image> <out.png>            # the exact 2048 input the model sees
```

## 8. Phases

| Phase | What | Gate |
|---|---|---|
| **0 Fit & Quantize** (on this machine) | 0A worker env with Baidu's pins in dev `runtime/`, model in dev `models/`; Baidu's `infer_hf.py` run **unchanged** on 3 images: does it fit, spill or fail; time; tokens/s. 0B vendored code + L1-L5: outputs identical, peak VRAM per stage. 0C evaluation harness, noise band, quantization ladder (docs/QUANTIZATION_PLAN.md). 0D speed: a no-sync MoE decode + CUDA graphs (Nynxz/NidAll reach ~150 tok/s on big GPUs that way), then speculative decoding from the SVG's own repetition; both measured against the noise band and offered as a named speed option. 0E coordinate space; newer torch vs 2.6. Track G (llama.cpp) in parallel: shown feasible by Xylolabs' 14 kB llama.cpp patch (2048 no-tile view, pre-resized position tables, SAM per head); our part would be proposing it upstream. | a default precision for 8 GB with its numbers in `docs/LEARNINGS.md`, and your go |
| 1 Core + CLI | settings, folders, runtime manager (uv download + verify, Python, `uv sync --frozen`, rollback), models manager (resumable sha256 downloads, local quantization), worker supervisor, trace pipeline, folder mode, report, doctor, golden test | golden set identical through the CLI |
| 2 Window | Setup, Trace (live drawing), Runtime, Models, Settings, Logs, About; typed commands; mock preview | every page walked by hand |
| 3 Quality | render-and-compare in the report (resvg, similarity to the input), measured retry policy for loops and cap hits, presets measured on the evaluation set, the pelican demo; from others' engines: a loop watchdog (stop reported as `loop`), "Continue" after Cancel/crash from the saved token ids, read the image once for several seeds, cut-off XML repair offered as a marked copy, grey padding removed from the viewBox, region tracing for 4K inputs | measured gains only |
| 4 Platforms and release | Linux, macOS (MPS), vLLM backend, installers (NSIS, .deb, .AppImage, .dmg), signed self-update, CI | installers built in CI |

## 9. What comes from Sift

| Sift | Here |
|---|---|
| `paths.rs` (settings, portable mode, user folders without defaults) | same; `runtime_dir` replaces `engine_dir` |
| `config.rs`, `docs/settings.md` | same pattern: `[folders] [runtime] [trace] [precision] [updates]` |
| `engine.rs` (official builds: check, download, verify, use, roll back, remove) | `runtime.rs`: official uv build, Python, one environment per lock, `current.txt`/`previous.txt` |
| `models.rs` + `catalog/*.toml` (pinned revision, resumable, sha256) | as is, one catalog file |
| `llm/mod.rs` + `llm/jobobject.rs` (child supervisor, kill-on-close, idle stop) | `worker.rs` + `jobobject.rs` as is |
| `meters.rs`, `events.rs`, `updater.rs` + `sift-sign` | as is |
| app: `ui.tsx`, Sidebar, Footer, Setup/Models/Engine/Settings/Logs/About pages, `store.ts`, tauri-specta fork | as is or adapted |
| `scripts/precommit.ts`, `update-deps.ts`, `gen-icons.ts`, `install/*`, `release.yml`, `.githooks` | as is or adapted (+ `uv lock --check`) |

## 10. Risks

| Risk | Answer |
|---|---|
| The 8 GB fit is computed, not measured | Phase 0's first gate |
| Quantization hurts coordinates | measured against BF16's own noise band; lossy rungs only by explicit choice |
| Transformers path is slow (minutes per image) | the live view; L6; vLLM on Linux; track G |
| transformers 4.46.3 pinned for good | vendored code can be ported later, measured like any change |
| torch 2.6 lacks RTX 50 support | D13: newer torch once proven identical |
| MPS untested by Baidu (BF16, SDPA with a bias) | measured in Phase 4 on a Mac; 16 GB unified memory fits Q0 |
| A model SVG carries a script | D10 |
| Windows spills to shared memory instead of failing (slow, silent) | done: before every trace the worker sizes the SAM block and the KV cache to the free VRAM, grows the cache only after re-checking, and stops with `stop: "vram"` instead of spilling |
| Other apps take VRAM mid-session (measured: Fusion 360 + Firefox, 1.3 GiB) | the same checks; the bf16 trace length is shortened and said; int4/int8 leave room |

## 11. Open questions

1. The name: "Limn" / `limn` is a placeholder.
2. Same stack as Sift (Tauri 3 alpha, SolidJS 2, Bun)? Recommended.
3. Platform order Windows -> Linux -> macOS?
4. vLLM backend: keep it for big Linux GPUs, or drop it?
5. Start Phase 0? It downloads 6.7 GB of model and ~5 GB of Python packages into git-ignored
   `runtime/` and `models/` here.
6. Images for the evaluation set: any of yours (diagrams, logos, photos)? And which tool should make
   the 4K pelican?
7. Later: publish the quantized copy on your Hugging Face account, or always quantize locally?

## 12. Stack and versions (starting points)

Rust 1.99+ (edition 2024), Tauri 3 alpha, SolidJS 2, Bun 1.4+, uv 0.13.7 (this machine), Python 3.12.16
(uv-managed), torch 2.16.0.dev20261130+cu135 (nightly), torchvision 0.30.0.dev20261130+cu135,
transformers 4.46.3, tokenizers 0.20.3, safetensors 0.8.0, pillow 13.0.0, einops 0.8.2, addict 2.4.0,
easydict 1.14, accelerate 1.16.0. GPU here: RTX 4070 Laptop, 8,188 MiB, driver 621.40; ~1.0 GiB
already used by the desktop and other apps, so **~7.0 GiB free** is the real budget.
