# Limn: the app, planned step by step

From the measured worker (Phase 0) to an app anyone can install: everything local, behind a window
built like Sift's. This file is the detailed plan for Phases 1-4 of `MASTER_PLAN.md`; each step
has a gate (what must be true before the next step starts). Numbers come from `docs/LEARNINGS.md`.

## 0. Where we start (2026-12-01)

- The model runs on the 8 GB laptop GPU, **byte-identical to Baidu's own script in bf16**, at
  **95-100 tok/s** (Baidu's script: 12 tok/s, and it needs 12.7 GiB). int8 (the 8 GB default) is
  inside bf16's own noise band at 75-78 tok/s; int4 runs at 123-128 tok/s in 1.9 GiB.
- A 2048x2048 image is read in ~1-2 s; a typical icon traces in ~4 s, a chart in ~11 s, a
  30,000-token drawing in ~7 min. RAM ~2-3 GiB. VRAM is checked before every trace; it never spills.
- What is missing is everything around it: installation, the window, folders, the long tail.

## 0.1 Decided (2026-12-01)

The app runs on **llama.cpp** (Sift's way): for now our fork's build
(`NairoDorian/llama.cpp@unlimited-svg-2048-view`, PR ggml-org/llama.cpp#33456), official builds once
the faithful 2048 view is merged. Target: **6-8 GB GPUs and 32 GB of RAM** (Q8_0 on 8 GB, Q4_K_M on
6 GB, `plan.rs`). The PyTorch worker stays as the exact reference for checks. The Rust core and
`limn trace` exist (crates/); the desktop window runs (`app/`, `bunx tauri dev`): Trace with
the live pen drawing, Engine, Models, Settings, Logs, About. Decode speed is never shown to users
(it depends on the machine). Next: Setup (first run), downloads of the engine build and the
model files, the result compare view, installers.

## 1. Principles (inherited from Sift, plus this model's own)

1. **Local only.** Tracing never touches the network. The network is used only when the user asks:
   install or update the runtime/engine, download the model, check for updates.
2. **The user's folders.** A runtime (or engine) folder and a models folder, chosen at Setup; no
   defaults; nothing in `%APPDATA%` but `settings.toml`; portable mode.
3. **One model, faithful.** Unlimited-SVG at the pinned revision, Baidu's preprocessing and
   generation settings; every speed-up proven byte-identical; lossy choices (int4) are named,
   measured and chosen by the user.
4. **The model's SVG is untrusted.** Shown only through `<img>` (never inline, never in a frame);
   the report flags scripts, event handlers and external references.
5. **No process outlives its job.** The worker (or llama-server) starts on the first trace, stays
   warm while the user works, stops when idle, dies with the app (Job Object / process group).
6. **Plain language** in every message, page and report.

## 2. The engine question: PyTorch worker or llama.cpp? (measured 2026-12-01)

The app has one **trace engine** behind a Rust trait, so the window and the command line do not
care which one runs. Track G measured both (docs/LEARNINGS.md, "track G"):

| | **PyTorch worker** (worker/, L1-L9) | **llama.cpp, Baidu's 2048 view** (Xylolabs' patch, local build) | llama.cpp mainline (+ draft PR #33436) |
|---|---|---|---|
| What runs | `uv run` -> Python 3.12 -> `limn_worker serve` | `llama-server` from the engine folder (Sift's manager as is) | same |
| Install | uv + Python + PyTorch nightly + CUDA libs: **~5 GB** | one build: **~0.3-0.6 GB** | same |
| Fidelity | **byte-identical to Baidu** (bf16) | drew the 4 golden images **at least as well as Baidu's bf16** (SSIM vs input 0.975-0.980 vs 0.931; the chart much better) | **not faithful**: tiled 1024 view, the logo drawn wrong (0.891) |
| Decode (this laptop) | bf16 95-100, int8 75-78, int4 123-128 tok/s | Q8_0 260-264, **Q4_K_M 328-342 tok/s** | 204-287 tok/s |
| Read the image | ~1-2 s | Q4_K_M 1.9 s; Q8_0 11-20 s at the 8 GB ceiling (SAM attention per head) | 1.5-1.9 s |
| Official build today | n/a | **no**: needs the 2048 view merged upstream | yes, once the PR lands, but unfaithful |

**Recommendation** (your call, section 9):
1. **Target llama.cpp**, Sift's way: one engine folder, official builds, no Python in the app,
   ~10x less to install, ~3x faster. The engine trait and Sift's `engine.rs` + `llm/` carry most of it.
2. **Get the faithful view upstream**: on PR #33436 (or a follow-up PR), the 2048 no-tile mode
   (Xylolabs' change) + SAM global attention in row blocks (our L2: 0.19 GiB instead of 1 GiB per
   head), with these measurements as the evidence. Outward-facing: only with your go, from your account.
3. **Keep the PyTorch worker** as the reference (golden checks, precision research) and as the
   fallback engine if upstream stalls: Phase 1 builds the trait with both behind it; the release
   ships whichever is official and faithful by then.
4. Development may use our local patched build (runtime/tools/, never shipped: Sift's rule, official
   builds only in a release).

## 3. The steps

### Phase 1: core + command line (no window yet)

| Step | What | Gate |
|---|---|---|
| **1.1 Worker `serve`** | JSON lines on stdin/stdout (section 5): `hello`, `load`, `trace`, `cancel`, `shutdown`; events `ready`, `loaded`, `stage`, `tokens` (batched every ~50 ms), `done`, `error`; Python's stdout redirected to stderr inside the worker so model prints can never corrupt the protocol; OOM, bad image and VRAM-limit errors as typed `error.kind` | a Python test drives 3 traces + a cancel + a shutdown through the pipe; golden bytes unchanged |
| **1.2 Rust skeleton** | `crates/limn-core` + `crates/limn-cli` from Sift: `paths.rs`, `config.rs` (`settings.toml`, priority flags > env > file > defaults), `events.rs`, `util.rs`, `build_info.rs`; `limn config show|path|set`, `limn doctor` (GPU, driver, CUDA, VRAM, disk) | `cargo test` green; config round-trips; doctor prints this machine |
| **1.3 Runtime manager** (`runtime.rs`, Sift's `engine.rs` pattern) | download the official uv build (pinned version + sha256), install Python 3.12 with it, `uv sync --frozen` the shipped `uv.lock` into `envs/<lock sha12>/` with progress; verify (`import torch`, CUDA visible, the vendored files' sha256); `current.txt` / `previous.txt`; rollback; remove. Every `UV_*`, `HF_*`, `TORCH_*` variable set by the app (MASTER_PLAN section 4) | fresh folder -> working environment on this machine; a broken lock leaves the active environment untouched |
| **1.4 Models manager** (`models.rs`, Sift's) | the catalog (13 files, sha256), resumable downloads, verify, delete, revision check | the 6.7 GB download resumes after a kill; a flipped byte is caught |
| **1.5 Worker supervisor** (`worker.rs` + `jobobject.rs`, Sift's `llm/`) | spawn via uv with the environment, handshake, load the chosen precision, idle stop (setting), crash -> one restart then a clear error, Cancel that never starts a model, kill-on-close | kill the app mid-trace: no process left; VRAM back to idle |
| **1.6 Trace pipeline** (`trace.rs`) + `limn trace <image>` | check the image (decodable, size, alpha, EXIF), send, stream, finalize: extract `<svg>`, **crop the viewBox to the image** (exact; `--keep-canvas`), width/height = image size, safety scan, write `<name>.svg` + `<name>.limn.txt` report (+ `<name>.raw.txt` when incomplete); `--json` events | **golden test through the CLI**: bf16 byte-identical to Baidu's reference on the golden set; int8/int4 identical to their recorded outputs |
| **1.7 Folder mode** (`batch.rs`) | a folder -> one SVG per image, the worker kept warm, skip up-to-date files (options recorded beside the SVG), Cancel between and inside files | 50 images traced, one cancelled midway, rerun skips the done ones |

### Phase 2: the window (Tauri 3 + SolidJS 2 + Bun, Sift's shell and ZER0's look)

| Step | What | Gate |
|---|---|---|
| **2.1 Shell** | Sift's `App.tsx`, Sidebar, Footer, theme/motion, `store.ts`, tauri-specta bindings, mock mode for UI work without a GPU | every page renders with mock data |
| **2.2 Setup** | four steps: runtime folder, models folder, install the runtime (progress per step: uv, Python, packages), download the model; then a **first trace** of a bundled test icon, compared with its known output ("your installation traces exactly like the reference") | a fresh Windows user account reaches a traced SVG without a terminal |
| **2.3 Trace page** | section 4; drop an image or a folder; presets; live drawing; Cancel; the result with compare tools | traced by hand: icon, chart, photo, a 20k-token drawing, a cancel, a VRAM-limited case |
| **2.4 Runtime / Models / Settings / Logs / About** | Sift's pages, adapted: environments instead of llama.cpp builds; precision chooser with each precision's measured numbers; worker idle stop; GPU sharing note | every setting has one control, on one page |
| **2.5 Audit** | Sift's `docs/AUDIT.md` routine: security (the SVG path), process lifetimes, folder rules, plain language, accessibility | audit findings closed |

### Phase 3: quality (measured gains only)
Loop guard already in; Continue after Cancel/crash from the saved token ids; a seed sweep that reads
the image once; cut-off XML repair offered as a separate, marked copy; region tracing for large
images (the 4K pelican); presets measured on the evaluation set; the importance matrix for int4
once a licence-clean calibration set exists.

### Phase 4: platforms and release
Linux (CUDA), macOS (MPS: measure), installers (NSIS first, then .deb/.AppImage/.dmg), signed
self-update (Sift's `updater.rs` + `sift-sign`), CI. The runtime is not bundled: Setup installs
it into the user's runtime folder (as Sift installs llama.cpp into the engine folder), so the
installer stays small.

## 4. The Trace page

```
+-------------+-------------------------------------------------------------------------+
| LIMN   | TRACE                                                                   |
|             |  +-------------------------------+  +--------------------------------+  |
| > Trace     |  | IMAGE                          |  | SVG (drawing as it is written) |  |
|   Runtime   |  |  chart.png  1200 x 800  RGB    |  |                                |  |
|   Models    |  |  [the image]                   |  |  [the partial SVG, via <img>]  |  |
|   Settings  |  |                                |  |                                |  |
|   Logs      |  +-------------------------------+  +--------------------------------+  |
|   About     |  Preset  [ Exact | Drawing | Photo ]   Precision  int8 (auto)   [Trace]  |
|             |  ######################------------  12,408 tokens  .  76 tok/s  .  2:43 |
|             |  reading the image > tracing > writing                       [Cancel] |
+-------------+-------------------------------------------------------------------------+
| worker: ready (int8)   GPU 61 %   VRAM 3.2 / 8.0 GB   RAM 2.9 GB          v0.1.0      |
+---------------------------------------------------------------------------------------+
```

- **Live drawing**: token text arrives in ~50 ms batches; the window keeps the raw text, cuts it
  at the last complete tag, closes the open tags from a running tag stack (O(new text) per
  update), and shows it as `<img src="blob:...">` about 8 times a second (old blob URLs revoked).
  Never inline: the drawing is untrusted until the safety scan, and even then.
- **Progress**: there is no total; the bar shows tokens against the cap, with tok/s and elapsed
  time; the stages (reading the image ~1-2 s, tracing, writing) as a line of steps.
- **Result**: side by side, a **wipe slider** (image | SVG) and an opacity overlay, synced zoom and
  pan; numbers (tokens, time, elements, groups, text labels found); Open, Reveal, Copy SVG, Save
  as, Trace again (another preset or seed); the report's warnings (loop stopped, cut at the cap,
  shortened for VRAM, unsafe elements found) in plain words.
- **Folder**: one row per image (thumbnail, status, tokens, time), the current one drawing live.
- **Messages people will see**, measured, never generic: "This GPU can hold 18,000 tokens at bf16
  right now (other apps use 1.3 GB). int8 holds 30,000: switch?"; "Stopped: the model was repeating
  ' 0 0 0' (loop). The SVG is cut; Continue or Trace again with Drawing."

## 5. The worker protocol (step 1.1)

One JSON object per line. App -> worker on stdin; worker -> app on stdout (the only writer: the
worker redirects `sys.stdout` to stderr at start, logs go to stderr, which the app saves to the log).

```
-> {"op":"hello"}
<- {"ev":"ready","worker":"0.1.0","torch":"2.16.0.dev...+cu135","device":"cuda:0","gpu":"RTX 4070 Laptop","vram_total":8.0,"vram_free":6.9}
-> {"op":"load","precision":"auto","patches":"default"}
<- {"ev":"loaded","precision":"int8-experts","seconds":5.1,"vram_gib":2.91,"ram_gib":1.8}
-> {"op":"trace","id":"7f3a...","image":"C:\\in\\chart.png","temperature":null,"seed":0,"max_new_tokens":30000}
<- {"ev":"stage","id":"7f3a...","stage":"read"}
<- {"ev":"stage","id":"7f3a...","stage":"trace","memory":{"sam_rows":512,"kv_capacity_tokens":31060,"limited_by_vram":false}}
<- {"ev":"tokens","id":"7f3a...","text":"<svg xmlns=...","n":64}
<- {"ev":"done","id":"7f3a...","stop":"end","n_tokens":821,"seconds":11.2,"decode_tok_per_s":76.1,"raw":"...","svg_ok":true,"peaks":{...}}
-> {"op":"cancel","id":"7f3a..."}     (stops at the next token; done arrives with stop "cancel")
-> {"op":"shutdown"}
```
Errors: `{"ev":"error","id":...,"kind":"oom|bad_image|vram|internal","message":"..."}`. The Rust
side keeps its own copy of the protocol types and a contract test runs both.

## 6. Settings (`settings.toml`)

| Section.key | Default | Meaning |
|---|---|---|
| `folders.runtime_dir` | empty | uv, Python, environments, caches |
| `folders.models_dir` | empty | the model (+ quantized copies when cached) |
| `trace.precision` | `"auto"` | auto / bf16 / int8-experts / int4-experts (auto: bf16 >= 12 GB, int8 8-11 GB, int4 below) |
| `trace.preset` | `"exact"` | exact (greedy) / drawing (0.3) / photo (0.6) |
| `trace.max_new_tokens` | `30000` | Baidu's cap |
| `trace.loop_guard` | `true` | stop a trace stuck repeating (no token changed before it) |
| `trace.keep_canvas` | `false` | keep the 1024 square with the grey bars instead of cropping to the image |
| `trace.keep_raw` | `false` | always write `<name>.raw.txt` |
| `worker.idle_minutes` | `10` | stop the worker (free VRAM and RAM) after this long without work |
| `updates.*` | as Sift | |

## 7. What comes from Sift, file by file

| Sift | Limn | Change |
|---|---|---|
| `paths.rs`, `config.rs`, `docs/settings.md` | same | sections above |
| `engine.rs` (llama.cpp builds) | `runtime.rs` (uv + Python + environments); `engine.rs` itself only if track G wins | same check / install / verify / switch / rollback flow |
| `models.rs`, `catalog/*.toml` | as is | one model |
| `llm/mod.rs`, `llm/jobobject.rs` | `worker.rs`, `jobobject.rs` | JSON lines instead of HTTP |
| `batch.rs`, `events.rs`, `meters.rs`, `doctor.rs`, `updater.rs`, `sift-sign` | as is or adapted | |
| app shell, Sidebar, Footer, Setup/Models/Engine/Settings/Logs/About, `ui.tsx`, `store.ts`, `format.ts`, `mock.ts`, tauri-specta | as is or adapted | Convert -> Trace; Engine -> Runtime |
| `scripts/precommit.ts`, `update-deps.ts`, `release.yml`, `.githooks` | adapted | + `uv lock --check`, the worker's Python tests |

## 8. Tests

- **Golden** (every change between the image and the SVG): bf16 byte-identical to Baidu's own
  output on the golden set; int8 and int4 byte-identical to their recorded outputs; run through the
  CLI from Phase 1.6 on.
- **Stress**: `dense.png` (loops: the guard must stop it), a VRAM-limited run (another process
  holding memory), a cancel mid-trace, a crash (kill the worker) -> clear message, no leftovers.
- **Protocol contract**: the same JSON fixtures parsed by Python and Rust.
- **UI**: every page walked by hand with mock data, then live (Sift's routine).

## 9. Open questions for you

0. **The engine** (section 2): target llama.cpp and propose the faithful view upstream (recommended),
   or ship the PyTorch worker first?
1. The name: "Limn" / `limn` is still a placeholder.
2. Output default: next to the image (`<name>.svg`), or an output folder like Sift's Markdown?
3. Do you want the Continue button (resume a cut trace) in the first version, or Phase 3?
4. The evaluation set: your own images (diagrams, logos, photos) and the 4K pelican.
