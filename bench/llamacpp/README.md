# Track G: can official llama.cpp run Unlimited-SVG well enough to replace the Python worker?

Why it matters: Sift runs no Python. Its models are official llama.cpp builds (`llama-server`)
started from the user's engine folder. If llama.cpp traces Unlimited-SVG faithfully and fast, SVG
Works can be built the same way: no PyTorch, no uv environment, no 5 GB of Python packages, one
engine shared with Sift's design. If not, the PyTorch worker (worker/, L1-L9) stays.

## What is compared (same images, same prompt `<image> SVG:`, greedy, 30,000-token cap)

| Variant | Source | Image path | Question |
|---|---|---|---|
| **PyTorch worker** (reference) | worker/, bf16 = Baidu's bytes; int8 default | Baidu's 2048x2048 global view, no tiles | the bar |
| **A: mainline + PR #33436** | `references/llama.cpp-pr`: master `c82b798` + the draft PR's conversion (13 lines, no C++ change) | mainline DeepSeek-OCR preprocessing: as Unlimited-OCR (a global view + up to 32 tiles), **not** Baidu's | what official llama.cpp would do if the PR is merged as is |
| **B: Xylolabs' patch** | `references/llama.cpp-xylo`: `ce94c09` + `llama.cpp-unlimited-svg.patch` (Hugging Face `Xylolabs/Unlimited-SVG-GGUF`, read before use) | a single 2048 view, no tiles, position tables pre-resized at conversion, SAM attention per head | what a faithful upstream change would give |

Quantizations: Q8_0 (closest to our int8) and Q4_K_M (closest to int4), converted by us from the
sha256-verified BF16 file (`catalog/unlimited-svg.toml`), not downloaded.

## Measured for each

- M3: valid SVG, finished, tokens; M4: SSIM vs the input and vs the bf16 reference (bench/eval/compare.py);
  M2: first character that differs from the bf16 reference.
- Speed: prompt (image) time, decode tok/s, total; peak VRAM (nvidia-smi), RAM.
- The long case: `dense.png` (loops in every PyTorch precision; where does llama.cpp loop?).

## Steps

1. Build both (`bench\llamacpp\build.cmd <src> <out>`, CUDA sm_89, into git-ignored `runtime/tools/`).
2. Convert: text model once (same for A and B), one mmproj per variant; quantize with `llama-quantize`.
3. Run `llama-mtmd-cli` on the golden images (input prepared exactly as the worker's `prepare()`),
   collect outputs into `bench/out/llamacpp-<variant>-<quant>/<image>/output.txt`, compare.

Results go to docs/LEARNINGS.md; the decision (worker stays, or the app moves to llama.cpp) to
MASTER_PLAN.md. Never shipped from here: an app would use official builds only (Sift's rule), so
variant B counts only if its change is proposed upstream and merged.

## Results (2026-12-01; full table in docs/LEARNINGS.md, "track G")

- **A (mainline + PR)**: 204-287 tok/s, but the tiled 1024 view draws the logo wrong (SSIM vs input
  0.80-0.82 on it; mean 0.891 vs bf16's 0.931). Not faithful.
- **B (Xylolabs' 2048 view)**: Q8_0 260-264 tok/s, Q4_K_M 328-342 tok/s; SSIM vs input mean
  0.975-0.980, the chart drawn better than Baidu's own bf16. Reading the image: 1.9 s on Q4_K_M,
  11-20 s on Q8_0 at the 8 GB ceiling (SAM attention per head).
- Both loop on `dense.png` like every PyTorch precision.
- Runner: `run_server_eval.py` (llama-server, native `/completion`, the media marker read from
  `/props` since it is random per start). `run_eval.py` (llama-mtmd-cli) works but prints no timings.
