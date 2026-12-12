# Learnings: what was measured

Every number here comes from a run, with its command. Machine: RTX 4070 Laptop GPU (8,188 MiB,
~1.0 GiB already used by the desktop and apps, so 6.9 GiB free), i9-13900H, 31.6 GB RAM,
Windows 11. Stack: Python 3.12.16 (uv), torch 2.16.0.dev20261130+cu135 (nightly), CUDA 13.5,
cuDNN 9.28, transformers 4.46.3. Model: `baidu/Unlimited-SVG` @ `b75458ab`, BF16.

## 2026-12-01: Phase 0A/0B, first image (`icon.png`, 512x512 flat icon)

Commands: `bench/reference/run.sh bench/eval/images/icon.png bench/out/ref/icon` (Baidu's script,
changes R1-R3 only) and `bench/run_worker.sh bench/out/bf16 bench/eval/images/icon.png [-- --sam-rows N]`.

| | Baidu, unchanged | Worker, L1-L5, SAM rows 1024 | rows 512 | rows 256 |
|---|---|---|---|---|
| Output vs reference | (the reference: 266 tokens + EOS, 667 bytes) | **byte-identical** | **byte-identical** | **byte-identical** |
| Load | 8.7 s, 6.305 GiB on the GPU | 3.2 s, 5.239 GiB | | |
| Peak, reading the image | 12.660 GiB (PyTorch), 13.287 reserved | 7.079 GiB | **6.704 GiB** | 6.534 GiB |
| Peak, tracing (267 tokens) | | 5.397 GiB | 5.397 GiB | 5.397 GiB |
| Trace time | 21.9 s (12.2 tok/s overall) | 14.9 s | **8.6 s** | 9.0 s |
| Decode speed | | 39.4 tok/s | 39.3 tok/s | 36.1 tok/s |
| Device peak (nvidia-smi, includes ~1 GiB of other apps) | 7,824 MiB | 7,782 MiB | | |

What this says:
- **The memory analysis holds.** Computed 12.2 GiB for the unchanged code's image step, measured
  12.66. With 6.9 GiB free, **Windows did not fail: it spilled ~5.5 GiB into shared system memory**
  (device stayed at 7.8 GiB while PyTorch held 12.7). Slow and silent, as feared; the worker must
  detect it, never rely on it.
- **L1-L5 are lossless on this image**: same 266 tokens, same bytes. Default SAM block = 512 rows
  (lowest peak that is not slower; 1024 rows still spilled a little at 7.08 GiB).
- Decoding runs at ~39 tok/s with Baidu's Transformers code: a 10,000-token SVG would take ~4-5 min.
- The image step's transient beyond the weights is ~0.7 GiB at 512 rows (5.99 GiB of weights with
  the encoder back on the GPU).

## 2026-12-01: the first golden set (4 images), lossless

`icon` (512x512), `chart` (1200x800 bar chart), `diagram` (1600x1000 flowchart), `transparent`
(800x400 RGBA logo); `bench/eval/make_synthetic.py`. Reference: Baidu's script (R1-R3) ->
`bench/out/ref/`; worker with L1-L5, 512 SAM rows -> `bench/out/bf16/`.

| Image | Tokens | Baidu: trace s (spilled) | Worker: trace s | Worker decode tok/s | Identical |
|---|---|---|---|---|---|
| icon | 267 | 21.9 | 9.1 | 38.0 | **yes** |
| chart | 859 | 36.3 | 27.0 | 33.7 | **yes** |
| diagram | 752 | 32.8 | 24.7 | 32.4 | **yes** |
| transparent | 448 | 24.5 | 14.9 | 33.4 | **yes** |

Worker peaks, every image: 6.704 GiB reading, 5.501 GiB prefill, 5.40-5.43 GiB tracing (<900 tokens).
Baidu's: 12.660 GiB every image (spilled). **4/4 byte-identical: L1-L5 are the default.**

### Output coordinate space (0E): answered
Always `width="1024" height="1024" viewBox="0 0 1024 1024"`: the whole padded square, grey bars
included, at half the model's 2048 input. The model never paints the bars: its background covers the
image's own area exactly (chart 1200x800: `M0 171H1024V853H0Z`, i.e. 683 = 1024 x 800/1200 tall,
centred). **So the app can crop the viewBox to the image's area (`0 171 1024 683` here) and set
width/height to the image's own size: an exact, path-free change.**

### What the model is good at (seen on these 4)
- **Text: exact.** Every word and number is a real `<text>` element with a `data-ocr` attribute
  (DeepSeek-OCR's inheritance): chart title, ticks, Q1-Q5, 42/67/55/88/73, all six flowchart labels.
- **Geometry: approximate on charts.** Bar heights snapped to a few levels (42 drawn at ~54 %), grid
  lines and ticks misplaced, one tick ("10") invented. Flat shapes (icon, logo): near-exact.
- Groups get meaningful ids (`rounded-tile`, `confirmation-badge`, `revenue-bars`, `flow-connectors`).

## 2026-12-01: quantization, first measurements (Q1 int8, Q3 int4)

Weight error (`bench/eval/weight_error.py`, all 2,112 expert matrices, CPU): **int8 per-row RTN
0.81 % mean (max 1.02 %)**, **int4 group-64 RTN 9.15 % (max 9.75 %)**. Flat across all 11 layers and
the three projections: no layer stands out, nothing to keep at higher precision by sensitivity.

Memory and speed (`bench/run_worker.sh ... -- --precision P`):

| | bf16 | int8-experts | int4-experts |
|---|---|---|---|
| GPU after load | 5.239 GiB | **2.958 GiB** | **2.061 GiB** |
| Peak reading | 6.704 | 4.419 | 3.525 |
| Peak tracing (<900 tokens) | 5.43 | 3.15 | 2.26 |
| Decode tok/s | 32-38 | 24-27 | 16.5-17.4 |

Quantization costs speed on this path (dequantizing on every call), as expected: it buys memory.

**M1, teacher-forced flips** (`bench/eval/teacher_forced.py`, reference = the bf16 tokens, 2,326
positions over the 4 images, chunks of 512):

| | Flips | numbers | words | structure | Mean NLL |
|---|---|---|---|---|---|
| **bf16 vs itself** (chunked vs one-by-one) | 82 (3.53 %) | 81 | 0 | 1 | 0.209 |
| int8-experts | 96 (4.13 %) | 93 | 2 | 1 | 0.224 |
| int4-experts | 136 (5.85 %) | 113 | 22 | 1 | 0.253 |

**The noise band is wide: bf16 disagrees with itself on 3.5 % of positions**, nearly all numbers.
Coordinates are often near-ties, and the order of floating-point sums tips them. So byte identity is
the right test for lossless changes only; for lossy ones, M1 against this band and M4 decide.
int8 sits 0.6 points above the band; int4 2.3 points, and starts flipping words.

**The int4 word flips are ordering, not reading**: the free-running int4 SVGs contain every label
right (chart: values written before axis labels; diagram: "yes" written earlier). No misspelling in
any precision. bf16's invented "10" tick is absent from both quantized charts.

**M4, SSIM vs the input** (resvg renders at 512, image area only):

| Image | bf16 | int8 | int4 |
|---|---|---|---|
| icon | 0.979 | 0.942 | 0.974 |
| chart | 0.881 | 0.897 | 0.919 |
| diagram | 0.885 | 0.873 | 0.927 |
| transparent | 0.978 | 0.980 | 0.976 |
| mean | 0.931 | 0.923 | 0.949 |

Four images cannot rank these (int4 "winning" is luck at n = 4); they do say neither quantization
visibly damages flat graphics, text or diagrams. Still to measure: long outputs, photos, the pelican.

## 2026-12-01: long output, bf16 (`dense.png`, 300 shapes on a gradient): 112 minutes, spilled

`bench/run_worker.sh bench/out/dense-bf16 bench/eval/images/dense.png`: the session reported it
stopped at 25,500 tokens (~64 min) when system RAM ran critically low, and the int8/int4 runs queued
after it never started. **Correction (read later from its metrics.json): the worker itself kept going
and finished: 30,000 tokens (the cap) in 6,727 s = 112 min, 4.46 tok/s**, ending in a `0 0 0 ...` loop.
Device memory sat at 7.85-7.90 GiB of 8.0 from minute 10 on; GPU load rose from ~40 % (early,
overhead-bound) to 95-100 %; 33 tok/s on short outputs.

Why (two causes, both on the plan's own terms):
1. **The KV cache outgrew VRAM.** 25k tokens = 1.43 GiB on top of 5.24 GiB of weights plus
   transients: Windows spilled into shared memory, which is system RAM, hence the memory pressure.
2. **Transformers' DynamicCache rebuilds itself every token** (`torch.cat` per layer): at 25k tokens,
   ~1.5 GB of copying per token, quadratic over the run, and worse across PCIe once spilled.

Consequences:
- **L7 (next, lossless): a KV cache allocated once** for prompt + max tokens, written in place: no
  copies, no fragmentation, same values (proven by the golden set like L1-L5). 31k tokens = 1.78 GiB
  allocated up front, so the worker knows before tracing whether it fits.
- **On 8 GB, bf16 cannot hold a 30k-token trace without spilling**; int8 experts (2.96 GiB) can
  (2.96 + 1.78 + transients ~ 5.2 GiB). This is the strongest argument yet for int8 as the 8 GB default.
- The worker must check free VRAM against the worst case before starting, and say so, never spill.
- Long stress runs must not leave the machine short of RAM: run them one at a time, with the
  spill detection in place first.

## 2026-12-01: after the long run: the KV cache, RAM, and a fast 4-bit

### L7, the static KV cache, and fitting the GPU (worker/PATCHES.md)
- `bench/out/bf16-L7`: **4/4 byte-identical to Baidu** with L7 (`kvcache.StaticKV`). Attention on a
  view of a larger buffer gives the same bits as on a contiguous tensor (probe: scores and output
  `torch.equal`). Same speed on short outputs: chart 30.95 tok/s with L7, 30.57 without (back to back).
- Fusion 360 and Firefox held 1.3 GiB of the GPU during that run. The worker now decides before
  tracing: the SAM block shrinks to fit the image step (icon ran at **256 rows: still identical**),
  and the cache gets what is left: bf16 could hold **14-19k tokens**, so `max_new_tokens` was
  lowered and reported (`memory.limited_by_vram`) instead of spilling. The decode speed with those apps
  open: 18-28 tok/s (they compete for the GPU), 31 when closed.

### RAM: three findings (`sysmem.py` in the metrics now; Windows 11)
1. **On Windows every GPU allocation is also charged to system commit**: a 2 GiB `torch.empty` on
   CUDA raised private commit by 2.0 GiB (working set unchanged). PyTorch's cached-but-unused GPU
   blocks count too: the loader now calls `empty_cache()` once loaded.
2. **The loader kept the whole 6.7 GB file mapped**: `safe_open(...).get_tensor()` returns a view of the
   memory map, and `.to("cpu")` on it is a no-op, so the embeddings (kept in RAM by L4) pinned the
   mapping. Working set after load **7.89 -> 2.29 GiB**, private **12.09 -> 5.62 GiB** (int4).
3. **Even unpinned, the map pulls every page into the process while loading.** `tensorfile.py` reads
   one tensor at a time with plain file reads: **peak working set while loading 8.6 -> 2.09 GiB**
   (load 4.8 -> 6.4 s; the OS keeps the file as reclaimable cache, not as the worker's memory).

### The fused 4-bit kernel (`torch._weight_int4pack_mm`, CUDA 8.0+)
Per expert call (1 token, 1280 -> 896): bf16 `F.linear` 15.8 us, our int4 dequantize path ~100 us,
**fused 9.8 us**; int8 dequantize 60 us (int8 alternatives: cast + scale on output 51 us, fp32-output
mm 58 us, `_weight_int8pack_mm` 70 us; none worth it, int8 stays as is).
Golden set, `bench/out/int4-fused`: **28-30 tok/s (was 17)**, **1.92 GiB after load (was 2.06)**,
**peak 3.78 GiB while tracing with the full 30,000-token cache allocated** (31,060 tokens, 1.78 GiB).
BF16 scale and zero (instead of float32) cost nothing measurable (expert error 7.590 vs 7.590 %).

### Which 4-bit recipe? Measured on the experts' real work (`bench/eval/quant_variants.py`)
The BF16 model's own activations (6,562 tokens: the 4 golden images, prompt and SVG), every expert
run on the tokens routed to it; relative RMS error of the expert's output vs BF16:

| Recipe | bits/weight | gate | up | down | **expert output** |
|---|---|---|---|---|---|
| int8 per row, RTN | 8.03 | 0.67 | 0.69 | 0.67 | **0.69 %** |
| int4 g64 RTN | 4.5 | 7.55 | 7.81 | 7.10 | 7.59 % |
| int4 g32 RTN | 5.0 | 6.68 | 6.92 | 6.27 | 6.78 % |
| int4 g64 + clipping search (plain MSE) | 4.5 | 7.25 | 7.50 | 6.89 | **8.35 % (worse)** |
| int4 g64 + HQQ zero refinement | 4.5 | 7.22 | 7.48 | 6.88 | 7.34 % |
| int4 g64 + Hadamard-128 rotation (ConvRot idea) | 4.5 | 7.51 | 7.77 | 6.95 | 7.37 % |
| int4 g64 + rotation + clipping | 4.5 | 7.22 | 7.46 | 6.67 | 7.41 % |
| int4 g64 + importance matrix | 4.5 | 7.16 | 7.41 | 5.32 | **6.09 %** |
| int4 g64 + rotation + importance | 4.5 | 7.15 | 7.40 | 6.61 | 7.28 % |

- **Per-matrix error misleads**: clipping lowers every matrix's error yet raises the expert's (its
  bias compounds through silu(gate) x up -> down). Measure at the expert output.
- **Rotation is not worth it here** (-3 %): these experts have few outliers to spread.
- **The importance matrix** (mean x^2 per input channel, llama.cpp's idea) helps most on `down_proj`,
  whose input h = silu(gate) x up has very uneven channels. **Held out**: calibrated on chart+diagram
  and measured on icon+transparent, then the other way: 6.34 / 6.00 % (RTN 7.65 / 7.55 %; in-sample
  6.24 / 5.99 %): it generalises across these images.

M1 (teacher-forced flips vs the BF16 tokens, 2,326 positions; BF16's own noise band 3.53 %, NLL 0.209):

| int4 | icon | chart | diagram | transparent | **all** | mean NLL |
|---|---|---|---|---|---|---|
| RTN, fused kernel | 4.87 | 4.54 | 4.92 | 12.50 | **6.23 %** | 0.248 |
| importance matrix, every image held out | 5.24 | 4.89 | 3.86 | 10.94 | **5.76 %** | 0.242 |

The importance matrix buys a modest, real gain end to end (-8 % flips, -2.5 % NLL), uneven per image.
`transparent` is 4-bit's hard case (numbers: 46-53 of its 186 number tokens flip).

### The long run again, int4 on the fused kernel with the tiered cache (`bench/out/dense-int4`)
| `dense.png` | time | tok/s | VRAM peak | RAM (working set) | elements drawn | loop from | end |
|---|---|---|---|---|---|---|---|
| bf16, DynamicCache (spilled) | 112 min | 4.46 | 7.9 GiB device (spill) | system short of RAM | 1,092 | char 60,079 | cap, `0 0 0 ...` |
| **int4 fused + L7 tiers** | **16.3 min** | **30.7** | **3.81 GiB** (cache grew 3 times to 1.78 GiB) | **2.9 GiB** | 647 | char 50,033 | cap, `0 0 0 ...` |
| **int8 + L7 tiers** | 23.6 min | 21.2 | 4.85 GiB | 2.9 GiB | **1,131** | char 53,111 | cap, `0 0 0 ...` |
| **int8 (new math) + L6-L9 + loop guard** | **6.7 min** | **52.8** | 4.80 GiB | 2.95 GiB | 729 | char 43,735 | **`loop` at token 21,088** (guard stopped it 260 characters into the loop) |

- **6.9x faster on a long output, no spill, no slowdown over 30,000 tokens.**
- **The loop is the model's, not the quantization's**: bf16 loops on this image too (Baidu's greedy
  settings have no repetition penalty). Where it starts (loop guard's point): **bf16 28,732, int8
  27,566, int4 19,607 tokens**; elements drawn before it: 1,092 / 1,131 / 647. **int8 behaves like
  bf16 on a long output; int4 degenerates ~9,000 tokens earlier**: long, dense outputs are where
  4-bit costs, so int4 is the low-VRAM choice, int8 the faithful 8 GB default.
- Open: with the new int8 math (closer to bf16 on the golden set: 3.53 % vs 4.13 % flips) this one
  image looped earlier (21,088 vs 27,566 tokens). One long image is chaotic (a single early near-tie
  changes the path); it needs more long inputs (photos, the pelican) before it says anything.
- **Loop guard** (`generate.LoopGuard`, on by default, `--no-loop-guard`): stops when the last 256
  generated tokens repeat with a period of <= 8 tokens; `stop: "loop"`, no token changed.
  `bench/eval/loop_check.py` over every saved trace: **never fires on the 30 golden traces**; fires at
  28,732 (bf16), 27,566 (int8) and 19,607 (int4) on `dense.png`, saving 1,268 / 2,434 / 10,393 tokens.
  A wider rule (512 tokens, period <= 32) would fire at token ~1,600-2,300 on stretches the model
  recovers from: too eager.

## 2026-12-01: speed, ~3x without changing a bit (L6, L8, L9) and a better int8

**Where the time went** (`bench/profile_decode.py`, chart.png, per generated token, profiler on):
| | wall | GPU kernels | GPU busy | launches | host syncs |
|---|---|---|---|---|---|
| bf16, L1-L7 | 39.3 ms | 8.6 ms | 22 % | 1,336 | 15 |
| int8 (dequantize to float32 first) | 57.2 ms | 15.9 ms | 28 % | 1,930 | 15 |
| int4 fused | 44.8 ms | 7.2 ms | 16 % | 1,336 | 15 |
| bf16 + L6 + L8 | 23.4 ms | 8.75 ms | 37 % | 1,413 | 4 |
| int8 + L6 + L8 | 23.7 ms | 14.3 ms | **61 %** | 2,205 | 4 |

The step was bound by Python and launches, broken by 15 syncs (11 = `tokens_per_expert.cpu()` in
Baidu's `moe_infer`), as NidAll's and Nynxz's engines found. Fixes, each measured byte-identical
(bf16 vs Baidu's own output, int8 and int4 vs themselves without the fix), 4/4 golden images:

| decode tok/s (golden set) | L1-L7 | + L6 sync-free MoE | + L8 MoE as CUDA graphs | **+ L9 piecewise graphs** |
|---|---|---|---|---|
| bf16 | 31-38 | 37-41 | 64-76 | **95-100** |
| int8 | 24-27 | | 51-54 -> 64-66 (new int8 math) | **75-78** |
| int4 | 31-33 | | 62-69 | **123-128** |

- **L6**: experts stacked into banks (views, no extra memory), the chosen 6 fetched by GPU index,
  then the modules' own ops: no sync. First version built all banks before freeing: the second copy
  (4.8 GB bf16) spilled into system RAM (+3 GiB working set); now one layer at a time (1.8 GiB RAM).
- **L8**: each MoE layer as a CUDA graph, one shared memory pool: VRAM +0.03 GiB.
- **L9**: vLLM's "piecewise" idea: per layer, graph A (norm, q/k/v, rotary) + eager attention over
  the growing cache + graph B (o_proj, norm, experts, residuals).
- bf16 is now within ~12 % of its GPU-only bound (8.75 ms/token = ~114 tok/s); int4 within ~9 %.
  Beyond this, only less GPU work helps: fewer bytes (quantization), or several tokens per step
  (speculative decoding, not byte-identical by construction).

**int8, new math** (`quant.int8_linear`): `(x @ q^T) * scale` with a float32 product instead of a
float32-dequantized weight. GPU time per expert call (graph-replayed, no launch cost): bf16 10.3 us,
old int8 51.7 us, **new 31.7 us**; error vs exact float64: old 2.4e-3, **new 1.66e-3** (bf16's own
rounding 1.6e-3). Golden set: **M1 3.53 % flips (= bf16 vs itself; old int8 4.13 %), mean NLL 0.199,
SSIM vs input 0.933 (bf16 0.931)**: int8 is now inside the noise band, i.e. accurate by the plan's
rule. Hence `--precision auto`: bf16 on >= 12 GB, **int8 on 8-11 GB**, int4 below.

## 2026-12-01: track G, llama.cpp measured (bench/llamacpp/)

Built from official source with CUDA 13.5 for sm_89 (`bench/llamacpp/build.cmd`): **A** = master
`c82b798` + draft PR #33436's conversion (13 lines; mainline reads the image as Unlimited-OCR does:
a global view + tiles, prompt 1,917 tokens), **B** = `ce94c09` + Xylolabs' patch (one 2048 view, no
tiles, prompt 1,060 tokens = Baidu's). GGUFs converted by us from the verified BF16 file (sizes
match Xylolabs' to the byte, give or take 128 bytes of metadata); Q8_0 and Q4_K_M without an
importance matrix. Measured through `llama-server` (`run_server_eval.py`: the worker's own image
preparation, native `/completion` with the exact prompt, greedy, 30,000 cap, offline).

| Golden set (4 images) | decode tok/s | read the image | SSIM vs input: icon / chart / diagram / logo | **mean** | device peak (incl. ~0.3 GB others) | RAM |
|---|---|---|---|---|---|---|
| worker bf16 (= Baidu) | 95-100 | ~1-2 s | 0.978 / 0.881 / 0.885 / 0.978 | 0.931 | PyTorch 6.6 GiB | 2.9 GiB |
| worker int8 (default) | 75-78 | ~1-2 s | 0.967 / 0.911 / 0.879 / 0.975 | 0.933 | PyTorch 4.4 GiB | 2.9 GiB |
| worker int4 | 123-128 | ~1-2 s | 0.972 / 0.889 / 0.925 / 0.970 | 0.939 | PyTorch 3.4 GiB | 3.0 GiB |
| A mainline Q8_0 | 213-220 | 1.6-1.9 s | 0.953 / 0.876 / 0.934 / **0.801** | 0.891 | 7.6 GB | 4.2 GB |
| A mainline Q4_K_M | 204-287 | 1.5-1.8 s | 0.948 / 0.861 / 0.929 / **0.824** | 0.891 | 6.7 GB | 3.3 GB |
| **B patched Q8_0** | 260-264 | **10.8-20.5 s** | 0.982 / 0.969 / 0.978 / 0.991 | **0.980** | **7.8-7.9 GB** (at the ceiling) | 4.7 GB |
| **B patched Q4_K_M** | **328-342** | 1.9-2.0 s | 0.990 / 0.958 / 0.960 / 0.990 | **0.975** | 7.15 GB | 3.1 GB |

`dense.png` (30,000 cap; the server has no loop guard): A Q8_0 80.7 tok/s average, loops `0 0 0`
from char 37,583; B Q8_0 **104.7 tok/s average**, the same line 531 times then `0 853 ...`. Every
implementation loops on this image: it is the model's.

What it says:
- **Mainline as the PR leaves it is fast but not faithful**: the tiled 1024 view draws the logo's
  circle twice too big, over the letters (bench/out/renders-llamacpp-A/transparent.png). The PR's
  "comparable output quality" does not hold for this image.
- **With Baidu's 2048 view (B), llama.cpp drew all four images at least as well as Baidu's own
  bf16**, and the chart much better (bar heights right, no invented tick: renders-llamacpp-B/chart.png),
  at **2.6-3.4x our decode speed** (Q4_K_M 4.4x our int8). Four synthetic images; it needs the
  evaluation set, but the direction is clear.
- Why llama.cpp draws better is open. Not the vision encoder's precision: our `--vision-fp32`
  (V1, opt-in) improved the chart (0.920) but worsened the logo (0.949) and made the diagram loop
  (`312 628 ...`, caught by the loop guard at token 720); bf16 + V1 does not fit 8 GB (refused
  cleanly: 1.48 GiB free, 1.98 needed). Candidates: llama.cpp keeps activations (the residual
  stream) in float32 where Baidu's code runs bf16 under autocast; position tables resized in float32
  at conversion; chance on four images.
- **B's weak spot is reading the image**: SAM's global attention one head at a time materialises
  16,384 x 16,384 per head; with Q8_0 + a 32k context reserved up front it sits at the 8 GB ceiling
  (10.8-20.5 s). Q4_K_M leaves room (1.9 s). Our L2 (row blocks, 0.19 GiB) is the fix to propose.
- No Python, no PyTorch: one llama.cpp build is ~0.3-0.6 GB against ~5 GB for the worker's
  environment, and Sift's engine manager handles it as is.

## 2026-12-01: our llama.cpp fork, and the PR upstream (ggml-org/llama.cpp#33456)

Branch `NairoDorian/llama.cpp@unlimited-svg-2048-view` (on master `ae2b404`): #33436's commit
(automataIA's conversion) + the single 2048 view (from Xylolabs' patch) + **SAM global attention
in blocks of query rows** (~256 MiB of scores per block, existing ops only) instead of one head at
a time. Converting with it gives files byte-identical to the Xylolabs-patch conversion.

| Golden set (4) | read the image | decode | device peak | SSIM vs input (mean) |
|---|---|---|---|---|
| Xylolabs' per-head, Q8_0 | 10.8-20.5 s | 260-264 tok/s | 7.8-7.9 GB (ceiling) | 0.980 |
| **fork, Q8_0** | **2.2-2.4 s** | 258-271 tok/s | **7.0 GB** | 0.979 |
| Xylolabs' per-head, Q4_K_M | 1.9-2.0 s | 328-342 tok/s | 7.15 GB | 0.975 |
| **fork, Q4_K_M** | 2.2-2.4 s | 328-341 tok/s | **6.0 GB** | 0.967 |

`dense.png` (30,000 tokens, Q8_0): **4.6 min, 109.8 tok/s on average, 7.0 GB** (per-head 104.7
tok/s, 7.8 GB, image read 6 s). The text differs from per-head (other kernel shapes flip near-ties);
the drawings are as close to the input.

Upstream: a comment on #33436 with this evidence first (the project's rule for a materially
different approach), then **PR #33456** (`mtmd : Unlimited-SVG single 2048 view, chunked SAM
global attention`), AI use disclosed, `Assisted-by:` in the commits.

### The app's first end-to-end trace (crates/, `limn trace`)
- **`prepare.rs` = Baidu's Python, pixel for pixel**: Pillow's bicubic resampling (fixed-point
  coefficients, two 8-bit passes), its alpha `DIV255` blend and Python's half-to-even padding,
  ported to Rust: identical on the 5 golden PNGs, a synthetic 4K photo (downscale) and a portrait
  RGBA image with random alpha (`limn dev prepare` vs the worker's `generate.prepare`).
- `limn trace` on the fork (Q8_0 chosen by the plan, f16 KV, 31,232 context): engine ready in
  2.6 s, 3.5-5.5 s per golden image, 260-268 tok/s; the SVG bodies are identical to the
  measured llama-server runs; viewBox cropped to the image, report written.
- The engine folder holds 0.09 GB for our sm_89-only build (the CUDA runtime comes from the
  toolkit here; a shipped build carries the official cudart package, as Sift's).

## 2026-12-01: what others did with the model (Hugging Face, read 2026-12-01)

Searched `huggingface.co/models?search=unlimited svg` (19 repos) and the Space
`akhaliq/Unlimited-SVG-ZeroGPU`. Read model cards, configs, the llama.cpp patch and the Space's
`app.py`/`index.html` as data (nothing downloaded was run). What each teaches us:

| Source | What they did | Measured | What we take |
|---|---|---|---|
| `Xylolabs/Unlimited-SVG-GGUF` | llama.cpp GGUF BF16 -> IQ4_XS, importance matrix from SVG text, a 14 kB llama.cpp patch (commit `ce94c09`) | held-out SVG text vs BF16: Q8_0 top-1 96.9 % (KL 0.0025), Q6_K 93.7 %, Q5_K_M 92.3 %, Q4_K_M 88.0 % (7/8 valid), IQ4_XS 86.0 % | **track G is feasible**: mainline already has the DeepSeek-OCR path; the patch adds a 2048 no-tile view, pre-resized position tables, SAM attention per head (their L2), no "\n" after the image. The patch is the upstream PR we would propose. |
| `markldn/Unlimited-SVG-GGUF` | mainline llama.cpp, config reordered to `DeepseekOCRForCausalLM`, tokenizer hash mapped to deepseek-v3 | one red circle | GPU vision path segfaulted on ROCm; CPU vision worked |
| `Xylolabs/Unlimited-SVG-MLX-4/5/8bit` | MLX: 4-bit (g64) experts, **8-bit attention, shared experts, dense layer, embeddings, head**, BF16 vision/router/norms | 8-bit 96.3 %, 5-bit 95.2 %, 4-bit 92.8 % top-1 (all 8/8 valid) | mixed precision by part; experts-only 4-bit beats all-4-bit K-quants (92.8 vs 88.0 %) |
| `vanch007/Unlimited-SVG-MLX-4bit` | 4-bit, embeddings and head kept BF16 | **4-bit embeddings + lm_head: logit cosine 0.787 and a 14,606-token repetition loop on a dense chart**; 8-bit: cosine 0.9967; 181 tok/s on M3 Max | never quantize `lm_head`/embeddings below 8 bits (our plan already keeps them BF16) |
| `NidAll/Unlimited-SVG-ComfyUI` | fused `qkv` and `gate_up`, 64 experts stacked per layer; int8 / w6a8 / w4a8 with **ConvRot-256** (orthogonal rotation of 256-blocks before quantizing; `down_proj` padded 896 -> 1024) | sizes only (w4a8 2.19 GB, w6a8 2.78 GB, int8 3.25 GB) | rotation before quantizing (tested here: `bench/eval/quant_variants.py`); fused gate+up = one call per expert |
| `nynxz/Unlimited-SVG` | experts stacked into `[64, 1792, 1280]` / `[64, 1280, 896]` banks: 2,710 -> 620 tensors, ~14x faster load; dropped the unused CLIP `patch_embedding` | load 0.36 s | stacked banks for the quantized cache file |
| `Essid/Unlimited-SVG-FP8` | torchao FP8 W8A8 on the experts, per-tensor scales; SAM in 512-query chunks (our L2) | RTX 5060 8 GB: BF16 8.78 GiB reserved (spilled), FP8 6.48 GiB, slower (30.8 vs 27.3 s); NVFP4 broke a colour | W8A8 costs speed on consumer GPUs; our int8 weight-only already peaks at 4.42 GiB |
| `dennny123/...-mlx-8bit` | SAM chunked attention for 16 GB Macs | "identical results" | the SAM bias problem hits every runtime |
| Space `akhaliq/Unlimited-SVG-ZeroGPU` | transformers 4.46.3, torch 2.8, `expandable_segments:True`; **continues a long SVG from the partial text** across GPU sessions; samples with `top_k=0, top_p=1` | ~40 tok/s on A10G | resume after Cancel/crash (from our saved token ids, stricter than re-tokenized text); prepares the image in the browser as JPEG 0.92 (lossy, not PIL bicubic): we keep preparation in Python; its live preview inserts SVG inline (we use `<img>` only) |

Their engines (GitHub, read as data):
- **NidAll/ComfyUI-Unlimited-SVG** (Triton): a GPU-indexed fused 6-expert MoE kernel **with no `.cpu()`
  routing sync**, the whole decoder + `lm_head` captured in **CUDA graphs** (M = 1..8); **speculative
  decoding without a draft model** (rolling n-gram lookup over the SVG so far + a trie of SVG
  snippets, verifying 2-8 tokens per step; lossless in exact arithmetic, but a batched verify changes
  the rounding, like our chunked-vs-one-by-one noise band); a **tiered KV cache** 4K -> 8K -> 16K ->
  32K with optional int8/FP8 KV; an anti-loop watchdog; XML truncation repair; automatic removal of
  the grey padding from the viewBox; the image read once and reused across seeds; region tracing of
  masked crops at full resolution composited into one SVG (a route for 4K inputs, the pelican).
- **Nynxz/ComfyUI-UnlimitedSVG**: experts stacked in banks, a zero-sync single-token decode
  (`bmm` on the 6 chosen experts' gathered weights): **~150 tok/s on an RTX 5090** in 7.24 GB peak; a
  parity test against Baidu; query-chunked SAM "bit-exact `cos = 1.000000`".
- What we took now: the tiered cache (L7 grows 4,096 -> x2, checking free VRAM before each growth).
  Next for speed: a no-sync MoE + CUDA graphs (Triton has no official Windows build: a `bmm`/grouped
  path in plain PyTorch first), then speculative decoding, both measured against the noise band (not
  byte-identical by construction) and offered as a named speed option, never silently.

Fixed from this: sampling now passes `top_k=0, top_p=1` (Baidu's `infer_vllm.py:37-38`); Transformers
would otherwise apply its default `top_k=50` when `do_sample=True`.

### Stack notes
- PyTorch nightly removed `torch.jit.script`; Baidu's code needs shim C1 (worker/PATCHES.md) to import.
- `resvg` 0.2.0 (PyPI) renders nothing (a plain red `<rect>` comes out transparent); `skia-python`
  144.1's SVG module renders no `<text>` (no font manager). The bench renders with the official
  **resvg 0.50.0** command line (`runtime/tools/`, sha256-checked): the renderer the app will use.
- Baidu's demo GIF is 640x188 per frame: too small to serve as test input.

## 2026-12-12: GitHub ecosystem survey (8 reference projects)

Surveyed page 1 of GitHub searches for `Unlimited-SVG` (best match, stars, recently updated) and
cloned 8 distinct, high-signal projects into `references/` (git-ignored, read as source only):

| Project | Stack | Standout ideas | What we take for Limn |
|---|---|---|---|
| `fish2lab/unlimited-svg-mlx` | Python / MLX + CLI + Playground | `sanitize_svg_ids`: renames body `id="..."` attributes that collide with `<defs>` IDs (Unlimited-SVG often emits both `<linearGradient id="coat">` and `<g id="coat">`, which breaks `url(#coat)` in strict renderers like `resvg`, Figma, and Illustrator); progressive timelapse export | Adopt lossless `sanitize_duplicate_ids` in `crates/limn-core/src/svg.rs` (no-op when IDs do not collide; fixes broken fills in Figma/Illustrator/resvg) |
| `biaoto/ComfyUI-AdobeSVG` | Python / ComfyUI | Documented exact Illustrator SVG 1.1 rejection causes: inherited text attrs on `<g>` (`[STEX]`), multi-value `font-family` stacks, bare `<use href>` without `xlink:href`, non-zero `viewBox` origins | Keep documented for a future opt-in Illustrator export pass; keep Limn's default crop exact (paths untouched) |
| `ptdove-jiuzi/Picture2SVG` | Python / Windows | Interactive A/B overlay slider (original vs SVG), Photoshop-style layer panel, PSD export | Adopt the A/B overlay compare slider on the Trace page (rendering the SVG strictly through `<img>` per D10) + Copy SVG button |
| `2600th/inkwell-svg` | Python / Svelte 5 | Local studio UX: drag-and-drop, clipboard paste, side-by-side & overlay compare, copy SVG, auto-retry warmer on loop/cap, 4 presets, tiled floor plans | Adopt drag-and-drop, clipboard paste (`Ctrl+V`/`Cmd+V`), Copy SVG, and overlay compare |
| `hintcnuie/IMG2SVG-Toolkit` | Python / llama.cpp + HTML | Same GGUF + llama.cpp stack; drag/paste input, Light/Dark/Auto theme switcher, partial SVG tag closing for live/incomplete outputs | Wire Limn's existing CSS theme variables (`Settings → Appearance`), add drag/paste, and offer repaired `<name>.partial.svg` copies when a trace stops early |
| `awychoi/vixel-studio` | Python / MLX | Session replay, cropped canvas preview, interactive layer inspector | Recorded for future Phase 3 studio enhancements |
| `tyrchen/unlimited-svg-rs` | Rust / Metal 4 | Pure Rust core + SVG validation + embedded Web Studio | Confirms our `roxmltree`-based extraction & stats pipeline |
| `DearBobby9/Unlimited-SVG-Text` | Python / MLX + Apple Vision | Short-label OCR verification and in-place `<text>` repair for misread diagram labels | Recorded as a strong future Phase 3 quality option (especially on diagrams/charts) |

