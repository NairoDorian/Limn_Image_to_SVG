# Fit & Quantize: making Unlimited-SVG small without making it worse

Phase 0 of `MASTER_PLAN.md`. The question: how much smaller can the model get on the GPU while
its SVGs stay as good as BF16? The answer is measured on this plan's evaluation set, never assumed.
All sizes below are computed from the weights header (`docs/REFERENCE_ANALYSIS.md` section 2).

## 0. Results so far (2026-12-01, details in docs/LEARNINGS.md)

| | Q0 bf16 + L1-L7 | Q1 int8 experts | Q3 int4 experts (fused kernel) |
|---|---|---|---|
| Measured GPU after load | 5.16 GiB | 2.91 GiB | **1.95 GiB** |
| Peak reading the image | 6.70 GiB | 4.42 GiB | 3.38 GiB |
| Peak tracing, **full 30k-token cache allocated** | does not fit 8 GB (cache shortened to 14-19k) | ~4.8 GiB (computed) | **3.78 GiB (measured)** |
| Expert output error on real activations | 0 | 0.69 % | 7.59 % RTN, **6.0-6.3 % with importance matrix (held out)** |
| Teacher-forced flips (noise band 3.53 %) | 3.53 % | **3.53 %** (new int8 math; first version 4.13 %) | 6.23 % RTN, **5.76 % importance matrix (held out)** |
| Decode tok/s (RTX 4070 Laptop, L1-L9) | **95-100** | **75-78** | **123-128** (17 before the fused kernel and L6-L9) |

Lessons that change this plan: (1) the noise band is bf16 against itself (chunked vs token by
token): 3.5 % of positions, nearly all numbers; (2) judge a recipe at the **expert's output** on real
activations, never by weight error: a clipping search that lowers every matrix's error raised the
expert's (bench/eval/quant_variants.py); (3) int4 on PyTorch's fused kernel is both the smallest and
nearly the fastest rung: memory **and** speed, so it is the low-VRAM default candidate; (4) an
importance matrix (calibration) helps int4 modestly, but generalises on held-out images: it needs a
larger, licence-clean calibration set before it ships (pinned with sha256 like the model);
(5) rotation (ConvRot/QuaRot) and HQQ were measured and are not worth their cost here; (6) int8
with a float32 product (`quant.int8_linear`) lands inside the noise band: **int8 is the 8 GB default**
(`--precision auto`), int4 the low-memory choice.

## 1. Where the bytes are

```
6.214 GiB BF16, 3.34B params
|=================================================| routed experts   4.512 GiB  73 %  <- the target
|=======|                                           vision encoder   0.748 GiB  12 %  (runs once per image)
|=====|                                             embed + lm_head  0.616 GiB  10 %
|=|                                                 attention        0.146 GiB
|=|                                                 shared experts   0.141 GiB
|                                                   rest + routers   0.051 GiB
```

Each routed expert is three plain `nn.Linear` (1280 -> 896 -> 1280); a token uses 6 of 64 per
layer. Plain `nn.Linear` is the easiest thing in PyTorch to swap for a quantized one, and MoE
experts usually tolerate quantization better than attention does. **That's where to start.**

## 2. First, the free gigabytes (lossless, no quantization)

Before any bit is dropped, the lossless patches L1-L5 (`REFERENCE_ANALYSIS.md` section 6) take the
BF16 model from "does not fit" (12.2 GiB peak) to **6.3 GiB peak, 5.16 GiB resident while tracing**:
the 6 GiB SAM bias computed in row blocks, the vision encoder parked in system RAM after it has
read the image, the token embeddings kept in RAM. These are also needed to produce the BF16
reference outputs that every quantization is judged against, so they come first.

## 3. The ladder (cheapest and safest first)

GPU memory while tracing = resident weights + KV cache (61,440 bytes per token). "30k" = the
worst case, a prompt plus 30,000 new tokens (1.78 GiB of cache). CUDA context (~0.4 GiB) not included.

| Rung | What changes | On the GPU while reading the image | Resident while tracing | Tracing at 30k | Expected accuracy |
|---|---|---|---|---|---|
| **Q0** | BF16 + lossless patches | 5.91 GiB | 5.16 GiB | 6.94 GiB | the reference |
| **Q1** | routed experts **int8**, per-output-channel, round-to-nearest; everything else BF16 | 3.65 GiB | **2.90 GiB** | **4.68 GiB** | expected inside the noise band |
| Q1f | routed experts **FP8 e4m3** (RTX 40/50 only: `torch._scaled_mm`) | 3.65 GiB | 2.90 GiB | 4.68 GiB | same as Q1; only if it is faster |
| **Q3** | routed experts **4-bit**, group 64 (RTN, then HQQ if RTN drifts) | 2.66 GiB | **1.92 GiB** | **3.69 GiB** | unknown: coordinates are numbers |
| Q3m | Q3 with the most sensitive layers kept at int8 (measured per layer) | ~2.9 GiB | ~2.1 GiB | ~3.9 GiB | between Q1 and Q3 |
| Q5 | KV cache int8 on top of any rung | | | -0.9 GiB at 30k | to measure: long-range consistency |
| G8 | GGUF Q8_0 decoder + F16 projector on llama.cpp (track G) | ~2.9 + 0.75 GiB | | | ~lossless, and fast |
| G4 | GGUF Q4_K_M + importance matrix (track G) | ~1.7 + 0.75 GiB | | | to measure |

What each rung means for GPUs: Q0 fits 8 GB (just), Q1 fits 6 GB comfortably, Q3 targets 4-6 GB,
and every rung leaves the desktop and other apps more room on your 8 GB card.

### Kept in BF16, and why
- **Routers** (64 x 1280 per layer, tiny): they choose the experts; one flipped choice cascades.
- **Vision encoder**: it runs once per image and sees the thin strokes, small text and exact
  positions; parking it in RAM already removes it from the GPU while tracing, for free.
- **Embeddings**: already in RAM (a lookup costs nothing there).
- **lm_head**: the last step before the argmax over digits; 0.31 GiB. int8 only if measured harmless.

### Rejected, with the reason
- **2-3 bit**: SVG is mostly coordinates; Sift's "never Q2" rule stands here too.
- **Pruning or merging experts**: changes the model; rare experts may be exactly the ones for rare shapes.
- **Expert offloading to RAM**: lossless but ~450 MB over PCIe per token without a cache; for 10-30k
  tokens far too slow. Last resort for <= 4 GB GPUs only.
- **bitsandbytes LLM.int8**: slow (outlier split) and one more native dependency. NF4 only as a comparison point.

### No new dependency for Q1
int8 round-to-nearest is ~50 lines of our own code (`Int8Linear`: int8 weight + BF16 scale per
output row, dequantized inside `forward`), works the same on CUDA, Apple MPS and CPU, and is fully
deterministic. HQQ (calibration-free) is added for Q3 only if plain RTN 4-bit drifts; GPTQ/AWQ (calibration
on SVGs the BF16 model itself produced) only if HQQ is not enough. MoE calibration has a catch:
rare experts see few tokens; calibration must route enough tokens to each.

### Where the quantized weights come from
Made **locally** from the pinned, sha256-verified BF16 file at setup (deterministic RTN: same
input, same bytes), saved as `<models>/Unlimited-SVG/quant/<rung>-<source sha prefix>.safetensors`,
its own sha256 recorded. The download stays 6.7 GB; nothing is re-hosted. (Publishing pre-quantized
files on your own Hugging Face account is possible, MIT allows it. That's an open question.)

### Speed, honestly
Per token the decoder reads ~0.57B params (~1.1 GB in BF16): on the 4070 Laptop's 256 GB/s that's
a ceiling of ~220 tokens/s. Baidu's Transformers path is almost certainly far below that, limited by
Python and the 11 GPU->CPU syncs per token in `moe_infer`, not by bytes. So **quantization will not
make the Transformers path faster** (dequantizing may even cost a little). Speed comes from L6
(MoE without host syncs), CUDA graphs, and track G. Quantization buys memory.

## 4. How accuracy is judged

### The evaluation set (`bench/eval/`, ~40 images, licence-clean)
Five each of: diagrams and flowcharts; charts and plots; CAD and technical line art; icons, logos,
flat illustration; text-heavy (posters, UI screenshots); cartoons and illustrations; photos
(scenes, portraits); edge cases (transparent PNG, EXIF-rotated JPEG, 1:6 panorama, 64 px icon, 8K).

**And the pelican test.** A Reddit comment on Baidu's demo: *"Where is conversion of a 4k ultra
photo realistic AI generated image of a pelican riding a bicycle converted to the SVG code?"* So it
is in the set by name: a **4K photorealistic pelican riding a bicycle** (generated by us, so its licence is
clean), traced at greedy and at the README's photo temperature (0.5-0.8, fixed seed). It's the worst
case on every axis: the longest output (likely at the 30k cap, so the full 1.78 GiB of cache), the
most loop-prone, the strongest 4K -> 2048 downscale. Every rung must pass it, and its live tracing is the README's demo.

### The metrics
| Id | Metric | Why |
|---|---|---|
| M1 | **Teacher-forced flips**: feed the BF16 output to the quantized model; % of positions whose top-1 token differs, split by token class (digits, colours, tag and attribute names, structure); mean KL | one forward pass per image, precise, cheap: the primary signal |
| M2 | First divergence: where free-running greedy output first differs from BF16 | how long it stays identical |
| M3 | Valid SVG, finished before the cap, no loop, token count vs BF16 | the failures a user sees |
| M4 | Render similarity: both SVGs rendered with resvg at 1024 px; quantized vs BF16 render, and each vs the input (SSIM, edge F1) | a different SVG text can still draw the same picture |
| M5 | Peak VRAM per stage, tokens/s, load time, disk | the reason to quantize at all |

### The threshold comes from the model, not from us
First measure how much BF16 differs **from itself** under harmless changes: two runs, row-block SAM (L2), torch 2.6 vs a newer torch, eager vs SDPA attention. That is the noise band.
A rung whose M1 and M4 sit inside it counts as **accurate**, and can become the default. A rung
outside it is **lossy**: it is only offered as an explicit "Low memory" choice, with its measured
numbers shown next to it. You pick the default after seeing the table.

## 5. Track G: the llama.cpp spike (in parallel, 1-2 days, high payoff)

If official llama.cpp can run Unlimited-SVG, the app becomes Sift-pure (Rust + official llama.cpp,
no Python while tracing), quantization is solved by GGUF (Q8_0 near-lossless), and decoding gets real
kernels. Steps: convert with upstream `convert_hf_to_gguf.py` (DeepSeek-OCR path; the config lists
`UnlimitedSVGForCausalLM` first, which the converter may not know); check whether `mtmd`'s
DeepSeek-OCR preprocessing accepts a 2048 global view without tiles; compare its first 500
tokens to BF16 on 3 images (M1-M2). Outcome is one of: works as is / works with a small upstream PR (we'd propose it, never ship a fork, the Sift rule) / no. Note the
SAM bias problem may exist in its implementation too (measure peak memory).

## 6. Order of work

1. Phase 0A/0B (MASTER_PLAN): run as shipped, then the lossless patches, golden outputs identical.
2. Evaluation harness (M1-M5) + BF16 references + the noise band.
3. Q1 int8 experts -> table. If inside the band: it's the 8 GB default candidate.
4. Q3 4-bit experts (RTN -> HQQ) -> table; per-layer sensitivity -> Q3m.
5. Q1f FP8 and Q5 KV int8 only if steps 3-4 leave a reason.
6. Track G in parallel from step 2 on.
7. Write `docs/LEARNINGS.md`: every number, every decision with the measurement behind it.
