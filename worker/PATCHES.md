# Changes over Baidu's code

`src/limn_worker/vendor/unlimited_svg/` holds Baidu's five model files from Hugging Face
revision `b75458ab68df9088cbb3ad64db7ea59ac6d062d6`, **byte-identical** (their sha256 are in
`catalog/unlimited-svg.toml`; never edit them). Every change lives in our own modules, as a
replacement installed at import, so each one can be switched off and measured.

## Compatibility shims (`compat.py`): Baidu's code on PyTorch nightly

| Id | Replaces | Why it keeps the math |
|---|---|---|
| C1 | `torch.jit.script` (removed in torch 2.16): an identity decorator | Baidu uses it once, on `quick_gelu(x) = x * sigmoid(1.702 * x)` (`deepencoder.py:237`); TorchScript only compiled that function |

The reference run (`bench/reference/infer_hf_ref.py`) applies C1 too (its change R3): on nightly
torch, Baidu's script cannot import otherwise.

## Patches (`patches.py`, `model.py`): memory and portability

| Id | Where | What | Saves | Lossless? |
|---|---|---|---|---|
| L1 | `model.py`, `tensorfile.py` | build the model with empty weights, read each tensor on its own with plain file reads (no memory map) and send it straight to its device | ~12 GiB of RAM at load (Baidu's path); our own memory-mapped first version still peaked at 8.6 GiB of working set and kept 7.9 GiB after load: now **2.1 GiB peak** | by construction (same bytes) |
| L2 | `deepencoder.py:819-847` | SAM global attention with the relative-position bias built per block of query rows (512 by default, smaller when VRAM is short) | 6.0 GiB -> 0.19 GiB while reading the image | **measured: byte-identical** at 256, 512, 1024 rows |
| L3 | `modeling_unlimitedsvg.py:585-587` | logits for the last position only while generating | 0.77 GiB at the first step | **measured: byte-identical** (golden set) |
| L4 | `modeling_unlimitedsvg.py:391-393`, model.py | token embeddings looked up in system RAM; vision encoder parked in RAM after reading the image | 1.06 GiB while tracing | embeddings: by construction; parking: by construction |
| L5 | `modeling_unlimitedsvg.py:505`, `435-438`, `478-481` | `.cuda()` -> the model's device; shape `print()`s dropped | (MPS, CPU possible) | by construction |
| L7 | `kvcache.py`, generate.py | a KV cache written in place instead of Transformers' DynamicCache (`torch.cat` per layer per token), allocated after the image is read, in tiers (4,096 tokens, doubled between two steps when full, up to the planned capacity; each growth checks the free VRAM first) | the copies (~1.5 GB per token at 25k tokens) and the fragmentation that made Windows spill into RAM; a short trace holds 0.23 GiB, not 1.78 | **measured: 4/4 byte-identical**, also with a growth mid-trace (`--kv-first-tier 1100`) |
| L6 | `fastmoe.py` | one token's MoE without `tokens_per_expert.cpu()` (`moe_infer`, modeling_deepseekv2.py:629-718): experts stacked into per-layer banks at load (the experts become views: no extra memory), the 6 chosen experts fetched by `index_select` on the router's GPU indices (exact copies), then each expert's own ops in top-k order and `moe_infer`'s float32 combine | 11 of the 15 host syncs per token | **measured: 4/4 byte-identical** (bf16 vs Baidu; int8 and int4 vs themselves without it) |
| L8 | `fastmoe.py` | each MoE layer of a decode step captured once as a CUDA graph (one memory pool for all) | ~50 launches per layer -> 1 | **measured: byte-identical** |
| L9 | `fastdecode.py` | each decoder layer of a decode step as two CUDA graphs around the attention: A = input norm, q/k/v, rotary; eager = cache update, scores, mask, softmax, x V (length-dependent); B = o_proj, residual, post norm, MLP/MoE, residual | the remaining per-layer launches outside the attention | **measured: byte-identical** (bf16 vs Baidu, int8 and int4 vs themselves) |

Patch switches: `python -m limn_worker trace ... --patches L2,L3,L4,L5,L6,L7,L8,L9` (default) or `--patches none`.

Decode speed on the RTX 4070 Laptop (golden set, tok/s): bf16 31-38 -> L6+L8 64-76 -> **L9 95-100**;
int8 24-27 -> **75-78**; int4 31-33 -> **123-128**. Same bits at every step (docs/LEARNINGS.md).

### Fitting the GPU (generate.py): decided before every trace, never a spill

- **Image step:** the SAM block size (L2) is the largest of `--sam-rows`, /2, /4, /8 whose image
  step fits the free VRAM (encoder + ~0.38 GiB + 0.70 MiB per row). Lossless: 256, 512 and 1024
  rows are byte-identical (the icon ran at 256 rows when 1.38 GiB was free: identical).
- **Tracing:** the KV cache gets what is left after a 0.5 GiB headroom. If prompt + 30,000 tokens
  do not fit, `max_new_tokens` is lowered and the result says so (`stop: "vram"`,
  `memory.limited_by_vram`). bf16 on the 8 GB laptop with ~1.3 GiB used by other apps: 14-19k tokens.
- `metrics.json` -> `memory`: free VRAM before, SAM rows chosen, cache capacity and size, the limit.

## Precisions (`quant.py`)

| Name | What |
|---|---|
| `bf16` | the reference |
| `int8-experts` | routed experts' weights int8 per output row (round-to-nearest, float32 scale); `y = (x @ q^T) * scale` with a float32 product (`quant.int8_linear`): **inside BF16's own noise band** (3.53 % teacher-forced flips, = BF16 vs itself). **The default on 8-11 GB cards** (`--precision auto`) |
| `int4-experts` | routed experts' weights 4-bit, groups of 64, `w = (q - 8) * scale + zero` with BF16 scale/zero; on CUDA 8.0+ PyTorch's fused kernel `_weight_int4pack_mm` (faster than BF16 per call), elsewhere dequantized in `forward`. Round-to-nearest by default; with `--importance <file>` (bench/eval/make_imatrix.py) each group's range is chosen by the importance-weighted error |

Every precision is made locally from the verified BF16 file at load (deterministic); nothing
quantized is downloaded. Measurements: docs/LEARNINGS.md, docs/QUANTIZATION_PLAN.md section 0.

## Experiments (off by default, not Baidu's numerics)

| Id | Switch | What | Measured |
|---|---|---|---|
| V1 | `--vision-fp32` | the vision encoder (SAM, CLIP, projector) reads the image in float32 instead of under bf16 autocast; its weights are converted on the GPU while reading and back (exact round trip) | golden set, int8: chart better (SSIM vs input 0.920 vs 0.911), logo worse (0.949 vs 0.975), the diagram looped (stopped by the guard at 720 tokens); bf16 + V1 does not fit 8 GB (refused before reading). **Not the reason llama.cpp draws better**; kept for research only |
