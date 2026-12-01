# Reference analysis: baidu/Unlimited-SVG

What Baidu actually ships, read line by line on 2026-12-01. Every number below is computed from
the code or from the weights file's own header, **not measured on a GPU yet** (Phase 0 measures
them; see `MASTER_PLAN.md`). Sources, both git-ignored, LF bytes exactly as served:

| Copy | What | Revision |
|---|---|---|
| `references/Unlimited-SVG/` | GitHub `baidu/Unlimited-SVG` (full clone) | `576e8e6` (2026-12-01) |
| `references/hf-Unlimited-SVG/` | Hugging Face `baidu/Unlimited-SVG` (code + tokenizer; weights left as an LFS pointer) | `b75458ab68df9088cbb3ad64db7ea59ac6d062d6` |

## 1. The GitHub repository is two scripts

`infer_hf.py` (71 lines, Transformers) and `infer_vllm.py` (49 lines, client for a `vllm serve`
child), plus the README that holds the install commands. No package, no tests, no GUI. The model's
real code lives in the Hugging Face repository and is loaded with `trust_remote_code=True`.

Officially supported: **x86-64 Linux, NVIDIA, BF16-capable GPU, uv**. Nothing for Windows or macOS.

## 2. The model

`UnlimitedSVGForCausalLM` = DeepSeek-OCR's architecture, retrained to emit SVG.

| Part | What | Params | BF16 bytes |
|---|---|---|---|
| Vision encoder | SAM ViT-B (12 layers, window 14, global attention at layers 2/5/8/11, relative positions) -> CLIP-L (24 layers) on SAM's features -> linear projector 2048 -> 1280 | 401,372,160 | 0.748 GiB |
| Decoder: routed experts | 64 experts x 11 MoE layers (layer 0 is dense), each a `gate/up/down` `nn.Linear` trio, 1280 <-> 896 | 2,422,210,560 | **4.512 GiB** |
| Decoder: embeddings + lm_head | two separate 129,280 x 1,280 matrices | 330,956,800 | 0.616 GiB |
| Decoder: attention | 12 layers, plain multi-head (10 heads x 128, `use_mla: false`) | 78,643,200 | 0.146 GiB |
| Decoder: shared experts | 2 per MoE layer | 75,694,080 | 0.141 GiB |
| Decoder: rest | dense MLP of layer 0, norms, routers | 27,229,440 | 0.051 GiB |
| **Total** | 6 routed experts active per token: ~0.5B active params | **3,336,106,240** | **6.214 GiB** |

One file, `model-00001-of-000001.safetensors`, 6,672,547,088 bytes, sha256 `50b172bc...8cdc`,
all BF16. Its header has **no `__metadata__`**, which is why Baidu's script falls back to
`load_file()` + `low_cpu_mem_usage=False` (see section 6, L1).

Tokenizer: `PreTrainedTokenizerFast` (no custom code needed), vocabulary 129,280.

## 3. One image, end to end (what `infer_hf.py` does)

```
image file
  1 prepare ...... exif_transpose -> flatten alpha onto white -> ImageOps.pad to 2048x2048,
  |                BICUBIC, grey (127,127,127) bars                       (infer_hf.py:52-56)
  2 tokens ....... BOS + 1,057 image tokens ((32+1) x 32 + 1) + " SVG:"  (modeling_unlimitedsvg.py:829-830, 866-869)
  3 read image ... SAM on a 128x128 patch grid -> CLIP -> projector -> 1,024 vision tokens + 32
  |                row-ends + 1 separator, scattered into the prompt   (modeling_unlimitedsvg.py:474-494)
  4 trace ........ greedy decode, up to 30,000 new tokens
  5 extract ...... first `<svg\b.*?</svg>` (regex), then ElementTree parse; else "Incomplete SVG"
  6 write ........ output.txt (raw) + output.svg
```

Generation settings: the README **overrides** `infer()`'s own defaults by wrapping `generate`:

| Setting | `infer()` default (`modeling_unlimitedsvg.py:932-946`) | README override (`infer_hf.py:44-48`), the intended one |
|---|---|---|
| `max_new_tokens` | 8,192 | **30,000** |
| `no_repeat_ngram_size` | 35 (eval mode) / 20 | **0** (an n-gram ban would break SVG's repetitive path syntax) |
| sampling | `temperature=0.0` | **`do_sample=False`**, `repetition_penalty=1`, temperature removed |

Temperature advice from the README: 0-0.3 for CAD, diagrams and charts; 0.5-0.8 for photos and
natural scenes (to avoid loops).

## 4. Memory, stage by stage (computed)

KV cache: 12 layers x 2 (K, V) x 10 heads x 128 x 2 bytes = **61,440 bytes per token**
(10k tokens 0.59 GiB, 20k 1.17 GiB, 31k = the full prompt + 30k 1.78 GiB).

**The hidden peak, step 3:** SAM's four global-attention blocks run over all 128 x 128 = 16,384
patches with a relative-position bias that the code materialises in full
(`deepencoder.py:834-838`): `(rel_h + rel_w)` -> shape (1, 12 heads, 16,384, 16,384), BF16 =
**6.0 GiB**, allocated and freed four times. At DeepSeek-OCR's own 1024 input it was 0.375 GiB;
going to 2048 multiplied it by 16.

The decoder's first step also computes float32 logits for every prompt position
(`modeling_unlimitedsvg.py:586-587`): 1,063 x 129,280 x 4 bytes = 0.51 GiB (+ the BF16 copy).

| Stage | As shipped | With the lossless patches (section 6) |
|---|---|---|
| Load | 6.21 GiB on the GPU, **~12 GiB of system RAM** (state dict + model) | 5.91 GiB on the GPU (embeddings stay in RAM), RAM ~0 |
| Read image (step 3) | 6.21 + **6.0** ~= **12.2 GiB** | 5.91 + ~0.4 (bias in row blocks) ~= 6.3 GiB |
| First decoder step | 6.21 + 0.77 | 5.91 + ~0 (last position only) |
| Trace, 10k tokens | 6.21 + 0.59 = 6.8 GiB | 5.16 + 0.59 = 5.75 GiB |
| Trace, 30k tokens | 6.21 + 1.78 = **8.0 GiB** | 5.16 + 1.78 = **6.94 GiB** |

Add the CUDA context (~0.3-0.5 GiB, not counted by PyTorch). On the RTX 4070 Laptop (8,188 MiB)
the shipped code cannot hold step 3 in VRAM; on Windows the driver may spill it into shared
system memory (slow) instead of failing. With the patches, BF16 fits, with ~0.6-0.9 GiB left at
the 30k-token worst case. Quantization (docs/QUANTIZATION_PLAN.md) is what buys real headroom.

## 5. Portability blockers in the model code

| Where | What | Consequence |
|---|---|---|
| `modeling_unlimitedsvg.py:505, 914-937, 950` | `.cuda()` and `torch.autocast("cuda")` hard-coded | no Apple MPS, no CPU without a patch |
| `modeling_unlimitedsvg.py:435-438, 478-481, 343-348` | `print()` to stdout inside `forward` and the streamer | would corrupt a stdout protocol: the worker must own a separate channel |
| `modeling_deepseekv2.py:59, 892, 1556, 1580, 1796-1797` | `is_torch_fx_available`, `get_usable_length`, `seen_tokens`, `get_max_length`, `_prepare_4d_causal_attention_mask` | APIs removed in later Transformers: **pins `transformers==4.46.3`** unless the code is ported |
| `modeling_deepseekv2.py:629-668` `moe_infer` | sorts tokens per expert and calls `.cpu().numpy()` on every MoE layer | 11 GPU->CPU syncs per generated token: the likely speed limit (Phase 0 measures) |
| `modeling_deepseekv2.py:63-65` | flash-attn imported only if installed | not needed (Baidu runs `attn_implementation="eager"`); no flash-attn build on Windows |
| `modeling_unlimitedsvg.py:65, 1000-1013` | `eval()` on model output (only in the `save_results` path) | never call that path |
| torch 2.6.0 (README pin) | built for sm_50-sm_90 | **no RTX 50 (Blackwell)** support: a newer torch must be proven output-identical |

## 6. Lossless patches the worker needs (no output token may change)

| Id | Patch | Saves |
|---|---|---|
| L1 | Load the safetensors file straight onto the device (model built on `meta`, `load_state_dict(assign=True)`) | ~12 GiB of system RAM at load, load time |
| L2 | SAM global attention computed in blocks of query rows (bias block = rows x 16,384 instead of 16,384 x 16,384) | 6.0 GiB -> ~0.4 GiB at step 3 |
| L3 | Logits for the last position only while generating | 0.77 GiB at the first step |
| L4 | Vision encoder parked in system RAM while tracing; token embeddings kept in RAM (a lookup) | 1.06 GiB during tracing |
| L5 | `.cuda()`/`autocast("cuda")` -> the chosen device; `print` -> stderr | MPS and CPU become possible; a clean protocol |
| L6 (speed) | MoE dispatch without host syncs for batch-1 decoding (index the 6 chosen experts directly) | tokens per second (to measure) |

L2 and L6 can change floating-point rounding order. "Lossless" is proven, not assumed: the
golden set must stay byte-identical, or the measured difference is recorded and decided on.

## 7. The vLLM path (Linux only)

`vllm==0.33.0`, `torch==2.14.0`, `nvidia-cudnn-cu13==9.24.0.43`, `openai==3.60.0`; a source
patch of vLLM's `deepseek_ocr.py` processor (`BASE_SIZE=2048`, `IMAGE_SIZE=2048`,
`CROP_MODE=False`); `VLLM_USE_V2_MODEL_RUNNER=0`, `TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1`, cuDNN on
`LD_LIBRARY_PATH`; `--max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization 0.8`, full
decode CUDA graphs. vLLM has no native Windows support. With 0.8 x 8 GiB = 6.4 GiB it cannot even
hold the BF16 weights plus cache: a backend for >= 16 GB Linux GPUs only.

## 8. The llama.cpp question

Upstream llama.cpp supports DeepSeek-OCR through `mtmd` (PR #17400, "mtmd: Add DeepSeekOCR
Support"; DeepSeek-OCR 2 in #20975). Unlimited-SVG is the same architecture with a 2048 global
view that DeepSeek-OCR never used (its modes stop at 1280 + tiles). Community GGUFs exist for the
sibling `baidu/Unlimited-OCR`, but only for PR branches. Whether official llama.cpp reads an
Unlimited-SVG GGUF at 2048 is unknown: a Phase 0 spike (docs/QUANTIZATION_PLAN.md, track G).

## 9. Licences

GitHub code and Hugging Face model: MIT (Baidu, 2026). DeepSeek-OCR (the base): MIT. Vendoring
the model code into the worker is allowed with the notice kept.

## 10. Gotchas met while reading

- Git's `core.autocrlf=true` on this machine rewrote the cloned files to CRLF and changed every
  sha256. Both reference clones are now `core.autocrlf=false` (LF, exact bytes); this repository
  stores every text file LF (`.gitattributes`).
- Windows' console code page (cp1252) crashed `python` printing the tokenizer's special tokens
  (`<｜end▁of▁sentence｜>`): the worker runs with `PYTHONUTF8=1`.
