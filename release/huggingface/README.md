---
license: mit
base_model: baidu/Unlimited-SVG
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- svg
- vectorization
- image-to-svg
---

# Unlimited-SVG GGUF

[Baidu's Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) for llama.cpp: an image in,
a structured, editable SVG out. These are the files [Limn](https://github.com/NairoDorian/Limn_Image_to_SVG)
downloads, a desktop app and command line that runs the model locally and draws the SVG live as it is
written.

| File | What | Size | Video memory with a full 31k-token context |
|---|---|---|---|
| `Unlimited-SVG-Q8_0.gguf` | decoder, 8-bit (the default on 8 GB cards) | 3.13 GB | about 7.0 GB |
| `Unlimited-SVG-Q4_K_M.gguf` | decoder, 4-bit (6 GB cards) | 1.95 GB | about 6.0 GB |
| `mmproj-Unlimited-SVG-BF16.gguf` | vision encoder and projector (SAM + CLIP), BF16 | 0.87 GB | (included above) |

SHA-256:

```
40cfb593f24120df607fb2344fae1d12c22209d9aa706ad4db56c9ddd2c3c99d  Unlimited-SVG-Q8_0.gguf
fa2dd9aec897b611ec4cfc68e2d23c52fddeeb236b90bf1e497b1bc419bffad5  Unlimited-SVG-Q4_K_M.gguf
a75fccc2c7f877e69dd0f7a6d1f00f12ad93a703aa5302f2db569b2891ac3dea  mmproj-Unlimited-SVG-BF16.gguf
```

## Which llama.cpp

Unlimited-SVG reads the image as **one 2048 x 2048 view, without tiles**. Mainline llama.cpp
(and the original conversion support in [#33436](https://github.com/ggml-org/llama.cpp/pull/33436))
tiles a 1024 view instead, which redraws some images wrongly (a logo came out misshapen). These files
need the changes in [#33456](https://github.com/ggml-org/llama.cpp/pull/33456): the 2048 view, and
the SAM encoder's global attention computed in blocks of rows so that view fits in 8 GB.
Until it is merged, builds of that branch for Windows, Linux and macOS are published at
[NairoDorian/llama.cpp releases](https://github.com/NairoDorian/llama.cpp/releases) (tags `limn-engine-*`).

## Running it

```sh
llama-server -m Unlimited-SVG-Q8_0.gguf --mmproj mmproj-Unlimited-SVG-BF16.gguf \
  -c 31232 -ngl 99 -fa on --no-webui
```

Send the prompt Baidu's reference code uses, `<image> SVG:` with no chat template, greedy, on the
native `/completion` endpoint (read the media marker from `/props`; it is random per start):

```json
{ "prompt": { "prompt_string": "<marker> SVG:", "multimodal_data": ["<base64 PNG>"] },
  "temperature": 0, "n_predict": 30000 }
```

Prepare the image as Baidu's code does: flatten transparency onto white, pad to a square, resize to
2048 x 2048 (bicubic). The SVG is written on a 1024 x 1024 canvas; crop its `viewBox` to the image's
area. Limn does all of this for you.

## How they were made and checked

- Converted from the BF16 checkpoint `baidu/Unlimited-SVG` at revision
  `b75458ab68df9088cbb3ad64db7ea59ac6d062d6` (sha256-verified) with `convert_hf_to_gguf.py` from
  the #33456 branch, then `llama-quantize` (no importance matrix).
- Compared on a fixed set of images against Baidu's PyTorch reference in BF16: the drawings' SSIM
  against the input image averages 0.975 to 0.980 for both quantizations, against 0.931 for the BF16
  PyTorch reference on the same images.
- Like every precision, including Baidu's own, it can loop on very dense images; Limn stops a
  trace that repeats itself.

## License and credit

The model is Baidu's, released under the MIT license; see [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
and [github.com/baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG). These files only change
its format. Cite Baidu's work when you use it.
