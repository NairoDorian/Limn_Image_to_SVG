## Overview

Run Unlimited-SVG on one 2048x2048 view without tiles, as the reference does, and attend in blocks of query rows in the SAM global attention so that view fits on common GPUs. With the tiled 1024 view the model draws shapes at the wrong size; with this it matches the reference closely.

This builds on #33436 and keeps its commit first (unchanged), then two commits. The first stores the position tables at the 2048 grid at conversion (resized as the reference resizes them at run time), writes `max_tiles = 0` and the image size, skips tiling when `max_tiles` is 0, and puts no newline after the image, so the prompt is the reference's token for token (BOS + 1057 image tokens + " SVG:"). It starts from the patch Xylolabs published with [their GGUF files](https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF); the projector gets its own type so an older build refuses the file instead of reading a tiled 1024 view.

The second commit changes the global attention for large views. At 2048 px the full bias here is `n_heads x 16384 x 16384`, about 12 GiB in f32:

https://github.com/ggml-org/llama.cpp/blob/ae2b404f082d8d10d97309a343ac1d571c04c5c4/tools/mtmd/models/deepseekocr.cpp#L208-L212

It now attends in blocks of whole query rows, each holding about 256 MiB of scores, with existing ops only. This is a manual loop around `build_attn`, which the review notes ask to justify: one head at a time (Xylolabs' version) still needs 1 GiB of bias plus 1 GiB of scores per head and took 11-20 s per image at the 8 GB ceiling; blocks of rows take 2.2 s and 0.8 GB less.

## Additional information

Discussed on #33436 first. Conversion is the existing command (`convert_hf_to_gguf.py <model>` and `--mmproj`); run with `llama-server -m <gguf> --mmproj <mmproj gguf>` and the prompt `<image> SVG:` (greedy).

<details>
<summary>Measurements (RTX 4070 Laptop 8 GB, CUDA 13.5, llama-server, greedy, 30k token cap)</summary>

Four synthetic test images (icon, bar chart, flowchart, logo). "Similarity" is SSIM between the rendered SVG (resvg) and the input image, on the image area, mean of the four.

| | prompt tokens | read the image | decode | GPU peak | similarity |
|---|---|---|---|---|---|
| Baidu's PyTorch code, BF16 (reference) | 1060 | | | | 0.931 |
| master + #33436, Q8_0 (1024 view + tiles) | 1917 | 1.6-1.9 s | 213-220 t/s | 7.6 GB | 0.891 (logo 0.80) |
| 2048 view, attention per head, Q8_0 | 1060 | 10.8-20.5 s | 260-264 t/s | 7.8-7.9 GB | 0.980 |
| this PR, Q8_0 | 1060 | 2.2-2.4 s | 258-271 t/s | 7.0 GB | 0.979 |
| this PR, Q4_K_M | 1060 | 2.2-2.4 s | 328-341 t/s | 6.0 GB | 0.967 |

A 30,000-token output (Q8_0): 109.8 t/s on average, GPU peak 7.0 GB. The GGUFs converted with this branch are byte-identical to those converted with Xylolabs' patch.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. At my request, Claude Opus 5.5 (Claude Code) ported Xylolabs' patch onto master, wrote the chunked attention, built the branch, ran the conversions and the measurements above, and drafted this description. I am responsible for the change.

_Written with Claude Opus 5.5_
