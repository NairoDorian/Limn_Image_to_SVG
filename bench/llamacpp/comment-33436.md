Thanks for adding Unlimited-SVG. In my tests the tiled path inherited from Unlimited-OCR does not match the reference: Baidu runs this model on one 2048x2048 view with no tiles, and with a 1024 view plus tiles it draws shapes at the wrong size.

For example, on a small logo (a red circle next to the letters "SVG") the circle comes out about twice too large and covers the text, while a single 2048 view draws it like the input. Getting there needs a few runtime changes beyond conversion: no tiles when `max_tiles` is 0, the position tables stored at the 2048 grid, no newline after the image, and a chunked SAM global attention, because at 2048 px the full bias built here is `n_heads x 16384 x 16384` (about 12 GiB in f32):

https://github.com/ggml-org/llama.cpp/blob/ae2b404f082d8d10d97309a343ac1d571c04c5c4/tools/mtmd/models/deepseekocr.cpp#L208-L212

I have these changes on top of your commit in [NairoDorian/llama.cpp, branch unlimited-svg-2048-view](https://github.com/NairoDorian/llama.cpp/tree/unlimited-svg-2048-view), starting from the patch Xylolabs published with [their GGUF files](https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF). I will open them as a follow-up PR that keeps your commit first; tell me if you would rather take them into this one.

<details>
<summary>Measurements (RTX 4070 Laptop 8 GB, CUDA 13.5, llama-server, greedy, 30k token cap)</summary>

Four synthetic test images (icon, bar chart, flowchart, logo), prompt `<image> SVG:` on `/completion`. "Similarity" is SSIM between the rendered SVG (resvg) and the input image, on the image area, mean of the four.

| | prompt tokens | read the image | decode | GPU peak | similarity |
|---|---|---|---|---|---|
| Baidu's PyTorch code, BF16 (reference) | 1060 | | | | 0.931 |
| master + this PR, Q8_0 (1024 view + tiles) | 1917 | 1.6-1.9 s | 213-220 t/s | 7.6 GB | 0.891 (logo 0.80) |
| single 2048 view, attention per head (Xylolabs' patch), Q8_0 | 1060 | 10.8-20.5 s | 260-264 t/s | 7.8-7.9 GB | 0.980 |
| single 2048 view, chunked attention (my branch), Q8_0 | 1060 | 2.2-2.4 s | 258-271 t/s | 7.0 GB | 0.979 |
| same, Q4_K_M | 1060 | 2.2-2.4 s | 328-341 t/s | 6.0 GB | 0.967 |

A 30,000-token output on the branch (Q8_0): 109.8 t/s on average, GPU peak 7.0 GB. The prompt of the 2048 view is the reference's token for token (BOS + 1057 image tokens + " SVG:" = 1060).

</details>

_Written with Claude Opus 5.5_
