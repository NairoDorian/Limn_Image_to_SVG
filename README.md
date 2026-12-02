<div align="center">

<img src="app/design/logo.svg" width="96" alt="Limn's logo: a pen nib drawing a Bezier curve" />

# Limn

**Image in, editable SVG out, on your own computer.**

*limn* (verb): to draw the outline of; to depict in clear lines.

</div>

Limn runs Baidu's [Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) locally. Drop in a
diagram, chart, logo, icon or drawing and watch a pen redraw it as a clean, structured SVG: real
shapes, paths, groups and text you can open and edit in any vector editor, element by element as
the model writes them. Nothing leaves your computer while it traces.

A desktop app for Windows, Linux and macOS (Apple Silicon), and the `limn` command line.

![Limn tracing a bar chart on an RTX 4070 Laptop GPU, recorded at real speed: the image on the left, the pen redrawing it shape by shape in the middle, the SVG code streaming on the right, then the finished SVG (46 elements, 17 text labels, 808 tokens in 8.7 s)](docs/images/limn-demo.gif)

## Install

Download the newest version from [Releases](https://github.com/NairoDorian/Limn_Image_to_SVG/releases):

| System | File |
|---|---|
| Windows 10 / 11 (x64) | `Limn_<version>_x64-setup.exe` (installer) or `Limn_<version>_win-x64.zip` (portable, updates itself) |
| Linux (x64) | `.deb` or `.AppImage` |
| macOS (Apple Silicon) | `.dmg` |

Each file has a `.sha256` and a Minisign signature (`.minisig`) beside it; the public key is
[`crates/limn-core/release-key.pub`](crates/limn-core/release-key.pub).

### First run

1. **Choose two folders**: one for the engine (llama.cpp), one for the model. Limn installs
   nothing anywhere else.
2. **Engine → Download and use**: the llama.cpp build for your GPU's family (0.4 to 0.6 GB with
   NVIDIA's CUDA runtime), checked by sha256.
3. **Models → Download for this GPU**: the vision encoder and the decoder that fits your video
   memory (3.1 GB on 8 GB cards, 2.0 GB on 6 GB cards), resumable, checked by sha256.
4. **Trace**: choose an image, press Trace.

### What it needs

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA GTX 900 series or newer with 6 GB of video memory | 8 GB (RTX 2070 / 3060 Ti / 4060 or better) |
| Driver | any driver for CUDA 12 (528 or newer on Windows, 525 on Linux) | the newest: GTX 16 / RTX 20 and newer then run the CUDA 13.5 build |
| Memory | 16 GB | 32 GB |
| Mac | Apple Silicon (Metal; preview, less tested) | |

On 8 GB cards Limn runs the 8-bit decoder, on 6 GB cards the 4-bit one, with room for SVGs of
up to 30,000 tokens. It measures the free video memory before it starts the engine.

## The command line

```sh
limn engine folder D:\limn\engine      # where the llama.cpp build goes
limn models folder D:\limn\models      # where the model goes
limn engine install                    # download the build for this machine
limn models download                   # the model files for this GPU (--quant q8_0|q4_k_m|all)
limn trace logo.png                    # writes logo.svg beside it
limn trace ./scans --out ./svg         # a whole folder
```

Presets: `exact` (greedy, the same SVG every time; diagrams, charts, logos), `drawing` and
`photo` (sampled, Baidu's settings).

## How it works

- **The model**: Unlimited-SVG (Baidu, MIT), a DeepSeek-OCR vision encoder (SAM + CLIP) reading
  the image as one 2048 x 2048 view, and a mixture-of-experts decoder that writes SVG code. The
  image is prepared exactly as Baidu's reference code does it, bit for bit on PNG inputs.
- **The engine**: [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, started on
  the first trace, kept warm between traces, stopped when idle and with the app. Until
  [ggml-org/llama.cpp#33456](https://github.com/ggml-org/llama.cpp/pull/33456) (the single 2048
  view, and the SAM attention computed in blocks so it fits in 8 GB) is merged, Limn downloads
  builds of that branch from [NairoDorian/llama.cpp](https://github.com/NairoDorian/llama.cpp/releases):
  one package per NVIDIA GPU family, Maxwell (GTX 900) to Blackwell (RTX 50), with finished
  machine code for exactly those GPUs (nothing is compiled when it starts), in CUDA 12.9 and
  13.5, plus one for Apple Silicon. Limn downloads the one for your GPU and driver.
- **The model files**: [Nairod785/Unlimited-SVG-GGUF](https://huggingface.co/Nairod785/Unlimited-SVG-GGUF),
  converted from Baidu's checkpoint and pinned by sha256 in [`catalog/`](catalog/).
- **Safety**: the model's SVG is only shown as an image, never run as page code. The live drawing
  rebuilds each element from an allow-list of SVG elements and attributes.
- **Updates**: two lanes, Releases and Dev builds (Settings → App updates), every file signed
  with Limn's own Minisign key and checked before it is installed. Limn never restarts on its own.

## Build from source

Needs Rust (stable), [Bun](https://bun.sh), and for the app, Tauri 3's system dependencies.

```sh
cargo build --release -p limn-cli          # the command line: target/release/limn
cd app && bun install && bunx tauri dev    # the desktop app, in development
```

The engine is llama.cpp: `limn engine install`, or `limn engine add <bin folder>` for your own
build of the branch above.

## For contributors

| Document | What it holds |
|---|---|
| [MASTER_PLAN.md](MASTER_PLAN.md) | the idea, decisions, architecture, folders, phases, risks |
| [docs/APP_PLAN.md](docs/APP_PLAN.md) | the desktop app's design |
| [docs/LEARNINGS.md](docs/LEARNINGS.md) | every measurement: precision, speed, memory, accuracy |
| [docs/REFERENCE_ANALYSIS.md](docs/REFERENCE_ANALYSIS.md) | what Baidu ships, line by line |
| [bench/llamacpp/README.md](bench/llamacpp/README.md) | the llama.cpp track: how the engine was made faithful |
| [worker/](worker/) | the PyTorch reference worker (Baidu's code with numbered, measured patches) |
| [AGENTS.md](AGENTS.md) | working rules |

## License and credit

Limn is licensed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE). The model is
Baidu's [Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) (MIT), built on DeepSeek-OCR (MIT).
The engine is [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Limn's structure follows
its sibling [Sift](https://github.com/NairoDorian/Sift_PDF_to_MD).
