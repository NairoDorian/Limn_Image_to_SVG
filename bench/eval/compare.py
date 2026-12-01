"""M2-M4: compare two trace runs image by image (docs/QUANTIZATION_PLAN.md section 4).

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/eval/compare.py \
        --a bench/out/ref --b bench/out/int8 [--renders bench/out/renders] <image stems...>

For each image: byte-identical?, where the raw text first differs (M2), both runs' validity and
length (M3), SSIM between the two renders and between each render and the input (M4), on the
image's own area only (the model draws on a 1024 square covering the grey bars too; it leaves them
empty). SSIM is scikit-image's default (7x7 uniform window, K1 0.01, K2 0.03) on greyscale.

Rendering: the official resvg command line (the renderer the app will use), in the runtime folder:
runtime/tools/resvg-0.50.0/resvg(.exe), or LIMN_RESVG.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIZE = 512
ROOT = Path(__file__).resolve().parents[2]
RESVG = Path(os.environ.get("LIMN_RESVG", ROOT / "runtime" / "tools" / "resvg-0.50.0" / "resvg.exe"))


def render(svg: str, size: int = SIZE) -> Image.Image:
    """The SVG drawn on white, `size` pixels wide (resvg keeps the aspect ratio)."""
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.svg", Path(tmp) / "out.png"
        source.write_text(svg, encoding="utf-8")
        subprocess.run([str(RESVG), "--background", "white", "-w", str(size), str(source), str(target)],
                       check=True, capture_output=True)
        return Image.open(io.BytesIO(target.read_bytes())).convert("RGB")


def image_box(source: Path, size: int) -> tuple[int, int, int, int]:
    """Where the image sits inside the padded square, at `size` (ImageOps.pad centres it)."""
    with Image.open(source) as im:
        w, h = ImageOps.exif_transpose(im).size
    if w >= h:
        inner = round(h * size / w)
        top = (size - inner) // 2
        return 0, top, size, top + inner
    inner = round(w * size / h)
    left = (size - inner) // 2
    return left, 0, left + inner, size


def _box(x: np.ndarray, k: int = 7) -> np.ndarray:
    """Mean over k x k windows (valid region), through an integral image."""
    c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), axis=0), axis=1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("L"), dtype=np.float64)
    y = np.asarray(b.convert("L").resize(a.size, Image.Resampling.BICUBIC), dtype=np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    n = 49
    mx, my = _box(x), _box(y)
    vx = (_box(x * x) - mx * mx) * n / (n - 1)
    vy = (_box(y * y) - my * my) * n / (n - 1)
    cxy = (_box(x * y) - mx * my) * n / (n - 1)
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s.mean())


def model_view(image_path: Path, size: int) -> Image.Image:
    """The input as the model saw it (flattened, padded square with grey bars), at `size`."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "worker" / "src"))
    from limn_worker.generate import prepare  # noqa: E402  (lazy: torch import only here)

    return prepare(image_path).resize((size, size), Image.Resampling.BICUBIC)


def first_difference(a: str, b: str) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stems", nargs="+")
    parser.add_argument("--a", required=True, type=Path)
    parser.add_argument("--b", required=True, type=Path)
    parser.add_argument("--images", type=Path, default=Path("bench/eval/images"))
    parser.add_argument("--renders", type=Path, help="save side-by-side renders here")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    rows = []
    for stem in args.stems:
        row: dict = {"image": stem}
        raws, svgs = [], []
        for side in (args.a, args.b):
            raw_file, svg_file = side / stem / "output.txt", side / stem / "output.svg"
            raws.append(raw_file.read_text(encoding="utf-8") if raw_file.exists() else "")
            svgs.append(svg_file.read_text(encoding="utf-8") if svg_file.exists() else None)
        row["identical"] = raws[0] == raws[1] and raws[0] != ""
        row["first_diff_char"] = first_difference(*raws)
        row["chars"] = [len(r) for r in raws]
        row["svg_ok"] = [s is not None for s in svgs]
        source = next(iter(sorted(args.images.glob(f"{stem}.*"))), None)
        renders = [render(s).resize((SIZE, SIZE)) if s else None for s in svgs]
        box = image_box(source, SIZE) if source is not None else (0, 0, SIZE, SIZE)
        if all(renders):
            row["ssim_a_b"] = round(ssim(renders[0].crop(box), renders[1].crop(box)), 5)
        if source is not None:
            view = model_view(source, SIZE)
            row["ssim_input"] = [round(ssim(view.crop(box), r.crop(box)), 5) if r else None for r in renders]
            if args.renders:
                args.renders.mkdir(parents=True, exist_ok=True)
                tiles = [view] + [r.resize((SIZE, SIZE)) if r else Image.new("RGB", (SIZE, SIZE), "red") for r in renders]
                sheet = Image.new("RGB", (SIZE * len(tiles) + 8 * (len(tiles) - 1), SIZE), "black")
                for i, tile in enumerate(tiles):
                    sheet.paste(ImageOps.pad(tile, (SIZE, SIZE), color="black"), (i * (SIZE + 8), 0))
                sheet.save(args.renders / f"{stem}.png")
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
