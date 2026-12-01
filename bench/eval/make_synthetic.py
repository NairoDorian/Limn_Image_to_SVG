"""Licence-clean synthetic test images for Phase 0 (drawn here, so they belong to this project).

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/eval/make_synthetic.py <out dir>

Small and simple on purpose: the first reference runs must finish in minutes, not hours.
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def icon(path: Path) -> None:
    """A flat app icon: three shapes, three colours (expected: a short SVG)."""
    im = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((32, 32, 480, 480), radius=96, fill="#1f6feb")
    d.ellipse((136, 136, 376, 376), fill="#f2a900")
    d.line([(196, 262), (244, 312), (330, 208)], fill="white", width=34, joint="curve")
    im.save(path)


def chart(path: Path) -> None:
    """A bar chart with axes, ticks, labels and a title."""
    im = Image.new("RGB", (1200, 800), "white")
    d = ImageDraw.Draw(im)
    d.text((600, 50), "Quarterly revenue (k$)", fill="black", font=font(40), anchor="mm")
    x0, y0, x1, y1 = 140, 120, 1140, 700
    d.line([(x0, y0), (x0, y1), (x1, y1)], fill="black", width=3)
    for i, value in enumerate(range(0, 101, 20)):
        y = y1 - (y1 - y0) * value / 100
        d.line([(x0 - 10, y), (x0, y)], fill="black", width=2)
        d.line([(x0, y), (x1, y)], fill="#dddddd", width=1)
        d.text((x0 - 20, y), str(value), fill="black", font=font(24), anchor="rm")
    colours = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
    for i, (label, value) in enumerate(zip(["Q1", "Q2", "Q3", "Q4", "Q5"], [42, 67, 55, 88, 73])):
        left = x0 + 60 + i * 190
        top = y1 - (y1 - y0) * value / 100
        d.rectangle((left, top, left + 120, y1 - 2), fill=colours[i])
        d.text((left + 60, y1 + 30), label, fill="black", font=font(28), anchor="mm")
        d.text((left + 60, top - 22), str(value), fill="black", font=font(26), anchor="mm")
    im.save(path)


def diagram(path: Path) -> None:
    """A four-box flowchart with arrows and a decision diamond."""
    im = Image.new("RGB", (1600, 1000), "#fafafa")
    d = ImageDraw.Draw(im)

    def box(cx: int, cy: int, text: str, fill: str) -> None:
        d.rounded_rectangle((cx - 170, cy - 60, cx + 170, cy + 60), radius=18, fill=fill,
                            outline="#333333", width=3)
        d.text((cx, cy), text, fill="black", font=font(34), anchor="mm")

    def arrow(a: tuple[int, int], b: tuple[int, int]) -> None:
        d.line([a, b], fill="#333333", width=4)
        bx, by = b
        if a[0] == b[0]:
            d.polygon([(bx - 14, by - 24), (bx + 14, by - 24), (bx, by)], fill="#333333")
        else:
            d.polygon([(bx - 24, by - 14), (bx - 24, by + 14), (bx, by)], fill="#333333")

    box(400, 140, "Image in", "#cfe2ff")
    box(400, 420, "Read image", "#d1e7dd")
    d.polygon([(400, 600), (580, 720), (400, 840), (220, 720)], fill="#fff3cd", outline="#333333")
    d.text((400, 720), "Fits?", fill="black", font=font(34), anchor="mm")
    box(1150, 720, "Trace SVG", "#f8d7da")
    box(1150, 140, "SVG out", "#e2d9f3")
    arrow((400, 200), (400, 360))
    arrow((400, 480), (400, 600))
    arrow((580, 720), (980, 720))
    arrow((1150, 660), (1150, 200))
    d.text((780, 690), "yes", fill="#333333", font=font(28), anchor="mm")
    im.save(path)


def transparent(path: Path) -> None:
    """A logo on a transparent background (checks Baidu's flatten-alpha step)."""
    im = Image.new("RGBA", (800, 400), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((40, 60, 320, 340), fill=(220, 40, 60, 255))
    d.text((360, 200), "SVG", fill=(20, 20, 20, 255), font=font(150), anchor="lm")
    im.save(path)


def dense(path: Path) -> None:
    """Stress test: a gradient sky and 300 overlapping shapes (fixed seed) -> a long SVG, high memory."""
    import random

    rng = random.Random(20261201)
    size = 2048
    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    for y in range(size):  # vertical gradient, dusk blue -> peach
        t = y / (size - 1)
        d.line([(0, y), (size, y)], fill=(int(40 + 200 * t), int(60 + 120 * t), int(140 - 40 * t)))
    for _ in range(300):
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randrange(20, 160)
        colour = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        kind = rng.randrange(3)
        if kind == 0:
            d.ellipse((x - r, y - r // 2, x + r, y + r // 2), fill=colour, outline=(20, 20, 20), width=3)
        elif kind == 1:
            d.rectangle((x - r, y - r, x + r // 2, y + r // 3), fill=colour)
        else:
            d.polygon([(x, y - r), (x + r, y + r), (x - r, y + r)], fill=colour, outline=(250, 250, 250))
    im.save(path)


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, make in [("icon", icon), ("chart", chart), ("diagram", diagram), ("transparent", transparent),
                       ("dense", dense)]:
        make(out / f"{name}.png")
        print(out / f"{name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
