"""Recorded frames (PNG files + frames.json with their times, from app/scripts/readme-gif.ts)
into the README's looping GIF: resampled to a steady frame rate, scaled to `width`, one palette
for every frame (no colour flicker), no dithering (the app's colours are flat).

  scripts/uv-dev.sh run --no-project --with pillow python -I scripts/frames-to-gif.py \
      <frames dir> <out.gif> [width=960] [fps=12] [hold seconds at the end=2]
"""

import json
import sys
from pathlib import Path

from PIL import Image

src, out = Path(sys.argv[1]), Path(sys.argv[2])
width = int(sys.argv[3]) if len(sys.argv) > 3 else 960
fps = float(sys.argv[4]) if len(sys.argv) > 4 else 12.0
hold = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0

frames = json.loads((src / "frames.json").read_text(encoding="utf-8"))
if not frames:
    sys.exit("no frames recorded")
t0, t1 = frames[0]["t"], frames[-1]["t"]

# at each tick of the steady rate, the newest frame recorded by then
ticks, i = [], 0
for k in range(int((t1 - t0) * fps) + 1):
    t = t0 + k / fps
    while i + 1 < len(frames) and frames[i + 1]["t"] <= t:
        i += 1
    ticks.append(i)
runs = []  # (frame index, ticks it is shown)
for j in ticks:
    if runs and runs[-1][0] == j:
        runs[-1][1] += 1
    else:
        runs.append([j, 1])


def load(j: int) -> Image.Image:
    im = Image.open(src / frames[j]["file"]).convert("RGB")
    return im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)


# one palette from a mosaic of frames spread over the recording
picks = [runs[k][0] for k in range(0, len(runs), max(1, len(runs) // 16))] + [runs[-1][0]]
samples = [load(j) for j in picks]
mosaic = Image.new("RGB", (width, samples[0].height * len(samples)))
for k, s in enumerate(samples):
    mosaic.paste(s, (0, k * s.height))
palette = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT)

images, durations = [], []
for j, n in runs:
    images.append(load(j).quantize(palette=palette, dither=Image.Dither.NONE))
    durations.append(round(n * 1000 / fps))
durations[-1] += round(hold * 1000)

images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
size = out.stat().st_size
print(f"{out}: {len(images)} frames, {sum(durations) / 1000:.1f} s, {images[0].width}x{images[0].height}, {size / 1e6:.1f} MB")
