"""Track G: trace images with llama.cpp's `llama-mtmd-cli`, the way the worker does (bench/llamacpp/README.md).

The input is prepared by the worker's own `generate.prepare()` (Baidu's README recipe: EXIF, alpha
on white, padded to 2048x2048 grey, bicubic) and saved as a lossless PNG; the prompt is the image
then " SVG:" (the `deepseek-ocr` template adds nothing: Baidu's "<image> SVG:"); greedy; 30,000
new tokens at most. Per image it writes <out>/<stem>/output.txt (the generated text, like the
worker's) and metrics.json (image encode ms, prompt ms, decode tok/s, tokens, peak VRAM of the
device, peak working set of the llama.cpp process).

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/llamacpp/run_eval.py \
        --bin runtime/tools/llama.cpp-xylo/bin --model models/gguf-eval/Unlimited-SVG-Q8_0.gguf \
        --mmproj models/gguf-eval/mmproj-xylo-BF16.gguf --out bench/out/llamacpp-xylo-q8 \
        bench/eval/images/{icon,chart,diagram,transparent}.png
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from limn_worker import generate, sysmem  # noqa: F401  (generate.prepare = the worker's exact input)


def peak_vram_sampler(stop: threading.Event, peak: list[int]) -> None:
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().splitlines()
        if out:
            peak[0] = max(peak[0], int(out[0]))
        stop.wait(0.25)


def process_peak_working_set(popen: subprocess.Popen) -> float | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    if not kernel32.K32GetProcessMemoryInfo(wintypes.HANDLE(int(popen._handle)), ctypes.byref(counters), counters.cb):
        return None
    return round(counters.PeakWorkingSetSize / 2**30, 3)


def parse_timings(log: str) -> dict:
    found: dict = {}
    m = re.search(r"image slice encoded in (\d+) ms", log) or re.search(r"image encoded in (\d+) ms", log)
    if m:
        found["image_encode_ms"] = int(m.group(1))
    m = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", log)
    if m:
        found["prompt_ms"], found["prompt_tokens"] = float(m.group(1)), int(m.group(2))
    m = re.search(r"\beval time =\s*([\d.]+) ms /\s*(\d+) runs\s*\(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second", log)
    if m:
        found["decode_ms"], found["tokens"], found["decode_tok_per_s"] = float(m.group(1)), int(m.group(2)), float(m.group(3))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--mmproj", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--extra", default="", help="more llama-mtmd-cli arguments, space separated")
    args = parser.parse_args()
    cli = args.bin / ("llama-mtmd-cli.exe" if sys.platform == "win32" else "llama-mtmd-cli")
    for image_path in args.images:
        out = args.out / image_path.stem
        out.mkdir(parents=True, exist_ok=True)
        prepared = out / "input-2048.png"
        generate.prepare(image_path).save(prepared)
        cmd = [str(cli), "-m", str(args.model), "--mmproj", str(args.mmproj), "--image", str(prepared),
               "-p", " SVG:", "--chat-template", "deepseek-ocr", "--temp", "0", "-n", str(args.max_new_tokens),
               "-c", "32768", "-ngl", "99", "--no-warmup", "--perf", "--offline"] + args.extra.split()
        stop, peak = threading.Event(), [0]
        sampler = threading.Thread(target=peak_vram_sampler, args=(stop, peak), daemon=True)
        sampler.start()
        t0 = time.perf_counter()
        popen = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = popen.communicate()
        wall = time.perf_counter() - t0
        ram = process_peak_working_set(popen)
        stop.set()
        sampler.join()
        text = stdout.decode("utf-8", errors="replace").strip()
        log = stderr.decode("utf-8", errors="replace")
        (out / "output.txt").write_text(text, encoding="utf-8")
        (out / "llama.log").write_text(log, encoding="utf-8")
        svg, error = generate.extract_svg(text)
        if svg is not None:
            (out / "output.svg").write_text(svg, encoding="utf-8")
        metrics = {"image": str(image_path), "exit": popen.returncode, "wall_s": round(wall, 2),
                   "device_peak_mib": peak[0], "process_peak_ram_gib": ram, "svg_ok": svg is not None,
                   "error": error, "chars": len(text), **parse_timings(log)}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
