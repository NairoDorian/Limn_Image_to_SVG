"""Track G through `llama-server` (the shape an app would use, as Sift does): the model is loaded
once, each image is one chat request, and the server reports exact timings per request.

Input: the worker's own `generate.prepare()` (Baidu's recipe), as a lossless PNG data URL; the
prompt is `<media marker> SVG:` on the native /completion endpoint (BOS + image + " SVG:", no chat
roles: Baidu's "<image> SVG:"); temperature 0 (greedy); up to 30,000 new tokens; no prompt cache; offline.
Writes <out>/<stem>/output.txt + metrics.json (prompt ms incl. the image, decode tok/s, tokens,
device peak MiB, the server's peak working set), and <out>/server.log.

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/llamacpp/run_server_eval.py \
        --bin runtime/tools/llama.cpp-xylo/bin --model models/gguf-eval/Unlimited-SVG-Q8_0.gguf \
        --mmproj models/gguf-eval/mmproj-xylo-BF16.gguf --out bench/out/llamacpp-B-q8 bench/eval/images/*.png
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_eval import peak_vram_sampler, process_peak_working_set  # noqa: E402

from limn_worker import generate  # noqa: E402

PORT = 8137


def post(path: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def wait_ready(popen: subprocess.Popen, seconds: float = 180) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if popen.poll() is not None:
            raise RuntimeError("llama-server exited while loading")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--mmproj", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--extra", default="", help="more llama-server arguments, space separated")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    server = args.bin / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    cmd = [str(server), "-m", str(args.model), "--mmproj", str(args.mmproj), "-c", str(args.ctx), "-ngl", "99",
           "-np", "1", "--port", str(PORT), "--host", "127.0.0.1",
           "--offline", "--no-webui"] + args.extra.split()
    log = open(args.out / "server.log", "w", encoding="utf-8")
    stop, peak = threading.Event(), [0]
    sampler = threading.Thread(target=peak_vram_sampler, args=(stop, peak), daemon=True)
    sampler.start()
    t_load = time.perf_counter()
    popen = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(popen)
        load_s = time.perf_counter() - t_load
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=10) as response:
            marker = json.loads(response.read()).get("media_marker", "<__media__>")  # random per start
        for image_path in args.images:
            out = args.out / image_path.stem
            out.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            generate.prepare(image_path).save(buffer, format="PNG")
            b64 = base64.b64encode(buffer.getvalue()).decode()
            peak[0] = 0
            t0 = time.perf_counter()
            # The native endpoint: the exact prompt (BOS is added by the server), no chat formatting.
            reply = post("/completion", {
                "prompt": {"prompt_string": marker + " SVG:", "multimodal_data": [b64]},
                "temperature": 0, "n_predict": args.max_new_tokens, "cache_prompt": False, "stream": False,
            }, timeout=3600)
            wall = time.perf_counter() - t0
            text = reply["content"].strip()
            timings = reply.get("timings", {})
            (out / "output.txt").write_text(text, encoding="utf-8")
            svg, error = generate.extract_svg(text)
            if svg is not None:
                (out / "output.svg").write_text(svg, encoding="utf-8")
            metrics = {
                "image": str(image_path), "wall_s": round(wall, 2), "server_load_s": round(load_s, 1),
                "prompt_tokens": timings.get("prompt_n"), "prompt_ms": round(timings.get("prompt_ms", 0)),
                "tokens": timings.get("predicted_n"), "decode_tok_per_s": round(timings.get("predicted_per_second", 0), 2),
                "finish": reply.get("stop_type"), "device_peak_mib": peak[0],
                "svg_ok": svg is not None, "error": error, "chars": len(text),
            }
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            print(json.dumps(metrics), flush=True)
    finally:
        ram = process_peak_working_set(popen)
        popen.terminate()
        popen.wait(timeout=30)
        stop.set()
        sampler.join()
        log.close()
        print(json.dumps({"server_peak_ram_gib": ram}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
