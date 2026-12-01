"""Limn's worker, command line (Phase 0: measurement). The JSON-lines `serve` mode comes in Phase 1.

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I -m limn_worker \
        trace <image> --out <dir> [--precision auto|bf16|int8-experts|int4-experts] [--patches L2,L3,L4,L5,L7|none]
Writes <dir>/output.txt (raw, as Baidu's), output.svg (when complete), metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

GIB = 2**30


def main() -> int:
    parser = argparse.ArgumentParser(prog="limn_worker")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("trace", help="one or more images -> SVG")
    t.add_argument("images", nargs="+", type=Path)
    t.add_argument("--out", required=True, type=Path, help="output folder (one subfolder per image)")
    t.add_argument("--model-dir", type=Path, default=os.environ.get("LIMN_MODEL_DIR"))
    t.add_argument("--device")
    t.add_argument("--precision", default="auto", help="auto | bf16 | int8-experts | int4-experts")
    t.add_argument("--patches", default="L2,L3,L4,L5,L6,L7,L8,L9", help="comma list, or 'none'")
    t.add_argument("--importance", type=Path, help="importance matrix for int4-experts (bench/eval/make_imatrix.py)")
    t.add_argument("--sam-rows", type=int, default=512)
    t.add_argument("--kv-first-tier", type=int, default=4096, help="KV cache tokens per layer at first (L7)")
    t.add_argument("--no-loop-guard", action="store_true", help="never stop a trace stuck in a loop early")
    t.add_argument("--vision-fp32", action="store_true", help="V1: vision encoder in float32 (not Baidu's numerics)")
    t.add_argument("--max-new-tokens", type=int, default=30000)
    t.add_argument("--temperature", type=float, default=None)
    t.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.model_dir is None:
        parser.error("--model-dir or LIMN_MODEL_DIR is required")

    import torch  # imported late: argument errors stay instant

    from . import generate, model, patches, quant, sysmem

    enabled = set() if args.patches == "none" else {p.strip() for p in args.patches.split(",") if p.strip()}
    patches.SETTINGS.sam_rows = args.sam_rows
    patches.SETTINGS.vision_fp32 = args.vision_fp32
    device = model.pick_device(args.device)
    if args.precision == "auto":
        args.precision = quant.auto_precision(device)
    loaded = model.load(args.model_dir, device, args.precision, enabled, args.importance)
    after_load = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    ram_after_load = sysmem.snapshot()
    print(f"[worker] loaded in {loaded.load_seconds:.1f}s on {device} ({args.precision}, patches "
          f"{','.join(sorted(enabled)) or 'none'}); {after_load / GIB:.3f} GiB allocated", file=sys.stderr, flush=True)

    status = 0
    for image_path in args.images:
        out = args.out / image_path.stem
        out.mkdir(parents=True, exist_ok=True)
        image = generate.prepare(image_path)
        result = generate.trace(
            loaded, image, temperature=args.temperature, seed=args.seed, max_new_tokens=args.max_new_tokens,
            kv_first_tier=args.kv_first_tier, loop_guard=not args.no_loop_guard,
            on_tokens=lambda n: print(f"[worker] {image_path.name}: {n} tokens", file=sys.stderr, flush=True),
        )
        (out / "output.txt").write_text(result.raw, encoding="utf-8")
        (out / "tokens.json").write_text(json.dumps(result.token_ids), encoding="utf-8")
        if result.svg is not None:
            (out / "output.svg").write_text(result.svg, encoding="utf-8")
        metrics = {
            "image": str(image_path),
            "torch": torch.__version__,
            "device": str(device),
            "precision": args.precision,
            "importance": str(args.importance) if args.importance else None,
            "patches": sorted(enabled),
            "sam_rows": args.sam_rows,
            "vision_fp32": args.vision_fp32,
            "temperature": args.temperature,
            "load_s": round(loaded.load_seconds, 2),
            "after_load_gib": round(after_load / GIB, 3),
            "tokens": result.n_tokens,
            "stop": result.stop,
            "trace_s": round(result.seconds, 2),
            "decode_tok_per_s": round(result.decode_tokens_per_s, 2),
            "peak_gib": {k: round(v / GIB, 3) for k, v in result.peaks.items()},
            "svg_ok": result.svg is not None,
            "error": result.error,
            "memory": result.memory,
            "ram_after_load": ram_after_load,
            **sysmem.snapshot(),
        }
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[worker] {json.dumps(metrics)}", file=sys.stderr, flush=True)
        status |= result.svg is None
    return status


if __name__ == "__main__":
    sys.exit(main())
