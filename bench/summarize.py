"""One line per image from a trace output folder's metrics.json files (and byte identity vs a reference).

    scripts/uv-dev.sh run --no-project python -I bench/summarize.py bench/out/int4-fused [--ref bench/out/ref]
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--ref", type=Path)
    args = parser.parse_args()
    for metrics_file in sorted(args.out.glob("*/metrics.json")):
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        name = metrics_file.parent.name
        mem = m.get("memory", {})
        line = (
            f"{name:<12} {m['tokens']:>6} tok  {m['stop']:<4}  {m['decode_tok_per_s']:>6} tok/s  "
            f"load {m['after_load_gib']} GiB  peaks {m['peak_gib']}  "
            f"KV {mem.get('kv_capacity_tokens')} tok{' (VRAM-limited)' if mem.get('limited_by_vram') else ''}  "
            f"SAM rows {mem.get('sam_rows')}  RAM private after load {m.get('ram_after_load', {}).get('ram_private_gib')} "
            f"peak {m.get('ram_private_peak_gib')} GiB, working set peak {m.get('ram_peak_gib')} GiB"
        )
        if args.ref:
            ref = args.ref / name / "output.txt"
            same = ref.exists() and ref.read_bytes() == (metrics_file.parent / "output.txt").read_bytes()
            line += f"  {'IDENTICAL' if same else 'differs'} vs {args.ref.name}"
        print(line)


if __name__ == "__main__":
    main()
