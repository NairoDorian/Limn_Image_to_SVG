"""Where does a decode step's time go? (Phase 0D, speed.)

Traces one image twice, to `--short` and `--long` new tokens, under torch.profiler; the
difference between the two is pure decoding, so per generated token it reports: wall time, GPU
kernel time (the GPU's real work), kernel launches, host<->device syncs, and the CPU ops that cost
the most. If the GPU time is a small part of the wall time, the step is bound by Python and
launches, not by the GPU: the case for removing syncs and capturing CUDA graphs.

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/profile_decode.py \
        bench/eval/images/chart.png --precision int8-experts
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from limn_worker import generate, model

SYNC_OPS = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync", "cudaEventSynchronize")


def run(loaded, image, n: int) -> dict:
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        result = generate.trace(loaded, image, max_new_tokens=n, loop_guard=False)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    events = prof.events()
    kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    syncs = Counter(e.name for e in events if e.name in SYNC_OPS)
    cpu_ops = Counter()
    for e in events:
        if e.device_type == torch.autograd.DeviceType.CPU and e.name.startswith("aten::"):
            cpu_ops[e.name] += e.self_cpu_time_total
    return {
        "tokens": result.n_tokens,
        "wall_s": wall,
        "kernel_count": len(kernels),
        "kernel_us": sum(e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total for e in kernels),
        "syncs": syncs,
        "cpu_ops": cpu_ops,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--short", type=int, default=24)
    parser.add_argument("--long", type=int, default=120)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("LIMN_MODEL_DIR"))
    args = parser.parse_args()
    loaded = model.load(args.model_dir, model.pick_device(), args.precision)
    image = generate.prepare(args.image)
    generate.trace(loaded, image, max_new_tokens=4, loop_guard=False)  # warm-up (cuBLAS handles, allocator)
    a = run(loaded, image, args.short)
    b = run(loaded, image, args.long)
    n = b["tokens"] - a["tokens"]
    wall = (b["wall_s"] - a["wall_s"]) / n * 1e3
    gpu = (b["kernel_us"] - a["kernel_us"]) / n / 1e3
    print(f"\n{args.precision}: per generated token ({n} tokens compared)")
    print(f"  wall {wall:.2f} ms  ({1000 / wall:.1f} tok/s)   GPU kernels {gpu:.2f} ms  "
          f"-> GPU busy {100 * gpu / wall:.0f} % of the step")
    print(f"  kernel launches {(b['kernel_count'] - a['kernel_count']) / n:.0f} per token")
    for name in SYNC_OPS:
        d = (b["syncs"][name] - a["syncs"][name]) / n
        if d:
            print(f"  {name}: {d:.1f} per token")
    print("  CPU time per token by op (top 15, self time):")
    diff = {k: (b["cpu_ops"][k] - a["cpu_ops"][k]) / n for k in b["cpu_ops"]}
    for name, us in sorted(diff.items(), key=lambda kv: -kv[1])[:15]:
        print(f"    {name:<40} {us / 1e3:7.3f} ms")
    print(f"    {'(all aten ops)':<40} {sum(diff.values()) / 1e3:7.3f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
