"""How much each quantization changes the routed experts' weights (CPU only, no GPU needed).

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/eval/weight_error.py \
        models/Unlimited-SVG/model-00001-of-000001.safetensors

Relative error ||W - deq(Q(W))|| / ||W|| for every expert matrix, summarised per layer and per
projection (gate, up, down). A weight-space number, not an output one: it says where to look, M1-M4 decide.
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import defaultdict

import torch
from safetensors import safe_open

from limn_worker import quant

KEY = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def main() -> int:
    errors: dict[str, dict[tuple[int, str], list[float]]] = {"int8": defaultdict(list), "int4": defaultdict(list)}
    with safe_open(sys.argv[1], framework="pt", device="cpu") as f:
        for key in f.keys():
            m = KEY.match(key)
            if not m:
                continue
            layer, proj = int(m.group(1)), m.group(3)
            w = f.get_tensor(key).to(torch.float32)
            norm = w.norm()
            q8 = quant.dequantize("int8", *quant.quantize_int8(w))
            q, scale, zero = quant.quantize_int4(w)
            q4 = quant.dequantize("int4", quant.pack_int4(q), scale, zero)
            errors["int8"][(layer, proj)].append(float((w - q8).norm() / norm))
            errors["int4"][(layer, proj)].append(float((w - q4).norm() / norm))
    for scheme, table in errors.items():
        every = [e for values in table.values() for e in values]
        print(f"\n{scheme}: {len(every)} matrices, relative error mean {statistics.mean(every):.5f}, "
              f"max {max(every):.5f}")
        print("layer  " + "  ".join(f"{p:>22}" for p in ("gate_proj", "up_proj", "down_proj")))
        for layer in sorted({k[0] for k in table}):
            cells = []
            for proj in ("gate_proj", "up_proj", "down_proj"):
                v = table[(layer, proj)]
                cells.append(f"mean {statistics.mean(v):.5f} max {max(v):.5f}")
            print(f"{layer:>5}  " + "  ".join(f"{c:>22}" for c in cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
