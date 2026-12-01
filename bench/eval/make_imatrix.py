"""Build an importance matrix for the int4 experts (llama.cpp's idea, as Xylolabs' GGUFs use).

For every routed expert: the mean square of each input channel over the tokens routed to it, on
the BF16 model's own activations (captured by bench/eval/quant_variants.py into moe-acts.pt).
gate_proj and up_proj see the token's hidden state x; down_proj sees h = silu(gate x) * up x.
quant.quantize_int4 then picks each group's clipping range by the importance-weighted error.
Measured on held-out images: expert output error 7.6 % (RTN) -> 6.0-6.3 % (docs/LEARNINGS.md).

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/eval/make_imatrix.py \
        --ref bench/out/bf16 --images chart,diagram --out bench/out/imatrix-chart-diagram.safetensors \
        bench/eval/images/{icon,chart,diagram,transparent}.png
(the image list must be the one the activations were captured from, in the same order)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limn_worker import tensorfile  # noqa: E402

EXPERT = "model.layers.{l}.mlp.experts.{e}.{p}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("captured", nargs="+", type=Path, help="the images moe-acts.pt was captured from, in order")
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--images", default="", help="comma list of image stems to calibrate on (default: all)")
    parser.add_argument("--acts", type=Path, default=Path("bench/out/moe-acts.pt"))
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("LIMN_MODEL_DIR"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    acts = torch.load(args.acts)
    n_tokens = next(iter(acts.values()))["x"].shape[0]
    counts = [len(json.loads((args.ref / i.stem / "tokens.json").read_text(encoding="utf-8"))) - 1
              for i in args.captured]
    prompt = (n_tokens - sum(counts)) // len(counts)
    owner = torch.cat([torch.full((prompt + c,), k) for k, c in enumerate(counts)])
    wanted = set(args.images.split(",")) if args.images else {i.stem for i in args.captured}
    keep = torch.isin(owner, torch.tensor([k for k, i in enumerate(args.captured) if i.stem in wanted]))
    device = torch.device("cuda")
    weights = {k: v for k, v in tensorfile.iter_tensors(next(Path(args.model_dir).glob("model*.safetensors")))
               if ".mlp.experts." in k}
    out: dict[str, torch.Tensor] = {}
    covered = total = 0
    for layer, a in sorted(acts.items()):
        x_all = a["x"][keep].to(device).float()
        topk = a["topk"][keep].to(device).long()
        for e in range(64):
            total += 1
            x = x_all[(topk == e).any(1)]
            if x.shape[0] == 0:
                continue  # never routed here: int4 falls back to round-to-nearest for this expert
            covered += 1
            wg = weights[EXPERT.format(l=layer, e=e, p="gate_proj") + ".weight"].to(device).float()
            wu = weights[EXPERT.format(l=layer, e=e, p="up_proj") + ".weight"].to(device).float()
            h = F.silu(x @ wg.T) * (x @ wu.T)
            imp_x, imp_h = (x ** 2).mean(0).cpu(), (h ** 2).mean(0).cpu()
            out[EXPERT.format(l=layer, e=e, p="gate_proj") + ".importance"] = imp_x
            out[EXPERT.format(l=layer, e=e, p="up_proj") + ".importance"] = imp_x.clone()
            out[EXPERT.format(l=layer, e=e, p="down_proj") + ".importance"] = imp_h
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(args.out), metadata={
        "images": ",".join(sorted(wanted)), "tokens": str(int(keep.sum())),
        "experts_covered": f"{covered}/{total}",
    })
    print(f"{args.out}: {covered}/{total} experts covered, {int(keep.sum())} tokens, "
          f"{args.out.stat().st_size / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
