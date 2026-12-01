"""Which way of quantizing the routed experts keeps their outputs closest to BF16?

Weight error alone (bench/eval/weight_error.py) treats every input channel alike. This measures what
the experts actually compute, on the model's own activations:

1. capture (once, cached): the BF16 model reads the golden images and is teacher-forced through its
   own reference tokens (as M1); a hook on every MoE layer keeps each token's input x and the 6
   experts the router chose for it (prompt and SVG tokens alike).
2. for each recipe, every expert is quantized and run on the tokens routed to it:
   gate/up on x, then down on the quantized expert's own h = silu(gate x) * up x. The error of the
   expert's output (weighted by the router's weight squared) is the number that matters; the
   per-projection errors say where it comes from.

Recipes (bits per weight include the scales):
  int8-row        Q1 as shipped: int8 per output row, round-to-nearest (RTN), float32 scale
  int4-g64        Q3 as shipped: 4-bit asymmetric, groups of 64, RTN, float32 scale and zero
  int4-g64-bf16   the same with BF16 scale/zero in the fused kernel's form (what the GPU would run)
  int4-g32        groups of 32
  int4-g64-clip   per-group search of a clipping range (16 shrink factors), least squared error
  int4-g64-hqq    zero points refined with HQQ's half-quadratic solver (calibration-free)
  int4-g64-rot    inputs rotated by a 128-wide Hadamard block first (NidAll's ConvRot idea, QuaRot):
                  W' = W R, x' = x R, exact in theory; spreads outliers before RTN
  int4-g64-rot-clip  rotation + clipping search
  int4-g64-imat   clipping search weighted by each input channel's mean x^2 (llama.cpp's
                  importance matrix, as Xylolabs' GGUFs): calibrated on these images
  int4-g64-rot-imat  rotation + importance-weighted search

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/eval/quant_variants.py \
        --ref bench/out/bf16 --out bench/out/quant-variants.json bench/eval/images/{icon,chart,diagram,transparent}.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_forced  # noqa: E402

from limn_worker import model as worker_model  # noqa: E402
from limn_worker.vendor.unlimited_svg.modeling_deepseekv2 import DeepseekV2MoE  # noqa: E402

EXPERT = "model.layers.{l}.mlp.experts.{e}.{p}.weight"


# ---------------------------------------------------------------- capture
def capture(args) -> dict:
    loaded = worker_model.load(args.model_dir, worker_model.pick_device(), "bf16", {"L2", "L4", "L5"})
    store: dict[int, dict[str, list]] = {}
    hooks = []
    for idx, layer in enumerate(loaded.model.model.layers):
        if not isinstance(layer.mlp, DeepseekV2MoE):
            continue

        def hook(module, inputs, idx=idx):
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            topk_idx, topk_weight, _ = module.gate(inputs[0])
            entry = store.setdefault(idx, {"x": [], "topk": [], "w": []})
            entry["x"].append(x.to(torch.bfloat16).cpu())
            entry["topk"].append(topk_idx.reshape(x.shape[0], -1).to(torch.int16).cpu())
            entry["w"].append(topk_weight.reshape(x.shape[0], -1).float().cpu())

        hooks.append(layer.mlp.register_forward_pre_hook(hook))
    for image_path in args.images:
        ref = json.loads((args.ref / image_path.stem / "tokens.json").read_text(encoding="utf-8"))
        teacher_forced.score(loaded, image_path, ref, 512)
        print(f"captured {image_path.name}: {len(ref)} SVG tokens", flush=True)
    for h in hooks:
        h.remove()
    acts = {l: {k: torch.cat(v) for k, v in e.items()} for l, e in store.items()}
    del loaded
    torch.cuda.empty_cache()
    return acts


# ---------------------------------------------------------------- recipes (return the dequantized float32 weight)
def hadamard(n: int, device) -> torch.Tensor:
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rotation(k: int, device, block: int = 128) -> torch.Tensor:
    return torch.block_diag(*[hadamard(block, device)] * (k // block))


def int8_row(w: torch.Tensor, imp=None) -> torch.Tensor:
    scale = w.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
    return torch.round(w / scale).clamp(-127, 127) * scale


def _affine(w: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, levels: int = 15):
    scale = ((hi - lo) / levels).clamp(min=1e-12)
    zero = torch.round(-lo / scale)
    q = torch.round(w / scale + zero).clamp(0, levels)
    return (q - zero) * scale, scale, zero


def int4(w: torch.Tensor, group: int = 64, clip: bool = False, imp: torch.Tensor | None = None,
         hqq: bool = False, bf16_params: bool = False) -> torch.Tensor:
    out_f, in_f = w.shape
    g = w.view(out_f, in_f // group, group)
    lo, hi = g.amin(2, keepdim=True), g.amax(2, keepdim=True)
    weight = None if imp is None else imp.view(1, in_f // group, group)
    if clip or imp is not None:
        best, best_err = None, None
        for shrink in torch.linspace(1.0, 0.70, 16).tolist():
            deq, _, _ = _affine(g, lo * shrink, hi * shrink)
            err = (deq - g) ** 2
            if weight is not None:
                err = err * weight
            err = err.sum(2, keepdim=True)
            if best is None:
                best, best_err = deq, err
            else:
                better = err < best_err
                best = torch.where(better, deq, best)
                best_err = torch.where(better, err, best_err)
        return best.view(out_f, in_f)
    deq, scale, zero = _affine(g, lo, hi)
    if hqq:
        # HQQ (Badri & Shaji 2023): refine the zero point under an l_p (p < 1) error, scale fixed.
        beta, kappa, p = 1e1, 1.01, 0.7
        q = torch.round(g / scale + zero).clamp(0, 15)
        for _ in range(20):
            r = g - (q - zero) * scale
            e = torch.sign(r) * F.relu(r.abs() - (1 / beta) * r.abs().clamp(min=1e-8) ** (p - 1))
            zero = torch.mean(q - (g - e) / scale, dim=2, keepdim=True)
            q = torch.round(g / scale + zero).clamp(0, 15)
            beta *= kappa
        deq = (q - zero) * scale
    if bf16_params:
        # the fused kernel's form: w = (q - 8) * s + z', s and z' in BF16
        q = torch.round(g / scale + zero).clamp(0, 15)
        s_bf = scale.to(torch.bfloat16).float()
        z_bf = ((8 - zero) * scale).to(torch.bfloat16).float()
        deq = (q - 8) * s_bf + z_bf
    return deq.view(out_f, in_f)


RECIPES = {
    "int8-row": dict(fn=int8_row, rot=False, bits=8 + 32 / 1280),
    "int4-g64": dict(fn=lambda w, imp=None: int4(w), rot=False, bits=4 + 64 / 64),
    "int4-g64-bf16": dict(fn=lambda w, imp=None: int4(w, bf16_params=True), rot=False, bits=4.5),
    "int4-g32": dict(fn=lambda w, imp=None: int4(w, 32), rot=False, bits=4 + 32 / 32),
    "int4-g64-clip": dict(fn=lambda w, imp=None: int4(w, clip=True), rot=False, bits=4.5),
    "int4-g64-hqq": dict(fn=lambda w, imp=None: int4(w, hqq=True), rot=False, bits=4.5),
    "int4-g64-rot": dict(fn=lambda w, imp=None: int4(w), rot=True, bits=4.5),
    "int4-g64-rot-clip": dict(fn=lambda w, imp=None: int4(w, clip=True), rot=True, bits=4.5),
    "int4-g64-imat": dict(fn=lambda w, imp=None: int4(w, imp=imp) if imp is not None else int4(w), rot=False,
                          bits=4.5, imat=True),
    "int4-g64-rot-imat": dict(fn=lambda w, imp=None: int4(w, imp=imp), rot=True, bits=4.5, imat=True),
}


# ---------------------------------------------------------------- evaluation
def evaluate(args, acts: dict, calib: torch.Tensor | None = None, held: torch.Tensor | None = None) -> dict:
    """calib/held: boolean masks over the captured tokens. The importance matrix is computed on
    `calib` tokens, the errors on `held` tokens (default: all tokens for both, i.e. in-sample)."""
    device = torch.device("cuda")
    names = args.recipes.split(",") if args.recipes else list(RECIPES)
    sums = {n: {"gate": [0.0, 0.0], "up": [0.0, 0.0], "down": [0.0, 0.0], "expert": [0.0, 0.0]} for n in names}
    r_in, r_mid = rotation(1280, device), rotation(896, device)
    weights_file = next(Path(args.model_dir).glob("model*.safetensors"))
    t0 = time.perf_counter()
    with safe_open(str(weights_file), framework="pt", device="cpu") as f:
        for layer, a in sorted(acts.items()):
            x_all = a["x"].to(device).float()
            topk = a["topk"].to(device).long()
            w_all = a["w"].to(device)
            n_all = x_all.shape[0]
            calib_mask = (calib if calib is not None else torch.ones(n_all, dtype=torch.bool)).to(device)
            held_mask = (held if held is not None else torch.ones(n_all, dtype=torch.bool)).to(device)
            for e in range(64):
                hit = (topk == e)
                routed = hit.any(1)
                rows = routed & held_mask
                if not rows.any():
                    continue
                x = x_all[rows]
                route_w = (w_all[rows] * hit[rows]).sum(1, keepdim=True)  # the router's weight for e
                wg, wu, wd = (f.get_tensor(EXPERT.format(l=layer, e=e, p=p)).to(device).float()
                              for p in ("gate_proj", "up_proj", "down_proj"))
                g_ref, u_ref = x @ wg.T, x @ wu.T
                h_ref = F.silu(g_ref) * u_ref
                o_ref = h_ref @ wd.T
                xc = x_all[routed & calib_mask]
                if xc.shape[0]:
                    hc = F.silu(xc @ wg.T) * (xc @ wu.T)
                    imp_in, imp_in_rot = (xc ** 2).mean(0), ((xc @ r_in) ** 2).mean(0)
                    imp_mid, imp_mid_rot = (hc ** 2).mean(0), ((hc @ r_mid) ** 2).mean(0)
                else:
                    imp_in = imp_in_rot = imp_mid = imp_mid_rot = None
                for n in names:
                    rec = RECIPES[n]
                    use_imp = rec.get("imat", False)
                    if rec["rot"]:
                        qg = rec["fn"](wg @ r_in, imp_in_rot if use_imp else None) @ r_in.T
                        qu = rec["fn"](wu @ r_in, imp_in_rot if use_imp else None) @ r_in.T
                        qd = rec["fn"](wd @ r_mid, imp_mid_rot if use_imp else None) @ r_mid.T
                    else:
                        qg = rec["fn"](wg, imp_in if use_imp else None)
                        qu = rec["fn"](wu, imp_in if use_imp else None)
                        qd = rec["fn"](wd, imp_mid if use_imp else None)
                    g_q, u_q = x @ qg.T, x @ qu.T
                    h_q = F.silu(g_q) * u_q
                    s = sums[n]
                    for key, out, ref in (("gate", g_q, g_ref), ("up", u_q, u_ref), ("down", h_ref @ qd.T, o_ref)):
                        s[key][0] += float(((out - ref) ** 2).sum())
                        s[key][1] += float((ref ** 2).sum())
                    o_q = h_q @ qd.T
                    s["expert"][0] += float((((o_q - o_ref) * route_w) ** 2).sum())
                    s["expert"][1] += float(((o_ref * route_w) ** 2).sum())
            print(f"layer {layer} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    table = {}
    for n in names:
        table[n] = {k: round(100 * math.sqrt(v[0] / v[1]), 3) for k, v in sums[n].items()}
        table[n]["bits_per_weight"] = round(RECIPES[n]["bits"], 3)
    return table


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("LIMN_MODEL_DIR"))
    parser.add_argument("--acts", type=Path, default=Path("bench/out/moe-acts.pt"))
    parser.add_argument("--recipes", default="")
    parser.add_argument("--holdout", action="store_true",
                        help="importance matrix from half the images, errors on the other half, both ways")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.acts.exists():
        acts = torch.load(args.acts)
    else:
        acts = capture(args)
        args.acts.parent.mkdir(parents=True, exist_ok=True)
        torch.save(acts, args.acts)
    n_tokens = next(iter(acts.values()))["x"].shape[0]
    print(f"{len(acts)} MoE layers, {n_tokens} tokens each", flush=True)
    if args.holdout:
        # tokens were captured image by image: prompt + reference tokens - 1 each
        counts = [len(json.loads((args.ref / i.stem / "tokens.json").read_text(encoding="utf-8"))) - 1
                  for i in args.images]
        prompt = (n_tokens - sum(counts)) // len(counts)
        owner = torch.cat([torch.full((prompt + c,), k) for k, c in enumerate(counts)])
        half = len(args.images) // 2
        tables = {}
        for name, calib_ids in (("A", range(half, len(counts))), ("B", range(half))):
            calib = torch.isin(owner, torch.tensor(list(calib_ids)))
            held = ~calib
            tables[f"held-out {name}"] = evaluate(args, acts, calib, held)
            tables[f"in-sample {name}"] = evaluate(args, acts, held, held)
        for label, table in tables.items():
            print(f"--- {label} (errors on {'held-out' if 'held' in label else 'calibration'} images)")
            for n, r in table.items():
                print(f"{n:<20} expert {r['expert']:>7} %  (gate {r['gate']}, up {r['up']}, down {r['down']})")
        args.out.write_text(json.dumps(tables, indent=2), encoding="utf-8")
        return 0
    table = evaluate(args, acts)
    print(f"{'recipe':<20} {'bits':>6} {'gate %':>8} {'up %':>8} {'down %':>8} {'expert %':>9}")
    for n, r in table.items():
        print(f"{n:<20} {r['bits_per_weight']:>6} {r['gate']:>8} {r['up']:>8} {r['down']:>8} {r['expert']:>9}")
    args.out.write_text(json.dumps({"tokens": n_tokens, "relative_rms_error_percent": table}, indent=2),
                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
