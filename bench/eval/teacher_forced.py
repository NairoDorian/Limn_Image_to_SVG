"""M1, teacher-forced flips (docs/QUANTIZATION_PLAN.md section 4).

Feeds a reference run's own tokens (tokens.json, written by `limn_worker trace`) through a model
at a given precision, in chunks over the KV cache, and records for every position whether that model's
top-1 token differs from the reference token, plus the reference token's negative log-likelihood.

    scripts/uv-dev.sh --project worker run --frozen --no-sync python -I bench/eval/teacher_forced.py \
        --ref bench/out/bf16 --precision int8-experts --out bench/out/tf-int8.json bench/eval/images/*.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from limn_worker import generate, model, patches


def token_class(text: str) -> str:
    if any(c.isdigit() for c in text):
        return "number"
    if any(c.isalpha() for c in text):
        return "word"
    return "structure"


def score(loaded: model.Loaded, image_path: Path, ref_tokens: list[int], chunk: int) -> dict:
    tokenizer, device = loaded.tokenizer, loaded.device
    inputs = generate.build_inputs(tokenizer, generate.prepare(image_path))
    images = [(inputs.images_crop.to(device), inputs.images_ori.to(device))]
    blank = [(torch.zeros_like(images[0][0]), torch.zeros_like(images[0][1]))]
    targets = torch.tensor(ref_tokens, device=device)
    argmax, nll = [], []

    def collect(logits: torch.Tensor, wanted: torch.Tensor) -> None:
        logp = torch.log_softmax(logits.float(), dim=-1)
        argmax.append(logp.argmax(dim=-1))
        nll.append(-logp.gather(-1, wanted[:, None])[:, 0])

    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        out = loaded.model(
            input_ids=inputs.input_ids[None].to(device), images=images,
            images_seq_mask=inputs.images_seq_mask[None].to(device),
            images_spatial_crop=inputs.images_spatial_crop, use_cache=True,
        )
        collect(out.logits[0, -1:], targets[:1])
        past = out.past_key_values
        for start in range(0, len(ref_tokens) - 1, chunk):
            piece = targets[start : min(start + chunk, len(ref_tokens) - 1)]
            out = loaded.model(
                input_ids=piece[None], past_key_values=past, images=blank, images_seq_mask=None,
                images_spatial_crop=inputs.images_spatial_crop, use_cache=True,
            )
            past = out.past_key_values
            collect(out.logits[0], targets[start + 1 : start + 1 + piece.numel()])
    argmax_t = torch.cat(argmax).cpu()
    nll_t = torch.cat(nll).cpu()
    ref = torch.tensor(ref_tokens)
    flips = (argmax_t != ref).nonzero().flatten().tolist()
    classes: dict[str, list[int]] = {}
    for i, t in enumerate(ref_tokens):
        classes.setdefault(token_class(tokenizer.decode([t])), []).append(i)
    by_class = {
        name: {"positions": len(idx), "flips": int(sum(1 for i in idx if argmax_t[i] != ref[i]))}
        for name, idx in classes.items()
    }
    return {
        "image": image_path.name,
        "positions": len(ref_tokens),
        "flips": len(flips),
        "flip_rate": len(flips) / max(len(ref_tokens), 1),
        "first_flips": flips[:20],
        "by_class": by_class,
        "mean_nll": float(nll_t.mean()),
        "nll": [round(float(x), 5) for x in nll_t],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--ref", required=True, type=Path, help="a trace output folder (one subfolder per image)")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--patches", default="L2,L4,L5", help="L3 is never used here: every logit is needed")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--importance", type=Path)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("LIMN_MODEL_DIR"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    enabled = {p for p in args.patches.split(",") if p and p != "L3"}
    loaded = model.load(args.model_dir, model.pick_device(), args.precision, enabled, args.importance)
    results = []
    for image_path in args.images:
        ref_file = args.ref / image_path.stem / "tokens.json"
        if not ref_file.exists():
            print(f"skip {image_path.name}: no {ref_file}", file=sys.stderr)
            continue
        r = score(loaded, image_path, json.loads(ref_file.read_text(encoding="utf-8")), args.chunk)
        print(f"{r['image']}: {r['flips']}/{r['positions']} flips ({100 * r['flip_rate']:.3f} %), "
              f"mean NLL {r['mean_nll']:.5f}, by class {r['by_class']}", flush=True)
        results.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"precision": args.precision, "ref": str(args.ref), "results": results}),
                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
