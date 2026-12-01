"""Precisions (docs/QUANTIZATION_PLAN.md). Only the routed experts are ever quantized: 4.51 of the
model's 6.21 GiB, plain `nn.Linear` trios, used 6 of 64 per token. Routers, attention, shared
experts, the vision encoder, embeddings and lm_head stay BF16 (others measured what happens to
lm_head/embeddings at 4 bits: a 14,606-token repetition loop; docs/LEARNINGS.md).

  bf16          the reference (Q0)
  int8-experts  Q1: int8 weight per output row, symmetric round-to-nearest, float32 scale;
                y = (x @ q^T) * scale with a float32 product (int8_linear). No dependency,
                same on CUDA, MPS and CPU.
  int4-experts  Q3: 4-bit, asymmetric, groups of 64 inputs, BF16 scale and zero in the form
                w = (q - 8) * scale + zero, the clipping range of each group searched for the
                least squared error (calibration-free). On CUDA (compute capability 8.0+, RTX 30
                and newer) it runs PyTorch's fused int4 kernel (`_weight_int4pack_mm`, ~10 us per
                expert call vs ~16 us for BF16); elsewhere it is dequantized inside forward.
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F
from torch import nn

PRECISIONS = ("bf16", "int8-experts", "int4-experts")

# model.layers.<i>.mlp.experts.<j>.<gate_proj|up_proj|down_proj>.weight
EXPERT_WEIGHT = re.compile(r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$")


# ------------------------------------------------------------------------------------------ int8
class Int8Linear(nn.Module):
    """Q1: y = x @ (q * scale)^T, q int8 (out, in), scale float32 (out, 1). Bias-free (as the experts)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8, device="meta"))
        self.register_buffer("scale", torch.empty(out_features, 1, dtype=torch.float32, device="meta"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_linear(x, self.qweight, self.scale)


def int8_linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """y = (x @ q^T) * scale, rounded to x's dtype once. int8 -> BF16 is exact (|q| <= 127), the
    product accumulates in float32 and stays float32 until the scale is applied. Measured per
    expert call (GPU time, 1 token): 31.7 us and 1.66e-3 relative error vs exact, against 51.7 us
    and 2.4e-3 for dequantizing the weight to float32 first (the first int8 version, 2026-12-01);
    PyTorch's `_weight_int8pack_mm`: 69.1 us, 2.5e-3."""
    lead = x.shape[:-1]
    y = torch.mm(x.reshape(-1, x.shape[-1]).to(torch.bfloat16), q.to(torch.bfloat16).t(), out_dtype=torch.float32)
    return (y * scale.view(1, -1)).to(x.dtype).view(*lead, q.shape[0])


def quantize_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per output row: scale = max|w| / 127, q = round(w / scale). Computed in float32."""
    w = weight.to(torch.float32)
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


# ------------------------------------------------------------------------------------------ int4
GROUP = 64
INNER_K_TILES = 8  # the fused kernel's packing; needs in_features % (INNER_K_TILES * 16) == 0
CLIP_SHRINKS = torch.linspace(1.0, 0.70, 16).tolist()


def fused_int4_available(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and hasattr(torch, "_weight_int4pack_mm")
        and torch.cuda.get_device_capability(device) >= (8, 0)
    )


class Int4Linear(nn.Module):
    """Q3: 4-bit weight, groups of 64 inputs, w = (q - 8) * scale + zero with BF16 scale and zero.

    fused=True: the fused kernel's layout (`weight_int4pack` int32, `scale_zero` (groups, out, 2)).
    fused=False: `packed` uint8 (two weights per byte, low nibble = even column), `scale`, `zero`
    (out, groups) BF16, dequantized inside forward."""

    def __init__(self, in_features: int, out_features: int, fused: bool) -> None:
        super().__init__()
        if in_features % GROUP:
            raise ValueError(f"in_features {in_features} is not a multiple of {GROUP}")
        self.in_features = in_features
        self.out_features = out_features
        self.fused = fused
        groups = in_features // GROUP
        if fused:
            shape = (out_features // 8, in_features // (INNER_K_TILES * 16), 32, INNER_K_TILES // 2)
            self.register_buffer("weight_int4pack", torch.empty(shape, dtype=torch.int32, device="meta"))
            self.register_buffer("scale_zero", torch.empty(groups, out_features, 2, dtype=torch.bfloat16, device="meta"))
        else:
            self.register_buffer("packed", torch.empty(out_features, in_features // 2, dtype=torch.uint8, device="meta"))
            self.register_buffer("scale", torch.empty(out_features, groups, dtype=torch.bfloat16, device="meta"))
            self.register_buffer("zero", torch.empty(out_features, groups, dtype=torch.bfloat16, device="meta"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return int4_fused_linear(x, self.weight_int4pack, self.scale_zero, self.in_features, self.out_features)
        weight = dequantize("int4", self.packed, self.scale, self.zero).to(x.dtype)
        return F.linear(x, weight)


def int4_fused_linear(x: torch.Tensor, weight: torch.Tensor, scale_zero: torch.Tensor,
                      in_features: int, out_features: int) -> torch.Tensor:
    lead = x.shape[:-1]
    y = torch._weight_int4pack_mm(x.reshape(-1, in_features).to(torch.bfloat16).contiguous(), weight, GROUP, scale_zero)
    return y.view(*lead, out_features).to(x.dtype)


def quantize_int4(
    weight: torch.Tensor, importance: torch.Tensor | None = None, clip: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> q uint8 (out, in) in 0..15, scale and zero BF16 (out, groups), w ~ (q - 8) * scale + zero.

    Per group of 64: an asymmetric range [lo, hi], scale = (hi - lo) / 15, an integer zero point;
    then scale and zero are rounded to BF16 and q re-fitted to the rounded values. The range is
    min/max (round-to-nearest), or, with `importance` (mean x^2 per input channel, from
    bench/eval/make_imatrix.py), shrunk by the factor in CLIP_SHRINKS with the least
    importance-weighted squared error. `clip` without importance (plain squared error) is kept for
    measurements only: it lowers each matrix's error but raised the experts' output error
    (7.6 -> 8.4 %, bench/eval/quant_variants.py), so it is never the default."""
    out_f, in_f = weight.shape
    g = weight.to(torch.float32).view(out_f, in_f // GROUP, GROUP)
    lo0, hi0 = g.amin(2, keepdim=True), g.amax(2, keepdim=True)
    best_lo, best_hi, best_err = lo0, hi0, None
    weights = None if importance is None else importance.to(g.device, torch.float32).view(1, in_f // GROUP, GROUP)
    for shrink in (CLIP_SHRINKS if (clip or weights is not None) else [1.0]):
        lo, hi = lo0 * shrink, hi0 * shrink
        scale = ((hi - lo) / 15).clamp(min=1e-12)
        zero = torch.round(-lo / scale)
        err = ((torch.round(g / scale + zero).clamp(0, 15) - zero) * scale - g).pow(2)
        err = (err if weights is None else err * weights).sum(2, keepdim=True)
        if best_err is None:
            best_err = err
            continue
        better = err < best_err
        best_lo, best_hi = torch.where(better, lo, best_lo), torch.where(better, hi, best_hi)
        best_err = torch.where(better, err, best_err)
    scale = ((best_hi - best_lo) / 15).clamp(min=1e-12)
    zero_int = torch.round(-best_lo / scale)
    scale_bf = scale.to(torch.bfloat16)
    zero_bf = ((8 - zero_int) * scale).to(torch.bfloat16)  # the kernel's zero: w = (q - 8) * s + z
    q = torch.round((g - zero_bf.float()) / scale_bf.float() + 8).clamp(0, 15).to(torch.uint8)
    return q.view(out_f, in_f), scale_bf.view(out_f, -1), zero_bf.view(out_f, -1)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Two weights per byte, low nibble = even column (the portable layout)."""
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    low, high = packed & 0x0F, packed >> 4
    return torch.stack((low, high), dim=-1).view(packed.shape[0], -1)


def to_fused(q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The fused kernel's layout (CUDA): high nibble = even column, then its own tiling."""
    packed = ((q[:, 0::2] << 4) | q[:, 1::2]).to(torch.uint8).contiguous()
    weight = torch._convert_weight_to_int4pack(packed, INNER_K_TILES)
    scale_zero = torch.stack((scale, zero), dim=-1).transpose(0, 1).contiguous()
    return weight, scale_zero


def dequantize(kind: str, *parts: torch.Tensor) -> torch.Tensor:
    """The float32 weight a quantized layer computes with (portable layouts; error measurements)."""
    if kind == "int8":
        q, scale = parts
        return q.to(torch.float32) * scale
    packed, scale, zero = parts
    out_f = packed.shape[0]
    q = unpack_int4(packed).view(out_f, -1, GROUP).to(torch.float32)
    return ((q - 8) * scale.float()[..., None] + zero.float()[..., None]).view(out_f, -1)


# ------------------------------------------------------------------------------------------ wiring
def prepare_model(model: nn.Module, precision: str, device: torch.device) -> None:
    """Swap the routed experts' linears for their quantized modules (before weights are loaded)."""
    if precision == "bf16":
        return
    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}; one of {PRECISIONS}")
    fused = fused_int4_available(device)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}.weight" if name else f"{child_name}.weight"
            if isinstance(child, nn.Linear) and EXPERT_WEIGHT.match(full):
                if precision == "int8-experts":
                    layer = Int8Linear(child.in_features, child.out_features)
                else:
                    layer = Int4Linear(child.in_features, child.out_features, fused)
                setattr(module, child_name, layer)


def convert_tensor(
    key: str, tensor: torch.Tensor, precision: str, importance: dict[str, torch.Tensor] | None = None
) -> dict[str, torch.Tensor]:
    """One checkpoint tensor -> the state-dict entries the prepared model expects.
    The tensor is already on its device: quantizing runs there (GPU: ~2 s for all 2,112).
    `importance`: an importance matrix (`<prefix>.importance` per expert projection), int4 only."""
    if precision == "bf16" or not EXPERT_WEIGHT.match(key):
        return {key: tensor}
    prefix = key[: -len(".weight")]
    if precision == "int8-experts":
        q, scale = quantize_int8(tensor)
        return {f"{prefix}.qweight": q, f"{prefix}.scale": scale}
    q, scale, zero = quantize_int4(tensor, (importance or {}).get(f"{prefix}.importance"))
    if fused_int4_available(tensor.device):
        weight, scale_zero = to_fused(q, scale, zero)
        return {f"{prefix}.weight_int4pack": weight, f"{prefix}.scale_zero": scale_zero}
    return {f"{prefix}.packed": pack_int4(q), f"{prefix}.scale": scale, f"{prefix}.zero": zero}


def auto_precision(device: torch.device) -> str:
    """The default precision for this device (decided 2026-12-01 from docs/LEARNINGS.md):
    bf16 where a 30,000-token trace fits (>= 12 GB cards), int8 experts on 8-11 GB (behaves like
    bf16 on long outputs, fits 30k tokens in 4.85 GiB), int4 experts below (3.8 GiB with 30k).
    Not CUDA (Apple MPS, CPU): bf16 until measured there."""
    if device.type != "cuda":
        return "bf16"
    total = torch.cuda.get_device_properties(device).total_memory
    if total >= 11.5 * 2**30:
        return "bf16"
    if total >= 7 * 2**30:
        return "int8-experts"
    return "int4-experts" if fused_int4_available(device) else "int8-experts"


def bits_per_weight(precision: str) -> float:
    return {"bf16": 16.0, "int8-experts": 8 + 32 / 1280, "int4-experts": 4 + 32 / GROUP}[precision]


assert math.isclose(bits_per_weight("int4-experts"), 4.5)
