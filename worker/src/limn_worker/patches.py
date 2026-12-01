"""Numbered patches over Baidu's vendored model code (worker/PATCHES.md).

The vendored files stay byte-identical; every change is a replacement method installed here, so
each patch can be switched on and off and measured against the reference (docs/QUANTIZATION_PLAN.md).
Line numbers cite the vendored files.

  L2  SAM global attention in blocks of query rows (deepencoder.py:819-847): the full
      (heads, 16384, 16384) relative-position bias is 6.0 GiB at 2048x2048; a block of 1,024 rows
      is 0.375 GiB. Same math per row.
  L3  Logits for the last position only while generating (modeling_unlimitedsvg.py:585-587):
      generate() reads logits[:, -1] only; the prompt's 1,063 float32 rows were 0.51 GiB.
  L4  Vision encoder parked in system RAM once it has read the image; token embeddings looked up
      where they live (system RAM when the loader put them there).
  L5  `.cuda()` (modeling_unlimitedsvg.py:505) -> the model's device; the shape `print()`s inside
      forward (435-438, 478-481) dropped.
L1 (loading straight onto the device) lives in model.py.
"""

from __future__ import annotations

import contextlib
import functools
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import compat  # noqa: F401  (before the vendored code: torch nightly shims)
from .vendor.unlimited_svg import deepencoder, modeling_unlimitedsvg
from .vendor.unlimited_svg.deepencoder import add_decomposed_rel_pos

ALL = ("L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9")  # L6/L8: fastmoe.py; L7: kvcache.py; L9: fastdecode.py (all measured identical)

_original_sam_attention_forward = deepencoder.Attention.forward
_original_model_forward = modeling_unlimitedsvg.UnlimitedSVGModel.forward
_original_lm_forward = modeling_unlimitedsvg.UnlimitedSVGForCausalLM.forward


@dataclass
class Settings:
    """What the installed patches do; one instance, read at call time so tests can flip it."""

    enabled: set[str] = field(default_factory=set)
    sam_rows: int = 512  # L2 block size (rows of queries); measured: 1024 -> 7.08 GiB read peak,
    # 512 -> 6.70, 256 -> 6.53 (slower); all three byte-identical to the reference (docs/LEARNINGS.md)
    park_encoder: bool = True  # L4
    device: torch.device | None = None  # L4/L5: where the decoder runs
    # V1 (opt-in, NOT Baidu's numerics): read the image with the vision encoder in float32 instead of
    # under bf16 autocast. llama.cpp computes the encoder in float32 and drew the golden charts more
    # faithfully than Baidu's own bf16 path (docs/LEARNINGS.md); this measures whether precision is why.
    vision_fp32: bool = False


SETTINGS = Settings()


@dataclass
class StageMeter:
    """Peak memory and time per stage of one trace (read image, prefill, trace)."""

    t_start: float = 0.0
    t_prefill_end: float = 0.0
    peaks: dict[str, int] = field(default_factory=dict)

    def mark(self, stage: str) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peaks[stage] = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()


METER = StageMeter()


def _sam_attention_forward_rows(self: deepencoder.Attention, x: torch.Tensor) -> torch.Tensor:
    """L2: deepencoder.Attention.forward with the relative-position bias built per block of rows."""
    B, H, W, _ = x.shape
    if not self.use_rel_pos or H * W <= SETTINGS.sam_rows or "L2" not in SETTINGS.enabled:
        return _original_sam_attention_forward(self, x)
    qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
    rel_h, rel_w = add_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
    q = q.view(B, self.num_heads, H * W, -1)
    k = k.view(B, self.num_heads, H * W, -1)
    v = v.view(B, self.num_heads, H * W, -1)
    rel_h = rel_h.view(B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
    rel_w = rel_w.view(B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))
    out = torch.empty_like(q)
    rows = SETTINGS.sam_rows
    for start in range(0, H * W, rows):
        end = min(start + rows, H * W)
        bias = (rel_h[:, :, start:end] + rel_w[:, :, start:end]).view(
            B, self.num_heads, end - start, rel_h.size(3) * rel_w.size(4)
        )
        out[:, :, start:end] = F.scaled_dot_product_attention(q[:, :, start:end], k, v, attn_mask=bias)
    x = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
    return self.proj(x)


def encoder_modules(model: modeling_unlimitedsvg.UnlimitedSVGModel) -> list[torch.nn.Module]:
    return [model.sam_model, model.vision_model, model.projector]


def move_encoder(model: modeling_unlimitedsvg.UnlimitedSVGModel, device: torch.device) -> None:
    for module in encoder_modules(model):
        module.to(device)


def _model_forward(
    self: modeling_unlimitedsvg.UnlimitedSVGModel,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    output_attentions=None,
    output_hidden_states=None,
    images=None,
    images_seq_mask=None,
    images_spatial_crop=None,
    return_dict=None,
):
    """L4/L5: UnlimitedSVGModel.forward (modeling_unlimitedsvg.py:372-515), global view only
    (this app always runs crop_mode=False: Baidu's 2048x2048 global view, no tiles)."""
    if not ({"L4", "L5"} & SETTINGS.enabled):
        return _original_model_forward(
            self, input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache,
            output_attentions, output_hidden_states, images, images_seq_mask, images_spatial_crop,
            return_dict,
        )
    device = SETTINGS.device or self.norm.weight.device
    if inputs_embeds is None:
        embed = self.get_input_embeddings()
        inputs_embeds = embed(input_ids.to(embed.weight.device)).to(device)

    sam_model = getattr(self, "sam_model", None)
    vision_model = getattr(self, "vision_model", None)
    reading = (
        sam_model is not None
        and (input_ids.shape[1] != 1 or self.training)
        and torch.sum(images[0][1]).item() != 0
    )
    if reading:
        if "L4" in SETTINGS.enabled:
            move_encoder(self, device)
        fp32 = SETTINGS.vision_fp32
        if fp32:  # bf16 -> float32 -> bf16 is exact: the weights come back unchanged
            for module in encoder_modules(self):
                module.float()
        for idx, (image, _crop_shape) in enumerate(zip(images, images_spatial_crop)):
            patches, image_ori = image[0], image[1]
            precision = torch.autocast(device.type, enabled=False) if fp32 else contextlib.nullcontext()
            with torch.no_grad(), precision:
                if torch.sum(patches).item() != 0:
                    raise NotImplementedError("tiles (crop_mode=True) are not used by this app")
                if fp32:
                    image_ori = image_ori.float()
                global_features_1 = sam_model(image_ori)
                global_features_2 = vision_model(image_ori, global_features_1)
                global_features = torch.cat(
                    (global_features_2[:, 1:], global_features_1.flatten(2).permute(0, 2, 1)), dim=-1
                )
                global_features = self.projector(global_features)
                _, hw, n_dim = global_features.shape
                h = w = int(hw**0.5)
                global_features = global_features.view(h, w, n_dim)
                newline = self.image_newline.to(global_features.dtype)
                global_features = torch.cat(
                    [global_features, newline[None, None, :].expand(h, 1, n_dim)], dim=1
                )
                global_features = global_features.view(-1, n_dim)
                features = torch.cat([global_features, self.view_seperator.to(global_features.dtype)[None, :]], dim=0)
                features = features.to(inputs_embeds.dtype)
            inputs_embeds[idx].masked_scatter_(
                images_seq_mask[idx].unsqueeze(-1).to(inputs_embeds.device), features
            )
        if fp32:
            for module in encoder_modules(self):
                module.to(torch.bfloat16)
        if "L4" in SETTINGS.enabled and SETTINGS.park_encoder:
            move_encoder(self, torch.device("cpu"))
        METER.mark("read")  # after parking: the next stage's peak starts without the encoder

    return super(modeling_unlimitedsvg.UnlimitedSVGModel, self).forward(
        input_ids=None, attention_mask=attention_mask, past_key_values=past_key_values,
        inputs_embeds=inputs_embeds, use_cache=use_cache, position_ids=position_ids,
        output_attentions=output_attentions, output_hidden_states=output_hidden_states,
        return_dict=return_dict,
    )


@functools.wraps(_original_lm_forward)  # generate() validates its kwargs against this signature
def _lm_forward(self: modeling_unlimitedsvg.UnlimitedSVGForCausalLM, input_ids=None, *args, **kwargs):
    """L3: UnlimitedSVGForCausalLM.forward (modeling_unlimitedsvg.py:540-614) computing the
    logits of the last position only, when generating (no labels)."""
    first_step = input_ids is not None and input_ids.shape[1] != 1
    if "L3" not in SETTINGS.enabled or kwargs.get("labels") is not None:
        result = _original_lm_forward(self, input_ids, *args, **kwargs)
    else:
        lm_head = self.lm_head
        self.lm_head = _LastPosition(lm_head)
        try:
            result = _original_lm_forward(self, input_ids, *args, **kwargs)
        finally:
            self.lm_head = lm_head
    if first_step:
        METER.mark("prefill")
        METER.t_prefill_end = time.perf_counter()
    return result


class _LastPosition(torch.nn.Module):
    """Wraps lm_head: hidden states (B, T, D) -> logits of the last position only (B, 1, V)."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.inner(hidden_states[:, -1:, :])


def install(enabled: set[str] | tuple[str, ...] = ALL) -> None:
    """Install the replacement methods (idempotent); `enabled` chooses which patches act."""
    SETTINGS.enabled = set(enabled)
    deepencoder.Attention.forward = _sam_attention_forward_rows
    modeling_unlimitedsvg.UnlimitedSVGModel.forward = _model_forward
    modeling_unlimitedsvg.UnlimitedSVGForCausalLM.forward = _lm_forward
