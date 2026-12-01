"""One image -> SVG, exactly as Baidu's reference does it.

prepare(): Baidu's README code word for word (references/Unlimited-SVG/infer_hf.py:19-26, 52-56).
build_inputs(): Baidu's `infer()` for prompt "<image> SVG:", base_size = image_size = 2048,
crop_mode=False (modeling_unlimitedsvg.py:703-910). trace(): the README's `generate` settings
(infer_hf.py:44-48) on top of infer()'s own call (modeling_unlimitedsvg.py:932-946).
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from transformers import StoppingCriteria, StoppingCriteriaList
from transformers.generation.streamers import BaseStreamer

from . import kvcache, patches
from .model import Loaded
from .vendor.unlimited_svg.modeling_unlimitedsvg import BasicImageTransform, format_messages, text_encode

SIZE = 2048
PATCH_SIZE = 16
DOWNSAMPLE_RATIO = 4
IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_ID = 128815
PROMPT = "<image> SVG:"
STOP = "<｜end▁of▁sentence｜>"
MAX_NEW_TOKENS = 30000


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare(image_path: Path) -> Image.Image:
    """The 2048x2048 picture the model sees (Baidu's README, then infer()'s own loading)."""
    with Image.open(image_path) as image:
        padded = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (SIZE, SIZE),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        )
    return padded.convert("RGB")


@dataclass
class Inputs:
    input_ids: torch.Tensor
    images_seq_mask: torch.Tensor
    images_ori: torch.Tensor
    images_crop: torch.Tensor
    images_spatial_crop: torch.Tensor


def build_inputs(tokenizer, image: Image.Image) -> Inputs:
    conversation = [
        {"role": "<|User|>", "content": PROMPT, "images": ["(in memory)"]},
        {"role": "<|Assistant|>", "content": ""},
    ]
    prompt = format_messages(conversations=conversation, sft_format="plain", system_prompt="")
    transform = BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    text_splits = prompt.split(IMAGE_TOKEN)
    if len(text_splits) != 2:
        raise ValueError(f"prompt must hold one {IMAGE_TOKEN}: {prompt!r}")

    tokens: list[int] = []
    mask: list[bool] = []
    first = text_encode(tokenizer, text_splits[0], bos=False, eos=False)
    tokens += first
    mask += [False] * len(first)
    global_view = ImageOps.pad(image, (SIZE, SIZE), color=tuple(int(x * 255) for x in transform.mean))
    pixels = transform(global_view)
    # Baidu rounds the normalised pixels to bf16; V1 (vision_fp32) keeps them float32.
    images_ori = torch.stack([pixels if patches.SETTINGS.vision_fp32 else pixels.to(torch.bfloat16)], dim=0)
    num_queries = math.ceil((SIZE // PATCH_SIZE) / DOWNSAMPLE_RATIO)
    image_tokens = ([IMAGE_TOKEN_ID] * num_queries + [IMAGE_TOKEN_ID]) * num_queries + [IMAGE_TOKEN_ID]
    tokens += image_tokens
    mask += [True] * len(image_tokens)
    last = text_encode(tokenizer, text_splits[-1], bos=False, eos=False)
    tokens += last
    mask += [False] * len(last)
    tokens = [0] + tokens  # BOS
    mask = [False] + mask
    return Inputs(
        input_ids=torch.LongTensor(tokens),
        images_seq_mask=torch.tensor(mask, dtype=torch.bool),
        images_ori=images_ori,
        images_crop=torch.zeros((1, 3, SIZE, SIZE)),
        images_spatial_crop=torch.tensor([[1, 1]], dtype=torch.long),
    )


class TokenSink(BaseStreamer):
    """Collects generated token ids; calls `on_tokens(n)` every `every` tokens (progress)."""

    def __init__(self, on_tokens: Callable[[int], None] | None = None, every: int = 500) -> None:
        self.prompt_seen = False
        self.n = 0
        self.on_tokens = on_tokens
        self.every = every

    def put(self, value: torch.Tensor) -> None:
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        self.n += value.numel()
        if self.on_tokens and self.n % self.every == 0:
            self.on_tokens(self.n)

    def end(self) -> None:
        if self.on_tokens:
            self.on_tokens(self.n)


class Cancel(StoppingCriteria):
    def __init__(self, event: threading.Event) -> None:
        self.event = event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.event.is_set()


class LoopGuard(StoppingCriteria):
    """Stops a trace that is stuck: its last `window` tokens repeat with a period of at most
    `max_period` tokens (" 0 0 0 ..." forever). It never changes a token, it only stops early;
    the result says `stop: "loop"`. Measured (bench/eval/loop_check.py): never fires on any of
    the 30 golden traces (every precision); on the 300-shape `dense.png`, which loops until the
    30,000 cap in bf16 and int4 alike, it stops 1,268 (bf16) and 10,393 (int4) tokens earlier.
    Checked every `every` tokens (one small device-to-host copy)."""

    def __init__(self, window: int = 256, max_period: int = 8, every: int = 16) -> None:
        self.window, self.max_period, self.every = window, max_period, every
        self.calls = 0
        self.prompt_len: int | None = None
        self.fired_at: int | None = None

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if self.prompt_len is None:  # first call: one token generated after the prompt
            self.prompt_len = input_ids.shape[1] - 1
        self.calls += 1
        # Only generated tokens count: the prompt holds 1,057 identical image tokens.
        if self.calls % self.every or input_ids.shape[1] - self.prompt_len < self.window + self.max_period:
            return False
        tail = input_ids[0, -(self.window + self.max_period):].tolist()
        for period in range(1, self.max_period + 1):
            if tail[-self.window:] == tail[-self.window - period : len(tail) - period]:
                self.fired_at = self.calls
                return True
        return False


@dataclass
class Result:
    raw: str
    svg: str | None
    n_tokens: int
    stop: str  # end | cap | cancel | loop | vram
    seconds: float
    decode_tokens_per_s: float
    peaks: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    token_ids: list[int] = field(default_factory=list)  # generated, EOS included when it ended
    memory: dict = field(default_factory=dict)  # free VRAM, SAM block chosen, L7 cache capacity, VRAM limit


def extract_svg(raw: str) -> tuple[str | None, str | None]:
    """Baidu's rule: the first <svg ...>...</svg>, and it must parse as XML."""
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        return None, "incomplete SVG"
    try:
        ElementTree.fromstring(match.group())
    except ElementTree.ParseError as error:
        return None, f"invalid XML: {error}"
    return match.group(), None


def trace(
    loaded: Loaded,
    image: Image.Image,
    *,
    temperature: float | None = None,
    seed: int = 0,
    max_new_tokens: int = MAX_NEW_TOKENS,
    on_tokens: Callable[[int], None] | None = None,
    cancel: threading.Event | None = None,
    kv_first_tier: int = kvcache.FIRST_TIER,
    loop_guard: bool = True,
) -> Result:
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    inputs = build_inputs(tokenizer, image)
    cache_kwargs: dict = {}
    cache: kvcache.StaticKV | None = None
    memory: dict = {}
    requested_rows = patches.SETTINGS.sam_rows
    if device.type == "cuda":
        free = kvcache.free_bytes(device)
        patches.SETTINGS.sam_rows = pick_sam_rows(loaded, free, requested_rows)
        memory = {"free_gib_before": round(free / GIB, 3), "sam_rows": patches.SETTINGS.sam_rows}
    if "L7" in patches.SETTINGS.enabled:
        kv_plan = kvcache.plan(model, device, int(inputs.input_ids.shape[0]), max_new_tokens)
        layers, kv_heads, head_dim = kvcache.model_shape(model)
        cache = kvcache.StaticKV(layers, kv_heads, head_dim, kv_plan.capacity, torch.bfloat16, device, kv_first_tier)
        cache_kwargs["past_key_values"] = cache
        max_new_tokens = kv_plan.max_new_tokens
        memory |= kv_plan.summary()
    sampling: dict = {"do_sample": False}
    if temperature:
        torch.manual_seed(seed)
        # Baidu's sampled deployment (infer_vllm.py:37-38) samples from the whole distribution:
        # top_p=1, top_k=0. Transformers would otherwise apply its default top_k=50 silently.
        sampling = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    sink = TokenSink(on_tokens)
    guard = LoopGuard() if loop_guard else None
    cancel = cancel or threading.Event()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    patches.METER.peaks = {}
    t0 = time.perf_counter()
    patches.METER.t_start = t0
    patches.METER.t_prefill_end = t0
    try:
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
            output_ids = model.generate(
                inputs.input_ids.unsqueeze(0).to(device),
                images=[(inputs.images_crop.to(device), inputs.images_ori.to(device))],
                images_seq_mask=inputs.images_seq_mask.unsqueeze(0).to(device),
                images_spatial_crop=inputs.images_spatial_crop,
                eos_token_id=tokenizer.eos_token_id,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=0,
                repetition_penalty=1,
                use_cache=True,
                streamer=sink,
                stopping_criteria=StoppingCriteriaList(
                    [Cancel(cancel)] + ([kvcache.KVGuard(cache)] if cache is not None else [])
                    + ([guard] if guard is not None else [])
                ),
                **cache_kwargs,
                **sampling,
            )
    finally:
        patches.SETTINGS.sam_rows = requested_rows
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    patches.METER.mark("trace")
    generated = output_ids[0, inputs.input_ids.shape[0]:]
    raw = tokenizer.decode(generated)
    ended = raw.endswith(STOP)
    if ended:
        raw = raw[: -len(STOP)]
    raw = raw.strip()
    n = int(generated.shape[0])
    stop = "cancel" if cancel.is_set() else ("end" if ended else "cap")
    if stop == "cap" and guard is not None and guard.fired_at is not None:
        stop = "loop"  # stuck repeating; stopped early, every token before is unchanged
    svg, error = extract_svg(raw)
    decode_s = max(t1 - patches.METER.t_prefill_end, 1e-9)
    if cache is not None:
        memory |= {"kv_allocated_tokens": cache.allocated, "kv_growths": cache.growths,
                   "kv_allocated_gib": round(cache.allocated_bytes() / GIB, 3)}
        if cache.stopped_for_vram and stop == "cap":
            stop = "vram"  # the next cache tier no longer fit (another app took the memory)
    if memory.get("limited_by_vram") and stop == "cap":
        stop = "vram"  # shortened to fit the GPU, not Baidu's 30,000-token cap
    return Result(raw, svg, n, stop, t1 - t0, max(n - 1, 0) / decode_s, dict(patches.METER.peaks), error,
                  generated.tolist(), memory)


# The image step's memory above the resident weights, before the KV cache exists: the vision
# encoder back on the GPU, plus SAM's transient, measured at bf16 (docs/LEARNINGS.md): 0.717 GiB at
# 512 rows per block, 0.544 GiB at 256 -> ~0.37 GiB + 0.68 MiB per row (rounded up below).
# Every block size measured so far (256, 512, 1024) is byte-identical, so shrinking it to fit is lossless.
GIB = 2**30
SAM_BASE = int(0.38 * GIB)
SAM_PER_ROW = int(0.70 * 2**20)
READ_MARGIN = 64 * 2**20


def encoder_bytes(loaded: Loaded) -> int:
    return sum(
        t.numel() * t.element_size()
        for module in patches.encoder_modules(loaded.model.model)
        for t in list(module.parameters()) + list(module.buffers())
    )


def pick_sam_rows(loaded: Loaded, free: int, requested: int) -> int:
    """The largest SAM block (<= requested, halving) whose image step fits in `free` bytes."""
    encoder = encoder_bytes(loaded)
    scale = 2 if patches.SETTINGS.vision_fp32 else 1  # float32 weights and activations: twice the bytes
    encoder *= scale
    rows = requested
    while rows >= 64:
        if encoder + scale * (SAM_BASE + rows * SAM_PER_ROW) + READ_MARGIN <= free:
            return rows
        rows //= 2
    raise MemoryError(
        f"not enough GPU memory to read the image: {free / GIB:.2f} GiB free, at least "
        f"{(encoder + SAM_BASE + 64 * SAM_PER_ROW + READ_MARGIN) / GIB:.2f} GiB needed "
        "(close other GPU apps, or choose a smaller precision)"
    )
