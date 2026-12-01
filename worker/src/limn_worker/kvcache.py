"""L7: a KV cache with a fixed capacity, written in place (worker/PATCHES.md).

Transformers' DynamicCache (the default `generate` uses) grows by `torch.cat` per layer per token:
at 25,000 tokens that is ~1.5 GB copied per token, and the freed blocks fragment the GPU's memory
until Windows spills into system RAM (docs/LEARNINGS.md, the `dense.png` run). StaticKV is a
drop-in for it:
- one buffer per layer and per K/V, allocated lazily on the first write (after the vision encoder
  has read the image and been parked, so the image step's peak does not include it), in tiers
  (as NidAll's engine): 4,096 tokens first, doubled between two steps when full, up to the
  planned capacity. A 300-token icon holds 0.23 GiB instead of 1.78; growing copies each layer
  once (exact) and checks the free VRAM first: if the next tier does not fit any more (another
  app took the memory), the trace stops with `stop: "vram"` instead of spilling;
- `update` copies the new rows in and returns views of the filled part. The first call (the
  prompt) returns the very tensors it got, as DynamicCache does; afterwards a view of the same
  values as DynamicCache's concatenation (same shapes, same row strides; measured: identical
  matmul bits, bench/LEARNINGS);
- everything the vendored code and `generate` read from a cache (`get_seq_length`,
  `seen_tokens`, `get_max_length` = None, `len()`) answers exactly as DynamicCache's would.

`plan()` decides the capacity before tracing from the device's free memory, so a trace that
does not fit is shortened and says so, never spilled.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import StoppingCriteria
from transformers.cache_utils import Cache

GIB = 2**30
FIRST_TIER = 4096  # tokens per layer at the first allocation (the prompt is 1,061)
GROW_MARGIN = 128 * 2**20
# Headroom kept free while tracing: the prompt's own pass (1,061 tokens through the decoder,
# measured 0.26 GiB over the resident weights at bf16) plus a margin for the desktop's own changes.
DECODE_HEADROOM = 512 * 2**20


class CacheFull(RuntimeError):
    pass


class StaticKV(Cache):
    def __init__(self, layers: int, kv_heads: int, head_dim: int, capacity: int,
                 dtype: torch.dtype, device: torch.device, first_tier: int = FIRST_TIER) -> None:
        super().__init__()
        self.layers, self.kv_heads, self.head_dim = layers, kv_heads, head_dim
        self.capacity = capacity  # the most it may grow to (plan())
        self.first_tier = first_tier
        self.allocated = 0  # tokens per layer the buffers hold now
        self.dtype, self.device = dtype, device
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.lengths = [0] * layers
        self.layers_seen = 0  # DynamicCache's len(): layers written at least once
        self._seen_tokens = 0  # DynamicCache's tally, read by prepare_inputs_for_generation
        self.stopped_for_vram = False
        self.growths = 0

    @staticmethod
    def bytes_per_token(layers: int, kv_heads: int, head_dim: int, dtype: torch.dtype) -> int:
        return 2 * layers * kv_heads * head_dim * torch.empty((), dtype=dtype).element_size()

    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.keys + self.values)

    def _tier(self, needed: int) -> int:
        tier = self.first_tier
        while tier < needed:
            tier *= 2
        return min(tier, self.capacity)

    def _allocate(self, batch: int, dtype: torch.dtype, needed: int) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()  # hand back the encoder's blocks first: one clean allocation
        self.dtype = dtype  # the states' own dtype: copies are exact
        self.allocated = self._tier(needed)
        shape = (batch, self.kv_heads, self.allocated, self.head_dim)
        self.keys = [torch.empty(shape, dtype=self.dtype, device=self.device) for _ in range(self.layers)]
        self.values = [torch.empty(shape, dtype=self.dtype, device=self.device) for _ in range(self.layers)]

    def grow(self, needed: int) -> bool:
        """Between two steps: room for `needed` tokens per layer. False when the next tier is past
        the planned capacity or no longer fits in the free VRAM (nothing is changed then)."""
        if not self.keys or needed <= self.allocated:
            return True
        if needed > self.capacity:
            return False
        new = self._tier(needed)
        per_token = self.bytes_per_token(self.layers, self.kv_heads, self.head_dim, self.dtype)
        if self.device.type == "cuda" and free_bytes(self.device) < (new - self.allocated) * per_token + GROW_MARGIN:
            return False
        for buffers in (self.keys, self.values):
            for i, old in enumerate(buffers):
                grown = torch.empty((old.shape[0], old.shape[1], new, old.shape[3]), dtype=old.dtype, device=old.device)
                grown[:, :, : self.lengths[i]].copy_(old[:, :, : self.lengths[i]])
                buffers[i] = grown
                del old
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()  # the old block back to the device, one layer at a time
        self.allocated = new
        self.growths += 1
        return True

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if not self.keys:
            self._allocate(key_states.shape[0], key_states.dtype, key_states.shape[-2])
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]
        start = self.lengths[layer_idx]
        end = start + key_states.shape[-2]
        if end > self.allocated:
            raise CacheFull(f"KV cache full: {end} > {self.allocated} tokens (KVGuard grows it between steps)")
        self.keys[layer_idx][:, :, start:end].copy_(key_states)
        self.values[layer_idx][:, :, start:end].copy_(value_states)
        self.lengths[layer_idx] = end
        self.layers_seen = max(self.layers_seen, layer_idx + 1)
        if start == 0:
            return key_states, value_states  # DynamicCache keeps and returns the first tensors as given
        return self.keys[layer_idx][:, :, :end], self.values[layer_idx][:, :, :end]

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.lengths[layer_idx or 0]

    def get_max_cache_shape(self) -> int | None:
        return None  # as DynamicCache: no eviction, no attention-mask cropping in generate

    def __len__(self) -> int:
        return self.layers_seen

    def __bool__(self) -> bool:  # `if past_key_values:` (modeling_unlimitedsvg.py:651) means len() > 0
        return self.layers_seen > 0


class KVGuard(StoppingCriteria):
    """Runs after every generated token: makes room for the next one, or stops the trace."""

    def __init__(self, cache: StaticKV) -> None:
        self.cache = cache

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if self.cache.grow(self.cache.lengths[0] + 1):
            return False
        self.cache.stopped_for_vram = True
        return True


@dataclass
class Plan:
    capacity: int  # tokens the cache holds: prompt + new tokens
    max_new_tokens: int  # possibly lowered to fit
    requested_new_tokens: int
    bytes_per_token: int
    free_bytes: int  # device free + PyTorch's cached-but-unused, before tracing
    limited: bool  # True when max_new_tokens was lowered to fit the GPU

    def summary(self) -> dict:
        return {
            "kv_capacity_tokens": self.capacity,
            "kv_gib": round(self.capacity * self.bytes_per_token / GIB, 3),
            "free_gib_before": round(self.free_bytes / GIB, 3),
            "max_new_tokens": self.max_new_tokens,
            "limited_by_vram": self.limited,
        }


def model_shape(model) -> tuple[int, int, int]:
    config = model.config
    heads = config.num_attention_heads
    return config.num_hidden_layers, config.num_key_value_heads, config.hidden_size // heads


def free_bytes(device: torch.device) -> int:
    """What this process can still use on the GPU: the device's free memory (other apps' use
    already subtracted) plus PyTorch's cached-but-unused blocks."""
    if device.type != "cuda":
        return 0
    free, _total = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def plan(model, device: torch.device, prompt_tokens: int, max_new_tokens: int) -> Plan:
    """How many new tokens fit on this GPU once the image has been read (encoder parked)."""
    layers, kv_heads, head_dim = model_shape(model)
    per_token = StaticKV.bytes_per_token(layers, kv_heads, head_dim, torch.bfloat16)
    if device.type != "cuda":
        return Plan(prompt_tokens + max_new_tokens, max_new_tokens, max_new_tokens, per_token, 0, False)
    free = free_bytes(device)
    fit_tokens = max(0, (free - DECODE_HEADROOM) // per_token - prompt_tokens)
    new_tokens = min(max_new_tokens, fit_tokens)
    if new_tokens < 1:
        raise MemoryError(f"no GPU memory left for the KV cache ({free / GIB:.2f} GiB free)")
    return Plan(prompt_tokens + new_tokens, new_tokens, max_new_tokens, per_token, free, new_tokens < max_new_tokens)
