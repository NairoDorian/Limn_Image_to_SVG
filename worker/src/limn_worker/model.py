"""Loading Unlimited-SVG from the verified models folder.

L1: the model is built without memory (accelerate's empty weights; buffers stay real), then each
tensor is read from the safetensors file on its own (tensorfile.py, plain reads, no memory map)
and goes straight to where it will live: the GPU, or system RAM for the token embeddings (L4). Baidu's path held the whole state dict plus a randomly
initialised model in RAM (~12 GiB) because the file has no `__metadata__`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import init_empty_weights
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from . import fastdecode, fastmoe, patches, quant, tensorfile
from .vendor.unlimited_svg.modeling_unlimitedsvg import UnlimitedSVGConfig, UnlimitedSVGForCausalLM

WEIGHTS = "model-00001-of-000001.safetensors"
EMBEDDINGS = "model.embed_tokens.weight"


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Loaded:
    model: UnlimitedSVGForCausalLM
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    precision: str
    load_seconds: float


def load(
    model_dir: Path,
    device: torch.device,
    precision: str = "bf16",
    enabled_patches: set[str] | tuple[str, ...] = patches.ALL,
    importance_file: Path | None = None,
) -> Loaded:
    t0 = time.perf_counter()
    patches.install(enabled_patches)
    patches.SETTINGS.device = device
    embeddings_in_ram = "L4" in patches.SETTINGS.enabled

    config = UnlimitedSVGConfig.from_pretrained(model_dir)
    config._attn_implementation = "eager"  # Baidu: attn_implementation="eager"
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # as from_pretrained(torch_dtype=bfloat16): BF16 buffers
    try:
        with init_empty_weights():
            model = UnlimitedSVGForCausalLM(config)
    finally:
        torch.set_default_dtype(previous)
    quant.prepare_model(model, precision, device)

    cpu = torch.device("cpu")
    state: dict[str, torch.Tensor] = {}
    # One tensor at a time with plain reads, not a memory map: RAM stays at baseline + one tensor
    # (tensorfile.py). Each tensor owns its buffer, so what stays in RAM (embeddings) holds no file.
    importance = dict(tensorfile.iter_tensors(importance_file)) if importance_file else None
    for key, tensor in tensorfile.iter_tensors(model_dir / WEIGHTS):
        target = cpu if (embeddings_in_ram and key == EMBEDDINGS) else device
        tensor = tensor.to(target)
        state.update(quant.convert_tensor(key, tensor, precision, importance))
        del tensor
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    del state
    if unexpected:
        raise RuntimeError(f"unexpected weights: {unexpected[:5]}")
    meta = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b.is_meta
    ]
    if meta:
        raise RuntimeError(f"weights missing from the checkpoint: {meta[:5]} (and {missing[:5]})")

    # Buffers were built on the CPU (rotary caches, position ids): move them next to their weights.
    for module in model.modules():
        for name, buffer in list(module.named_buffers(recurse=False)):
            if buffer is not None and buffer.device != device and not (
                embeddings_in_ram and module is model.model.embed_tokens
            ):
                module._buffers[name] = buffer.to(device)
    model.eval()
    fastmoe.install(patches.SETTINGS.enabled)
    fastdecode.install(patches.SETTINGS.enabled)
    if "L6" in patches.SETTINGS.enabled:
        fastmoe.build_banks(model)  # experts become views of per-layer banks (no extra memory)
    if "L4" in patches.SETTINGS.enabled and patches.SETTINGS.park_encoder:
        patches.move_encoder(model.model, cpu)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if device.type == "cuda":
        torch.cuda.synchronize()
        # Hand back the blocks the BF16 tensors used on their way to quantization: on Windows every
        # reserved GPU byte is also charged to system memory (commit), measured in docs/LEARNINGS.md.
        torch.cuda.empty_cache()
    return Loaded(model, tokenizer, device, precision, time.perf_counter() - t0)
