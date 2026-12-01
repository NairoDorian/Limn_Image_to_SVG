"""Read a .safetensors file one tensor at a time with plain file reads (no memory map).

The `safetensors` library maps the whole file: every tensor read pulls its pages into this
process's working set, so loading the 6.7 GB model peaked at ~8 GiB of RAM even though each
tensor went straight to the GPU (docs/LEARNINGS.md). Reading each tensor into its own buffer
keeps the process at baseline + the largest tensor (the 0.31 GiB embeddings); the OS file cache
still keeps the file's pages, but as reclaimable cache, not as this process's memory.

The format (https://github.com/huggingface/safetensors): 8 bytes little-endian header length, a
JSON header {name: {dtype, shape, data_offsets: [begin, end]}} (+ optional "__metadata__"), then
the raw little-endian tensor bytes.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from pathlib import Path

import torch

DTYPES = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool,
}
MAX_HEADER = 100 * 2**20


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        if length > MAX_HEADER:
            raise ValueError(f"{path.name}: header of {length} bytes is not a safetensors header")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header, 8 + length


def iter_tensors(path: Path) -> Iterator[tuple[str, torch.Tensor]]:
    """(name, CPU tensor owning its own memory), in file order."""
    header, data_start = read_header(path)
    with open(path, "rb", buffering=0) as f:
        for name, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            begin, end = info["data_offsets"]
            dtype, shape = DTYPES[info["dtype"]], info["shape"]
            if end == begin:
                yield name, torch.empty(shape, dtype=dtype)
                continue
            buffer = bytearray(end - begin)
            view = memoryview(buffer)
            f.seek(data_start + begin)
            done = 0
            while done < len(buffer):
                n = f.readinto(view[done:])
                if not n:
                    raise EOFError(f"{path.name}: {name} is cut short")
                done += n
            yield name, torch.frombuffer(buffer, dtype=dtype).view(shape)
