# Baidu's infer_hf.py (references/Unlimited-SVG/infer_hf.py, commit 576e8e6), run as the Phase 0A
# reference. Changes, none of which touch the computation:
#   R1  model_path: LIMN_MODEL_DIR (the pinned, verified models/ folder) instead of
#       snapshot_download (which would fetch the unpinned latest revision into a global cache)
#   R2  timing, token count and PyTorch's peak memory printed to stderr ("[ref] ..." lines)
#   R3  torch.jit.script as an identity decorator when PyTorch nightly no longer has it (TorchScript
#       was removed in 2.16; Baidu uses it once, on quick_gelu): worker/src/limn_worker/compat.py C1
# Run it with the output folder as the working directory (Baidu writes output.txt/output.svg there):
#   bench/reference/run.sh <image> <out dir>
import os  # R1
import re
import sys
import time  # R2
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

if not hasattr(torch.jit, "script"):  # R3
    torch.jit.script = lambda obj=None, *a, **k: obj if obj is not None else (lambda fn: fn)  # R3

model_name = "baidu/Unlimited-SVG"
image_path = sys.argv[1]
t0 = time.perf_counter()  # R2


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


model_path = os.environ.get("LIMN_MODEL_DIR") or snapshot_download(model_name)  # R1
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
options = {"low_cpu_mem_usage": True}
weights = list(Path(model_path).glob("model*.safetensors"))
if len(weights) == 1:
    with safe_open(weights[0], framework="pt", device="cpu") as shard:
        metadata = shard.metadata()
    if metadata is None:
        options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

model = AutoModel.from_pretrained(
    model_path, trust_remote_code=True, use_safetensors=True,
    torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
).eval().cuda()
original_generate = model.generate

def generate(*args, **kwargs):
    kwargs.pop("temperature", None)
    kwargs.update(max_new_tokens=30000, no_repeat_ngram_size=0,
                  do_sample=False, repetition_penalty=1)
    return original_generate(*args, **kwargs)

model.generate = generate
torch.cuda.synchronize()  # R2
t1 = time.perf_counter()  # R2
print(f"[ref] load_s={t1 - t0:.1f} after_load_alloc_gib={torch.cuda.memory_allocated() / 2**30:.3f}",
      file=sys.stderr, flush=True)  # R2
torch.cuda.reset_peak_memory_stats()  # R2
with TemporaryDirectory() as directory:
    prepared = Path(directory) / "input.png"
    with Image.open(image_path) as image:
        ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        ).save(prepared)
    with torch.inference_mode():
        raw = model.infer(
            tokenizer, prompt="<image> SVG:", image_file=str(prepared),
            output_path=directory, base_size=2048, image_size=2048,
            crop_mode=False, eval_mode=True,
        )

torch.cuda.synchronize()  # R2
t2 = time.perf_counter()  # R2
n_tokens = len(tokenizer.encode(raw, add_special_tokens=False))  # R2
print(f"[ref] infer_s={t2 - t1:.1f} tokens={n_tokens} tok_per_s={n_tokens / max(t2 - t1, 1e-9):.1f} "
      f"peak_alloc_gib={torch.cuda.max_memory_allocated() / 2**30:.3f} "
      f"peak_reserved_gib={torch.cuda.max_memory_reserved() / 2**30:.3f}", file=sys.stderr, flush=True)  # R2
Path("output.txt").write_text(raw, encoding="utf-8")
match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
if match is None:
    raise RuntimeError("Incomplete SVG. See output.txt.")
svg = match.group()
ElementTree.fromstring(svg)
Path("output.svg").write_text(svg, encoding="utf-8")
