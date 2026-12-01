"""Baidu's code (written for torch 2.6) on PyTorch nightly (MASTER_PLAN D13). Imported before the
vendored model code. Each shim says what it replaces and why it keeps the math.

  C1  torch.jit.script: TorchScript was removed from torch 2.16 nightly. Baidu uses it once, as a
      decorator on `quick_gelu(x) = x * sigmoid(1.702 * x)` (deepencoder.py:237-239). An identity
      decorator runs the same function in eager PyTorch (TorchScript only compiled it).
"""

import torch


def _identity_script(obj=None, *args, **kwargs):
    if obj is None:  # used as @torch.jit.script(...)
        return lambda fn: fn
    return obj


def install() -> None:
    if not hasattr(torch.jit, "script"):  # C1
        torch.jit.script = _identity_script


install()
