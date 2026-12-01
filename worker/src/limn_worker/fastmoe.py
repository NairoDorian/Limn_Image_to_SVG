"""L6 + L8: the MoE layers of one decode step without a host sync, then as CUDA graphs.

Measured before (bench/profile_decode.py, chart.png): a decode step is 16-28 % GPU work; the rest
is Python and 1,300-1,900 kernel launches per token, broken by 15 host<->device syncs, 11 of them
`tokens_per_expert.cpu()` in Baidu's `moe_infer` (modeling_deepseekv2.py:629-718): the CPU waits for
the GPU to drain, then the GPU waits for the CPU, eleven times per token.

L6, for one token (decoding; the prompt keeps Baidu's path):
- the experts' weights of each layer are stacked into banks at load time (each expert's tensors
  become views of its bank: no extra memory), so the 6 chosen experts are fetched with
  `index_select` on the router's own GPU indices: exact copies, no sync;
- each expert then runs the very ops of its module (`F.linear`, the same act_fn, the same int8 or
  int4 forward) on the same values and shapes, in the router's top-k order, and the outputs are
  combined exactly as `moe_infer` does (float32, `mul_` by the weights, `sum(dim=1)`, back to BF16).
  Same kernels on the same values: meant to be byte-identical, and measured so on the golden set.
- cost: the copies (6 experts x 3 matrices per layer), ~0.9 GB/token more traffic in BF16.

L8: with no sync and static shapes, a whole MoE layer (router, 6 experts, combine, shared expert)
is captured once as a CUDA graph and replayed: one launch instead of ~50. All 11 graphs share one
memory pool (they never run concurrently), so their temporaries cost one layer's worth.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import quant
from .vendor.unlimited_svg.modeling_deepseekv2 import DeepseekV2MoE

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_original_moe_forward = DeepseekV2MoE.forward


class Settings:
    sync_free = False  # L6
    graphs = False  # L8


SETTINGS = Settings()
_POOL: tuple | None = None  # the graphs' shared memory pool


def _kind(module: torch.nn.Module) -> str:
    if isinstance(module, quant.Int8Linear):
        return "int8"
    if isinstance(module, quant.Int4Linear):
        return "int4-fused" if module.fused else "int4"
    return "bf16"


def build_banks(model: torch.nn.Module) -> int:
    """Stack every MoE layer's expert tensors into banks; the experts keep views of them.
    Returns the number of layers banked."""
    count = 0
    for module in model.modules():
        if not isinstance(module, DeepseekV2MoE):
            continue
        banks: dict[str, dict[str, torch.Tensor]] = {}
        kinds = set()
        for proj in PROJECTIONS:
            linears = [getattr(expert, proj) for expert in module.experts]
            kinds.add(_kind(linears[0]))
            names = [n for n, _ in linears[0].named_parameters(recurse=False)] + \
                    [n for n, _ in linears[0].named_buffers(recurse=False)]
            banks[proj] = {}
            for name in names:
                bank = torch.stack([getattr(linear, name).detach() for linear in linears])
                banks[proj][name] = bank
                for i, linear in enumerate(linears):
                    if name in linear._parameters:
                        linear._parameters[name] = torch.nn.Parameter(bank[i], requires_grad=False)
                    else:
                        linear._buffers[name] = bank[i]
        if len(kinds) != 1:
            raise RuntimeError(f"mixed expert kinds in one layer: {kinds}")
        module._limn_banks = banks
        module._limn_kind = kinds.pop()
        module._limn_template = module.experts[0]
        count += 1
        # Hand the layer's old expert blocks back now: kept cached, the banks of all 11 layers
        # would need a second copy of the experts (4.8 GB in BF16) and Windows would spill it into
        # system RAM (measured: +3 GiB working set). One layer at a time: +0.44 GB at most.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return count


def _linear(kind: str, bank: dict[str, torch.Tensor], e: torch.Tensor, template, x: torch.Tensor) -> torch.Tensor:
    """One expert projection with its weights fetched by GPU index: the module's own forward math."""
    if kind == "bf16":
        return F.linear(x, bank["weight"].index_select(0, e)[0])
    if kind == "int8":
        q = bank["qweight"].index_select(0, e)[0]
        scale = bank["scale"].index_select(0, e)[0]
        return quant.int8_linear(x, q, scale)
    if kind == "int4-fused":
        weight = bank["weight_int4pack"].index_select(0, e)[0]
        scale_zero = bank["scale_zero"].index_select(0, e)[0]
        return quant.int4_fused_linear(x, weight, scale_zero, template.in_features, template.out_features)
    raise NotImplementedError(kind)


def _moe_sync_free(self: DeepseekV2MoE, hidden_states: torch.Tensor) -> torch.Tensor:
    """DeepseekV2MoE.forward for one token, without `.cpu()`. Mirrors forward() + moe_infer()."""
    identity = hidden_states
    orig_shape = hidden_states.shape
    topk_idx, topk_weight, _ = self.gate(hidden_states)
    x = hidden_states.view(-1, hidden_states.shape[-1])
    kind, banks, template = self._limn_kind, self._limn_banks, self._limn_template
    outputs = []
    for k in range(topk_idx.shape[1]):
        e = topk_idx[0, k : k + 1]
        g = _linear(kind, banks["gate_proj"], e, template.gate_proj, x)
        u = _linear(kind, banks["up_proj"], e, template.up_proj, x)
        outputs.append(_linear(kind, banks["down_proj"], e, template.down_proj, template.act_fn(g) * u))
    new_x = torch.cat(outputs, dim=0)
    final = (
        new_x.view(*topk_idx.shape, -1)
        .type(topk_weight.dtype)
        .mul_(topk_weight.unsqueeze(dim=-1))
        .sum(dim=1)
        .type(new_x.dtype)
    )
    y = final.view(*orig_shape)
    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def _moe_graphed(self: DeepseekV2MoE, hidden_states: torch.Tensor) -> torch.Tensor:
    global _POOL
    graph = getattr(self, "_limn_graph", None)
    if graph is None:
        static_in = hidden_states.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):  # warm up: cuBLAS handles and workspaces exist before capture
                _moe_sync_free(self, static_in)
        torch.cuda.current_stream().wait_stream(stream)
        if _POOL is None:
            _POOL = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=_POOL):
            static_out = _moe_sync_free(self, static_in)
        self._limn_graph, self._limn_in, self._limn_out = graph, static_in, static_out
    self._limn_in.copy_(hidden_states)
    self._limn_graph.replay()
    return self._limn_out


def _moe_forward(self: DeepseekV2MoE, hidden_states: torch.Tensor) -> torch.Tensor:
    one_token = hidden_states.shape[0] * hidden_states.shape[1] == 1
    if not (SETTINGS.sync_free and one_token and not self.training and hasattr(self, "_limn_banks")):
        return _original_moe_forward(self, hidden_states)
    if SETTINGS.graphs and hidden_states.is_cuda:
        return _moe_graphed(self, hidden_states)
    return _moe_sync_free(self, hidden_states)


def reset_graphs(model: torch.nn.Module) -> None:
    """Drop captured graphs (e.g. before switching precision or freeing the model)."""
    global _POOL
    for module in model.modules():
        for name in ("_limn_graph", "_limn_in", "_limn_out"):
            if hasattr(module, name):
                delattr(module, name)
    _POOL = None


def install(enabled: set[str]) -> None:
    SETTINGS.sync_free = "L6" in enabled
    SETTINGS.graphs = "L6" in enabled and "L8" in enabled
    DeepseekV2MoE.forward = _moe_forward
