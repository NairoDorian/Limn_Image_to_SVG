"""L9: one decoder layer of a decode step as two CUDA graphs around the attention (piecewise).

After L6/L8 the step is still bound by the CPU (bench/profile_decode.py): per layer, ~40 small
kernels outside the MoE (two RMSNorms, q/k/v/o projections, rotary, residual adds) launched one by
one from Python. All of them have fixed shapes for one token; only the attention over the cache
(its length grows every token) does not. So, as vLLM's "piecewise" graphs do, each layer runs:

  graph A   input_layernorm, q/k/v projections, rotary embedding (position in a static buffer)
  eager     cache update (L7), q @ k^T / sqrt(d) + mask, softmax (float32), @ v   <- length-dependent
  graph B   o_proj, residual, post_attention_layernorm, MLP or MoE (L6's sync-free path), residual

Every op is the one Transformers' LlamaAttention (4.46.3) and Baidu's DeepseekV2DecoderLayer run,
in the same order, on the same values, under the same autocast: meant to be byte-identical, and
measured so on the golden set. 24 graphs share one memory pool with L8's.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb, repeat_kv

from . import fastmoe
from .vendor.unlimited_svg.modeling_deepseekv2 import DeepseekV2DecoderLayer, DeepseekV2MoE

_original_layer_forward = DeepseekV2DecoderLayer.forward


class Settings:
    piecewise = False  # L9


SETTINGS = Settings()


class _State:
    """Static buffers and the two graphs of one layer."""

    def __init__(self, layer: DeepseekV2DecoderLayer, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> None:
        attn = layer.self_attn
        self.h_in = hidden_states.clone()
        self.pos = position_ids.clone()
        self.attn_out = torch.zeros(1, attn.num_heads, 1, attn.head_dim, dtype=hidden_states.dtype,
                                    device=hidden_states.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):  # warm up: cuBLAS handles and workspaces before capture
                _part_a(layer, self.h_in, self.pos)
                _part_b(layer, self.attn_out, self.h_in)
        torch.cuda.current_stream().wait_stream(stream)
        if fastmoe._POOL is None:
            fastmoe._POOL = torch.cuda.graph_pool_handle()
        self.graph_a = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_a, pool=fastmoe._POOL):
            self.q, self.k, self.v, self.cos, self.sin = _part_a(layer, self.h_in, self.pos)
        self.graph_b = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_b, pool=fastmoe._POOL):
            self.h_out = _part_b(layer, self.attn_out, self.h_in)


def _part_a(layer: DeepseekV2DecoderLayer, h: torch.Tensor, position_ids: torch.Tensor):
    """DeepseekV2DecoderLayer.forward up to the cache, LlamaAttention.forward lines 319-357."""
    attn = layer.self_attn
    x = layer.input_layernorm(h)
    bsz, q_len, _ = x.size()
    q = attn.q_proj(x)
    k = attn.k_proj(x)
    v = attn.v_proj(x)
    q = q.view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
    k = k.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    v = v.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    cos, sin = attn.rotary_emb(v, position_ids)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v, cos, sin


def _part_b(layer: DeepseekV2DecoderLayer, attn_output: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """LlamaAttention.forward lines 383-392, then the rest of DeepseekV2DecoderLayer.forward."""
    attn = layer.self_attn
    bsz, q_len = residual.shape[0], residual.shape[1]
    o = attn_output.transpose(1, 2).contiguous()
    o = o.reshape(bsz, q_len, -1)
    o = attn.o_proj(o)
    h = residual + o
    residual = h
    x = layer.post_attention_layernorm(h)
    if isinstance(layer.mlp, DeepseekV2MoE):
        x = fastmoe._moe_sync_free(layer.mlp, x)  # graphs cannot nest: L6's body, not L8's graph
    else:
        x = layer.mlp(x)
    return residual + x


def _attention(layer: DeepseekV2DecoderLayer, st: _State, attention_mask, past_key_value) -> torch.Tensor:
    """LlamaAttention.forward lines 359-375: the length-dependent middle, eager."""
    attn: LlamaAttention = layer.self_attn
    cache_kwargs = {"sin": st.sin, "cos": st.cos, "cache_position": None}
    key_states, value_states = past_key_value.update(st.k, st.v, attn.layer_idx, cache_kwargs)
    key_states = repeat_kv(key_states, attn.num_key_value_groups)
    value_states = repeat_kv(value_states, attn.num_key_value_groups)
    attn_weights = torch.matmul(st.q, key_states.transpose(2, 3)) / math.sqrt(attn.head_dim)
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(st.q.dtype)
    attn_weights = F.dropout(attn_weights, p=attn.attention_dropout, training=attn.training)
    return torch.matmul(attn_weights, value_states)


def _layer_forward(self: DeepseekV2DecoderLayer, hidden_states, attention_mask=None, position_ids=None,
                   past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
    usable = (
        SETTINGS.piecewise
        and hidden_states.is_cuda
        and hidden_states.shape[0] == 1
        and hidden_states.shape[1] == 1
        and not output_attentions
        and not self.training
        and past_key_value is not None
        and isinstance(self.self_attn, LlamaAttention)
        and not kwargs
    )
    if not usable:
        return _original_layer_forward(self, hidden_states, attention_mask, position_ids, past_key_value,
                                       output_attentions, use_cache, **kwargs)
    st: _State | None = getattr(self, "_limn_pw", None)
    if st is None:
        st = self._limn_pw = _State(self, hidden_states, position_ids)
    st.h_in.copy_(hidden_states)
    st.pos.copy_(position_ids)
    st.graph_a.replay()
    st.attn_out.copy_(_attention(self, st, attention_mask, past_key_value))
    st.graph_b.replay()
    outputs = (st.h_out,)
    if use_cache:
        outputs += (past_key_value,)
    return outputs


def reset(model: torch.nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "_limn_pw"):
            del module._limn_pw


def install(enabled: set[str]) -> None:
    SETTINGS.piecewise = {"L6", "L9"} <= enabled
    DeepseekV2DecoderLayer.forward = _layer_forward
