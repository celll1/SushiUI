# Adapted from Hugging Face Transformers 5.17.0, src/transformers/models/qwen3_5/modeling_qwen3_5.py
# (Copyright 2025 The Qwen Team and The HuggingFace Inc. team), Apache-2.0.
# Modifications: text layers only; explicit caches; attention through the SushiUI conduit; the
# mixers can return the query that the ACE Music refiner reads; a static single-token decode mode
# (in-place cache writes at a position tensor) for CUDA-graph replay.
"""Qwen3.5 text layers shared by the ACE Music language model and DiT towers."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from core.attention import AttentionMode, dispatch_attention

LINEAR, FULL = "linear_attention", "full_attention"


@dataclass(frozen=True)
class TowerConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    layer_types: tuple[str, ...]
    vocab_size: int | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "TowerConfig":
        options = dict(raw.get("text_config") or raw)
        if options.get("hidden_act", "silu") != "silu" or options.get("attention_bias", False):
            raise ValueError("ACE Music towers use SiLU and bias-free attention")
        if not options.get("attn_output_gate", True):
            raise ValueError("ACE Music towers use the gated attention output")
        rope = options.get("rope_parameters") or {}
        count = int(options["num_hidden_layers"])
        interval = int(options.get("full_attention_interval", 4))
        types = tuple(options.get("layer_types") or
                      (FULL if (index + 1) % interval == 0 else LINEAR for index in range(count)))
        if len(types) != count or set(types) - {LINEAR, FULL}:
            raise ValueError("Unsupported Qwen3.5 layer layout")
        return cls(
            hidden_size=int(options["hidden_size"]),
            intermediate_size=int(options["intermediate_size"]),
            num_attention_heads=int(options["num_attention_heads"]),
            num_key_value_heads=int(options["num_key_value_heads"]),
            head_dim=int(options["head_dim"]),
            linear_num_key_heads=int(options["linear_num_key_heads"]),
            linear_num_value_heads=int(options["linear_num_value_heads"]),
            linear_key_head_dim=int(options["linear_key_head_dim"]),
            linear_value_head_dim=int(options["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(options["linear_conv_kernel_dim"]),
            rms_norm_eps=float(options["rms_norm_eps"]),
            rope_theta=float(rope["rope_theta"]),
            partial_rotary_factor=float(rope.get("partial_rotary_factor",
                                                 options.get("partial_rotary_factor", 1.0))),
            layer_types=types,
            vocab_size=int(options["vocab_size"]) if options.get("vocab_size") else None,
        )


class RMSNorm(nn.Module):
    """Zero-centred RMSNorm: ``x * (1 + w)`` computed in float32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).type_as(x)


class RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, gate):
        dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = self.weight * y.to(dtype)
        return (y * F.silu(gate.float())).to(dtype)


class Rotary(nn.Module):
    """Partial 1-D RoPE; the text positions of all three mRoPE axes coincide."""

    def __init__(self, config: TowerConfig):
        super().__init__()
        dim = int(config.head_dim * config.partial_rotary_factor)
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        freqs = positions.float()[:, None] * self.inv_freq.float().to(positions.device)[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin):
    """``x`` is ``[B, H, L, D]``; ``cos``/``sin`` are ``[L, R]`` with ``R <= D``."""
    width = cos.shape[-1]
    rot, keep = x[..., :width], x[..., width:]
    half = width // 2
    turned = torch.cat((-rot[..., half:], rot[..., :half]), dim=-1)
    return torch.cat((rot * cos + turned * sin, keep), dim=-1)


def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                           output_final_state=False):
    """Chunked gated delta rule in float32; tensors are ``[B, L, H, D]``."""
    initial_dtype = query.dtype
    batch, length, _, k_dim = key.shape
    heads, v_dim = value.shape[-2:]
    query, key, value, beta, decay = (
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g))
    query = l2norm(query)
    key = l2norm(key)
    query = query * k_dim ** -0.5
    pad = (chunk_size - length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = (x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
                                  for x in (query, key, k_beta, v_beta))
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    system = (k_beta @ key.transpose(-1, -2)) * pairwise
    intra = (query @ key.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(system, decayed_k_beta, upper=False, unitriangular=True)
    state = (torch.zeros((batch, heads, k_dim, v_dim), dtype=new_values.dtype, device=new_values.device)
             if initial_state is None else initial_state.to(new_values))
    out = torch.zeros_like(new_values)
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    for index in range(new_values.shape[2]):
        v_new = new_values[:, :, index] - k_cumdecay[:, :, index] @ state
        out[:, :, index] = query[:, :, index] @ state + intra[:, :, index] @ v_new
        state = state * chunk_decay[:, :, index] + key[:, :, index].transpose(-1, -2) @ v_new
    out = out.reshape(batch, heads, -1, v_dim)[:, :, :length]
    out = out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return out, (state if output_final_state else None)


def recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False):
    """Token-by-token gated delta rule in float32; tensors are ``[B, L, H, D]``."""
    initial_dtype = query.dtype
    batch, length, _, k_dim = key.shape
    heads, v_dim = value.shape[-2:]
    query, key, value, beta, decay = (
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g))
    query = l2norm(query)
    key = l2norm(key)
    query = query / (k_dim ** 0.5)
    state = (torch.zeros((batch, heads, k_dim, v_dim), dtype=value.dtype, device=value.device)
             if initial_state is None else initial_state.to(value))
    out = torch.zeros_like(value)
    for index in range(length):
        q_t, k_t, v_t = query[:, :, index], key[:, :, index], value[:, :, index]
        state = state * decay[:, :, index].exp()[..., None, None]
        delta = (v_t - (state * k_t.unsqueeze(-1)).sum(dim=-2)) * beta[:, :, index].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, index] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    out = out.transpose(1, 2).contiguous().to(initial_dtype)
    return out, (state if output_final_state else None)


class GDNState:
    """Convolution window (input dtype) and float32 recurrent state of one GDN visit."""

    def __init__(self):
        self.conv = None
        self.recurrent = None
        self.static = False

    def freeze(self):
        """Own contiguous buffers that later steps update in place."""
        self.conv = self.conv.contiguous().clone()
        self.recurrent = self.recurrent.contiguous().clone()
        self.static = True


class KVCache:
    """Preallocated key/value rows of one attention visit."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.key = self.value = None
        self.length = 0

    def update(self, key, value):
        count = key.shape[2]
        if self.key is None:
            shape = (key.shape[0], key.shape[1], self.capacity, key.shape[3])
            # Zeroed: the static decode attends over every row, masked rows included.
            self.key = key.new_zeros(shape)
            self.value = value.new_zeros(shape)
        if self.length + count > self.capacity:
            raise ValueError(f"KV cache capacity {self.capacity} exceeded")
        self.key[:, :, self.length:self.length + count] = key
        self.value[:, :, self.length:self.length + count] = value
        self.length += count
        return self.key[:, :, :self.length], self.value[:, :, :self.length]

    def write(self, key, value, position):
        """Static decode: one row at a position tensor; the mask hides rows after it."""
        self.key.index_copy_(2, position, key)
        self.value.index_copy_(2, position, value)
        visible = torch.arange(self.capacity, device=key.device) <= position
        return self.key, self.value, visible[None, None, None, :]


class GatedDeltaNet(nn.Module):
    def __init__(self, config: TowerConfig):
        super().__init__()
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, bias=False, kernel_size=self.conv_kernel_size,
                                groups=conv_dim, padding=self.conv_kernel_size - 1)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNormGated(self.head_v_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(config.hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)

    def _convolve(self, mixed, state):
        weight = self.conv1d.weight
        width = self.conv_kernel_size
        length = mixed.shape[-1]
        if state is not None and state.conv is not None:
            window = torch.cat((state.conv, mixed), dim=-1)
            out = F.conv1d(window.to(weight.dtype), weight, groups=weight.shape[0])[..., -length:]
            if state.static:
                state.conv.copy_(window[..., -width:])
            else:
                state.conv = window[..., -width:]
        else:
            out = F.conv1d(mixed.to(weight.dtype), weight, padding=width - 1,
                           groups=weight.shape[0])[..., :length]
            if state is not None:
                state.conv = F.pad(mixed, (max(0, width - length), 0))[..., -width:]
        return F.silu(out).to(mixed.dtype)

    def forward(self, x, state: GDNState | None = None, *, return_query=False):
        batch, length, _ = x.shape
        mixed = self._convolve(self.in_proj_qkv(x).transpose(1, 2), state).transpose(1, 2)
        z = self.in_proj_z(x).reshape(batch, length, -1, self.head_v_dim)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)
        query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch, length, -1, self.head_k_dim)
        key = key.reshape(batch, length, -1, self.head_k_dim)
        value = value.reshape(batch, length, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads != self.num_k_heads:
            repeat = self.num_v_heads // self.num_k_heads
            query_rep = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)
        else:
            query_rep = query
        previous = None if state is None else state.recurrent
        rule = recurrent_gated_delta_rule if previous is not None and length == 1 else chunk_gated_delta_rule
        out, final = rule(query_rep, key, value, g, beta, initial_state=previous,
                          output_final_state=state is not None)
        if state is not None:
            if state.static:
                state.recurrent.copy_(final)
            else:
                state.recurrent = final
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        out = self.out_proj(out.reshape(batch, length, -1))
        return (out, query) if return_query else out


class Attention(nn.Module):
    backend = "native"

    def __init__(self, config: TowerConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, x, cos, sin, *, causal, cache: KVCache | None = None, return_query=False, position=None):
        batch, length, _ = x.shape
        query, gate = torch.chunk(self.q_proj(x).view(batch, length, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(batch, length, -1)
        query = apply_rope(self.q_norm(query).transpose(1, 2), cos, sin)
        key = apply_rope(self.k_norm(self.k_proj(x).view(batch, length, -1, self.head_dim)).transpose(1, 2),
                         cos, sin)
        value = self.v_proj(x).view(batch, length, -1, self.head_dim).transpose(1, 2)
        past = 0 if cache is None else cache.length
        mask, is_causal = None, causal and length > 1
        if position is not None:
            key, value, mask = cache.write(key, value, position)
        elif cache is not None:
            key, value = cache.update(key, value)
        if is_causal and past:
            rows = torch.arange(length, device=x.device)[:, None] + past
            mask = (torch.arange(past + length, device=x.device)[None, :] <= rows)[None, None]
            is_causal = False
        out = dispatch_attention(
            query, key, value, attn_mask=mask, is_causal=is_causal, layout="BHSD",
            enable_gqa=query.shape[1] != key.shape[1], backend=self.backend,
            mode=AttentionMode.TRAINING if torch.is_grad_enabled() else AttentionMode.INFERENCE)
        out = out.transpose(1, 2).reshape(batch, length, -1) * torch.sigmoid(gate)
        out = self.o_proj(out)
        return (out, query.transpose(1, 2)) if return_query else out


class MLP(nn.Module):
    def __init__(self, config: TowerConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: TowerConfig, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        if layer_type == LINEAR:
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def mix(self, x, cos, sin, *, causal, cache=None, reverse=False, return_query=False, position=None):
        """Token mixer; ``reverse`` scans a GDN from the last row to the first."""
        if self.layer_type == FULL:
            return self.self_attn(x, cos, sin, causal=causal, cache=cache, return_query=return_query,
                                  position=position)
        if not reverse:
            return self.linear_attn(x, cache, return_query=return_query)
        if cache is not None:
            raise ValueError("A reversed GDN scan has no incremental state")
        result = self.linear_attn(x.flip(1), return_query=return_query)
        return tuple(value.flip(1) for value in result) if return_query else result.flip(1)

    def forward(self, x, cos, sin, *, causal, cache=None, reverse=False, position=None):
        x = x + self.mix(self.input_layernorm(x), cos, sin, causal=causal, cache=cache, reverse=reverse,
                         position=position)
        return x + self.mlp(self.post_attention_layernorm(x))
