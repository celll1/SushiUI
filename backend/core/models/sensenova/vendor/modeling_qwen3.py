# SushiUI vendored copy — MODIFIED (see the "SushiUI modifications" note below).
#
# Source: https://github.com/OpenSenseNova/SenseNova-U1, branch `feat/u1.5`
#         (commit a1ce053d25835e0785a0869ca1c97e717212ef64), file
#         `src/sensenova_u1/models/neo_unify/modeling_qwen3.py`, retrieved 2026-08-21.
# Upstream license: Apache-2.0 (see `backend/core/models/sensenova/vendor/__init__.py`).
#
# SushiUI modifications:
#   * `_flash_or_sdpa` (the sole attention call in the generation-branch
#     forward, `Qwen3Attention.forward_gen`) now routes through SushiUI's
#     unified attention conduit (`core.attention.dispatch_attention`) instead
#     of its own flash-attn/SDPA branch, so the repo-wide `attention_type`
#     vocabulary (native/flash/sage/tq) selects the kernel here as on every
#     other architecture. The backend/mode are read off the calling
#     `Qwen3Attention` instance's `_attn_backend` / `_attn_mode` attributes
#     (default `"native"` / `AttentionMode.INFERENCE`), set by whichever unit
#     drives generation — the same shape as MiniMax-H3's
#     `_attn_backend` / `_attn_mode` stamping (see
#     `backend/core/models/minimax_h3/vendor/transformer_minimax_h3.py`).
#     q/k/v are already `[B, S, H, D]` (BSHD) at the call site (upstream's own
#     "Flash layout" comment), which is the conduit's canonical layout, so no
#     transpose is needed. The module-level `_ATTN_BACKEND` selector
#     (`set_attn_backend`/`get_attn_backend`/`effective_attn_backend`) is
#     UNCHANGED and still exported, but `_flash_or_sdpa` no longer consults it
#     — kept for API compatibility with anything importing this module
#     standalone (e.g. the upstream `t2i_generate` reference path).
#   * `Qwen3Attention.forward_und` (the understanding-branch path) is
#     untouched: it always asserts eager attention and never reaches
#     `_flash_or_sdpa`.
#   * The optimized flash-cache path (`update_cache=False`) now consults an
#     optional `past_key_values._kv_cache_streamer`
#     (`core.models.sensenova.kv_cache_streaming.SenseNovaKVCacheStreamer`) in
#     place of the preallocated `layer.flash_k_cache`/`flash_v_cache` when
#     attached; absent (the default), this path is byte-for-byte unchanged.
#   * `Qwen3Attention._negative_attention` (None unless armed for the
#     conditional pass by `core.models.sensenova.negative_attention`): the flash
#     path's image queries then take the routed output instead of
#     `_flash_or_sdpa`; the eager and packed paths refuse it.

from dataclasses import dataclass
from typing import Callable, Optional, Union

import torch
import torch._dynamo
from torch import nn

import copy
import math
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers import Qwen3Config

from .transformers_compat import causal_mask_kwargs, model_input_compat, tied_weights_keys

from core.attention import AttentionMode, dispatch_attention, resolve_backend


@dataclass
class SenseNovaBaseModelOutputWithPast(BaseModelOutputWithPast):
    """Base output plus opt-in understanding-layer K/V captures."""

    selected_kv: Optional[dict[int, tuple[torch.Tensor, torch.Tensor]]] = None

try:
    from flash_attn import flash_attn_func  # type: ignore

    _HAS_FLASH_ATTN = True
except ImportError:  # pragma: no cover - exercised only in CPU-only / no-flash envs
    flash_attn_func = None  # type: ignore
    _HAS_FLASH_ATTN = False


# Attention backend dispatch.
#
# Set via :func:`set_attn_backend`. Three modes are accepted:
#   * ``"auto"``  - use flash-attn if available, otherwise SDPA (default).
#   * ``"flash"`` - force flash-attn; raise if ``flash_attn`` is not installed.
#   * ``"sdpa"``  - force torch SDPA (useful for reproducibility tests and
#                    debugging, even when flash-attn is available).
_VALID_ATTN_BACKENDS = ("auto", "flash", "sdpa")
_ATTN_BACKEND: str = "auto"


def set_attn_backend(backend: str) -> str:
    """Choose the attention kernel used by the Qwen3 layers at runtime.

    Returns the backend string that was set. Raises ``ValueError`` for an
    unknown name and ``RuntimeError`` if ``flash`` is requested but the
    ``flash_attn`` package isn't importable.
    """
    global _ATTN_BACKEND
    backend = backend.lower()
    if backend not in _VALID_ATTN_BACKENDS:
        raise ValueError(
            f"Unknown attention backend {backend!r}. "
            f"Expected one of {_VALID_ATTN_BACKENDS}."
        )
    if backend == "flash" and not _HAS_FLASH_ATTN:
        raise RuntimeError(
            "Requested attn_backend='flash' but `flash_attn` is not installed. "
            "Install it (e.g. `uv pip install <flash_attn-*.whl>`) or use "
            "'auto' / 'sdpa'."
        )
    _ATTN_BACKEND = backend
    return _ATTN_BACKEND


def get_attn_backend() -> str:
    """Return the currently active attention backend name."""
    return _ATTN_BACKEND


def effective_attn_backend() -> str:
    """Resolve ``'auto'`` to the kernel that will actually run."""
    if _ATTN_BACKEND != "auto":
        return _ATTN_BACKEND
    return "flash" if _HAS_FLASH_ATTN else "sdpa"


def _sdpa_attn_func(q, k, v, dropout_p: float = 0.0, softmax_scale=None, causal: bool = False):
    """Drop-in SDPA fallback for ``flash_attn_func``.

    ``flash_attn_func`` expects q/k/v in layout ``[B, S, H, D]`` and returns
    ``[B, S_q, H_q, D]``. ``torch.nn.functional.scaled_dot_product_attention``
    expects ``[B, H, S, D]``; we transpose in and out.

    ``flash_attn_func`` natively handles Grouped-Query Attention (GQA) where
    ``H_q > H_kv``. Plain ``scaled_dot_product_attention`` only supports that
    via the ``enable_gqa=True`` kwarg (torch >= 2.5). For broader compatibility
    we just materialize the repeat manually when needed.
    """
    q_bhsd = q.transpose(1, 2)
    k_bhsd = k.transpose(1, 2)
    v_bhsd = v.transpose(1, 2)

    h_q = q_bhsd.shape[1]
    h_kv = k_bhsd.shape[1]
    if h_q != h_kv:
        if h_q % h_kv != 0:
            raise ValueError(
                f"Cannot broadcast key/value heads ({h_kv}) to query heads ({h_q}): not divisible."
            )
        n_rep = h_q // h_kv
        k_bhsd = k_bhsd.repeat_interleave(n_rep, dim=1)
        v_bhsd = v_bhsd.repeat_interleave(n_rep, dim=1)

    # SDPA does not support an explicit `scale` argument on older torch
    # versions; fall back to the manual path in that case.
    try:
        out = torch.nn.functional.scaled_dot_product_attention(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
    except TypeError:
        if softmax_scale is not None:
            q_bhsd = q_bhsd * softmax_scale
            out = torch.nn.functional.scaled_dot_product_attention(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                dropout_p=dropout_p,
                is_causal=causal,
            )
        else:
            out = torch.nn.functional.scaled_dot_product_attention(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                dropout_p=dropout_p,
                is_causal=causal,
            )
    return out.transpose(1, 2).contiguous()


def _flash_or_sdpa(q, k, v, dropout_p: float = 0.0, softmax_scale=None, causal: bool = False,
                   attn_module: "Qwen3Attention | None" = None):
    """SushiUI: routes through the unified attention conduit.

    ``q``/``k``/``v`` are ``[B, S, H, D]`` (BSHD) at the sole call site
    (``Qwen3Attention.forward_gen``), which is the conduit's canonical layout.
    ``attn_module`` (the calling ``Qwen3Attention`` instance) carries the
    resolved ``_attn_backend`` / ``_attn_mode``, defaulting to native/inference
    when unset -- see the module header for why the old flash/SDPA branch was
    replaced rather than kept as a fallback.
    """
    backend = getattr(attn_module, "_attn_backend", "native")
    mode = getattr(attn_module, "_attn_mode", AttentionMode.INFERENCE)
    return dispatch_attention(
        q, k, v,
        dropout_p=dropout_p,
        is_causal=causal,
        scale=softmax_scale,
        backend=backend,
        mode=mode,
        layout="BSHD",
    )


def create_block_causal_mask(index: torch.Tensor):
    """
    index: (L)
    return: (1, 1, L, L) block-wise causal attention mask
    """
    L = index.size(0)
    idx_i = index.unsqueeze(1).expand(L, L)
    idx_j = index.unsqueeze(0).expand(L, L)

    arange = torch.arange(L, device=index.device)
    mask = (idx_j == idx_i) | (arange.unsqueeze(0) <= arange.unsqueeze(1))

    return torch.where(mask[None, None, :, :] > 0, torch.tensor(0.0), torch.tensor(float('-inf')))


def is_plain_causal_thw_index(index: torch.Tensor) -> bool:
    """True iff ``create_block_causal_mask(index)`` degenerates to plain causal.

    ``create_block_causal_mask`` opens cell (i, j) when ``idx_i == idx_j`` or
    ``j <= i``; ``index`` is a running (non-decreasing) count, so ``idx_i ==
    idx_j`` for ``i != j`` happens exactly when it is NOT strictly increasing
    -- when it IS, the OR collapses to plain causal, an exact equivalence.

    One host sync (``.item()``), meant to be called ONCE per forward by the
    caller -- never per layer, since every layer shares the same ``index``.
    """
    if index.numel() <= 1:
        return True
    return bool(torch.all(index[1:] > index[:-1]).item())


class PackedSegments:
    """SushiUI: item boundaries of a PACKED (batch-dim 1) prefix sequence.

    Several prompts of different token counts are laid end to end along the
    sequence axis; ``cu_seqlens`` holds the ``n + 1`` segment offsets. Every
    per-token computation (projections, norms, MLP, RoPE from explicit
    ``indexes``) is unchanged by packing; only attention has to keep each
    segment to itself, which ``forward_und``/``forward_gen`` do below.
    """

    def __init__(self, cu_seqlens: torch.Tensor):
        cu = cu_seqlens.to(torch.int32)
        if cu.dim() != 1 or cu.numel() < 2:
            raise ValueError("PackedSegments needs n_segments + 1 offsets")
        self.cu_seqlens = cu
        self.lengths = [int(x) for x in (cu[1:] - cu[:-1]).tolist()]
        self.max_seqlen = max(self.lengths)
        self.total = int(cu[-1].item())

    @property
    def count(self) -> int:
        return len(self.lengths)

    def bounds(self):
        offsets = self.cu_seqlens.tolist()
        return [(int(offsets[i]), int(offsets[i + 1])) for i in range(len(offsets) - 1)]


def create_packed_block_causal_mask(index: torch.Tensor, packed: PackedSegments) -> torch.Tensor:
    """``create_block_causal_mask`` per segment, ``-inf`` across segments.

    ``index``: (total,) t coordinates of the packed sequence. Returns
    ``(1, 1, total, total)`` additive float, the same convention as the
    single-prompt builder so the eager attention path consumes it unchanged.
    """
    total = index.size(0)
    if total != packed.total:
        raise ValueError(
            f"packed mask: index has {total} tokens, cu_seqlens describe {packed.total}"
        )
    mask = torch.full((total, total), float("-inf"), device=index.device)
    for start, end in packed.bounds():
        mask[start:end, start:end] = create_block_causal_mask(index[start:end])[0, 0].to(mask.device)
    return mask[None, None, :, :]


def is_plain_causal_thw_index_packed(index: torch.Tensor, packed: PackedSegments) -> bool:
    """``is_plain_causal_thw_index`` for every segment of a packed sequence."""
    return all(
        is_plain_causal_thw_index(index[start:end]) for start, end in packed.bounds()
    )


class PackedGenPlan:
    """SushiUI: how packed generation tokens attend to a packed prefix.

    ``batch`` images of ``cur_len`` tokens each are packed as one sequence of
    ``batch * cur_len`` tokens; their prefixes are packed as ``prefix``
    (``PackedSegments``). Image segment ``i`` must attend to prefix segment
    ``i`` plus itself and nothing else. The plan precomputes, once per step,
    the gather order that lays ``cat([prefix_packed, cur_packed])`` out as
    ``[prefix_0, cur_0, prefix_1, cur_1, ...]`` so a varlen kernel (or the
    per-segment SDPA fallback) sees each item's keys contiguous.
    """

    def __init__(self, prefix: PackedSegments, batch: int, cur_len: int, device):
        if prefix.count != batch:
            raise ValueError(
                f"PackedGenPlan: {prefix.count} prefix segment(s) for a batch of {batch}"
            )
        self.prefix = prefix
        self.batch = int(batch)
        self.cur_len = int(cur_len)
        order = []
        lengths_k = []
        for i, (start, end) in enumerate(prefix.bounds()):
            order.append(torch.arange(start, end, device=device))
            order.append(prefix.total + torch.arange(i * cur_len, (i + 1) * cur_len, device=device))
            lengths_k.append((end - start) + cur_len)
        self.k_order = torch.cat(order)
        self.cu_seqlens_q = torch.arange(
            0, (batch + 1) * cur_len, cur_len, device=device, dtype=torch.int32)
        offsets_k = [0]
        for length in lengths_k:
            offsets_k.append(offsets_k[-1] + length)
        self.cu_seqlens_k = torch.tensor(offsets_k, device=device, dtype=torch.int32)
        self.max_seqlen_q = int(cur_len)
        self.max_seqlen_k = int(max(lengths_k))


def visualize_mask(mask: torch.Tensor, i: int = 0, j: int = 12):
    """
    mask: (1,1, L, L)
    """
    submask = torch.where(mask[0, 0, :, :] == 0, torch.tensor(1.0), torch.tensor(0.0))
    submask = mask[i:j, i:j].int().cpu().numpy()
    for row in submask:
        print(" ".join(map(str, row)))


@use_kernel_forward_from_hub("RMSNorm")
class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Qwen3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def _compute_default_rope_parameters(config, device=None, **_kwargs):
    """Default RoPE frequencies, inlined to avoid breakage across transformers versions.

    transformers <=4.x exposes this as ``ROPE_INIT_FUNCTIONS["default"]``, but
    5.x dropped the ``"default"`` key from that table. Having a local copy keeps
    ``Qwen3RotaryEmbedding`` working on both.
    """
    base = config.rope_theta
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    dim = int(head_dim * partial_rotary_factor)
    attention_factor = 1.0
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim)
    )
    return inv_freq, attention_factor


class Qwen3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    compute_default_rope_parameters = staticmethod(_compute_default_rope_parameters)

    def __init__(self, config: Qwen3Config, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        if self.rope_type == "default" or self.rope_type is None:
            base_rope_init_fn = _compute_default_rope_parameters
        else:
            base_rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        def _rope_init_fn_keep_freq_range(cfg: Qwen3Config, dev=None):
            inv_freq, attention_scaling = base_rope_init_fn(cfg, dev)

            cfg2 = copy.deepcopy(cfg)
            head_dim = getattr(cfg2, "head_dim", None)
            if head_dim is None:
                head_dim = cfg2.hidden_size // cfg2.num_attention_heads
                setattr(cfg2, "head_dim", head_dim)
            cfg2.head_dim = int(head_dim) * 2

            inv_freq_full, _ = base_rope_init_fn(cfg2, dev)
            inv_freq = inv_freq_full[::2]

            return inv_freq, attention_scaling

        self.rope_init_fn = _rope_init_fn_keep_freq_range

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _assert_style_cur_len(ref_k: torch.Tensor, cur_len: int, layer_idx: int) -> None:
    """``make_ref_value`` broadcasts the reference Value against the target's own,
    so a differing reference token count fails obscurely once ``ref_value_mix <
    1``. Raise a clear error instead. Stricter than the sibling archs, which
    tolerate a differently-sized reference at the default mix."""
    ref_len = ref_k.shape[1]
    if ref_len != cur_len:
        raise RuntimeError(
            f"SenseNova reference-style capture/inject token-count mismatch at layer {layer_idx}: "
            f"captured {ref_len}, injecting {cur_len}."
        )


class Qwen3Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    # SushiUI addition: conduit backend/mode, read by ``_flash_or_sdpa``.
    # Class-level defaults (native/inference); whichever unit drives
    # generation sets these per instance, the same shape as MiniMax-H3's
    # ``_attn_backend`` / ``_attn_mode`` stamping.
    _attn_backend: str = "native"
    _attn_mode: "AttentionMode" = AttentionMode.INFERENCE

    # Reference-style KV injection (``core.inference.reference_style``); None =
    # inactive, taking the byte-identical original path. Keyed by
    # ``self.layer_idx``, so no separate ``block_idx`` attribute.
    _style_ctx = None
    # negative_attention_routing state, set per instance for the conditional pass only.
    _negative_attention = None

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.q_proj_mot_gen = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )

        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj_mot_gen = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )

        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj_mot_gen = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.o_proj_mot_gen = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

        self.q_norm = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.q_norm_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)
        self.q_norm_hw = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)
        self.q_norm_hw_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)

        self.k_norm = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape
        self.k_norm_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)
        self.k_norm_hw = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape
        self.k_norm_hw_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps=config.rms_norm_eps)

        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

        t_config = copy.deepcopy(config)
        t_config.head_dim = config.head_dim // 2
        self.rotary_emb = Qwen3RotaryEmbedding(config=t_config)

        hw_config = copy.deepcopy(config)
        hw_config.head_dim = config.head_dim // 4
        hw_config.rope_theta = config.rope_theta_hw
        if isinstance(getattr(hw_config, "rope_parameters", None), dict):
            hw_config.rope_parameters = {**hw_config.rope_parameters, "rope_theta": config.rope_theta_hw}
        hw_config.max_position_embeddings = config.max_position_embeddings_hw
        self.rotary_emb_hw = Qwen3RotaryEmbedding(config=hw_config)
    
    def forward_und(
        self,
        hidden_states: torch.Tensor,
        indexes: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        *,
        return_kv: bool = False,
        causal_fastpath: bool = False,
        packed: Optional[PackedSegments] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # SushiUI addition: ``packed`` (several prompts laid end to end along
        # the sequence axis, batch dim 1). With ``causal_fastpath`` the segments
        # go through the varlen conduit entry; without it the caller supplies
        # ``create_packed_block_causal_mask`` and the eager path is unchanged.
        # SushiUI addition: ``causal_fastpath``. Equivalence proof and caller
        # contract live next to ``is_plain_causal_thw_index`` above. Default-off.
        #
        # SushiUI addition: ``return_kv`` additionally returns this call's post-RoPE
        # K/V. Opt-in and default-off, so every existing caller keeps the 2-tuple.
        # A differentiable prefix pass cannot let the K/V reach the next pass through
        # ``past_key_values.update()``: that write is a side effect of the checkpoint
        # segment, so a non-reentrant recompute would append a second time, and a
        # side-effected tensor is not an output autograd can route a gradient through.
        # Phase-exclusivity tripwire: style injection is armed only around a
        # denoise-phase forward_gen call, and mot_phase_eviction evicts the
        # understanding-branch weights to CPU for that phase -- so reaching
        # forward_und while armed means running against evicted weights.
        if self._style_ctx is not None:
            raise RuntimeError(
                "SenseNova reference-style KV injection: a style context is armed "
                "(_style_ctx is not None) but forward_und (the understanding branch) "
                "was invoked. Style injection only runs through forward_gen during the "
                "denoise phase -- this is a phase-exclusivity violation, not a valid state."
            )
        assert self.config._attn_implementation == "eager"
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states_t, query_states_hw = query_states.chunk(2, dim=-1)
        query_states_t = self.q_norm(query_states_t).transpose(1, 2)
        query_states_hw = self.q_norm_hw(query_states_hw).transpose(1, 2)
        query_states_h, query_states_w = query_states_hw.chunk(2, dim=-1)

        key_states = self.k_proj(hidden_states).view(hidden_shape)
        key_states_t, key_states_hw = key_states.chunk(2, dim=-1)
        key_states_t = self.k_norm(key_states_t).transpose(1, 2)
        key_states_hw = self.k_norm_hw(key_states_hw).transpose(1, 2)
        key_states_h, key_states_w = key_states_hw.chunk(2, dim=-1)

        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos_t, sin_t = self.rotary_emb(hidden_states, indexes[0].unsqueeze(0))
        query_states_t, key_states_t = apply_rotary_pos_emb(query_states_t, key_states_t, cos_t, sin_t)

        cos_h, sin_h = self.rotary_emb_hw(hidden_states, indexes[1].unsqueeze(0))
        query_states_h, key_states_h = apply_rotary_pos_emb(query_states_h, key_states_h, cos_h, sin_h)

        cos_w, sin_w = self.rotary_emb_hw(hidden_states, indexes[2].unsqueeze(0))
        query_states_w, key_states_w = apply_rotary_pos_emb(query_states_w, key_states_w, cos_w, sin_w)

        query_states = torch.cat([query_states_t, query_states_h, query_states_w], dim=-1)
        key_states = torch.cat([key_states_t, key_states_h, key_states_w], dim=-1)


        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            # cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            # key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
            update_cache = kwargs.get("update_cache", True)
            if update_cache:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs=None)
            else:
                # only use the past key values but do not append the current one
                layer = past_key_values.layers[self.layer_idx]
                past_k, past_v = layer.keys, layer.values

                if past_k is not None:
                    key_states   = torch.cat([past_k, key_states], dim=2)   # concat on seq_len
                    value_states = torch.cat([past_v, value_states], dim=2)

        if causal_fastpath and packed is not None:
            if key_states.shape[-2] != query_states.shape[-2]:
                raise RuntimeError(
                    "SenseNova packed causal_fastpath requires query/key sequence lengths "
                    f"to match (got q={query_states.shape[-2]}, k={key_states.shape[-2]})"
                )
            if query_states.shape[0] != 1:
                raise RuntimeError("SenseNova packed prefix attention expects batch dim 1")
            from core.attention import dispatch_attention_varlen

            attn_output = dispatch_attention_varlen(
                query_states[0].transpose(0, 1),  # [total, H, D]
                key_states[0].transpose(0, 1),
                value_states[0].transpose(0, 1),
                packed.cu_seqlens,
                packed.cu_seqlens,
                packed.max_seqlen,
                packed.max_seqlen,
                dropout_p=0.0 if not self.training else self.attention_dropout,
                is_causal=True,
                scale=self.scaling,
                backend=getattr(self, "_attn_backend", "native"),
                mode=getattr(self, "_attn_mode", AttentionMode.INFERENCE),
            ).unsqueeze(0)  # [1, total, H, D]
            attn_weights = None
        elif causal_fastpath:
            if key_states.shape[-2] != query_states.shape[-2]:
                # is_causal=True means top-left alignment on native SDPA but
                # bottom-right on FlashAttention once K is longer than Q (KV
                # cache present); the two backends would silently disagree.
                # No caller passes past_key_values today, so this is a guard
                # against a future caller, not a live path.
                raise RuntimeError(
                    "SenseNova causal_fastpath requires query/key sequence lengths to match "
                    f"(got q={query_states.shape[-2]}, k={key_states.shape[-2]}); "
                    "a KV cache is not supported with causal_fastpath."
                )
            # Equivalence proof: see is_plain_causal_thw_index above. Reads the
            # same `_attn_backend`/`_attn_mode` stamping `_flash_or_sdpa` uses
            # for forward_gen (und and gen share the Qwen3Attention class).
            backend = getattr(self, "_attn_backend", "native")
            mode = getattr(self, "_attn_mode", AttentionMode.INFERENCE)

            # dispatch.py:166 auto-sets enable_gqa=True whenever k/v heads
            # differ from q heads, and torch SDPA's enable_gqa path is far
            # slower than pre-expanding K/V (measured ~9x on this shape).
            # FlashAttention broadcasts GQA natively and is not affected, so
            # only pre-expand when the resolved backend is actually native.
            # ``key_states``/``value_states`` themselves are left untouched --
            # ``return_kv`` below must still return the un-expanded, per-kv-head
            # tensors the four-phase boundary expects.
            resolved = resolve_backend(backend, mode, query_states, key_states, None, layout="BHSD")
            dispatch_key, dispatch_value = key_states, value_states
            if resolved == "native" and key_states.shape[1] != query_states.shape[1]:
                dispatch_key = repeat_kv(key_states, self.num_key_value_groups)
                dispatch_value = repeat_kv(value_states, self.num_key_value_groups)

            attn_output = dispatch_attention(
                query_states,
                dispatch_key,
                dispatch_value,
                attn_mask=None,
                dropout_p=0.0 if not self.training else self.attention_dropout,
                is_causal=True,
                scale=self.scaling,
                backend=backend,
                mode=mode,
                layout="BHSD",
            )
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_weights = None
        else:
            attention_interface: Callable = eager_attention_forward
            if self.config._attn_implementation != "eager":
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,  # diff with Llama
                **kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        if return_kv:
            return attn_output, attn_weights, key_states, value_states
        return attn_output, attn_weights

    # def forward_gen(
    #     self,
    #     hidden_states: torch.Tensor,
    #     indexes: Optional[torch.LongTensor],
    #     attention_mask: Optional[torch.Tensor],
    #     past_key_values: Optional[Cache] = None,
    #     cache_position: Optional[torch.LongTensor] = None,
    #     **kwargs: Unpack[FlashAttentionKwargs],
    # ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    #     assert self.config._attn_implementation == "eager"
    #     input_shape = hidden_states.shape[:-1]
    #     hidden_shape = (*input_shape, -1, self.head_dim)

    #     query_states = self.q_proj_mot_gen(hidden_states).view(hidden_shape)
    #     query_states_t, query_states_hw = query_states.chunk(2, dim=-1)
    #     query_states_t = self.q_norm_mot_gen(query_states_t).transpose(1, 2)
    #     query_states_hw = self.q_norm_hw_mot_gen(query_states_hw).transpose(1, 2)
    #     query_states_h, query_states_w = query_states_hw.chunk(2, dim=-1)

    #     key_states = self.k_proj_mot_gen(hidden_states).view(hidden_shape)
    #     key_states_t, key_states_hw = key_states.chunk(2, dim=-1)
    #     key_states_t = self.k_norm_mot_gen(key_states_t).transpose(1, 2)
    #     key_states_hw = self.k_norm_hw_mot_gen(key_states_hw).transpose(1, 2)
    #     key_states_h, key_states_w = key_states_hw.chunk(2, dim=-1)

    #     value_states = self.v_proj_mot_gen(hidden_states).view(hidden_shape).transpose(1, 2)

    #     cos_t, sin_t = self.rotary_emb(hidden_states, indexes[0].unsqueeze(0))
    #     query_states_t, key_states_t = apply_rotary_pos_emb(query_states_t, key_states_t, cos_t, sin_t)

    #     cos_h, sin_h = self.rotary_emb_hw(hidden_states, indexes[1].unsqueeze(0))
    #     query_states_h, key_states_h = apply_rotary_pos_emb(query_states_h, key_states_h, cos_h, sin_h)

    #     cos_w, sin_w = self.rotary_emb_hw(hidden_states, indexes[2].unsqueeze(0))
    #     query_states_w, key_states_w = apply_rotary_pos_emb(query_states_w, key_states_w, cos_w, sin_w)

    #     query_states = torch.cat([query_states_t, query_states_h, query_states_w], dim=-1)
    #     key_states = torch.cat([key_states_t, key_states_h, key_states_w], dim=-1)


    #     if past_key_values is not None:
    #         # sin and cos are specific to RoPE models; cache_position needed for the static cache
    #         # cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
    #         # key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
    #         update_cache = kwargs.get("update_cache", True)
    #         if update_cache:
    #             key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs=None)
    #         else:
    #             # only use the past key values but do not append the current one
    #             layer = past_key_values.layers[self.layer_idx]
    #             past_k, past_v = layer.keys, layer.values

    #             if past_k is not None:
    #                 key_states   = torch.cat([past_k, key_states], dim=2)   # concat on seq_len
    #                 value_states = torch.cat([past_v, value_states], dim=2)

    #     attention_interface: Callable = eager_attention_forward
    #     if self.config._attn_implementation != "eager":
    #         attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    #     attn_output, attn_weights = attention_interface(
    #         self,
    #         query_states,
    #         key_states,
    #         value_states,
    #         attention_mask,
    #         dropout=0.0 if not self.training else self.attention_dropout,
    #         scaling=self.scaling,
    #         sliding_window=self.sliding_window,  # diff with Llama
    #         **kwargs,
    #     )

    #     attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    #     attn_output = self.o_proj_mot_gen(attn_output)
    #     return attn_output, attn_weights

    def forward_gen(
        self,
        hidden_states: torch.Tensor,
        indexes: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        packed_gen: Optional[PackedGenPlan] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # SushiUI addition: ``packed_gen`` -- a batch of images packed along the
        # sequence axis against a packed prefix (training only; see PackedGenPlan).
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # -----------------------------
        # Build q / k / v for current tokens
        # Internal layout before flash:
        #   q/k/v: [B, H, S, D]
        # Flash layout:
        #   q/k/v: [B, S, H, D]
        # -----------------------------
        query_states = self.q_proj_mot_gen(hidden_states).view(hidden_shape)
        query_states_t, query_states_hw = query_states.chunk(2, dim=-1)
        query_states_t = self.q_norm_mot_gen(query_states_t).transpose(1, 2)   # [B,H,S,D/2]
        query_states_hw = self.q_norm_hw_mot_gen(query_states_hw).transpose(1, 2)
        query_states_h, query_states_w = query_states_hw.chunk(2, dim=-1)

        key_states = self.k_proj_mot_gen(hidden_states).view(hidden_shape)
        key_states_t, key_states_hw = key_states.chunk(2, dim=-1)
        key_states_t = self.k_norm_mot_gen(key_states_t).transpose(1, 2)       # [B,H,S,D/2]
        key_states_hw = self.k_norm_hw_mot_gen(key_states_hw).transpose(1, 2)
        key_states_h, key_states_w = key_states_hw.chunk(2, dim=-1)

        value_states = self.v_proj_mot_gen(hidden_states).view(hidden_shape).transpose(1, 2)  # [B,H,S,D]

        # RoPE
        cos_t, sin_t = self.rotary_emb(hidden_states, indexes[0].unsqueeze(0))
        query_states_t, key_states_t = apply_rotary_pos_emb(query_states_t, key_states_t, cos_t, sin_t)

        cos_h, sin_h = self.rotary_emb_hw(hidden_states, indexes[1].unsqueeze(0))
        query_states_h, key_states_h = apply_rotary_pos_emb(query_states_h, key_states_h, cos_h, sin_h)

        cos_w, sin_w = self.rotary_emb_hw(hidden_states, indexes[2].unsqueeze(0))
        query_states_w, key_states_w = apply_rotary_pos_emb(query_states_w, key_states_w, cos_w, sin_w)

        # concat along head_dim
        # query/key current layout: [B, H, S, D]
        query_states = torch.cat([query_states_t, query_states_h, query_states_w], dim=-1)
        key_states = torch.cat([key_states_t, key_states_h, key_states_w], dim=-1)

        update_cache = kwargs.get("update_cache", True)

        if packed_gen is not None:
            if self._negative_attention is not None:
                raise RuntimeError("SenseNova negative attention routing is not implemented for packed generation")
            if self._style_ctx is not None:
                raise RuntimeError(
                    "SenseNova reference-style KV injection is not implemented for the "
                    "packed (batched training) generation path"
                )
            if attention_mask is not None or update_cache or past_key_values is None:
                raise RuntimeError(
                    "SenseNova packed generation attention takes a prefix cache read "
                    "through update_cache=False and no dense mask"
                )
            if query_states.shape[0] != 1:
                raise RuntimeError("SenseNova packed generation attention expects batch dim 1")
            layer = past_key_values.layers[self.layer_idx]
            past_k, past_v = layer.keys, layer.values  # [1, H_kv, prefix_total, D]
            if past_k is None or past_k.shape[0] != 1 or past_k.shape[2] != packed_gen.prefix.total:
                raise RuntimeError(
                    "SenseNova packed generation attention: the prefix cache does not "
                    f"match the plan (cache {None if past_k is None else tuple(past_k.shape)}, "
                    f"plan total {packed_gen.prefix.total})"
                )
            from core.attention import dispatch_attention_varlen

            q = query_states[0].transpose(0, 1)  # [B*S, H, D]
            k_all = torch.cat([past_k[0].transpose(0, 1), key_states[0].transpose(0, 1)], dim=0)
            v_all = torch.cat([past_v[0].transpose(0, 1), value_states[0].transpose(0, 1)], dim=0)
            k_all = k_all.index_select(0, packed_gen.k_order)
            v_all = v_all.index_select(0, packed_gen.k_order)
            attn_output = dispatch_attention_varlen(
                q, k_all, v_all,
                packed_gen.cu_seqlens_q, packed_gen.cu_seqlens_k,
                packed_gen.max_seqlen_q, packed_gen.max_seqlen_k,
                dropout_p=0.0 if not self.training else self.attention_dropout,
                is_causal=False,
                scale=self.scaling,
                backend=getattr(self, "_attn_backend", "native"),
                mode=getattr(self, "_attn_mode", AttentionMode.INFERENCE),
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj_mot_gen(attn_output), None

        # ------------------------------------------------------------------
        # Flash path:
        # Only use when there is no explicit dense mask.
        # This is exactly the t2i denoising use case:
        #   current image tokens attend to [prefix + current image tokens]
        #   fully bidirectional inside current block => causal=False
        # ------------------------------------------------------------------
        if attention_mask is None:
            # Convert current q/k/v to flash layout [B, S, H, D]
            q = query_states.transpose(1, 2).contiguous()
            k_cur = key_states.transpose(1, 2).contiguous()
            v_cur = value_states.transpose(1, 2).contiguous()

            # Reference-style capture. Must run HERE: post qk-RMSNorm (which is
            # scale-invariant, so pre-norm AdaIN would be erased) and post-RoPE
            # (pre-RoPE would desync the reference's positions from the target's).
            # 3-tuple ``(q, k, v)`` is the arity ``collect_block_refs`` unpacks.
            ctx = self._style_ctx
            if ctx is not None and ctx.mode == "capture" and ctx.active_for_block(self.layer_idx):
                ctx.store[self.layer_idx] = (
                    q.detach().clone(),
                    k_cur.detach().clone(),
                    v_cur.detach().clone(),
                )

            if past_key_values is not None:
                if update_cache:
                    # Rare path, keep compatibility.
                    # past_key_values.update expects [B,H,S,D]
                    key_states, value_states = past_key_values.update(
                        key_states, value_states, self.layer_idx, cache_kwargs=None
                    )
                    k = key_states.transpose(1, 2).contiguous()
                    v = value_states.transpose(1, 2).contiguous()
                else:
                    # Optimized path: preallocated flash_k_cache/flash_v_cache,
                    # or the streaming ring when attached (see file header).
                    streamer = getattr(past_key_values, "_kv_cache_streamer", None)
                    cur_len = k_cur.shape[1]
                    if streamer is not None:
                        branch = getattr(past_key_values, "_kv_cache_streamer_branch", None)
                        k_cache, v_cache, prefix_len = streamer.acquire(self.layer_idx, branch=branch)

                        k_cache[:, prefix_len:prefix_len + cur_len].copy_(k_cur)
                        v_cache[:, prefix_len:prefix_len + cur_len].copy_(v_cur)

                        k = k_cache[:, :prefix_len + cur_len]
                        v = v_cache[:, :prefix_len + cur_len]
                    else:
                        layer = past_key_values.layers[self.layer_idx]

                        if (
                            hasattr(layer, "flash_k_cache")
                            and layer.flash_k_cache is not None
                            and hasattr(layer, "flash_v_cache")
                            and layer.flash_v_cache is not None
                        ):
                            prefix_len = layer.flash_prefix_len

                            # overwrite current segment in-place
                            layer.flash_k_cache[:, prefix_len:prefix_len + cur_len].copy_(k_cur)
                            layer.flash_v_cache[:, prefix_len:prefix_len + cur_len].copy_(v_cur)

                            k = layer.flash_k_cache[:, :prefix_len + cur_len]
                            v = layer.flash_v_cache[:, :prefix_len + cur_len]
                        else:
                            # fallback if user forgot to prepare flash cache
                            layer = past_key_values.layers[self.layer_idx]
                            past_k, past_v = layer.keys, layer.values

                            if past_k is not None:
                                past_k = past_k.transpose(1, 2).contiguous()
                                past_v = past_v.transpose(1, 2).contiguous()
                                k = torch.cat([past_k, k_cur], dim=1)
                                v = torch.cat([past_v, v_cur], dim=1)
                            else:
                                k = k_cur
                                v = v_cur
            else:
                k = k_cur
                v = v_cur
            # Prefix keys end here; style references are appended after the image keys.
            image_start = k.shape[1] - q.shape[1]

            # Reference-style inject. Unlike the sibling archs, ``q`` covers only
            # the current tokens while ``k``/``v`` cover ``prefix + current``, so
            # one ``img_start``/``img_end`` pair cannot serve both -- AdaIN is
            # applied here against each tensor's own slice (``q`` whole, ``k``'s
            # tail; never the prefix, which carries text semantics) and
            # ``inject_kv`` is then called with ``adain_strength=0`` purely to
            # concat. ``k``/``v`` may be views into the flash cache or streamer
            # ring: every reassignment below is a ``torch.cat``, so the reference
            # segment never lands in either buffer.
            ctx = self._style_ctx
            if ctx is not None and ctx.mode == "inject" and ctx.active_for_block(self.layer_idx):
                cur_len = q.shape[1]
                prefix_len = k.shape[1] - cur_len
                k_img = k[:, prefix_len:prefix_len + cur_len]
                target_v_img = v[:, prefix_len:prefix_len + cur_len]

                if ctx.refs is not None:
                    from core.inference.reference_style import cross_batch_adain_qk, inject_kv, inject_kv_multi

                    block_refs = ctx.collect_block_refs(self.layer_idx, target_v_img, k.device, k.dtype)
                    for _r in block_refs:
                        _assert_style_cur_len(_r[0], cur_len, self.layer_idx)
                    if block_refs:
                        if ctx.combine_mode == "common_concept":
                            # Averaging every ref's K/V/Q/strength/adain into ONE
                            # consensus ref reduces this exactly to the single-ref
                            # shape below, so no q/k-length-aware variant of
                            # inject_kv_multi's own common_concept branch is needed.
                            ref_k_mean = torch.stack([r[0] for r in block_refs], dim=0).mean(dim=0)
                            ref_v_mean = torch.stack([r[1] for r in block_refs], dim=0).mean(dim=0)
                            if all(r[2] is not None for r in block_refs):
                                ref_q_mean = torch.stack([r[2] for r in block_refs], dim=0).mean(dim=0)
                            else:
                                ref_q_mean = None
                            strength = sum(r[3] for r in block_refs) / len(block_refs)
                            adain_strength = sum(r[4] for r in block_refs) / len(block_refs)
                            freq_vec = block_refs[0][5]
                            if adain_strength > 0.0:
                                anchor_q = ref_q_mean if ref_q_mean is not None else ref_k_mean
                                q, k_img = cross_batch_adain_qk(q, k_img, anchor_q, ref_k_mean, adain_strength)
                                k = torch.cat([k[:, :prefix_len], k_img], dim=1)
                            k, v = inject_kv(
                                k, v, ref_k_mean, ref_v_mean, prefix_len, prefix_len + cur_len,
                                strength, freq_vec, 0.0, q=None,
                            )
                        elif ctx.combine_mode == "stack":
                            active = [r for r in block_refs if not (r[3] == 0.0 and r[4] <= 0.0)]
                            if active:
                                mean_ref_k = torch.stack([r[0] for r in active], dim=0).mean(dim=0)
                                if all(r[2] is not None for r in active):
                                    mean_ref_q = torch.stack([r[2] for r in active], dim=0).mean(dim=0)
                                else:
                                    mean_ref_q = None
                                max_adain = max(r[4] for r in active)
                                if max_adain > 0.0:
                                    anchor_q = mean_ref_q if mean_ref_q is not None else mean_ref_k
                                    q, k_img = cross_batch_adain_qk(q, k_img, anchor_q, mean_ref_k, max_adain)
                                    k = torch.cat([k[:, :prefix_len], k_img], dim=1)
                                zeroed_refs = [
                                    (rk, rv, rq, rs, 0.0, fv) for (rk, rv, rq, rs, _a, fv) in block_refs
                                ]
                                k, v = inject_kv_multi(
                                    k, v, None, prefix_len, prefix_len + cur_len, zeroed_refs, "stack",
                                )
                        else:
                            raise ValueError(f"Unknown combine_mode: {ctx.combine_mode!r}")
                else:
                    entry = ctx.store.get(self.layer_idx)
                    if entry is not None:
                        from core.inference.reference_style import cross_batch_adain_qk, inject_kv, make_ref_value

                        ref_q, ref_k, ref_v = entry
                        _assert_style_cur_len(ref_k, cur_len, self.layer_idx)
                        cfg = ctx.config
                        if cfg.ref_k_strength != 0.0 or cfg.adain_strength > 0.0:
                            # cfg.axes_dims/rope_layout are set by the sensenova
                            # pipeline backend, not this vendor module.
                            freq_vec = cfg.get_freq_scale_vector(
                                self.head_dim, ctx.progress, k.device, k.dtype
                            )
                            ref_v_final = make_ref_value(
                                target_v_img, ref_v, cfg.value_mode, cfg.value_adain_strength, cfg.ref_value_mix
                            )
                            if cfg.adain_strength > 0.0:
                                q, k_img = cross_batch_adain_qk(q, k_img, ref_q, ref_k, cfg.adain_strength)
                                k = torch.cat([k[:, :prefix_len], k_img], dim=1)
                            k, v = inject_kv(
                                k, v, ref_k, ref_v_final, prefix_len, prefix_len + cur_len,
                                cfg.ref_k_strength, freq_vec, 0.0, q=None,
                            )

            # sanity checks
            assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
            assert q.shape[0] == k.shape[0] == v.shape[0], (q.shape, k.shape, v.shape)
            assert k.shape[1] == v.shape[1], (k.shape, v.shape)
            assert k.shape[2] == v.shape[2], (k.shape, v.shape)
            assert q.shape[3] == k.shape[3] == v.shape[3], (q.shape, k.shape, v.shape)

            if self._negative_attention is not None:
                attn_output = self._negative_attention.image_output(self.layer_idx, q, k, v, image_start)
            else:
                attn_output = _flash_or_sdpa(
                    q,
                    k,
                    v,
                    dropout_p=0.0 if not self.training else self.attention_dropout,
                    softmax_scale=self.scaling,
                    causal=False,
                    attn_module=self,
                )  # [B, S_q, H_q, D]

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj_mot_gen(attn_output)
            return attn_output, None

        # ------------------------------------------------------------------
        # Original eager fallback path
        # ------------------------------------------------------------------
        # Style injection is wired only into the flash path above. Unreachable
        # today (the denoise loop always passes {"full_attention": None}, so
        # attention_mask is None per layer); raise rather than let a future
        # caller silently lose the effect here.
        if self._negative_attention is not None:
            raise RuntimeError("SenseNova negative attention routing requires the mask-free flash path")
        ctx = self._style_ctx
        if ctx is not None and ctx.active_for_block(self.layer_idx):
            raise RuntimeError(
                "SenseNova reference-style KV injection is only implemented for the flash "
                "self-attention path (attention_mask is None). This forward_gen call reached "
                "the eager fallback path with attention_mask set while a style context is "
                "active, which would silently drop the injection."
            )

        if past_key_values is not None:
            if update_cache:
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, cache_kwargs=None
                )
            else:
                layer = past_key_values.layers[self.layer_idx]
                past_k, past_v = layer.keys, layer.values
                if past_k is not None:
                    key_states = torch.cat([past_k, key_states], dim=2)
                    value_states = torch.cat([past_v, value_states], dim=2)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj_mot_gen(attn_output)
        return attn_output, attn_weights

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        image_gen_indicators: torch.Tensor,
        exist_non_image_gen_tokens: bool,
        exist_image_gen_tokens: bool,
        indexes: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        *,
        return_kv: bool = False,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if exist_non_image_gen_tokens and not exist_image_gen_tokens:
            return self.forward_und(
                hidden_states, indexes, attention_mask, past_key_values, cache_position,
                return_kv=return_kv, **kwargs,
            )
        if return_kv:
            raise NotImplementedError(
                "return_kv is implemented for the understanding branch only; the "
                "generation branch reads an existing prefix instead of producing one."
            )
        if not exist_non_image_gen_tokens and exist_image_gen_tokens:
            return self.forward_gen(hidden_states, indexes, attention_mask, past_key_values, cache_position, **kwargs)

        # Mixed und/gen path: mirrors forward_und / forward_gen per token type.
        # (Fixed per issue #207: the time-dim qk-norm, the `.view(hidden_shape)` before
        # chunking, and the transpose on the time chunk were previously missing.)
        # Note: Remove this raise once fully tested.
        raise NotImplementedError(
            "The mixed und/gen forward path is not yet validated (issue #207): known "
            "issues are fixed, but it has no parity test and no production caller. "
            "Split the sequence at token-type boundaries and use forward_und / forward_gen."
        )

        assert self.config._attn_implementation == "eager"
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = hidden_states.new_zeros((*input_shape, self.config.num_attention_heads*self.head_dim))
        if exist_non_image_gen_tokens:
            query_states[~image_gen_indicators] = self.q_proj(hidden_states[~image_gen_indicators])
        if exist_image_gen_tokens:
            query_states[image_gen_indicators] = self.q_proj_mot_gen(hidden_states[image_gen_indicators])
        query_states = query_states.view(hidden_shape)  # [B, S, H, D]
        query_states_t, query_states_hw = query_states.chunk(2, dim=-1)

        _query_states_t = query_states_t.new_zeros(query_states_t.shape)
        if exist_non_image_gen_tokens:
            _query_states_t[~image_gen_indicators] = self.q_norm(query_states_t[~image_gen_indicators])
        if exist_image_gen_tokens:
            _query_states_t[image_gen_indicators] = self.q_norm_mot_gen(query_states_t[image_gen_indicators])
        query_states_t = _query_states_t.transpose(1, 2)  # [B, H, S, D/2]

        _query_states_hw = query_states_hw.new_zeros(query_states_hw.shape)
        if exist_non_image_gen_tokens:
            _query_states_hw[~image_gen_indicators] = self.q_norm_hw(query_states_hw[~image_gen_indicators])
        if exist_image_gen_tokens:
            _query_states_hw[image_gen_indicators] = self.q_norm_hw_mot_gen(query_states_hw[image_gen_indicators])
        query_states_hw = _query_states_hw.transpose(1, 2)
        query_states_h, query_states_w = query_states_hw.chunk(2, dim=-1)

        key_states = hidden_states.new_zeros((*input_shape, self.config.num_key_value_heads*self.head_dim))
        if exist_non_image_gen_tokens:
            key_states[~image_gen_indicators] = self.k_proj(hidden_states[~image_gen_indicators])
        if exist_image_gen_tokens:
            key_states[image_gen_indicators] = self.k_proj_mot_gen(hidden_states[image_gen_indicators])
        key_states = key_states.view(hidden_shape)  # [B, S, H_kv, D]
        key_states_t, key_states_hw = key_states.chunk(2, dim=-1)

        _key_states_t = key_states_t.new_zeros(key_states_t.shape)
        if exist_non_image_gen_tokens:
            _key_states_t[~image_gen_indicators] = self.k_norm(key_states_t[~image_gen_indicators])
        if exist_image_gen_tokens:
            _key_states_t[image_gen_indicators] = self.k_norm_mot_gen(key_states_t[image_gen_indicators])
        key_states_t = _key_states_t.transpose(1, 2)  # [B, H_kv, S, D/2]

        _key_states_hw = key_states_hw.new_zeros(key_states_hw.shape)
        if exist_non_image_gen_tokens:
            _key_states_hw[~image_gen_indicators] = self.k_norm_hw(key_states_hw[~image_gen_indicators])
        if exist_image_gen_tokens:
            _key_states_hw[image_gen_indicators] = self.k_norm_hw_mot_gen(key_states_hw[image_gen_indicators])
        key_states_hw = _key_states_hw.transpose(1, 2)
        key_states_h, key_states_w = key_states_hw.chunk(2, dim=-1)

        value_states = hidden_states.new_zeros((*input_shape, self.config.num_key_value_heads*self.head_dim))
        if exist_non_image_gen_tokens:
            value_states[~image_gen_indicators] = self.v_proj(hidden_states[~image_gen_indicators])
        if exist_image_gen_tokens:
            value_states[image_gen_indicators] = self.v_proj_mot_gen(hidden_states[image_gen_indicators])
        value_states = value_states.view(hidden_shape).transpose(1, 2)

        cos_t, sin_t = self.rotary_emb(hidden_states, indexes[0].unsqueeze(0))
        query_states_t, key_states_t = apply_rotary_pos_emb(query_states_t, key_states_t, cos_t, sin_t)

        cos_h, sin_h = self.rotary_emb_hw(hidden_states, indexes[1].unsqueeze(0))
        query_states_h, key_states_h = apply_rotary_pos_emb(query_states_h, key_states_h, cos_h, sin_h)

        cos_w, sin_w = self.rotary_emb_hw(hidden_states, indexes[2].unsqueeze(0))
        query_states_w, key_states_w = apply_rotary_pos_emb(query_states_w, key_states_w, cos_w, sin_w)

        query_states = torch.cat([query_states_t, query_states_h, query_states_w], dim=-1)
        key_states = torch.cat([key_states_t, key_states_h, key_states_w], dim=-1)


        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            # cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            # key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
            update_cache = kwargs.get("update_cache", True)
            if update_cache:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs=None)
            else:
                # only use the past key values but do not append the current one
                layer = past_key_values.layers[self.layer_idx]
                past_k, past_v = layer.keys, layer.values

                if past_k is not None:
                    key_states   = torch.cat([past_k, key_states], dim=2)   # concat on seq_len
                    value_states = torch.cat([past_v, value_states], dim=2)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,  # diff with Llama
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()

        _attn_output = attn_output.new_zeros((*input_shape, self.config.hidden_size))
        if exist_non_image_gen_tokens:
            _attn_output[~image_gen_indicators] = self.o_proj(attn_output[~image_gen_indicators])
        if exist_image_gen_tokens:
            _attn_output[image_gen_indicators] = self.o_proj_mot_gen(attn_output[image_gen_indicators])

        attn_output = _attn_output
        return attn_output, attn_weights


class Qwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3Attention(config=config, layer_idx=layer_idx)

        self.mlp = Qwen3MLP(config)
        self.mlp_mot_gen = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_mot_gen = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_mot_gen = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

    def forward_und(
        self,
        hidden_states: torch.Tensor,
        image_gen_indicators: torch.Tensor,
        exist_non_image_gen_tokens: bool,
        exist_image_gen_tokens: bool,
        indexes: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        *,
        return_kv: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        # SushiUI addition: see ``Qwen3Attention.forward_und``. Default-off.
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        attn = self.self_attn(
            hidden_states=hidden_states,
            image_gen_indicators=image_gen_indicators,
            exist_non_image_gen_tokens=exist_non_image_gen_tokens,
            exist_image_gen_tokens=exist_image_gen_tokens,
            indexes=indexes,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            return_kv=return_kv,
            **kwargs,
        )
        if return_kv:
            hidden_states, _, key_states, value_states = attn
        else:
            hidden_states, _ = attn
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        if return_kv:
            return hidden_states, key_states, value_states
        return hidden_states

    def forward_gen(
        self,
        hidden_states: torch.Tensor,
        image_gen_indicators: torch.Tensor,
        exist_non_image_gen_tokens: bool,
        exist_image_gen_tokens: bool,
        indexes: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm_mot_gen(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            image_gen_indicators=image_gen_indicators,
            exist_non_image_gen_tokens=exist_non_image_gen_tokens,
            exist_image_gen_tokens=exist_image_gen_tokens,
            indexes=indexes,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm_mot_gen(hidden_states)
        hidden_states = self.mlp_mot_gen(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        image_gen_indicators: torch.Tensor,
        exist_non_image_gen_tokens: bool,
        exist_image_gen_tokens: bool,
        indexes: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        *,
        return_kv: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if exist_non_image_gen_tokens and not exist_image_gen_tokens:
            return self.forward_und(hidden_states, image_gen_indicators, exist_non_image_gen_tokens, exist_image_gen_tokens, indexes, attention_mask, position_ids, past_key_values, use_cache, cache_position, return_kv=return_kv, **kwargs)
        if return_kv:
            raise NotImplementedError(
                "return_kv is implemented for the understanding branch only."
            )
        if not exist_non_image_gen_tokens and exist_image_gen_tokens:
            return self.forward_gen(hidden_states, image_gen_indicators, exist_non_image_gen_tokens, exist_image_gen_tokens, indexes, attention_mask, position_ids, past_key_values, use_cache, cache_position, **kwargs)

        # Mixed und/gen path — see the NOTE in Qwen3Attention.forward for caveats.
        raise NotImplementedError(
            "Mixed und/gen decoder-layer forward is not yet validated (issue #207). "
            "Split the sequence at token-type boundaries and use forward_und / forward_gen."
        )

        residual = hidden_states

        _hidden_states = hidden_states.new_zeros(hidden_states.shape)
        if exist_non_image_gen_tokens:
            _hidden_states[~image_gen_indicators] = self.input_layernorm(hidden_states[~image_gen_indicators])
        if exist_image_gen_tokens:
            _hidden_states[image_gen_indicators] = self.input_layernorm_mot_gen(hidden_states[image_gen_indicators])
        hidden_states = _hidden_states

        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            image_gen_indicators=image_gen_indicators,
            exist_non_image_gen_tokens=exist_non_image_gen_tokens,
            exist_image_gen_tokens=exist_image_gen_tokens,
            indexes=indexes,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states

        _hidden_states = hidden_states.new_zeros(hidden_states.shape)
        if exist_non_image_gen_tokens:
            _hidden_states[~image_gen_indicators] = self.mlp(self.post_attention_layernorm(hidden_states[~image_gen_indicators]))

        if exist_image_gen_tokens:
            _hidden_states[image_gen_indicators] = self.mlp_mot_gen(self.post_attention_layernorm_mot_gen(hidden_states[image_gen_indicators]))

        hidden_states = _hidden_states
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3PreTrainedModel(PreTrainedModel):
    config: Qwen3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3DecoderLayer,
        "attentions": Qwen3Attention,
    }


class Qwen3Model(Qwen3PreTrainedModel):
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_mot_gen = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types
        self.current_index = -1

        # Initialize weights and apply final processing
        self.post_init()

    @model_input_compat
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        image_gen_indicators: Optional[torch.Tensor] = None,
        indexes: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        capture_layers: Optional[tuple[int, ...]] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        
        # assert position_ids is not None
        # assert cache_position is not None
        # assert past_key_values is not None 

        if image_gen_indicators is None:
            exist_non_image_gen_tokens = True
            exist_image_gen_tokens = False
        else:
            # Normalize once before the decoder loop. Leaving these as CUDA
            # scalar tensors makes every layer's Python branch read them back
            # to the host, serializing the compute stream and defeating weight
            # prefetch overlap.
            exist_non_image_gen_tokens = bool((~image_gen_indicators).any().item())
            exist_image_gen_tokens = bool(image_gen_indicators.any().item())
        
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            if input_ids is not None:
                mask_kwargs = causal_mask_kwargs(
                    create_causal_mask,
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                )
                # Create the masks
                causal_mask_mapping = {
                    "full_attention": create_causal_mask(**mask_kwargs),
                }
                self.current_index += 1
                indexes = torch.LongTensor([[self.current_index], [0], [0]]).to(input_ids.device)
            else:
                causal_mask_mapping = {
                    "full_attention": create_block_causal_mask(indexes[0]),
                }
                self.current_index = indexes[0].max()
        else:
            self.current_index = indexes[0].max()
            # raise NotImplementedError('not isinstance(causal_mask_mapping := attention_mask, dict)')

            # The sliding window alternating layers are not always activated depending on the config
            # if self.has_sliding_layers:
            #     causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        capture = frozenset(int(index) for index in (capture_layers or ()))
        invalid = sorted(index for index in capture if index < 0 or index >= len(self.layers))
        if invalid:
            raise ValueError(f"capture_layers contains out-of-range layer(s): {invalid}")
        selected_kv = {}
        selected_hidden = []

        rewired = getattr(self, "_residual_unet_spec", None) is not None and exist_image_gen_tokens
        if rewired:
            from ..residual_unet import run_rewired_generation
            if exist_non_image_gen_tokens or capture or kwargs.get("update_cache", True):
                raise ValueError("SenseNova residual generation requires image-only immutable-cache execution")
            if set(causal_mask_mapping) != {"full_attention"}:
                raise ValueError("SenseNova residual generation requires native full attention")
            hidden_states = run_rewired_generation(self, hidden_states, indexes, past_key_values,
                attention_mask=causal_mask_mapping["full_attention"],
                checkpoint_layers=self.training and self.gradient_checkpointing,
                packed_gen=kwargs.get("packed_gen"))
        else:
            for layer_index, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
                layer_output = decoder_layer(
                    hidden_states,
                    image_gen_indicators=image_gen_indicators,
                    exist_non_image_gen_tokens=exist_non_image_gen_tokens,
                    exist_image_gen_tokens=exist_image_gen_tokens,
                    indexes=indexes,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    return_kv=layer_index in capture,
                    **kwargs,
                )
                if layer_index in capture:
                    hidden_states, key_states, value_states = layer_output
                    selected_kv[layer_index] = (key_states, value_states)
                    selected_hidden.append(hidden_states)
                else:
                    hidden_states = layer_output
        if not exist_image_gen_tokens:
            hidden_states = self.norm(hidden_states)
        elif not exist_non_image_gen_tokens:
            hidden_states = self.norm_mot_gen(hidden_states)
        else:
            _hidden_states = hidden_states.new_zeros(hidden_states.shape)
            _hidden_states[~image_gen_indicators] = self.norm(hidden_states[~image_gen_indicators])
            _hidden_states[image_gen_indicators] = self.norm_mot_gen(hidden_states[image_gen_indicators])
            hidden_states = _hidden_states
        return SenseNovaBaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=tuple(selected_hidden) if capture else None,
            selected_kv=selected_kv if capture else None,
        )


class Qwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = tied_weights_keys("lm_head.weight", "model.embed_tokens.weight")
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        indexes: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen3ForCausalLM

        >>> model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-8B")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""

        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            indexes=indexes,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3PreTrainedModel):
    pass


class Qwen3ForTokenClassification(GenericForTokenClassification, Qwen3PreTrainedModel):
    pass


class Qwen3ForQuestionAnswering(GenericForQuestionAnswering, Qwen3PreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


__all__ = [
    "Qwen3ForCausalLM",
    "Qwen3ForQuestionAnswering",
    "Qwen3PreTrainedModel",
    "Qwen3Model",
    "Qwen3ForSequenceClassification",
    "Qwen3ForTokenClassification",
]
