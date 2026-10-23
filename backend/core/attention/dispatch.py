"""
The unified attention conduit.

``dispatch_attention`` is the ONE backend-agnostic entry point used by every
architecture that routes attention through this module. It:

    1. Normalizes the backend string (``normal``/``none``/``sdpa``/``None`` ->
       ``native``; unknown -> native+warn; ``sla`` passthrough).
    2. Short-circuits non-fungible passthrough backends (``sla``) at the TOP,
       before registry resolution (R2).
    3. Resolves capability guards (MODE / mask / head_dim / GQA), downgrading to
       native with a one-time reason log where required.
    4. Transposes BHSD<->BSHD at the boundary so every architecture feeds its
       native tensors while the kernels see ONE canonical layout.
    5. Auto-enables GQA on the native path when ``H_kv != H`` (R3).
    6. Dispatches to the selected backend fn, falling back to native if the
       kernel fails (returns ``None``). A model never sees a raised kernel
       error or a wrong-shape output.

Canonical layout: BSHD == ``[batch, seq_len, num_heads, head_dim]`` -- what
FlashAttention / SageAttention want natively. Architectures holding
``[B, H, S, D]`` pass ``layout="BHSD"`` and the conduit transposes for them.
"""

from typing import Optional

import torch

from .config import (
    _PASSTHROUGH,
    normalize_backend,
    resolve_backend,
    to_diffusers_backend,  # noqa: F401 - re-exported for callers via __init__
)
from .contracts import (
    AttentionFallbackPolicy,
    AttentionMode,
    resolve_fallback_policy,
    validate_dense_qkv,
    validate_varlen_qkv,
)
from .observed import note_backend
from .registry import BACKENDS

# One-time dedup for the "which backend is actually running" info log.
_backend_used_logged = set()


def _repeat_kv_bshd(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand kv heads on the canonical BSHD layout ([B, S, H_kv, D], heads at
    dim 2) so the native path never calls SDPA's own ``enable_gqa`` broadcast.

    Equivalent to ``torch.repeat_interleave(x, dim=2, repeats=n_rep)`` -- the
    same grouping convention ``F.scaled_dot_product_attention(enable_gqa=True)``
    applies internally (each kv head is shared by ``n_rep`` consecutive query
    heads), so the result is numerically identical.
    """
    if n_rep == 1:
        return x
    b, s, h_kv, d = x.shape
    x = x[:, :, :, None, :].expand(b, s, h_kv, n_rep, d)
    return x.reshape(b, s, h_kv * n_rep, d)


def _log_backend_used(backend: str, fell_back_from: Optional[str] = None) -> None:
    """Log the effective backend once per (backend, origin) pair."""
    dedup_key = f"{backend}<-{fell_back_from}"
    if dedup_key in _backend_used_logged:
        return
    _backend_used_logged.add(dedup_key)
    if fell_back_from is not None and fell_back_from != backend:
        print(f"[Attention] using {backend.upper()} backend (fallback from {fell_back_from.upper()})")
    else:
        print(f"[Attention] using {backend.upper()} backend")


def _dispatch_passthrough(
    backend: str,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    layout: str,
    enable_gqa: bool,
    mode: AttentionMode,
    fallback_policy: AttentionFallbackPolicy,
) -> torch.Tensor:
    """Handle a non-fungible passthrough backend (currently only ``sla``).

    SLA (Sparse-Linear Attention) is a separate, non-fungible backend owned by
    the Z-Image SLA subsystem. When an SLA model is loaded, its attention
    modules run their OWN forward (with the extra ``proj_l`` projection); such a
    model never actually reaches this conduit with ``backend='sla'``.

    This branch exists so that (a) ``normalize_backend`` can preserve the
    ``'sla'`` string verbatim without clobbering it to native, and (b) if the
    string ever does reach the conduit in a build WITHOUT an SLA kernel present
    (as in this branch), we degrade gracefully to native math rather than
    warning "unknown backend" or crashing. A real SLA kernel plugs in HERE.
    """
    _log_backend_used(backend)
    # Reserved SLA hook. No SLA kernel is present in this build, so fall back to
    # native math (same result the legacy shim produced for an unrecognized
    # backend), keeping the input layout intact.
    return dispatch_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        backend="native",
        mode=mode,
        layout=layout,
        enable_gqa=enable_gqa,
        fallback_policy=fallback_policy,
    )


def dispatch_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    backend: Optional[str] = None,
    mode: AttentionMode = AttentionMode.INFERENCE,
    layout: str = "BSHD",
    enable_gqa: bool = False,
    fallback_policy: Optional[AttentionFallbackPolicy | str] = None,
    sparse_site: Optional[str] = None,
    sparse_exact: tuple[int, int] = (0, 0),
    sparse_layer: Optional[int] = None,
) -> torch.Tensor:
    """Backend-agnostic attention dispatch.

    Args:
        query: ``[B, S_q, H, D]`` (BSHD) or ``[B, H, S_q, D]`` (BHSD, see ``layout``).
        key:   ``[B, S_k, H_kv, D]`` (BSHD) or ``[B, H_kv, S_k, D]`` (BHSD).
        value: same layout/shape as ``key``.
        attn_mask: Optional mask in SDPA score space (bool or additive float).
        dropout_p: Attention dropout probability.
        is_causal: Apply causal masking.
        scale: Softmax scale; ``None`` uses ``1/sqrt(head_dim)``.
        backend: "native"|"flash"|"sage" (aliases "normal"/"none"/"sdpa"/None
            -> native); "sla" passes through.
        mode: ``AttentionMode.INFERENCE`` or ``AttentionMode.TRAINING`` (gates
            inference-only backends).
        layout: "BSHD" (canonical) or "BHSD" (transposed at the boundary).
        enable_gqa: Force GQA on the native path (auto-enabled when H_kv != H).
        fallback_policy: Runtime kernel-failure policy. Defaults to ``error``
            in training and ``warn`` in inference.

    Returns:
        Attention output in the SAME layout as the inputs.
    """
    if query.device.type in ("cuda", "cpu") and torch.is_autocast_enabled(query.device.type):
        # Like SDPA under autocast: element-wise ops with FP32 parameters (norms)
        # promote q/k to FP32 while projections stay in the autocast dtype.
        compute = torch.get_autocast_dtype(query.device.type)
        query, key, value = (t if t.dtype == compute or t.dtype not in (torch.float16, torch.bfloat16, torch.float32) else t.to(compute)
                             for t in (query, key, value))
    validate_dense_qkv(
        query, key, value, layout=layout, attn_mask=attn_mask, is_causal=is_causal
    )
    fallback_policy = resolve_fallback_policy(fallback_policy, mode)
    backend = normalize_backend(backend)

    # R2: short-circuit non-fungible passthrough backends BEFORE registry
    # resolution so a required backend (sla) is never rewritten to native.
    if backend in _PASSTHROUGH:
        return _dispatch_passthrough(
            backend, query, key, value, attn_mask, dropout_p, is_causal, scale,
            layout, enable_gqa, mode, fallback_policy
        )

    resolved = resolve_backend(
        backend, mode, query, key, attn_mask, layout, dropout_p=dropout_p
    )

    # Boundary transpose: BHSD -> canonical BSHD for the kernels.
    if layout == "BHSD":
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
    else:
        q, k, v = query, key, value

    from .sparse import try_sparse
    sparse = try_sparse(q, k, v, site=sparse_site, exact=sparse_exact, layer=sparse_layer,
        backend=backend, mode=mode, mask=attn_mask, causal=is_causal, dropout=dropout_p, scale=scale)
    if sparse is not None:
        return sparse.transpose(1, 2) if layout == "BHSD" else sparse

    # R3: auto-enable GQA on the native path when q/kv head counts differ.
    # Computed on the canonical BSHD view (heads at dim 2). FlashAttention
    # broadcasts GQA natively and ignores this flag.
    gqa = enable_gqa or (k.shape[2] != q.shape[2])

    # SDPA's own enable_gqa broadcast is far slower than pre-expanding K/V
    # (measured ~9x on a 32q/8kv, head_dim 128 shape -- see
    # backend/core/models/sensenova/vendor/modeling_qwen3.py). Only the native
    # kernel pays for enable_gqa, so only pre-expand there; flash/sage already
    # broadcast GQA natively or are downgraded to native beforehand.
    dispatch_k, dispatch_v = k, v
    if resolved == "native" and gqa and k.shape[2] != q.shape[2]:
        n_rep = q.shape[2] // k.shape[2]
        dispatch_k = _repeat_kv_bshd(k, n_rep)
        dispatch_v = _repeat_kv_bshd(v, n_rep)
        gqa = False

    out = BACKENDS[resolved].fn(
        q,
        dispatch_k,
        dispatch_v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=gqa,
    )

    if out is None and resolved != "native" and fallback_policy == AttentionFallbackPolicy.ERROR:
        raise RuntimeError(
            f"[Attention] {resolved} kernel failed and fallback_policy='error'; see prior error log"
        )
    if out is None and resolved != "native":
        # Interactive inference remains available when an optional kernel fails.
        _log_backend_used("native", fell_back_from=resolved)
        note_backend("native")
        out = BACKENDS["native"].fn(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=gqa,
        )
    elif out is not None:
        _log_backend_used(resolved)
        # Record the backend that actually produced this call's output, so the
        # generation's row can name what RAN rather than what was requested.
        note_backend(resolved)

    if out is None:
        # Native is the terminal fallback; if it also failed, surface the error
        # rather than returning a wrong-shape/None tensor to the model.
        raise RuntimeError("[Attention] native SDPA failed; see prior error log")

    # Boundary transpose back to the caller's layout.
    if layout == "BHSD":
        out = out.transpose(1, 2).contiguous()

    return out


def dispatch_attention_varlen(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    backend: Optional[str] = None,
    mode: AttentionMode = AttentionMode.INFERENCE,
    fallback_policy: Optional[AttentionFallbackPolicy | str] = None,
) -> torch.Tensor:
    """Variable-length (packed) attention over ``[total, H, D]`` tensors.

    Segment ``i`` of the queries (``cu_seqlens_q[i]:cu_seqlens_q[i+1]``) attends
    only to segment ``i`` of the keys/values. Segments may have different key
    lengths; nothing is padded. ``is_causal`` applies within a segment, with the
    query's last row aligned to the key's last column (FlashAttention's
    bottom-right convention), which reduces to plain causal when the two lengths
    are equal.

    Each backend advertises its packed kernel in the registry. Unsupported
    backends resolve to the exact native per-segment reference implementation.
    """
    validate_varlen_qkv(
        query, key, value, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
    )
    fallback_policy = resolve_fallback_policy(fallback_policy, mode)
    backend = normalize_backend(backend)
    if backend in _PASSTHROUGH:
        raise ValueError(f"varlen attention is not implemented for the {backend!r} backend")
    resolved = resolve_backend(
        backend,
        mode,
        query,
        key,
        None,
        "BSHD",
        dropout_p=dropout_p,
        varlen=True,
    )
    varlen_fn = BACKENDS[resolved].varlen_fn
    if varlen_fn is None:  # registry invariant; native must always be available
        raise RuntimeError(f"[Attention] resolved backend {resolved!r} has no varlen kernel")
    out = varlen_fn(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
    )
    if out is None and resolved != "native" and fallback_policy == AttentionFallbackPolicy.ERROR:
        raise RuntimeError(
            f"[Attention] {resolved} varlen kernel failed and fallback_policy='error'"
        )
    if out is None and resolved != "native":
        _log_backend_used("native", fell_back_from=resolved)
        resolved = "native"
        out = BACKENDS["native"].varlen_fn(
            query,
            key,
            value,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )
    if out is None:
        raise RuntimeError("[Attention] native varlen SDPA failed; see prior error log")
    _log_backend_used(resolved)
    note_backend(resolved)
    return out
