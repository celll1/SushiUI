"""Negative prompt as null-centered attention subtraction (``negative_attention_routing``).

With routing on, the Negative Prompt leaves CFG's unconditional branch (which then
uses the empty prompt) and acts inside every attention where image queries read
the text context:

    z = z_pos - clamp_norm(alpha * (z_neg - z_null), cap * ||z_pos||)

z_pos / z_neg / z_null are the outputs of the SAME image queries against the
positive, negative and empty-prompt contexts. Subtracting (z_neg - z_null) rather
than z_neg cancels the component every context shares, so only what the negative
text adds over an empty prompt is removed. The per-token cap bounds the
subtraction by the positive output's own norm, which keeps a short positive prompt
(small ||z_pos||) from being inverted.

Architecture hooks only produce the three outputs and call
``null_centered_subtract``; ``NegativeAttention`` is the per-segment state they read.

Joint-attention models attend the image queries over ``[context ; image]`` keys in
one softmax. The image keys are shared by the three contexts, so
``joint_routed_output`` attends them once and merges each context's keys in
through the softmax log-sum-exp; the result equals three full attentions.
"""

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

ALPHA_PER_SCALE = 0.5
DELTA_CAP = 0.9
_FUSED_FAILED = False


def routing_enabled(params) -> bool:
    from api.param_defaults import GENERATION_DEFAULTS
    value = (params or {}).get("negative_attention_routing", GENERATION_DEFAULTS["negative_attention_routing"])
    if type(value) is not bool:
        raise ValueError("negative_attention_routing must be boolean")
    return value


def routing_alpha(params) -> float:
    from api.param_defaults import GENERATION_DEFAULTS
    scale = (params or {}).get("negative_attention_scale", GENERATION_DEFAULTS["negative_attention_scale"])
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
        raise ValueError(f"negative_attention_scale must be finite and >= 0 (got {scale!r})")
    return ALPHA_PER_SCALE * float(scale)


def routed_negative_prompt(params):
    """The Negative Prompt to subtract, or None when routing is off, its scale is 0 or the prompt is blank."""
    if not routing_enabled(params) or routing_alpha(params) == 0:
        return None
    prompt = params.get("negative_prompt") or ""
    return prompt if prompt.strip() else None


def null_centered_subtract(z_pos: torch.Tensor, z_neg: torch.Tensor, z_null: torch.Tensor,
                           alpha: float, cap: float = DELTA_CAP,
                           feature_dims: Sequence[int] = (-1,)) -> torch.Tensor:
    """``z_pos - clamp_norm(alpha * (z_neg - z_null), cap * ||z_pos||)``.

    The norm is per token over ``feature_dims`` (all heads); z_neg / z_null may
    broadcast over z_pos's batch. Returns z_pos's dtype.
    """
    zp = z_pos.float()
    delta = (z_neg.float() - z_null.float()).mul_(alpha)
    if cap > 0:
        dims = tuple(feature_dims)
        pos_norm = torch.linalg.vector_norm(zp, dim=dims, keepdim=True)
        delta_norm = torch.linalg.vector_norm(delta, dim=dims, keepdim=True)
        delta = delta * (cap * pos_norm / delta_norm.clamp_min(1e-6)).clamp_(max=1.0)
    return (zp - delta).to(z_pos.dtype)


def joint_routed_output(query, image_key, image_value, contexts, routing):
    """Routed output (query dtype) of BSHD ``query`` over ``[context keys ; image keys]``
    for ``contexts`` = (positive, negative, null), each ``(key, value, key_valid)``."""
    from core.attention.lse import attention_with_lse, merge_attention
    image = attention_with_lse(query, image_key, image_value)
    parts = [attention_with_lse(query, key, value, key_valid) for key, value, key_valid in contexts]
    global _FUSED_FAILED
    if query.is_cuda and not _FUSED_FAILED:
        try:
            from core.inference.negative_attention_triton import routed_combine
            return routed_combine(image, *parts, routing.alpha, routing.cap).to(query.dtype)
        except Exception as error:  # Triton import, compile or launch; the reference math below is equivalent.
            _FUSED_FAILED = True
            print(f"[NegativeAttention] fused kernel unavailable, using PyTorch merge: {error}")
    z_pos, z_neg, z_null = (merge_attention((image, part))[0] for part in parts)
    return routing.subtract(z_pos, z_neg, z_null, feature_dims=(-2, -1)).to(query.dtype)


@dataclass
class NegativeAttention:
    """Per-segment routing state: the negative / empty-prompt contexts in the
    architecture's own conditioning form, plus the strength."""

    negative: object
    null: object
    alpha: float
    negative_weights: Optional[torch.Tensor] = None
    cap: float = DELTA_CAP

    def subtract(self, z_pos, z_neg, z_null, feature_dims=(-1,)):
        return null_centered_subtract(z_pos, z_neg, z_null, self.alpha, self.cap, feature_dims)
