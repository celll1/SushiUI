"""SD1.5 / SDXL hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

The routed-negative and empty-prompt contexts are encoded on their own (not padded
to the CFG pair). Each ``attn2`` module projects their K/V on its first call of a
conditioning segment; the NegPip / NAG cross-attention processors then call
``subtract_cond_rows`` between attention and ``to_out``.
"""

import torch

from core.inference.negative_attention import NegativeAttention


def _identity(modules):
    from core.inference.fixed_kv_cache import module_identity
    try:
        return module_identity(modules)
    except (RuntimeError, ValueError):
        return None


class SDNegativeAttention:
    """Per-segment state shared by every ``attn2`` processor."""

    def __init__(self, alpha, negative, null, negative_weights=None):
        self.routing = NegativeAttention(negative, null, alpha, negative_weights)
        self._kv = {}

    def _projected(self, attn, dtype):
        key = _identity((attn.to_k, attn.to_v, attn.norm_encoder_hidden_states if attn.norm_cross else None))
        cached = self._kv.get(attn)
        if key is not None and cached is not None and cached[0] == key:
            return tuple(t.to(dtype) for t in cached[1])
        from core.inference.fixed_kv_cache import project_cross_kv
        from core.inference.nag_processor import _align_token_weights
        heads = []
        for context in (self.routing.negative, self.routing.null):
            k, v = project_cross_kv(attn, context)
            head_dim = k.shape[-1] // attn.heads
            heads += [t.view(t.shape[0], -1, attn.heads, head_dim).transpose(1, 2) for t in (k, v)]
        k_neg, v_neg, k_null, v_null = heads
        if self.routing.negative_weights is not None:
            w = _align_token_weights(self.routing.negative_weights, 1, v_neg.shape[2], v_neg.device, v_neg.dtype)
            v_neg = v_neg * w[:, None, :, None]
        kv = (k_neg, v_neg, k_null, v_null)
        if key is not None:
            self._kv[attn] = (key, kv)
        else:
            self._kv.pop(attn, None)
        return tuple(t.to(dtype) for t in kv)

    def subtract(self, attn, query, hidden_states, attend):
        """``query`` / ``hidden_states`` are BHSD cond rows; ``attend(q, k, v)`` is the processor's kernel."""
        k_neg, v_neg, k_null, v_null = (t.expand(query.shape[0], -1, -1, -1)
                                        for t in self._projected(attn, query.dtype))
        z_neg = attend(query, k_neg, v_neg)
        z_null = attend(query, k_null, v_null)
        return self.routing.subtract(hidden_states, z_neg, z_null, feature_dims=(1, 3))


def subtract_cond_rows(state, attn, query, hidden_states, encoder_hidden_states, positive_context, attend):
    """Apply the routing to the cond rows of a BHSD attention output in place.

    When ``encoder_hidden_states`` is the positive context (CFG off, or style's
    split cond pass), all rows are conditional. Otherwise a batched CFG call is
    ``[uncond..., cond...]`` and a batch-1 call is unconditional (untouched).
    """
    if state is None:
        return hidden_states
    batch = hidden_states.shape[0]
    if encoder_hidden_states is positive_context:
        start = 0
    elif batch == 1:
        return hidden_states
    else:
        start = batch // 2
    hidden_states[start:] = state.subtract(attn, query[start:], hidden_states[start:], attend)
    return hidden_states


def build_state(alpha, conditioning, device=None, dtype=None):
    """State for one ``SDConditioning`` segment, or None when it routes nothing."""
    if conditioning.routed is None:
        return None
    def move(tensor):
        return None if tensor is None else tensor.to(device=device, dtype=dtype)
    weights = (conditioning.weights or {}).get("routed")
    return SDNegativeAttention(alpha, move(conditioning.routed), move(conditioning.null), move(weights))
