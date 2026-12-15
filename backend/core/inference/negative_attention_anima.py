"""Anima hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

Every block's cross-attention gets two extra attentions of the same image queries:
against the routed negative context and against the empty-prompt context. Both
contexts are the model's own LLMAdapter output, computed once per conditioning
segment; their K/V are projected on a block's first call of the segment and
reused for every later step and partition tile. The interception point is the
patched cross-attention forward shared with NAG and NegPip.
"""

from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn

from core.inference.negative_attention import NegativeAttention


def _identity(modules):
    from core.inference.fixed_kv_cache import module_identity
    try:
        return module_identity(modules)
    except (RuntimeError, ValueError):
        return None


def _context(preprocess, embeds):
    return preprocess(
        embeds["prompt_embeds"], embeds["t5_input_ids"],
        target_attention_mask=embeds["t5_attn_mask"], source_attention_mask=embeds["source_mask"],
    )


class _SegmentState:
    def __init__(self, routing: NegativeAttention, negative_context, null_context):
        self.routing = routing
        self.contexts = (negative_context, null_context)
        self._kv = {}

    def _projected(self, module):
        key = _identity((module.k_proj, module.v_proj, module.k_norm, module.v_norm))
        cached = self._kv.get(module)
        if key is not None and cached is not None and cached[0] == key:
            return cached[1]
        k_neg, v_neg = module.project_context_kv(self.contexts[0])
        k_null, v_null = module.project_context_kv(self.contexts[1])
        if self.routing.negative_weights is not None:
            from core.inference.nag_anima import _apply_negpip_v
            v_neg = _apply_negpip_v(v_neg, self.routing.negative_weights)
        kv = (k_neg, v_neg, k_null, v_null)
        if key is not None:
            self._kv[module] = (key, kv)
        else:
            self._kv.pop(module, None)
        return kv

    def apply(self, module, q, z_pos, attn_params):
        from core.models.anima import anima_attention as _attn
        k_neg, v_neg, k_null, v_null = (t.to(q.dtype) for t in self._projected(module))
        if k_neg.shape[0] != q.shape[0]:
            k_neg, v_neg, k_null, v_null = (t.expand(q.shape[0], *t.shape[1:]) for t in (k_neg, v_neg, k_null, v_null))
        z_neg = _attn.attention([q, k_neg, v_neg], attn_params=attn_params)
        z_null = _attn.attention([q, k_null, v_null], attn_params=attn_params)
        return self.routing.subtract(z_pos, z_neg, z_null)


class AnimaNegativeAttentionWrapper(nn.Module):
    """Cond-pass driver that arms the routed-negative subtraction on every block's
    cross-attention around the wrapped forward. ``set_conditioning`` switches the
    segment (prompt schedules); ``armed()`` is shared with the partition driver."""

    def __init__(self, transformer, alpha: float, routed: Optional[dict], null: Optional[dict]):
        super().__init__()
        self.transformer = transformer
        self.alpha = alpha
        real = transformer
        while hasattr(real, "transformer") and not hasattr(real, "blocks"):
            real = real.transformer
        self._cross_attns = [block.cross_attn for block in real.blocks]
        self._preprocess = real._preprocess_text_embeds
        self._llm_adapter = getattr(real, "llm_adapter", None)
        from core.inference.nag_anima import install_cross_attention_patch
        self._patched = install_cross_attention_patch(self._cross_attns)
        self.set_conditioning(routed, null)

    def set_conditioning(self, routed: Optional[dict], null: Optional[dict]):
        """``routed`` is ``{"embeds", "weights"}`` for the segment's negative text
        (None: nothing to subtract); ``null`` is the empty-prompt embeds."""
        self.routing = None if routed is None else NegativeAttention(
            routed["embeds"], null, self.alpha, routed.get("weights"))
        self._state = None
        self._state_key = None

    def _segment_state(self):
        if self.routing is None:
            return None
        key = _identity((self._llm_adapter,)) if self._llm_adapter is not None else ()
        if key is not None and self._state is not None and self._state_key == key:
            return self._state
        state = _SegmentState(self.routing, _context(self._preprocess, self.routing.negative),
                              _context(self._preprocess, self.routing.null))
        if key is not None:
            self._state, self._state_key = state, key
        else:
            self._state = self._state_key = None
        return state

    @contextmanager
    def armed(self):
        state = self._segment_state()
        for ca in self._cross_attns:
            ca._negative_attention = state
        try:
            yield
        finally:
            for ca in self._cross_attns:
                ca._negative_attention = None

    def forward(self, *args, **kwargs):
        with self.armed():
            return self.transformer(*args, **kwargs)

    def restore(self):
        from core.inference.nag_anima import remove_cross_attention_patch
        remove_cross_attention_patch(self._patched)
        for ca in self._cross_attns:
            if hasattr(ca, "_negative_attention"):
                delattr(ca, "_negative_attention")
        self._state = None
        self._state_key = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.transformer, name)
