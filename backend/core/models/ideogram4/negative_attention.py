"""Ideogram 4 hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

The conditional transformer is single-stream over ``[left-pad][text][image]`` and
updates text tokens in every block. A routed forward packs the real (unpadded)
tokens of each text, ``[positive ; negative ; empty ; image]``, keeping each text's
own features, NegPip V weights and position ids. Padding never attends to real
tokens and image positions start at ``IMAGE_POSITION_OFFSET`` whatever the text
length, so each text sees exactly its own forward. In every attention, image
queries go through ``packed_routed_attention``; each text's queries attend
``[own text ; image]``. The unconditional transformer is text-free and never routed.
"""
import importlib.util
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import torch

from core.inference.negative_attention import NegativeAttention, packed_routed_attention

from .vendor.transformer import (
    LLM_TOKEN_INDICATOR,
    Ideogram4Attention,
    _ideogram4_fa_varlen_capable,
    _rotate_half,
    ideogram4_dispatch_attention,
)


def _real_length(encoded) -> int:
    max_text = encoded["max_text_tokens"]
    text = encoded["indicator"][:, :max_text] == LLM_TOKEN_INDICATOR
    length = int(text[0].sum())
    if length == 0 or not bool(text[:, max_text - length:].all()) or bool(text[:, :max_text - length].any()):
        raise ValueError("Ideogram 4 negative attention routing requires one left-padded text per conditioning")
    return length


def text_segment(encoded, weights: Optional[torch.Tensor] = None):
    """Real tokens of an ``encode_prompt`` result; ``weights`` is its padded NegPip text-weight vector."""
    max_text, length = encoded["max_text_tokens"], _real_length(encoded)
    span = slice(max_text - length, max_text)
    return dict(features=encoded["llm_features"][:, span].clone(), positions=encoded["position_ids"][:, span].clone(),
                weights=None if weights is None else weights[span].clone())


def build_request(cond, negative, null, alpha: float, positive_weights: Optional[torch.Tensor] = None):
    """Routing request stored as ``cond["negative_attention"]``; ``negative``/``null`` come from ``text_segment``."""
    length = _real_length(cond)
    max_text = cond["max_text_tokens"]
    return dict(alpha=float(alpha), negative=negative, null=null, positive=dict(
        length=length, weights=None if positive_weights is None else positive_weights[max_text - length:max_text]))


def requested(cond, conditioning_schedule=None) -> bool:
    values = [cond] if conditioning_schedule is None else [cond, *(value[0] for value in conditioning_schedule.values)]
    return any(value.get("negative_attention") is not None for value in values)


@dataclass
class _Routing:
    texts: tuple
    image: tuple
    routing: NegativeAttention
    weights: Optional[torch.Tensor]


class Ideogram4RoutedAttnProcessor:
    """Vendored ``Ideogram4AttnProcessor`` math with the routed attention; installed for one forward."""

    def __init__(self, inner, state: _Routing):
        self.inner = inner
        self.state = state

    def __call__(self, attn, hidden_states, attention_mask, image_rotary_emb, segment_ids=None):
        query = attn.to_q(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        cos, sin = (t.unsqueeze(2) for t in image_rotary_emb)
        query = (query * cos) + (_rotate_half(query) * sin)
        key = (key * cos) + (_rotate_half(key) * sin)
        state = self.state
        if state.weights is not None:
            value = value * state.weights.to(value)[None, :, None, None]
        backend = getattr(self.inner, "_attention_backend", None)
        parallel = getattr(self.inner, "_parallel_config", None)

        def text_attention(q, k, v):
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            # A maskless flash call skips the vendored varlen fallback (pre-Ampere or no flash_attn).
            flash_ok = _ideogram4_fa_varlen_capable(q.device) and importlib.util.find_spec("flash_attn") is not None
            selected = "native" if backend == "flash" and not flash_ok else backend
            return ideogram4_dispatch_attention(q, k, v, None, selected, parallel).transpose(1, 2)

        out = packed_routed_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                                      state.image, state.texts, state.routing, text_attention)
        return attn.to_out[0](out.transpose(1, 2).flatten(2, 3))


def validate(transformer, cond):
    if "NAGWrapper" in type(transformer).__name__ or "nag_conditioning" in cond or cond.get("nag_llm_features") is not None:
        raise ValueError("Ideogram 4 negative attention routing cannot be combined with NAG")
    if getattr(transformer, "_residual_unet_spec", None) is not None:
        raise ValueError("Ideogram 4 negative attention routing requires the native trunk without a residual U-Net topology")
    # The routed kernels have no backward; a module left in train mode is still an inference forward.
    if torch.is_grad_enabled():
        raise ValueError("Ideogram 4 negative attention routing is inference-only")


@contextmanager
def _armed(model, state):
    modules = [module for module in model.modules() if isinstance(module, Ideogram4Attention)]
    saved = [module.processor for module in modules]
    if any(getattr(processor, "_style_ctx", None) is not None or type(processor).__name__.startswith("Style")
           for processor in saved):
        raise ValueError("Ideogram 4 negative attention routing cannot be combined with style transfer")
    try:
        for module, inner in zip(modules, saved):
            module.set_processor(Ideogram4RoutedAttnProcessor(inner, state))
        yield
    finally:
        for module, inner in zip(modules, saved):
            module.set_processor(inner)


def routed_cond_pass(transformer, latents, cond, t_model):
    """Routed conditional forward; returns the float32 image-token velocity like ``_ideogram4_cond_pass``."""
    validate(transformer, cond)
    request = cond["negative_attention"]
    max_text = cond["max_text_tokens"]
    batch, image_tokens = latents.shape[:2]
    length = request["positive"]["length"]
    positive = dict(features=cond["llm_features"][:, max_text - length:max_text],
                    positions=cond["position_ids"][:, max_text - length:max_text],
                    weights=request["positive"]["weights"])
    texts = (positive, request["negative"], request["null"])

    def rows(value):
        return value.expand(batch, *value.shape[1:])

    features = cond["llm_features"]
    spans, start = [], 0
    for text in texts:
        spans.append((start, start + text["features"].shape[1]))
        start = spans[-1][1]
    encoder = torch.cat([rows(text["features"]).to(features.dtype) for text in texts]
                        + [features.new_zeros(batch, image_tokens, features.shape[-1])], 1)
    positions = torch.cat([rows(text["positions"]) for text in texts] + [rows(cond["position_ids"][:, max_text:])], 1)
    indicator = torch.cat([torch.full((batch, start), LLM_TOKEN_INDICATOR, dtype=cond["indicator"].dtype,
                                      device=latents.device), rows(cond["indicator"][:, max_text:])], 1)
    weights = None
    if any(text["weights"] is not None for text in texts):
        weights = torch.cat([text["weights"].to(device=latents.device, dtype=features.dtype) if text["weights"] is not None
                             else features.new_ones(end - begin) for text, (begin, end) in zip(texts, spans)]
                            + [features.new_ones(image_tokens)])
    state = _Routing(tuple(spans), (start, start + image_tokens), NegativeAttention(None, None, request["alpha"]), weights)
    hidden = torch.cat([latents.new_zeros(batch, start, latents.shape[-1]), latents], 1).to(transformer.dtype)
    with _armed(transformer, state):
        out = transformer(hidden_states=hidden, timestep=t_model, encoder_hidden_states=encoder,
                          position_ids=positions, segment_ids=torch.ones_like(indicator), indicator=indicator,
                          return_dict=False)[0]
    return out[:, start:].to(torch.float32)
