"""SenseNova U1.5 hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

Generation-branch image queries attend one softmax over ``[text prefix ; image]``.
The prefix K/V come from an understanding-branch pass that never sees the image,
so the negative and empty-prompt prefixes are encoded once per generation in the
CFG unconditional template, and each layer attends the image keys once and merges
the three prefixes in (``joint_routed_output``).

The image's frame-axis rotary position is its prefix's length, so each context
prefix is re-rotated on that axis to keep its own distance to the image.
"""

from contextlib import contextmanager

import torch

from core.inference.negative_attention import NegativeAttention, joint_routed_output

LABEL = "SenseNova"


def attention_modules(transformer):
    return [layer.self_attn for layer in transformer.language_model.model.layers]


def require_default_rope(attention) -> None:
    rotary = attention.rotary_emb
    if getattr(rotary, "rope_type", "default") not in ("default", None) or rotary.attention_scaling != 1.0:
        raise ValueError(f"{LABEL} negative attention routing re-rotates prefixes and requires the default RoPE")


def _rerotate_frame(attention, keys, delta: int):
    """Post-RoPE ``keys`` (BHSD) moved ``delta`` positions on the frame axis (the first head_dim/2 channels)."""
    require_default_rope(attention)
    rotary = attention.rotary_emb
    if delta == 0:
        return keys
    from .vendor.modeling_qwen3 import rotate_half
    half = keys.shape[-1] // 2
    angle = rotary.inv_freq.to(device=keys.device, dtype=torch.float32) * float(delta)
    angle = torch.cat((angle, angle))
    frame = keys[..., :half].float()
    frame = frame * angle.cos() + rotate_half(frame) * angle.sin()
    return torch.cat((frame.to(keys.dtype), keys[..., half:]), dim=-1)


def context_layers(transformer, cache, image_frame: int, target_frame: int):
    """Per-layer BSHD ``(key, value)`` of a prefix cache whose own image sits at ``image_frame``,
    placed for an image at ``target_frame``; None for a layer without keys."""
    layers = []
    for attention in attention_modules(transformer):
        layer = cache.layers[attention.layer_idx]
        if layer.keys is None:
            layers.append(None)
            continue
        keys = _rerotate_frame(attention, layer.keys, target_frame - image_frame)
        layers.append((keys.transpose(1, 2).contiguous(), layer.values.transpose(1, 2).contiguous()))
    return layers


class SenseNovaNegativeAttention:
    """Routing state armed on every ``Qwen3Attention`` during the conditional pass."""

    def __init__(self, alpha: float, negative_layers, null_layers):
        self.routing = NegativeAttention(negative_layers, null_layers, alpha)

    def image_output(self, layer_idx: int, query, key, value, image_start: int):
        """Routed BSHD output of image ``query`` over ``key``/``value`` = ``[positive prefix ; image (; style refs)]``."""
        if torch.is_grad_enabled():
            raise ValueError(f"{LABEL} negative attention routing is inference-only")
        batch = query.shape[0]

        def context(k, v):
            # Grouped K/V heads are left to attention_with_lse; contexts are encoded at batch 1.
            if k.shape[0] != batch:
                k, v = (x.expand(batch, -1, -1, -1).contiguous() for x in (k, v))
            return k, v, None

        contexts = [None if image_start == 0 else context(key[:, :image_start], value[:, :image_start])]
        for layers in (self.routing.negative, self.routing.null):
            contexts.append(None if layers[layer_idx] is None else context(*layers[layer_idx]))
        return joint_routed_output(query, key[:, image_start:], value[:, image_start:], contexts, self.routing)


@contextmanager
def armed(transformer, state):
    """Arm ``state`` on every attention module for one forward; None is a no-op."""
    if state is None:
        yield
        return
    if torch.is_grad_enabled():
        raise ValueError(f"{LABEL} negative attention routing is inference-only")
    if any(getattr(owner, "_residual_unet_spec", None) is not None
           for owner in (transformer, transformer.language_model.model)):
        raise ValueError(f"{LABEL} negative attention routing requires the plain decoder, not a residual U-Net topology")
    modules = attention_modules(transformer)
    for module in modules:
        module._negative_attention = state
    try:
        yield
    finally:
        for module in modules:
            module.__dict__.pop("_negative_attention", None)
