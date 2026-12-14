"""Lens hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

A routed forward appends the negative text to the positive text stream, ``[image ; positive ; negative]``.
Lens's empty prompt is a fully masked text, so its attention output is the image-key part alone and it
carries no tokens. Each text is embedded as in its own forward, and text RoPE starts at an offset set by
the image shape alone, so restarting it per text keeps every text's own positions. Image queries attend
the image keys once and each text through the LSE merge; each text's queries attend ``[image ; own text]``.
"""
from contextlib import contextmanager

import torch

from core.inference.negative_attention import NegativeAttention, joint_routed_output

ATTRIBUTE = "_negative_attention"


def validate(model, *, nag, style):
    if nag:
        raise ValueError("Lens negative attention routing cannot be combined with NAG")
    if style:
        raise ValueError("Lens negative attention routing cannot be combined with style transfer")
    if getattr(model, "_residual_unet_spec", None) is not None:
        raise ValueError("Lens negative attention routing requires the native transformer without a residual U-Net topology")


def _first(features):
    return features[0] if isinstance(features, (list, tuple)) else features


class RoutedText:
    """Routing state for one conditioning; ``armed`` scopes it to a positive forward.

    ``negative``: the routed negative's text features (per-layer list or tensor), batch 1, valid tokens only.
    """

    def __init__(self, negative, alpha, negative_weights=None):
        first = _first(negative)
        if first.ndim != 3 or first.shape[0] != 1 or first.shape[1] < 1:
            raise ValueError("Lens negative attention routing needs one negative text with valid tokens")
        self.negative = negative
        self.negative_weights = negative_weights
        self.routing = NegativeAttention(negative, None, alpha)
        self.lengths = None
        self.positive_valid = None
        self.positive_keys = None

    @contextmanager
    def armed(self, model):
        validate(model, nag=False, style=model._style_ctx is not None)
        modules = [block.attn for block in model.transformer_blocks]
        setattr(model, ATTRIBUTE, self)
        for module in modules:
            setattr(module, ATTRIBUTE, self)
        try:
            yield
        finally:
            for target in (model, *modules):
                target.__dict__.pop(ATTRIBUTE, None)

    def pack(self, model, text, mask, img_shapes):
        """Embedded positive text ``[1, L, D]`` -> packed text and the ``(image, text)`` RoPE pair."""
        # The routed kernels have no backward; a module left in train mode is still an inference forward.
        if torch.is_grad_enabled():
            raise ValueError("Lens negative attention routing is inference-only")
        if text.shape[0] != 1:
            raise ValueError("Lens negative attention routing runs one positive row per forward")
        negative = model._embed_text(self.negative)
        self.lengths = (text.shape[1], negative.shape[1])
        self.positive_valid = mask.bool()
        # Resolved once per forward so the blocks never sync on the mask.
        self.positive_keys = ("all" if bool(self.positive_valid.all()) else
                              "some" if bool(self.positive_valid.any()) else "none")
        image_freqs, text_freqs = model.pos_embed(img_shapes, [max(self.lengths)], device=text.device)
        return (torch.cat((text, negative.to(text.dtype)), 1),
                (image_freqs, torch.cat([text_freqs[:length] for length in self.lengths])))

    def text_weights(self, weights):
        """NegPip weights of the packed text: the positive row, then the negative's own."""
        positive, negative = self.lengths
        row = (weights if weights.dim() == 2 else weights[None])[:1, :positive]
        ones = row.new_ones(1, positive - row.shape[1] + (negative if self.negative_weights is None else 0))
        tail = () if self.negative_weights is None else (self.negative_weights.to(row)[None],)
        return torch.cat((row, ones, *tail), 1)

    @torch.compiler.disable
    def attend(self, module, img_q, img_k, img_v, txt_q, txt_k, txt_v):
        """Rotated BSHD projections -> image and packed-text attention outputs, ``[B, S, H*D]``."""
        from core.attention import AttentionMode, dispatch_attention
        positive = self.lengths[0]
        if txt_q.shape[1] != sum(self.lengths):
            raise ValueError("Lens negative attention routing text length disagrees with the packed text")
        texts = ((slice(0, positive), self.positive_valid),
                 (slice(positive, None), self.positive_valid.new_ones(1, self.lengths[1])))
        image_keys, image_values = img_k.transpose(1, 2), img_v.transpose(1, 2)
        outputs = []
        for span, valid in texts:
            # Same additive mask as the plain forward, so each text keeps its own kernel choice.
            mask = torch.zeros(1, img_k.shape[1] + valid.shape[1], dtype=txt_q.dtype, device=txt_q.device)
            mask[:, img_k.shape[1]:].masked_fill_(~valid, float("-inf"))
            outputs.append(dispatch_attention(
                txt_q[:, span].transpose(1, 2), torch.cat((image_keys, txt_k[:, span].transpose(1, 2)), 2),
                torch.cat((image_values, txt_v[:, span].transpose(1, 2)), 2), attn_mask=mask[:, None, None],
                backend=getattr(module, "_attention_backend", "native"), mode=AttentionMode.INFERENCE,
                layout="BHSD").transpose(1, 2))
        positive_span, negative_span = texts[0][0], texts[1][0]
        # The empty prompt has no keys: its part is the image part alone.
        contexts = (None if self.positive_keys == "none" else
                    (txt_k[:, positive_span], txt_v[:, positive_span],
                     None if self.positive_keys == "all" else self.positive_valid),
                    (txt_k[:, negative_span], txt_v[:, negative_span], None), None)
        image = joint_routed_output(img_q, img_k, img_v, contexts, self.routing)
        return image.flatten(2), torch.cat(outputs, 1).flatten(2)
