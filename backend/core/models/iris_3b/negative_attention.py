"""Iris-3B hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

A routed forward appends the negative and empty-prompt texts to the positive text
stream, ``[positive ; negative ; empty]``. Each is embedded as in its own forward
and text RoPE restarts per segment; the trunk never masks text, so every segment
sees exactly its own forward's positions. Token-wise block work covers the extra
text once and the image is never duplicated. Trunk attention is replaced: image
queries attend the image keys once and each text through the LSE merge
(``joint_routed_output``); each text's queries attend ``[own text ; image]``.
"""
from contextlib import contextmanager

import torch

from core.inference.negative_attention import NegativeAttention, packed_routed_attention

ATTRIBUTE = "_iris_negative_attention"


def validate(model, *, nag, style):
    # The routed kernels have no backward; a module left in train mode is still an inference forward.
    if torch.is_grad_enabled():
        raise ValueError("Iris negative attention routing is inference-only")
    if nag:
        raise ValueError("Iris negative attention routing cannot be combined with NAG")
    if style:
        raise ValueError("Iris negative attention routing cannot be combined with style transfer")
    if getattr(model, "_residual_unet_spec", None) is not None:
        raise ValueError("Iris negative attention routing requires the native trunk without a residual U-Net topology")


class RoutedText:
    """Routing state for one conditioning; ``armed`` scopes it to a positive forward."""

    def __init__(self, negative, negative_mask, null, null_mask, alpha):
        self.texts = ((negative, negative_mask), (null, null_mask))
        self.routing = NegativeAttention(negative, null, alpha)
        self.text_length = None

    @contextmanager
    def armed(self, model):
        setattr(model, ATTRIBUTE, self)
        try:
            yield
        finally:
            model.__dict__.pop(ATTRIBUTE, None)

    def pack(self, model, y, rope_txt):
        texts = [model._embed_text(text, mask) for text, mask in self.texts]
        if any(text.shape != y.shape for text in texts):
            raise ValueError("Iris negative attention routing texts disagree with the positive text geometry")
        self.text_length = y.shape[1]
        return torch.cat((y, *texts), 1), None if rope_txt is None else torch.cat([rope_txt] * (len(texts) + 1))

    @torch.compiler.disable
    def attend(self, q, k, v, *, backend, mode, enable_gqa, query_chunk_tokens):
        """Text-first BHSD q/k/v of the packed sequence -> BHSD output."""
        from .attention import full_kv_attention
        length = self.text_length
        texts = [(index * length, (index + 1) * length) for index in range(len(self.texts) + 1)]
        return packed_routed_attention(
            q, k, v, (texts[-1][1], q.shape[-2]), texts, self.routing,
            lambda q, k, v: full_kv_attention(q, k, v, backend=backend, attn_mask=None, enable_gqa=enable_gqa,
                                              mode=mode, query_chunk_tokens=query_chunk_tokens))
