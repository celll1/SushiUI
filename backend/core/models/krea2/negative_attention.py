"""Krea 2 hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

Krea 2 is single-stream: text and image tokens share every block, modulation is
per sample, and every text token sits at the RoPE origin, so a text's rotary
phase does not depend on its length. A routed forward fuses each text on its own
and packs ``[positive ; negative ; empty ; image]``; image queries merge the
three texts through ``joint_routed_output`` and each text's queries attend
``[own text ; image]``. Pad tokens are dropped up front: they are never keys and
never reach the output, so no attention in a routed forward needs a mask.
"""
from contextlib import contextmanager
from itertools import accumulate

import torch

from core.attention import dispatch_attention
from core.inference.negative_attention import NegativeAttention, joint_routed_output

ATTRIBUTE = "_krea2_negative_attention"


def unsupported(model):
    """Features of the loaded transformer that routing cannot be combined with."""
    return [name for name, active in (
        ("residual U-Net topology", getattr(model, "_residual_unet_spec", None) is not None),
        ("block spatial operators", bool(getattr(model, "_block_operators", None)))) if active]


def _valid_index(mask):
    if mask is None:
        return None
    if mask.shape[0] > 1 and not torch.equal(mask, mask[:1].expand_as(mask)):
        raise ValueError("Krea 2 negative attention routing requires one text mask for the whole batch")
    index = mask[0].nonzero().squeeze(-1)
    return None if index.numel() == mask.shape[1] else index


def _gather(value, index, dim):
    return value if index is None else value.index_select(dim, index)


class RoutedText:
    """Routing state for one generation; ``armed`` scopes it to a positive forward."""

    def __init__(self, negative, negative_mask, null, null_mask, alpha):
        self.texts = tuple(_gather(text, _valid_index(mask), 1)
                           for text, mask in ((negative, negative_mask), (null, null_mask)))
        self.routing = NegativeAttention(*self.texts, alpha)
        self.segments = None
        self._positive = (None, None)

    @contextmanager
    def armed(self, model):
        attentions = [block.attn for block in model.transformer_blocks]
        setattr(model, ATTRIBUTE, self)
        for attention in attentions:
            attention._negative_attention = self
        try:
            yield
        finally:
            model.__dict__.pop(ATTRIBUTE, None)
            for attention in attentions:
                attention.__dict__.pop("_negative_attention", None)

    def _positive_index(self, mask):
        # The loop passes the same mask tensor every step; resolve it once.
        if self._positive[0] is not mask:
            self._positive = (mask, _valid_index(mask))
        return self._positive[1]

    def pack(self, model, text, mask, position_ids, text_seq_len):
        """Fused, projected ``[positive ; negative ; empty]`` text and its position ids."""
        # The routed kernels have no backward; a module left in train mode is still an inference forward.
        if torch.is_grad_enabled():
            raise ValueError("Krea 2 negative attention routing is inference-only")
        conflicts = unsupported(model)
        if conflicts:
            raise ValueError("Krea 2 negative attention routing cannot be combined with " + ", ".join(conflicts))
        index = self._positive_index(mask)
        batch = text.shape[0]
        texts = [_gather(text, index, 1)]
        for extra in self.texts:
            if extra.shape[0] not in (1, batch):
                raise ValueError("Krea 2 negative attention routing texts disagree with the positive batch")
            texts.append(extra.expand(batch, *extra.shape[1:]))
        fused = [model.txt_in(model.text_fusion(value)) for value in texts]
        bounds = list(accumulate((value.shape[1] for value in fused), initial=0))
        self.segments = list(zip(bounds[:-1], bounds[1:]))
        # prepare_position_ids puts every text token at the origin.
        extra_rows = position_ids.new_zeros(bounds[-1] - fused[0].shape[1], position_ids.shape[1])
        positions = torch.cat((_gather(position_ids[:text_seq_len], index, 0), extra_rows,
                               position_ids[text_seq_len:]))
        return torch.cat(fused, 1), positions

    def attend(self, query, key, value, *, backend, mode, enable_gqa):
        """Routed BSHD output; keys after the texts (image, then style references) are image keys."""
        start = self.segments[-1][1]
        image_key, image_value = key[:, start:], value[:, start:]
        texts = [dispatch_attention(query[:, s:e], torch.cat((key[:, s:e], image_key), 1),
                                    torch.cat((value[:, s:e], image_value), 1), backend=backend, mode=mode,
                                    layout="BSHD", enable_gqa=enable_gqa)
                 for s, e in self.segments]
        repeat = query.shape[2] // key.shape[2]
        if repeat > 1:
            key, value = (tensor.repeat_interleave(repeat, 2) for tensor in (key, value))
        image = joint_routed_output(query[:, start:], key[:, start:], value[:, start:],
                                    [(key[:, s:e], value[:, s:e], None) for s, e in self.segments],
                                    self.routing)
        return torch.cat((*texts, image), 1)
