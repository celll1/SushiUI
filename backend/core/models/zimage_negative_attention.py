"""Z-Image hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

A routed forward packs each unified row as ``[image ; positive ; negative ; empty]``.
Every caption is padded, embedded and context-refined as in its own forward and keeps
its own rotary ids (frames ``1..L``). Token-wise block work covers the extra captions
once; the image is never duplicated.

Z-Image puts the real image tokens at frame ``L + 1`` after a caption of padded length
``L`` and the image pad tokens at frame 0. The positive forward fixes the image at
``P + 1``, so wherever a caption of length ``L`` meets the real image tokens, the side
being read is re-rotated on the frame axis by ``P - L``; pairs involving image pad
tokens need no shift. Every caption therefore sees, and is seen at, its own forward's
distances. In joint layers, image queries attend the image keys once and each caption
through the LSE merge (``joint_routed_output``); each caption's queries attend
``[own caption ; image]``.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from core.inference.negative_attention import NegativeAttention, joint_routed_output

ATTRIBUTE = "_zimage_negative_attention"


def conflicts(params, transformer, attention_type) -> List[str]:
    """Active features the routing cannot be combined with exactly (empty when none)."""
    from api.param_defaults import GENERATION_DEFAULTS
    from core.attention import normalize_backend

    try:
        nag_scale = float(params.get("nag_scale", GENERATION_DEFAULTS["nag_scale"]))
    except (TypeError, ValueError):
        nag_scale = GENERATION_DEFAULTS["nag_scale"]
    active = (
        ("NAG", bool(params.get("nag_enable", GENERATION_DEFAULTS["nag_enable"])) and abs(nag_scale - 1.0) > 1e-5),
        ("style transfer", bool(params.get("style_transfer") or params.get("style_transfers"))),
        ("residual U-Net topology", getattr(transformer, "_residual_unet_spec", None) is not None),
        ("SLA attention", normalize_backend(attention_type) == "sla"),
    )
    return [name for name, on in active if on]


@dataclass
class _Row:
    length: int
    real: int
    image_end: int
    texts: Tuple[Tuple[int, int], ...]
    # Per caption: its key rotary as read by real image queries, and the real image key
    # rotary as read by its queries; None where the caption length equals the positive's.
    text_freqs: Tuple[Optional[torch.Tensor], ...]
    image_freqs: Tuple[Optional[torch.Tensor], ...]


def _frame_rotation(model, shift, device):
    rotation = model.rope_embedder(torch.tensor([[abs(shift), 0, 0]], device=device))
    return rotation if shift >= 0 else rotation.conj()


class RoutedCaptions:
    """Routing state for one conditioning segment; ``armed`` scopes it to one positive forward.

    ``negative`` / ``null``: per-row caption embeddings ``[L, cap_feat_dim]``.
    ``negative_weights``: per-row NegPip weights of the negative caption, or None.
    """

    def __init__(self, negative, null, alpha, negative_weights=None):
        if len(negative) != len(null):
            raise ValueError("Z-Image negative attention routing needs one negative and one empty caption per row")
        self.captions = (list(negative), list(null))
        self.negative_weights = negative_weights
        self.routing = NegativeAttention(self.captions[0], self.captions[1], alpha)
        self.rows: List[_Row] = []

    @contextmanager
    def armed(self, model):
        setattr(model, ATTRIBUTE, self)
        try:
            yield
        finally:
            model.__dict__.pop(ATTRIBUTE, None)
            self.release(model)

    def validate(self, model):
        if getattr(model, "_residual_unet_spec", None) is not None:
            raise ValueError("Z-Image negative attention routing requires the native trunk without a residual U-Net topology")
        if getattr(model, "_nag_request", None) is not None:
            raise ValueError("Z-Image negative attention routing cannot be combined with NAG")
        if getattr(model, "_style_ctx", None) is not None:
            raise ValueError("Z-Image negative attention routing cannot be combined with style transfer")
        if any(layer.attention._attention_backend == "sla" for layer in model.layers):
            raise ValueError("Z-Image negative attention routing cannot be combined with SLA attention")

    def release(self, model):
        for layer in model.layers:
            layer.attention._negative_attention = None

    def negpip_request(self, request, cap_item_seqlens):
        """Extend each row's positive NegPip weights over the negative caption that follows it."""
        if self.negative_weights is None:
            return request
        rows = request["weight_rows"] if request is not None else [None] * len(cap_item_seqlens)
        combined = []
        for row, length, negative in zip(rows, cap_item_seqlens, self.negative_weights):
            head = torch.ones(length, dtype=negative.dtype, device=negative.device)
            if row is not None:
                count = min(len(row), length)
                head[:count] = row[:count].to(head)
            combined.append(torch.cat((head, negative)))
        return {"weight_rows": combined}

    def pack(self, model, x, x_freqs_cis, x_item_seqlens, x_inner_pad_mask,
             cap_feats, cap_freqs_cis, cap_item_seqlens, device):
        # The routed kernels have no backward; a module left in train mode is still an inference forward.
        if torch.is_grad_enabled():
            raise ValueError("Z-Image negative attention routing is inference-only")
        bsz = len(x_item_seqlens)
        if any(len(captions) != bsz for captions in self.captions):
            raise ValueError("Z-Image negative attention routing captions disagree with the batch size")
        streams = [(cap_feats, cap_freqs_cis, cap_item_seqlens)]
        for captions in self.captions:
            padded = [model._pad_caption(caption.to(device=device), device) for caption in captions]
            feats, pos_ids, pad_masks = (list(values) for values in zip(*padded))
            streams.append(model._refine_captions(feats, pos_ids, pad_masks, bsz, device))
        unified, unified_freqs, self.rows = [], [], []
        for i in range(bsz):
            image_end = x_item_seqlens[i]
            real = image_end - int(x_inner_pad_mask[i].sum())
            tokens, freqs, texts = [x[i][:image_end]], [x_freqs_cis[i][:image_end]], []
            start = image_end
            for feats, text_freqs, lengths in streams:
                tokens.append(feats[i][:lengths[i]])
                freqs.append(text_freqs[i][:lengths[i]])
                texts.append((start, start + lengths[i]))
                start += lengths[i]
            positive = cap_item_seqlens[i]
            shifts = [positive - (end - begin) for begin, end in texts]
            self.rows.append(_Row(
                start, real, image_end, tuple(texts),
                tuple(None if shift == 0 else freq * _frame_rotation(model, shift, device)
                      for shift, freq in zip(shifts, freqs[1:])),
                tuple(None if shift == 0 else freqs[0][:real] * _frame_rotation(model, -shift, device)
                      for shift in shifts)))
            unified.append(torch.cat(tokens))
            unified_freqs.append(torch.cat(freqs))
        for layer in model.layers:
            layer.attention._negative_attention = self
        return unified, unified_freqs, [row.length for row in self.rows]

    def attend(self, module, query, key, value, freqs_cis):
        """Post-norm, pre-RoPE BSHD q/k/v of the packed rows -> BSHD attention output."""
        from core.models.zimage_transformer import apply_rotary_emb
        from core.zimage_utils import dispatch_attention

        dtype = value.dtype
        heads = query.shape[2]

        def rope(tensor, freqs):
            return apply_rotary_emb(tensor, freqs).to(dtype)

        def expand(tensor):
            return tensor if tensor.shape[2] == heads else tensor.repeat_interleave(heads // tensor.shape[2], dim=2)

        out = value.new_zeros(*query.shape[:3], value.shape[-1])
        for b, row in enumerate(self.rows):
            n, real, image_end = row.length, row.real, row.image_end
            q, k, v = query[b:b + 1, :n], key[b:b + 1, :n], value[b:b + 1, :n]
            q_rot, k_rot = rope(q, freqs_cis[b:b + 1, :n]), rope(k, freqs_cis[b:b + 1, :n])
            image_k, image_v = expand(k_rot[:, :image_end]), expand(v[:, :image_end])
            own = [k_rot[:, s:e] for s, e in row.texts]
            shifted = [key_own if freqs is None else rope(k[:, s:e], freqs[None])
                       for key_own, (s, e), freqs in zip(own, row.texts, row.text_freqs)]

            def image_queries(queries, text_keys):
                return joint_routed_output(queries, image_k, image_v,
                                           [(expand(text_key), expand(v[:, s:e]), None)
                                            for text_key, (s, e) in zip(text_keys, row.texts)], self.routing)

            target = out[b:b + 1]
            target[:, :real] = image_queries(q_rot[:, :real], shifted)
            if real < image_end:
                target[:, real:image_end] = image_queries(q_rot[:, real:image_end], own)
            for (s, e), key_own, freqs in zip(row.texts, own, row.image_freqs):
                image_real = k_rot[:, :real] if freqs is None else rope(k[:, :real], freqs[None])
                target[:, s:e] = dispatch_attention(
                    q_rot[:, s:e], torch.cat((key_own, image_real, k_rot[:, real:image_end]), 1),
                    torch.cat((v[:, s:e], v[:, :image_end]), 1),
                    attn_mask=None, dropout_p=0.0, is_causal=False, backend=module._attention_backend)
        return out
