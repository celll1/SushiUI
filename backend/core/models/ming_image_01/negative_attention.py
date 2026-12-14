"""Ming-Image 0.1 hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

CFG keeps Ming's zero conditioning. The routing's empty context is ``""`` encoded with
the negative's template and references: zero conditioning has neither, so ``z_neg -
z_null`` would carry them and subtract reference content. A routed positive forward
packs each unified row as ``[image ; positive ; negative ; empty]``. Every caption is
padded, embedded and context-refined as in its own forward and keeps its own rotary
frames ``1..L``; the image is not duplicated.

Real image tokens sit at frame ``L + 1 + f`` after a caption of padded length ``L`` and
image pad tokens at frame 0. The packed row places the image at the positive's ``P``, so
wherever a context of length ``L`` meets real image tokens, the side being read is
re-rotated on the frame axis by ``P - L``. Image queries take the log-sum-exp split
(``joint_routed_output``); each caption's queries attend ``[own caption ; image]``.
Zero-masked packages drop pad keys, as their own forward's mask does.
"""
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence

from core.inference.negative_attention import NegativeAttention, joint_routed_output

ATTRIBUTE = "_ming_negative_attention"


def conflicts(*, styles, partition_plan, transformer) -> List[str]:
    """Active features the routing cannot be combined with exactly (empty when none)."""
    active = (("style transfer", bool(styles)),
              ("partitioned generation", partition_plan is not None),
              ("residual U-Net topology", getattr(transformer, "_residual_unet_spec", None) is not None))
    return [name for name, on in active if on]


def check_request(*, styles, partition_plan, transformer, alpha):
    """Runtime refusal for direct callers, before any routing encoding."""
    found = conflicts(styles=styles, partition_plan=partition_plan, transformer=transformer)
    if found:
        raise ValueError("Ming negative attention routing cannot be combined with " + ", ".join(found))
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Ming negative attention routing needs a finite nonnegative strength")


@dataclass
class _Row:
    length: int
    real: int
    image_end: int
    texts: Tuple[Tuple[int, int], ...]
    keys: Tuple[int, ...]
    # Per caption, None where its padded length equals the positive's: its keys and the
    # image pad keys as read by real image queries, and the real image keys as read by
    # its own queries and by image pad queries.
    text_freqs: Tuple[Optional[torch.Tensor], ...]
    pad_freqs: Tuple[Optional[torch.Tensor], ...]
    image_freqs: Tuple[Optional[torch.Tensor], ...]


def _frame_rotation(model, shift, device):
    rotation = model.rope_embedder(torch.tensor([[abs(shift), 0, 0]], device=device))
    return rotation if shift >= 0 else rotation.conj()


class RoutedCaptions:
    """Routing state for one generation; ``armed`` scopes it to one positive forward.

    ``negative`` / ``null``: ``MingConditioning`` rows aligned with ``positive``, the
    query-stream row tensors the pipeline receives as the positive CFG rows.
    """

    def __init__(self, negative, null, alpha, positive):
        self.positive = list(positive)
        if any(value.shape[0] != len(self.positive)
               for value in (negative.queries, negative.direct, null.queries, null.direct)):
            raise ValueError("Ming negative attention routing needs one negative and one empty caption per positive row")
        self.captions = tuple((list(value.queries.unbind(0)), list(value.direct.unbind(0))) for value in (negative, null))
        self.routing = NegativeAttention(negative, null, alpha)
        self.rows: List[_Row] = []
        self.learned = False

    @contextmanager
    def armed(self, model):
        setattr(model, ATTRIBUTE, self)
        try:
            yield
        finally:
            model.__dict__.pop(ATTRIBUTE, None)
            self.release(model)

    def release(self, model):
        for layer in model.layers:
            layer.attention.__dict__.pop(ATTRIBUTE, None)

    def predict(self, bridge, hidden_states, timestep, encoder_hidden_states, *,
                ref_hidden_states, encoder_hidden_states_2, return_dict):
        """Run a ``[positive ; zero]`` CFG batch as a routed positive forward and a plain zero forward."""
        count, rows = len(self.positive), len(hidden_states)
        if (rows not in (count, 2 * count) or len(encoder_hidden_states) != rows
                or any(row is not value for row, value in zip(encoder_hidden_states, self.positive))
                or any(row is value for row in encoder_hidden_states[count:] for value in self.positive)):
            raise ValueError("Ming negative attention routing expects the positive CFG rows before the zero rows")

        def forward(part):
            return bridge._predict(hidden_states[part], timestep[part], encoder_hidden_states[part],
                ref_hidden_states=None if ref_hidden_states is None else ref_hidden_states[part],
                encoder_hidden_states_2=None if encoder_hidden_states_2 is None else encoder_hidden_states_2[part],
                return_dict=False)[0]

        with self.armed(bridge.transformer):
            sample = list(forward(slice(0, count)))
        if rows > count:
            sample += list(forward(slice(count, rows)))
        if return_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput
            return Transformer2DModelOutput(sample=sample)
        return (sample,)

    def validate(self, model, partitioned):
        # The routed kernels have no backward; a module left in train mode is still an inference forward.
        if torch.is_grad_enabled():
            raise ValueError("Ming negative attention routing is inference-only")
        if partitioned:
            raise ValueError("Ming negative attention routing cannot be combined with partitioned generation")
        if getattr(model, "_residual_unet_spec", None) is not None:
            raise ValueError("Ming negative attention routing requires the native trunk without a residual U-Net topology")
        if any(getattr(layer.attention, "_ming_style_info", None) is not None for layer in model.layers):
            raise ValueError("Ming negative attention routing cannot be combined with style transfer")
        from .attention import MingAttentionProcessor
        if any(not isinstance(layer.attention.processor, MingAttentionProcessor) for layer in model.layers):
            raise ValueError("Ming negative attention routing requires the installed conduit attention processors")

    def pack(self, model, unified, freqs_cis, x_item_seqlens, x_inner_pad_mask, cap_item_seqlens,
             cap_inner_pad_mask, *, partitioned):
        """Extend the plain ``[image ; positive]`` unified rows with the negative and empty captions."""
        from .vendor.inference_profile import LEARNED_PADDING
        self.validate(model, partitioned)
        bsz, device = len(x_item_seqlens), unified.device
        if len(self.positive) != bsz:
            raise ValueError("Ming negative attention routing captions disagree with the batch size")
        self.learned = model.alignment_padding_mode == LEARNED_PADDING
        streams = []
        for queries, direct in self.captions:
            padded = [model._pad_caption(q.to(device), d.to(device), device) for q, d in zip(queries, direct)]
            feats, feats_2, pos_ids, pad_masks = (list(values) for values in zip(*padded))
            refined = model._refine_captions([value for value in feats if value is not None],
                                             [value for value in feats_2 if value is not None],
                                             pos_ids, pad_masks, bsz, device)
            streams.append((*refined, pad_masks))
        tokens, freqs, self.rows = [], [], []
        for i in range(bsz):
            image_end, positive = x_item_seqlens[i], cap_item_seqlens[i]
            real = image_end - int(x_inner_pad_mask[i].sum())
            start = image_end + positive
            row_tokens, row_freqs = [unified[i, :start]], [freqs_cis[i, :start]]
            caption_freqs = [freqs_cis[i, image_end:start]]
            texts, keys = [(image_end, start)], [positive - int(cap_inner_pad_mask[i].sum())]
            for caption, refined_freqs, lengths, pad_masks in streams:
                length = lengths[i]
                row_tokens.append(caption[i, :length])
                row_freqs.append(refined_freqs[i, :length])
                caption_freqs.append(refined_freqs[i, :length])
                texts.append((start, start + length))
                keys.append(length - int(pad_masks[i].sum()))
                start += length
            if self.learned:
                keys = [end - begin for begin, end in texts]
            shifts = [positive - (end - begin) for begin, end in texts]

            def turn(value, shift):
                return None if shift == 0 else value * _frame_rotation(model, shift, device)

            image_freqs = freqs_cis[i, :image_end]
            self.rows.append(_Row(start, real, image_end, tuple(texts), tuple(keys),
                tuple(turn(value, shift) for value, shift in zip(caption_freqs, shifts)),
                tuple(turn(image_freqs[real:], shift) for shift in shifts),
                tuple(turn(image_freqs[:real], -shift) for shift in shifts)))
            tokens.append(torch.cat(row_tokens))
            freqs.append(torch.cat(row_freqs))
        for layer in model.layers:
            setattr(layer.attention, ATTRIBUTE, self)
        mask = torch.zeros((bsz, max(row.length for row in self.rows)), dtype=torch.bool, device=device)
        for i, row in enumerate(self.rows):
            mask[i, :row.length] = True
        return pad_sequence(tokens, batch_first=True), pad_sequence(freqs, batch_first=True), mask

    def attend(self, query, key, value, freqs_cis, *, backend, query_chunk_tokens):
        """Post-norm, pre-RoPE BSHD q/k/v of the packed rows -> BSHD attention output."""
        from .attention import joint_attention, rotary

        def routed(queries, image_key, image_value, contexts):
            step = query_chunk_tokens or queries.shape[1]
            return torch.cat([joint_routed_output(queries[:, s:s + step], image_key, image_value, contexts, self.routing)
                              for s in range(0, queries.shape[1], step)], 1)

        out = value.new_zeros(*query.shape[:3], value.shape[-1])
        for b, row in enumerate(self.rows):
            n, real, end = row.length, row.real, row.image_end
            k, v = key[b:b + 1, :n], value[b:b + 1, :n]
            freqs = freqs_cis[b:b + 1, :n]
            q_rot, k_rot = rotary(query[b:b + 1, :n], freqs), rotary(k, freqs)

            def keys(start, stop, turned):
                return k_rot[:, start:stop] if turned is None else rotary(k[:, start:stop], turned[None, :stop - start])

            pads = self.learned and real < end
            captions = [(start, start + count) for (start, _), count in zip(row.texts, row.keys)]
            image_v = v[:, :real]
            contexts = []
            for (s, e), text_freqs, pad_freqs in zip(captions, row.text_freqs, row.pad_freqs):
                context_k, context_v = keys(s, e, text_freqs), v[:, s:e]
                if pads:
                    context_k = torch.cat((keys(real, end, pad_freqs), context_k), 1)
                    context_v = torch.cat((v[:, real:end], context_v), 1)
                contexts.append((context_k, context_v, None))
            # Zero-masked pad queries are never read (their keys are masked), so they share the real path.
            stop = real if self.learned else end
            out[b:b + 1, :stop] = routed(q_rot[:, :stop], k_rot[:, :real], image_v, contexts)
            if pads:
                contexts = [(torch.cat((keys(0, real, image_freqs), k_rot[:, s:e]), 1),
                             torch.cat((image_v, v[:, s:e]), 1), None)
                            for (s, e), image_freqs in zip(captions, row.image_freqs)]
                out[b:b + 1, real:end] = routed(q_rot[:, real:end], k_rot[:, real:end], v[:, real:end], contexts)
            for (s, e), (ks, ke), image_freqs in zip(row.texts, captions, row.image_freqs):
                text_k = [k_rot[:, ks:ke], keys(0, real, image_freqs)]
                text_v = [v[:, ks:ke], image_v]
                if pads:
                    text_k.append(k_rot[:, real:end])
                    text_v.append(v[:, real:end])
                out[b:b + 1, s:e] = joint_attention(q_rot[:, s:e], torch.cat(text_k, 1), torch.cat(text_v, 1), None,
                                                    backend=backend, query_chunk_tokens=query_chunk_tokens)
        return out
