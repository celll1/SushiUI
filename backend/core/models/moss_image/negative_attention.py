"""MOSS-Image hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

The joint sequence becomes ``[image ; positive text ; negative text ; empty text]``,
so token-wise block work (norms, modulation, projections, FFN) covers the extra
text once. Attention is replaced: image queries attend the image keys once and
each text through the LSE merge (``joint_routed_output``); each text's queries
attend ``[image ; own text]``. Every text keeps the position it has in its own
forward relative to the image: the image sits at f = positive length, so a text
of length L takes f in ``[positive length - L, positive length)``.
"""
import torch

from core.inference.negative_attention import NegativeAttention, packed_routed_attention


def validate(model, request, *, nag, partition, batch):
    # The routed kernels have no backward; a module left in train mode is still an inference forward.
    if torch.is_grad_enabled():
        raise ValueError('MOSS negative attention routing is inference-only')
    if nag is not None:
        raise ValueError('MOSS negative attention routing cannot be combined with NAG')
    if partition is not None:
        raise ValueError('MOSS negative attention routing does not support partitioned execution')
    if getattr(model, '_residual_unet_spec', None) is not None or getattr(model, '_block_operators', None):
        raise ValueError('MOSS negative attention routing requires the plain transformer without spatial operators')
    for key in ('negative', 'null'):
        text, mask = request[key], request[key + '_mask']
        if text.ndim != 3 or text.shape[0] != batch or mask.shape != text.shape[:2]:
            raise ValueError('MOSS negative attention routing conditioning shape mismatch')


class RoutedJoint:
    def __init__(self, image_length, lengths, routing):
        self.image_length = image_length
        ends = torch.tensor(lengths).cumsum(0).tolist()
        self.segments = [(image_length + end - length, image_length + end) for end, length in zip(ends, lengths)]
        self.routing = routing

    def routed(self, q, k, v, *, backend=None, query_chunk_tokens=None):
        """BHSD rotated q/k/v -> ``[B, S, H*D]`` output of the packed sequence."""
        from core.attention import AttentionMode
        from core.models.moss_image.attention import full_kv_attention
        q, k = q.to(v.dtype), k.to(v.dtype)
        out = packed_routed_attention(
            q, k, v, (0, self.image_length), self.segments, self.routing,
            lambda q, k, v: full_kv_attention(q, k, v, backend=backend, mode=AttentionMode.INFERENCE,
                                              query_chunk_tokens=query_chunk_tokens))
        return out.transpose(1, 2).flatten(2)


def prepare_joint(model, video, positive, request, sample, height, width):
    """Packed tokens, rotary table and attention context for one sample."""
    texts = (positive,
             request['negative'][sample:sample + 1, request['negative_mask'][sample].bool()],
             request['null'][sample:sample + 1, request['null_mask'][sample].bool()])
    lengths = tuple(text.shape[1] for text in texts)
    if min(lengths) < 1:
        raise ValueError('MOSS negative attention routing needs valid negative and empty-prompt tokens')
    image_tokens = height * width
    rows, ropes = [], []
    for text, length in zip(texts, lengths):
        own = model.rope(height, width, length, video.device).to(video.dtype)[:, image_tokens:]
        rows.append(model.text_embedder(text, own))
        ropes.append(model.rope(height, width, length, video.device,
                                text_offset=lengths[0] - length).to(video.dtype)[:, image_tokens:])
    image_rope = model.rope(height, width, lengths[0], video.device).to(video.dtype)[:, :image_tokens]
    routing = NegativeAttention(texts[1], texts[2], request['alpha'])
    return (torch.cat((video, *rows), 1), torch.cat((image_rope, *ropes), 1),
            RoutedJoint(image_tokens, lengths, routing))
