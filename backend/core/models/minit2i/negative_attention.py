"""MiniT2I hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

A routed forward appends the negative and empty-prompt texts to the positive text
stream, ``[positive ; negative ; empty]``: each is masked, embedded and run through the
text preamble on its own, and the joint blocks restart text RoPE per text. Image RoPE
and the image position embedding do not depend on the text and joint attention is
unmasked, so every text sees exactly its own forward. The empty prompt is MiniT2I's CFG
null, an all-zero mask (every row becomes the learned mask token). Image queries attend
the image keys once and each text through the LSE merge (``joint_routed_output``); each
text's queries attend ``[own text ; image]``.
"""
from contextlib import contextmanager
from itertools import accumulate

import torch
import torch.nn.functional as F

from core.attention import AttentionMode
from core.inference.negative_attention import NegativeAttention, joint_routed_output

ATTRIBUTE = "_minit2i_negative_attention"


def validate(net, *, nag=False, style=False, negpip_wrapper=False):
    if net is None or not hasattr(net, "double_blocks"):
        raise ValueError("MiniT2I negative attention routing requires the MMJiT transformer")
    if nag:
        raise ValueError("MiniT2I negative attention routing cannot be combined with NAG")
    if style:
        raise ValueError("MiniT2I negative attention routing cannot be combined with style transfer")
    if negpip_wrapper:
        raise ValueError("MiniT2I negative attention routing carries NegPip weights itself, not through the NegPip wrapper")
    if getattr(net, "_residual_unet_spec", None) is not None:
        raise ValueError("MiniT2I negative attention routing requires the native trunk without a residual U-Net topology")


def _segment_weights(row, length, like):
    # Same pad/truncate rule as negpip_minit2i's per-row alignment.
    if row is None:
        return torch.ones(length, device=like.device, dtype=like.dtype)
    row = row.to(device=like.device)
    if row.shape[0] < length:
        return torch.cat((row, torch.ones(length - row.shape[0], device=like.device, dtype=row.dtype)))
    return row[:length]


class RoutedText:
    """Routing state for one prompt segment; ``armed`` scopes it to a positive forward.

    ``negative`` None (a blank segment) routes the empty prompt, which subtracts nothing.
    ``weights`` are the segment's NegPip rows ``(positive, negative, nag)`` or None.
    """

    def __init__(self, alpha, negative, negative_mask, weights=None):
        self.alpha = alpha
        self.update(negative, negative_mask, weights)

    def update(self, negative, negative_mask, weights=None):
        self.negative = None if negative is None else (negative, negative_mask)
        self.weights = weights
        self.routing = NegativeAttention(self.negative, None, self.alpha)
        self.spans = self.value_scale = None

    @contextmanager
    def armed(self, net):
        validate(net)
        if torch.is_grad_enabled():
            raise ValueError("MiniT2I negative attention routing is inference-only")
        from .vendor.mmjit import DoubleStreamDiTBlock
        if any(getattr(block.forward, "__func__", None) is not DoubleStreamDiTBlock.forward
               for block in net.double_blocks):
            raise ValueError("MiniT2I negative attention routing cannot run through a patched joint block")
        targets = (net, *net.double_blocks)
        for target in targets:
            setattr(target, ATTRIBUTE, self)
        try:
            yield
        finally:
            for target in targets:
                target.__dict__.pop(ATTRIBUTE, None)
            self.spans = self.value_scale = None

    def pack(self, net, txt, context, attn_mask):
        """Positive preamble output -> ``[positive ; negative ; empty]`` text stream.

        ``context`` / ``attn_mask`` are the positive's; the empty prompt takes its shape.
        """
        batch = txt.shape[0]
        null = (torch.zeros_like(context), torch.zeros_like(attn_mask))
        streams = [txt]
        for text, mask in (self.negative or null, null):
            text = text.to(device=context.device, dtype=context.dtype).expand(batch, -1, -1)
            mask = mask.to(device=context.device).expand(batch, -1)
            streams.append(net._text_preamble(net._embed_text(text, mask)[1], False))
        ends = list(accumulate(stream.shape[1] for stream in streams))
        self.spans = list(zip([0, *ends[:-1]], ends))
        self.value_scale = None
        if self.weights is not None and any(row is not None for row in self.weights[:2]):
            rows = (*self.weights[:2], None)
            self.value_scale = torch.cat([_segment_weights(row, end - start, txt)
                                          for row, (start, end) in zip(rows, self.spans)])
        return torch.cat(streams, 1)

    def double_block(self, block, x, txt, grid_h, grid_w):
        """``DoubleStreamDiTBlock.forward`` over the packed text stream."""
        b, li, _ = x.shape
        lt = txt.shape[1]
        if self.spans is None or self.spans[-1][1] != lt:
            raise ValueError("MiniT2I negative attention routing text stream was not packed")
        qkv_i = block.img_qkv(block.img_norm1(x)).reshape(b, li, 3, block.num_heads, block.head_dim)
        qkv_t = block.txt_qkv(block.txt_norm1(txt)).reshape(b, lt, 3, block.num_heads, block.head_dim)
        q_i, k_i, v_i = qkv_i[:, :, 0], qkv_i[:, :, 1], qkv_i[:, :, 2]
        q_t, k_t, v_t = qkv_t[:, :, 0], qkv_t[:, :, 1], qkv_t[:, :, 2]
        q_i, k_i = block.q_norm(q_i), block.k_norm(k_i)
        q_t, k_t = block.q_norm(q_t), block.k_norm(k_t)
        if self.value_scale is not None:
            v_t = v_t * self.value_scale.to(dtype=v_t.dtype)[None, :, None, None]
        copies = getattr(grid_h, "copies", 1)

        def text_rope(value):
            return torch.cat([block.rope.text_rope(value[:, s:e], copies=copies) for s, e in self.spans], 1)

        q = torch.cat([text_rope(q_t), block.rope.vision_rope(q_i, grid_h, grid_w)], 1).transpose(1, 2)
        k = torch.cat([text_rope(k_t), block.rope.vision_rope(k_i, grid_h, grid_w)], 1).transpose(1, 2)
        v = torch.cat([v_t, v_i], 1).transpose(1, 2)
        out = self._attend(block, q, k, v, lt)
        x = x + block.img_attn_proj(out[:, lt:].reshape(b, li, -1))
        txt = txt + block.txt_attn_proj(out[:, :lt].reshape(b, lt, -1))
        x = x + block.img_mlp(block.img_norm2(x))
        txt = txt + block.txt_mlp(block.txt_norm2(txt))
        return x, txt

    @torch.compiler.disable
    def _attend(self, block, q, k, v, text_length):
        """Text-first BHSD q/k/v -> ``[B, S, H, D]``."""
        from .vendor.mmjit import mem_efficient_sdpa
        backend = getattr(block, "_attn_backend", "native")
        mode = getattr(block, "_attn_mode", AttentionMode.INFERENCE)
        image_k, image_v = k[..., text_length:, :], v[..., text_length:, :]
        texts = [mem_efficient_sdpa(q[..., s:e, :], torch.cat((k[..., s:e, :], image_k), -2),
                                    torch.cat((v[..., s:e, :], image_v), -2), backend=backend, mode=mode)
                 for s, e in self.spans]
        dim = q.shape[-1]
        pad = (-dim) % 8
        if pad:
            # The LSE kernels need head dims in multiples of 8 and apply the padded dim's
            # default scale, so the query carries the original one (l16: 52 -> 56).
            q = F.pad((q.float() * ((dim + pad) / dim) ** 0.5).to(q.dtype), (0, pad))
            k, v = F.pad(k, (0, pad)), F.pad(v, (0, pad))

        def bshd(value):
            return value.transpose(1, 2)

        image = joint_routed_output(
            bshd(q[..., text_length:, :]), bshd(k[..., text_length:, :]), bshd(v[..., text_length:, :]),
            [(bshd(k[..., s:e, :]), bshd(v[..., s:e, :]), None) for s, e in self.spans], self.routing)
        return torch.cat([*(bshd(text) for text in texts), image[..., :dim]], 1)
