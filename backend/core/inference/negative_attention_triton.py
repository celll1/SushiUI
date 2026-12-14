"""Fused LSE merge + null-centered subtraction for joint-attention routing (one pass per token).

With ``(o_img, l_img)`` the image-key part and ``(o_c, l_c)`` a context part,
the output over their union is ``o_img + sigmoid(l_c - l_img) * (o_c - o_img)``.
The kernel forms z_pos / z_neg / z_null that way and applies
``negative_attention.null_centered_subtract`` without materialising them.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _routed_combine(OI, OP, ON, O0, LI, LP, LN, L0, OUT, seq, alpha, cap,
                    H: tl.constexpr, D: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    batch = row // seq
    token = row % seq
    heads = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, BLOCK_D)
    head_mask = heads < H
    mask = head_mask[:, None] & (dims < D)[None, :]
    offsets = row * H * D + heads[:, None] * D + dims[None, :]
    lse_offsets = batch * H * seq + heads * seq + token
    li = tl.load(LI + lse_offsets, mask=head_mask, other=0.0)
    sp = tl.sigmoid(tl.load(LP + lse_offsets, mask=head_mask, other=0.0) - li)[:, None]
    sn = tl.sigmoid(tl.load(LN + lse_offsets, mask=head_mask, other=0.0) - li)[:, None]
    s0 = tl.sigmoid(tl.load(L0 + lse_offsets, mask=head_mask, other=0.0) - li)[:, None]
    oi = tl.load(OI + offsets, mask=mask, other=0.0).to(tl.float32)
    z_pos = oi + sp * (tl.load(OP + offsets, mask=mask, other=0.0).to(tl.float32) - oi)
    delta = alpha * (sn * (tl.load(ON + offsets, mask=mask, other=0.0).to(tl.float32) - oi)
                     - s0 * (tl.load(O0 + offsets, mask=mask, other=0.0).to(tl.float32) - oi))
    if cap > 0:
        pos_norm = tl.sqrt(tl.sum(tl.sum(z_pos * z_pos, axis=1), axis=0))
        delta_norm = tl.maximum(tl.sqrt(tl.sum(tl.sum(delta * delta, axis=1), axis=0)), 1e-6)
        delta = delta * tl.minimum(cap * pos_norm / delta_norm, 1.0)
    tl.store(OUT + offsets, (z_pos - delta).to(OUT.dtype.element_ty), mask=mask)


def routed_combine(image, positive, negative, null, alpha, cap):
    """``(output, lse)`` BSHD/[B,H,S] parts -> routed BSHD output in the image output's dtype."""
    outputs = [part[0].contiguous() for part in (image, positive, negative, null)]
    lses = [part[1].float().contiguous() for part in (image, positive, negative, null)]
    batch, seq, heads, dim = outputs[0].shape
    result = torch.empty_like(outputs[0])
    _routed_combine[(batch * seq,)](*outputs, *lses, result, seq, float(alpha), float(cap),
                                    H=heads, D=dim, BLOCK_H=triton.next_power_of_2(heads),
                                    BLOCK_D=triton.next_power_of_2(dim), num_warps=8)
    return result
