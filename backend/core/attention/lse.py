"""Attention that also returns the softmax log-sum-exp, so outputs over disjoint key sets merge exactly."""
import torch

_MATH_CHUNK_BYTES = 256 * 1024 ** 2


def attention_with_lse(query, key, value, key_valid=None):
    """Non-causal BSHD attention returning ``(output, lse)``; ``lse`` is fp32 ``[B, H, S_q]``.

    ``key_valid`` ([B, S_k] bool) excludes keys per batch row. Grouped K/V heads
    (query heads a multiple of key heads) are expanded only where the kernel needs it.
    """
    if key_valid is not None and not bool(key_valid.all()):
        parts = []
        for b in range(query.shape[0]):
            if not bool(key_valid[b].any()):
                parts.append((
                    query.new_zeros(1, query.shape[1], query.shape[2], value.shape[-1]),
                    torch.full((1, query.shape[2], query.shape[1]), float("-inf"),
                               device=query.device, dtype=torch.float32),
                ))
            else:
                parts.append(attention_with_lse(
                    query[b:b + 1], key[b:b + 1, key_valid[b]], value[b:b + 1, key_valid[b]]
                ))
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    if query.is_cuda and query.shape[-1] % 8 == 0 and query.shape[-1] <= 256:
        if query.dtype in (torch.float16, torch.bfloat16) and _flash_attn_func() is not None:
            out, lse, _ = _flash_attn_func()(query, key, value, return_attn_probs=True)
            return out, lse
        key, value = _expand_heads(query, key, value)
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True)[:2]
        return out.transpose(1, 2), lse[..., :query.shape[1]].float()
    return _math_attention(query, *_expand_heads(query, key, value))


def _expand_heads(query, key, value):
    repeat = query.shape[2] // key.shape[2]
    if repeat == 1:
        return key, value
    return key.repeat_interleave(repeat, 2), value.repeat_interleave(repeat, 2)


def _flash_attn_func():
    # Windows PyTorch builds ship without the aten flash kernel; the flash-attn package returns the LSE.
    try:
        from flash_attn import flash_attn_func
    except ImportError:
        return None
    return flash_attn_func


def _math_attention(query, key, value):
    q, k, v = (t.float().transpose(1, 2) for t in (query, key, value))
    scale = q.shape[-1] ** -0.5
    step = max(1, _MATH_CHUNK_BYTES // max(1, q.shape[0] * q.shape[1] * k.shape[2] * 4))
    outputs, lses = [], []
    for start in range(0, q.shape[2], step):
        scores = (q[:, :, start:start + step] @ k.transpose(-1, -2)) * scale
        lse = scores.logsumexp(-1)
        outputs.append(torch.exp(scores - lse[..., None]) @ v)
        lses.append(lse)
    return torch.cat(outputs, 2).transpose(1, 2).to(query.dtype), torch.cat(lses, 2)


def merge_attention(parts):
    """Merge ``(output, lse)`` pairs over disjoint key sets into the fp32 output over their union."""
    lse = torch.stack([part_lse for _, part_lse in parts]).logsumexp(0)
    output = sum(out.float() * torch.exp(part_lse - lse).transpose(1, 2)[..., None] for out, part_lse in parts)
    return output, lse
