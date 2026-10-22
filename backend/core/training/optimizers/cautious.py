"""Cautious AdamW direction with the CUDA kernel's block normalization."""
import torch

BLOCK_WIDTH=256


def masked_momentum(momentum,gradient):
    dtype=torch.float64 if momentum.dtype==torch.float64 else torch.float32
    mask=(momentum*gradient>0).to(dtype=dtype).reshape(-1)
    full=mask.numel()//BLOCK_WIDTH*BLOCK_WIDTH
    if full:
        blocks=mask[:full].view(-1,BLOCK_WIDTH)
        blocks.div_(blocks.mean(1,keepdim=True).clamp_min(1e-3))
    if full<mask.numel():
        tail=mask[full:];tail.div_(tail.mean().clamp_min(1e-3))
    return momentum*mask.reshape(momentum.shape)
