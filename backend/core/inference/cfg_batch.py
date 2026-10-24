"""Exact-shape CFG packing shared by architecture-specific admission layers."""
import torch

def pack_conditions(positive, negative):
    if positive.keys() != negative.keys():
        raise ValueError("conditioning keys differ")
    packed = {}
    for key, value in positive.items():
        other = negative[key]
        if value is None and other is None:
            packed[key] = None
            continue
        if not isinstance(value, torch.Tensor) or not isinstance(other, torch.Tensor):
            raise ValueError("conditioning must contain tensors")
        if value.shape != other.shape or value.dtype != other.dtype or value.device != other.device:
            raise ValueError("conditioning geometry/dtype/device differs: " + key)
        if value.ndim == 0 or value.shape[0] != 1:
            raise ValueError("CFG packing requires single-image branches")
        packed[key] = torch.cat((value, other), dim=0)
    return packed
