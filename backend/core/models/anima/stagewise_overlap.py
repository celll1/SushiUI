"""Feather stagewise inference overlaps in feature and prediction space."""
import torch


def _axis_weight(start, end, lo, hi, length, halo, scale, device):
    position = (torch.arange(start * scale, end * scale, device=device, dtype=torch.float32) + .5) / scale
    weight = torch.ones_like(position)
    if lo > 0:
        rise = ((position - lo + halo) / (2 * halo)).clamp(0, 1)
        weight *= .5 - .5 * torch.cos(torch.pi * rise)
    if hi < length:
        fall = ((hi + halo - position) / (2 * halo)).clamp(0, 1)
        weight *= .5 - .5 * torch.cos(torch.pi * fall)
    return weight


def _spatial_slices(box, scale):
    return slice(box.top * scale, box.bottom * scale), slice(box.left * scale, box.right * scale)


def _normalized_weights(plan, halo, scale, device):
    total = torch.zeros(plan.height * scale, plan.width * scale, device=device, dtype=torch.float32)
    weights = []
    for core, box in zip(plan.cores, plan.inputs, strict=True):
        y = _axis_weight(box.top, box.bottom, core.top, core.bottom, plan.height, halo, scale, device)
        x = _axis_weight(box.left, box.right, core.left, core.right, plan.width, halo, scale, device)
        weight = y[:, None] * x
        total[_spatial_slices(box, scale)] += weight
        weights.append(weight)
    # Normalize the actual coverage at junctions of unequal tiles.
    return tuple(weight.div_(total[_spatial_slices(box, scale)])
                 for box, weight in zip(plan.inputs, weights, strict=True))


class FineOverlap:
    def __init__(self, plan, halo, patch, device):
        self.cores, self.inputs = plan.cores, plan.inputs
        self.entry_weights = _normalized_weights(plan, halo, 1, device)
        self.exit_weights = _normalized_weights(plan, halo, patch, device)
        self.patch = patch

    def add_features(self, output, index, value):
        y, x = _spatial_slices(self.inputs[index], 1)
        output[:, y, x].addcmul_(value, self.entry_weights[index][None, :, :, None])

    def add_prediction(self, output, index, value):
        y, x = _spatial_slices(self.inputs[index], self.patch)
        output[..., y, x].addcmul_(value, self.exit_weights[index])
