"""Conditioned, parent-mean-preserving control of boundary detail skips."""
import torch
from torch import nn
from torch.nn import functional as F


NAME = 'rewiring_detail_gates'
METHOD = 'adaptive_parent_v1'


class DetailGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(4))

    def correction(self, saved, coarse, factor):
        saved, coarse = saved.float(), coarse.float()
        parent = F.avg_pool2d(saved, factor)
        detail = saved - F.interpolate(parent, size=saved.shape[-2:], mode='nearest')
        energy = (F.avg_pool2d(detail.square(), factor) + 1e-12).sqrt()
        fields = (parent, energy, coarse)
        coefficients = self.coefficients.float()
        logit = coefficients[0]
        for weight, field in zip(coefficients[1:], fields):
            normalized = field * field.square().mean(1, keepdim=True).clamp_min(1e-12).rsqrt()
            logit = logit + weight * normalized
        # A parent-constant gain cannot send detail around the coarse mean path.
        gain_delta = F.interpolate(logit.tanh(), size=saved.shape[-2:], mode='nearest')
        return gain_delta * detail

    def forward(self, saved, coarse, factor):
        if torch.is_grad_enabled() and saved.is_cuda:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.correction, saved, coarse, factor, use_reentrant=False)
        return self.correction(saved, coarse, factor)


class DetailGates(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.regions = nn.ModuleDict({r['id']: DetailGate() for r in spec['regions']})
        self.register_load_state_dict_post_hook(self._validate_state)

    def _validate_state(self, module, incompatible_keys):
        if any(not p.is_meta and not torch.isfinite(p).all() for p in self.parameters()):
            raise ValueError('Detail-skip coefficients must be finite')


def install(model, spec):
    model = getattr(model, 'decoder', getattr(model, 'transformer', model))
    active = spec is not None and spec.get('detail_skip') == METHOD
    existing = getattr(model, NAME, None)
    if not active:
        if existing is not None:
            delattr(model, NAME)
        return
    if existing is not None:
        if set(existing.regions) != {r['id'] for r in spec['regions']}:
            raise ValueError('Changing detail-gate regions requires an explicit structure transition')
        return
    model.add_module(NAME, DetailGates(spec).to(device=next(model.parameters()).device))


def validate_loaded(model, missing=(), unexpected=()):
    if any(NAME + '.' in name for name in (*missing, *unexpected)):
        raise ValueError('Detail-skip structural weights are missing or unexpected')
    module = getattr(model, NAME, None)
    if module is not None and any(not p.is_meta and not torch.isfinite(p).all() for p in module.parameters()):
        raise ValueError('Detail-skip coefficients must be finite')
