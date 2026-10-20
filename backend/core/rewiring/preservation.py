"""Native-stream preservation while a pooled stream learns its transition."""
import torch
from torch import nn


NAME = 'rewiring_preservation'


class RegionGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(()))
        self.register_buffer('coarse_only', torch.tensor(False))

    def forward(self, teacher, coarse):
        fraction = self.gate.float().tanh()
        return (teacher.float()+fraction*(coarse.float()-teacher.float())).to(coarse.dtype)


class OutputPreservation(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.regions = nn.ModuleDict({region['id']: RegionGate() for region in spec['regions']})
        self.register_load_state_dict_post_hook(self._validate_state)

    def _validate_state(self, module, incompatible_keys):
        for region in self.regions.values():
            if region.coarse_only.dtype != torch.bool:
                raise ValueError('Output-preservation retirement flags must be boolean')
            if not region.gate.is_meta and not torch.isfinite(region.gate).all():
                raise ValueError('Output-preservation gates must be finite')


def install(model, spec):
    from .parent_grid import install as install_parent_grid
    install_parent_grid(model, spec, None if spec is None else spec['architecture'])
    from .detail_gate import install as install_detail_gates
    install_detail_gates(model, spec)
    from .phase import install as install_phase
    install_phase(model, spec)
    from .multiscale import install as install_multiscale
    install_multiscale(model, spec)
    model = getattr(model, 'decoder', getattr(model, 'transformer', model))
    active = spec is not None and spec.get('preserve_output') is not None
    existing = getattr(model, NAME, None)
    if not active:
        if existing is not None:
            delattr(model, NAME)
        return
    if existing is not None:
        if set(existing.regions) != {region['id'] for region in spec['regions']}:
            raise ValueError('Changing preservation regions requires a fresh model')
        return
    reference = next(model.parameters())
    model.add_module(NAME, OutputPreservation(spec).to(device=reference.device))


@torch.no_grad()
def retire_teacher(model, regions=None):
    """Explicitly accept the learned coarse prediction before removing fine compute."""
    model = getattr(model, 'decoder', getattr(model, 'transformer', model))
    module = getattr(model, NAME, None)
    if module is None:
        raise ValueError('Model has no gated teacher to retire')
    names = list(module.regions) if regions is None else list(regions)
    if any(name not in module.regions for name in names):
        raise ValueError('Unknown preservation region')
    for name in names:
        region = module.regions[name]
        region.gate.fill_(1)
        region.coarse_only.fill_(True)


def validate_loaded(model, missing=(), unexpected=()):
    model = getattr(model, 'decoder', getattr(model, 'transformer', model))
    from .detail_gate import validate_loaded as validate_detail_gates
    validate_detail_gates(model, missing, unexpected)
    from .phase import validate_loaded as validate_phase
    validate_phase(model, missing, unexpected)
    from .multiscale import validate_loaded as validate_multiscale
    validate_multiscale(model, missing, unexpected)
    if any(NAME+'.' in name for name in (*missing, *unexpected)):
        raise ValueError('Output-preservation structural weights are missing or unexpected')
    if any('parent_token_io.' in name for name in (*missing, *unexpected)):
        raise ValueError('Parent-token structural weights are missing or unexpected')
    parent = getattr(model, 'parent_token_io', None)
    if parent is not None and any(not parameter.is_meta and not torch.isfinite(parameter).all() for parameter in parent.parameters()):
        raise ValueError('Parent-token structural weights must be finite')
    module = getattr(model, NAME, None)
    if module is not None and any(not torch.isfinite(p).all() for p in module.parameters()):
        raise ValueError('Output-preservation gates must be finite')


def validate_execution(model, offloader):
    model = getattr(model, 'decoder', getattr(model, 'transformer', model))
    module = getattr(model, NAME, None)
    if (module is not None and offloader is not None
            and getattr(offloader, 'blocks_to_swap', 1) > 0
            and any(not bool(region.coarse_only) for region in module.regions.values())):
        raise ValueError('Output-preserving teacher replay requires Block Swap disabled')
