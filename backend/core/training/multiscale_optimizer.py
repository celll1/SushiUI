"""Explicit epsilon overrides for FP32 multiscale CNN training."""
import math

import torch

from api.param_defaults import TRAINING_DEFAULTS
from core.training.ops.training_method import is_full_finetune

KEY = 'multiscale_optimizer_epsilon'


def split_epsilon_groups(trainer, groups, optimizer_type):
    value = trainer.config.get(KEY, TRAINING_DEFAULTS[KEY])
    if value is None:
        return groups
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{KEY} must be a finite positive number or null')
    if not torch.finfo(torch.float32).tiny <= value <= torch.finfo(torch.float32).max:
        raise ValueError(f'{KEY} must fit a finite positive normal FP32 value')
    if not is_full_finetune(trainer) or not any(getattr(trainer, k, False) for k in ('is_anima', 'is_moss_image')):
        raise ValueError(f'{KEY} requires Anima/MOSS full-parameter training')
    if optimizer_type.lower() not in ('adamw', 'adamw8bit'):
        raise ValueError(f'{KEY} supports ordinary adamw or adamw8bit only')
    if getattr(trainer, 'blocks_to_swap', 0) or getattr(trainer, 'num_optimizer_groups', 0):
        raise ValueError(f'{KEY} requires blocks_to_swap=0 and num_optimizer_groups=0')
    module = getattr(getattr(trainer, 'transformer', None), 'rewiring_multiscale', None)
    target = {id(p): p for p in module.parameters() if p.requires_grad} if module is not None else {}
    if not target:
        raise ValueError(f'{KEY} requires an installed trainable multiscale CNN')
    if any(p.dtype != torch.float32 for p in target.values()):
        raise ValueError(f'{KEY} requires FP32 multiscale CNN parameter storage')
    result, seen, covered = [], set(), set()
    for group in groups:
        selected, other = [], []
        for p in group['params']:
            if id(p) in seen:
                raise ValueError(f'{KEY}: duplicate optimizer ownership')
            seen.add(id(p))
            (selected if id(p) in target else other).append(p)
        if other:
            result.append(dict(group, params=other) if selected else group)
        if selected:
            name = group.get('name', 'base')
            name = name if name.endswith('_multiscale') else name + '_multiscale'
            result.append(dict(group, params=selected, eps=float(value), name=name))
            covered.update(map(id, selected))
    if covered != set(target):
        raise ValueError(f'{KEY}: trainable CNN parameters are missing from the optimizer')
    print(f'{getattr(trainer, "log_prefix", "[Training]")} Multiscale CNN epsilon={value:g}: '
          f'{len(covered)} FP32 tensors; other groups retain their epsilon')
    return result



def validate_saved_optimizer(trainer, optimizer, payload):
    if (getattr(trainer, 'config', {}).get(KEY, TRAINING_DEFAULTS[KEY]) is None
            and getattr(trainer, 'config', {}).get('multiscale_coarse_scale') is None):
        return
    name = type(optimizer).__name__
    if payload.get('_sushi_opt_class') != name:
        raise ValueError('Multiscale epsilon continuation requires the same saved optimizer class')
    required = {'step', 'exp_avg', 'exp_avg_sq'} if name == 'AdamW' else {'step', 'state1', 'state2'}
    if any(not isinstance(state, dict) or not required.issubset(state) for state in payload.get('state', {}).values()):
        raise ValueError('Multiscale epsilon continuation requires complete named optimizer moments')
