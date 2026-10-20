"""Select recomputed blocks from native depth and declared hidden-grid ratios."""
from fractions import Fraction
from functools import lru_cache

from api.param_defaults import TRAINING_DEFAULTS


def policy_value(config):
    value = config.get('dit_gradient_checkpointing_policy',
                       TRAINING_DEFAULTS['dit_gradient_checkpointing_policy'])
    if value not in ('prefix', 'token_grid'):
        raise ValueError('Unknown DiT checkpoint policy')
    return value


def checkpoint_indices(depth, count, topology=None, *, policy=None, stream='main'):
    if type(depth) is not int or depth < 1 or type(count) is not int or not 0 <= count <= depth:
        raise ValueError('Checkpoint count must be within the native depth')
    policy = TRAINING_DEFAULTS['dit_gradient_checkpointing_policy'] if policy is None else policy
    if policy not in ('prefix', 'token_grid'):
        raise ValueError('Unknown DiT checkpoint policy')
    regions = tuple((item['start_block'], item['end_block'], *item['down_factor'])
                    for item in (topology or {}).get('regions', ()) if item['stream'] == stream
                    and item['id'] not in (topology or {}).get('phase_regions', ()))
    return _indices(depth, count, policy, regions)


@lru_cache(maxsize=256)
def _indices(depth, count, policy, regions):
    if policy == 'prefix':
        return tuple(range(count))
    scales = []
    for index in range(depth):
        area = Fraction(1)
        for start, end, height, width in regions:
            if start <= index < end:
                area /= height*width
        scales.append(area)
    return tuple(sorted(sorted(range(depth), key=lambda index: (-scales[index], index))[:count]))


def should_checkpoint(model, index, depth):
    count = getattr(model, '_training_gradient_checkpointing_blocks', depth)
    policy = getattr(model, '_training_gradient_checkpointing_policy',
                     TRAINING_DEFAULTS['dit_gradient_checkpointing_policy'])
    return index in checkpoint_indices(depth, count, getattr(model, '_residual_unet_spec', None), policy=policy)
