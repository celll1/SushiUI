"""Compact high-resolution state beside a native coarse stream."""
from copy import deepcopy
import math

ARCHITECTURES = ('anima','moss_image')


def coarse_scale(item):
    from api.param_defaults import DIT_HYBRID_DEFAULTS
    value = item.get('coarse_scale', DIT_HYBRID_DEFAULTS['multiscale_coarse_scale'])
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0.000001 <= value <= 1):
        raise ValueError('Multiscale coarse scale must be finite and between 1e-6 and 1')
    return float(value)


def override_coarse_scale(spec, config):
    from api.param_defaults import TRAINING_DEFAULTS
    value = config.get('multiscale_coarse_scale', TRAINING_DEFAULTS['multiscale_coarse_scale'])
    if value is None:
        return spec
    value = coarse_scale({'coarse_scale': value})
    if (spec is None or spec['architecture'] not in ARCHITECTURES
            or not spec.get('multiscale_regions')):
        raise ValueError('Coarse scale requires an installed Anima/MOSS pooled multiscale CNN')
    method = config.get('_rewiring_training_method', config.get('training_method'))
    if method not in ('full', 'full_finetune'):
        raise ValueError('Coarse scale override requires Full training')
    if config.get('optimizer', TRAINING_DEFAULTS['optimizer']).lower() not in ('adamw', 'adamw8bit'):
        raise ValueError('Coarse scale override supports ordinary AdamW/AdamW8bit only')
    if any(config.get(key, TRAINING_DEFAULTS[key]) for key in ('blocks_to_swap', 'num_optimizer_groups')):
        raise ValueError('Coarse scale override requires zero swap and optimizer groups')
    result = deepcopy(spec)
    for item in result['multiscale_regions']:
        item['coarse_scale'] = value
    from .spec import validate_spec
    return validate_spec(result)


def same_except_coarse_scale(left, right):
    def stripped(value):
        result = deepcopy(value)
        for item in (result or {}).get('multiscale_regions', ()):
            item.pop('coarse_scale', None)
        return result
    return stripped(left) == stripped(right)


def validate(value, regions):
    items = value.get('multiscale_regions', [])
    if not isinstance(items, list) or len(items) > 64:
        raise ValueError('Multiscale regions require a bounded list')
    if items and (value['architecture'] not in ARCHITECTURES or value.get('preserve_output')):
        raise ValueError('Multiscale regions require an explicit image condition port without teacher replay')
    if items and value.get('parent_grid'):
        from core.models.components.parent_grid import ParentGrid
        if ParentGrid.read(value['parent_grid']).dimensions != 2:
            raise ValueError('Multiscale parent regions require a two-dimensional image grid')
    known = {r['id']: r for r in regions}
    phases = value.get('phase_regions', [])
    if not isinstance(phases, list):
        raise ValueError('Phase regions require a list')
    used = set()
    for item in items:
        if not isinstance(item, dict) or not {'region', 'width'} <= set(item) or set(item)-{'region', 'width', 'coarse_scale'}:
            raise ValueError('Multiscale state requires region and fine width')
        coarse_scale(item)
        name, width = item['region'], item['width']
        if not isinstance(name, str) or name not in known or name in used:
            raise ValueError('Multiscale state requires distinct existing region IDs')
        used.add(name)
        if type(width) is not int or not 1 <= width <= 16384:
            raise ValueError('Multiscale fine width must be a positive bounded integer')
        region = known[name]
        if (region['parent'] is not None or region['down_factor'] != [2, 2]
                or any(r['parent'] == name for r in regions) or name in phases):
            raise ValueError('Multiscale state requires unnested pooled 2x2 image regions')
    if items and any(item.get('storage') == 'recompute' for item in value.get('skips', ())):
        raise ValueError('Multiscale state does not support compressed-skip encoder replay')
    return sorted(deepcopy(items), key=lambda item: item['region'])


def parameter_count(width, fine, blocks):
    return 2*width*fine + blocks*(18*fine*fine + 3*width*fine + 7*fine)


def grid_scale(regions, stream, index):
    height = width = 1
    for region in regions:
        if region['stream'] == stream and region['start_block'] <= index < region['end_block']:
            height *= region['down_factor'][0]
            width *= region['down_factor'][1]
    return height, width
