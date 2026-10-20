"""Rename native moments by source identity, including shifts of surviving block indices."""
from copy import deepcopy


def infer_prefix(names,plan,requested='auto'):
    from .ports import port_for
    body=port_for(plan['architecture']).blocks+'.'
    paths=[n for n in plan['parameter_map'] if n.startswith(body)]
    prefixes={name[:-len(path)] for name in names if isinstance(name,str)
              for path in paths if name.endswith(path)}
    if requested!='auto':
        if prefixes and requested not in prefixes:
            raise ValueError('Depth resume prefix differs from the saved native block owner')
        return requested
    if len(prefixes)>1:
        raise ValueError('Depth resume has ambiguous native block owners; specify resume_prefix')
    return next(iter(prefixes)) if prefixes else ''


def remap_named_optimizer(state, plan, *, prefix='', reset_fitted=True):
    names, groups = state.get('_sushi_param_names'), state.get('param_groups')
    if (not isinstance(names, list) or not isinstance(groups, list) or len(names) != len(groups)
            or not state.get('_sushi_opt_class')):
        raise ValueError('Depth resume requires named optimizer state and its optimizer class')
    prefix=infer_prefix([n for group in names for n in group],plan,prefix)
    native_mapping = dict(plan['parameter_map'], **plan.get('runtime_parameter_map', {}))
    mapping = {prefix + k: None if v is None else prefix + v for k, v in native_mapping.items()}
    reset = {prefix + k for k in plan.get('fitted_parameters', ())} if reset_fitted else set()
    result = deepcopy(state)
    seen, seen_ids = set(), set()
    for group_index, (old_names, group) in enumerate(zip(names, result['param_groups'])):
        if len(old_names) != len(group['params']):
            raise ValueError('Malformed named optimizer state')
        new_names, ids = [], []
        for name, key in zip(old_names, group['params']):
            if not isinstance(name, str) or name in seen or key in seen_ids:
                raise ValueError('Duplicate or invalid named optimizer state')
            seen.add(name); seen_ids.add(key)
            if name.startswith(prefix) and name not in mapping:
                raise ValueError(f'Optimizer parameter is absent from the depth source: {name}')
            target = mapping.get(name, name)
            if target is None or target in reset:
                result['state'].pop(key, None)
                result['state'].pop(str(key), None)
            if target is not None:
                new_names.append(target); ids.append(key)
        group['params'] = ids
        result['_sushi_param_names'][group_index] = new_names
    return result


def remap_ema(shadow, plan, target_parameters, *, prefix='', reset_fitted=True):
    mapping = {prefix + k: None if v is None else prefix + v for k, v in plan['parameter_map'].items()}
    reset = {prefix + k for k in plan.get('fitted_parameters', ())} if reset_fitted else set()
    result = {}
    for name, value in shadow.items():
        if name.startswith(prefix) and name not in mapping:
            raise ValueError(f'EMA parameter is absent from the depth source: {name}')
        target = mapping.get(name, name)
        if target is not None and target not in reset:
            if target in result:
                raise ValueError('Depth EMA mapping collided')
            result[target] = value.detach().clone()
    for name, p in target_parameters.items():
        key = prefix + name
        if key not in result:
            result[key] = p.detach().clone()
        elif result[key].shape != p.shape:
            raise ValueError('Depth EMA tensor shape changed')
    return result
