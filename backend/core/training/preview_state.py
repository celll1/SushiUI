"""Preserve optimizer tensor placement around staged training previews."""
from functools import wraps

import torch


def _leaves(value, path=()):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _leaves(child, path + (key,))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _leaves(child, path + (index,))


def _restore(value, devices, path=()):
    if isinstance(value, torch.Tensor):
        return value.to(devices[path]) if path in devices else value
    if isinstance(value, dict):
        for key in value:
            value[key] = _restore(value[key], devices, path + (key,))
    elif isinstance(value, list):
        for index in range(len(value)):
            value[index] = _restore(value[index], devices, path + (index,))
    elif isinstance(value, tuple):
        restored = [_restore(child, devices, path + (index,)) for index, child in enumerate(value)]
        return type(value)(*restored) if hasattr(value, '_fields') else type(value)(restored)
    return value


def preserve_preview_optimizer_devices(function):
    @wraps(function)
    def guarded(trainer, *args, **kwargs):
        optimizer = getattr(trainer, 'optimizer', None)
        states = getattr(optimizer, 'state', {})
        devices = {parameter: {path: value.device for path, value in _leaves(state)}
                   for parameter, state in states.items()}
        try:
            return function(trainer, *args, **kwargs)
        finally:
            # Non-capturable AdamW keeps its step tensor on CPU beside CUDA moments.
            for parameter, locations in devices.items():
                if parameter not in optimizer.state:
                    raise RuntimeError('Preview changed optimizer state ownership')
                optimizer.state[parameter] = _restore(optimizer.state[parameter], locations)
    return guarded
