"""Config-preserving flow grids shared by generation and training previews."""
import copy
import math

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler


def clone_flow_scheduler(source, *, scheduler_class=None, overrides=None):
    config = copy.deepcopy(dict(source.config if hasattr(source, 'config') else source))
    config.update(copy.deepcopy(overrides or {}))
    scheduler_class = scheduler_class or type(source)
    result = scheduler_class.from_config(config)
    # Heun's constructor omits Euler calibration fields; its grid adapter needs them.
    result.register_to_config(**{key: value for key, value in config.items() if not key.startswith('_')})
    return result


def validate_steps(steps):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError('Flow inference steps must be a positive integer')
    return steps


def set_flow_timesteps(scheduler, steps, *, device, mu=None):
    """Apply the upstream positive base grid, retaining the model's transforms."""
    validate_steps(steps)
    config = scheduler.config
    if mu is not None and (isinstance(mu, bool) or not math.isfinite(float(mu))):
        raise ValueError('Flow mu must be finite')
    if steps == 1 and config.get('shift_terminal'):
        raise ValueError('Terminal stretch requires at least two flow steps')
    if config.get('use_dynamic_shifting', False) and config.get('time_shift_type') == 'linear' and mu is not None and mu <= 0:
        raise ValueError('Linear flow mu must be positive')
    shift = float(config.get('shift', 1.0))
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError('Flow shift must be finite and positive')
    if config.get('use_dynamic_shifting', False) and mu is None:
        raise ValueError('Dynamic flow shifting requires architecture-specific mu')
    if isinstance(scheduler, FlowMatchHeunDiscreteScheduler):
        if config.get('stochastic_sampling', False) or config.get('invert_sigmas', False):
            raise ValueError('Flow Heun requires deterministic decreasing sigmas')
        euler = FlowMatchEulerDiscreteScheduler.from_config(dict(config))
        set_flow_timesteps(euler, steps, device=device, mu=mu)
        scheduler.set_timesteps(steps, device=device)
        scheduler.timesteps = torch.cat((euler.timesteps[:1], euler.timesteps[1:].repeat_interleave(2)))
        scheduler.sigmas = torch.cat((euler.sigmas[:1], euler.sigmas[1:-1].repeat_interleave(2), euler.sigmas[-1:]))
    elif isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
        kwargs = dict(device=device, mu=mu)
        if config.get('use_flow_sigmas', False):
            scheduler.set_timesteps(steps, **kwargs)
        else:
            scheduler.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), **kwargs)
    else:
        raise ValueError(f'Unsupported flow scheduler: {type(scheduler).__name__}')
    if not bool(torch.isfinite(scheduler.sigmas).all()) or not bool(torch.isfinite(scheduler.timesteps).all()):
        raise ValueError('Flow schedule contains non-finite values')
    scheduler.set_begin_index(0)
    return scheduler.timesteps


def flow_edit_steps(steps, strength):
    validate_steps(steps)
    if isinstance(strength, bool) or not math.isfinite(float(strength)) or not 0 < strength <= 1:
        raise ValueError('Flow edit strength must be finite and in (0,1]')
    return max(1, min(steps, int(steps * strength)))


def edit_timesteps(scheduler, steps, strength):
    """Select whole solver steps, including Heun's paired evaluations."""
    start = (steps - flow_edit_steps(steps, strength)) * scheduler.order
    scheduler.set_begin_index(start)
    return scheduler.timesteps[start:]
