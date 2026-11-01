"""Offline Anima update experiments; no production defaults or API installation."""
from dataclasses import dataclass, field
from contextlib import contextmanager, ExitStack
import math
from typing import Callable
from unittest.mock import patch

import torch
import torch.nn.functional as F


def shifted_grid(steps: int, shift: float) -> torch.Tensor:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError('steps must be a positive integer')
    if isinstance(shift, bool) or not math.isfinite(shift) or shift <= 0:
        raise ValueError('shift must be finite and positive')
    values = torch.linspace(1., 1./steps, steps, dtype=torch.float32)
    if shift != 1.:
        values = shift*values/(1+(shift-1)*values)
    return torch.cat((values, values.new_zeros(1)))


def splice_grid(prefix: torch.Tensor, suffix: torch.Tensor, sigma: float) -> torch.Tensor:
    if not 0 < sigma < 1:
        raise ValueError('splice sigma must lie inside (0, 1)')
    cut = prefix.new_tensor([sigma])
    return torch.cat((prefix[prefix > sigma+1e-7], cut, suffix[suffix < sigma-1e-7]))


def rms(value: torch.Tensor) -> torch.Tensor:
    return value.float().square().mean().sqrt()


def spatial_lowpass(value: torch.Tensor, kernel: int) -> torch.Tensor:
    if isinstance(kernel, bool) or not isinstance(kernel, int) or kernel < 1 or kernel % 2 != 1:
        raise ValueError('odd positive filter kernel required')
    image = value.squeeze(2) if value.ndim == 5 and value.shape[2] == 1 else value
    if image.ndim != 4:
        raise ValueError('spatial filtering requires image latents')
    r = kernel//2
    low = F.avg_pool2d(F.pad(image, (r,r,r,r), mode='replicate'), kernel, stride=1)
    return low.unsqueeze(2) if value.ndim == 5 else low


@contextmanager
def skip_blocks(blocks, indices):
    if (len(set(indices)) != len(indices) or
            any(isinstance(i,bool) or not isinstance(i,int) or not 0 <= i < len(blocks) for i in indices)):
        raise ValueError('skip layers must be unique integer block indices')
    with ExitStack() as stack:
        for i in indices:
            stack.enter_context(patch.object(blocks[i], 'forward', lambda x,*a,**kw:x))
        yield


@dataclass
class BoundedScheduler:
    boundaries: torch.Tensor
    method: str
    extra_budget: int
    indices: tuple[int, ...] = ()
    adaptive_window: tuple[float, float] | None = None
    relative_error: float = 0.
    history_cap: float = .25
    correction_filter: str = 'none'
    correction_kernel: int = 9
    ancestral_eta: float = 0.
    ancestral_window: tuple[float, float] = (0., 1.)
    noise_seed: int = 0
    evaluate: Callable | None = field(default=None, repr=False)

    def __post_init__(self):
        s = self.boundaries.detach().float().cpu().clone()
        if s.ndim != 1 or len(s) < 2 or not torch.isfinite(s).all():
            raise ValueError('finite one-dimensional boundaries required')
        if s[0] != 1 or s[-1] != 0 or not (s[:-1] > s[1:]).all():
            raise ValueError('boundaries must descend strictly from 1 to 0')
        if self.method not in ('euler', 'heun', 'midpoint', 'history'):
            raise ValueError('unsupported experimental method')
        if isinstance(self.extra_budget, bool) or not isinstance(self.extra_budget,int) or self.extra_budget < 0:
            raise ValueError('extra_budget must be a nonnegative integer')
        if (len(set(self.indices)) != len(self.indices) or
                any(isinstance(i,bool) or not isinstance(i,int) or i < 0 or i >= len(s)-1 for i in self.indices)):
            raise ValueError('correction indices must be unique and in range')
        if self.adaptive_window is not None:
            lo, hi = self.adaptive_window
            if not 0 <= lo < hi <= 1 or not math.isfinite(self.relative_error) or self.relative_error <= 0:
                raise ValueError('adaptive correction needs a valid sigma window and positive error')
        if not math.isfinite(self.history_cap) or self.history_cap < 0:
            raise ValueError('history_cap must be finite and nonnegative')
        if self.correction_filter not in ('none','mean','lowpass'):
            raise ValueError('unsupported correction filter')
        if (isinstance(self.correction_kernel,bool) or not isinstance(self.correction_kernel,int) or
                self.correction_kernel < 1 or self.correction_kernel % 2 != 1):
            raise ValueError('odd positive correction kernel required')
        if isinstance(self.ancestral_eta,bool) or not math.isfinite(self.ancestral_eta) or not 0 <= self.ancestral_eta <= 1:
            raise ValueError('ancestral_eta must lie in [0, 1]')
        lo, hi = self.ancestral_window
        if not 0 <= lo < hi <= 1:
            raise ValueError('invalid ancestral sigma window')
        if self.ancestral_eta and (self.method != 'euler' or self.extra_budget):
            raise ValueError('ancestral noise requires Euler without correctors')
        if isinstance(self.noise_seed,bool) or not isinstance(self.noise_seed,int):
            raise ValueError('noise_seed must be an integer')
        self.boundaries = s

    def set_timesteps(self, num_inference_steps, device, shift=None):
        if num_inference_steps != len(self.boundaries)-1:
            raise ValueError('step count must match the experimental grid')
        self.sigmas = self.boundaries.to(device=device).clone()
        self.timesteps = self.sigmas[:-1].clone()
        self.num_inference_steps = num_inference_steps
        self.effective_shift = shift
        self.extra_evaluations = 0
        self.previous_v = self.previous_h = None
        self.noise_generator = torch.Generator(device=device).manual_seed(self.noise_seed)
        self.records = []

    def get_timestep(self, step_index, device, dtype=torch.float32):
        return self.timesteps[step_index].to(device=device, dtype=dtype)

    def step(self, model_output, step_index, sample):
        if sample.dtype != torch.float32:
            raise ValueError('experimental updates require FP32 latents')
        i = step_index
        v = model_output.float()
        h = (self.sigmas[i+1]-self.sigmas[i]).to(sample)
        correction = torch.zeros_like(v)
        estimate = 0.
        if self.previous_v is not None:
            correction = h/(2*self.previous_h)*(v-self.previous_v)
            estimate = float((rms(h*correction)/rms(sample).clamp_min(1e-6)).detach())
        selected = i in self.indices
        if self.adaptive_window is not None:
            lo, hi = self.adaptive_window
            selected |= lo < float(self.sigmas[i]) <= hi and estimate >= self.relative_error
        selected &= self.extra_evaluations < self.extra_budget
        prediction = sample+h*v.to(sample.dtype)
        if selected and self.method in ('heun', 'midpoint'):
            if self.evaluate is None:
                raise RuntimeError('corrector requires a real velocity evaluator')
            if self.method == 'heun':
                other = self.evaluate(prediction, self.sigmas[i+1]).float()
                result = sample+h*(v+other)/2
            else:
                midpoint = (self.sigmas[i]+self.sigmas[i+1])/2
                other = self.evaluate(sample+h*v/2, midpoint).float()
                result = sample+h*other
            if self.correction_filter != 'none':
                change = result-prediction
                if self.correction_filter == 'mean':
                    change = change.mean(dim=(-2,-1), keepdim=True)
                else:
                    change = spatial_lowpass(change, self.correction_kernel)
                result = prediction+change
            self.extra_evaluations += 1
            self.previous_v = self.previous_h = None
        elif self.method == 'history' and self.previous_v is not None:
            scale = (self.history_cap*rms(v)/rms(correction).clamp_min(1e-12)).clamp(max=1.)
            result = sample+h*(v+scale*correction)
            self.previous_v, self.previous_h = v.detach().clone(), h
        else:
            result = prediction
            self.previous_v, self.previous_h = v.detach().clone(), h
        sigma, next_sigma = self.sigmas[i], self.sigmas[i+1]
        lo, hi = self.ancestral_window
        sigma_up = 0.
        if self.ancestral_eta and next_sigma > 0 and lo < float(sigma) <= hi:
            sigma_up = self.ancestral_eta*next_sigma*(1-(next_sigma/sigma).square()).clamp_min(0).sqrt()
            sigma_down = (next_sigma.square()-sigma_up.square()).clamp_min(0).sqrt()
            epsilon = sample+(1-sigma)*v
            noise = torch.randn(sample.shape, generator=self.noise_generator,
                                device=sample.device, dtype=torch.float32)
            result = prediction+(sigma_down-next_sigma)*epsilon+sigma_up*noise
        self.records.append(dict(step=i+1, sigma=float(self.sigmas[i]),
                                 next_sigma=float(self.sigmas[i+1]), error=estimate,
                                 corrected=bool(selected and self.method in ('heun','midpoint')),
                                 sigma_up=float(sigma_up)))
        return result


class GuidanceUpdate:
    """Offline CFG transforms with request-local state."""
    def __init__(self, mode: str, options: dict):
        if mode not in ('bandlimit', 'highpass', 'dc', 'ema', 'pressure', 'notch',
                        'orthogonal', 'rescale', 'x0_moments'):
            raise ValueError('unsupported experimental guidance')
        self.mode, self.options = mode, dict(options)
        def number(name):
            value = self.options[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
            return value
        if mode in ('bandlimit','highpass','dc'):
            if not 0 <= number('end') < number('start') <= 1 or not 0 <= number('initial_high') <= 1:
                raise ValueError('invalid guidance release window or strength')
            if mode != 'dc':
                kernel = self.options['kernel']
                if isinstance(kernel,bool) or not isinstance(kernel,int) or kernel < 1 or kernel % 2 != 1:
                    raise ValueError('odd positive guidance kernel required')
        elif mode == 'ema':
            if number('tau') <= 0 or number('initial_interval') < 0 or not 0 < number('release_sigma') <= 1:
                raise ValueError('invalid EMA intervals')
        elif mode == 'pressure':
            if number('ratio') <= 0:
                raise ValueError('positive pressure ratio required')
        elif mode == 'notch':
            if not 0 <= number('low') < number('high') <= 1 or number('scale') < 0:
                raise ValueError('invalid notch window or scale')
        elif not 0 <= number('strength') <= 1:
            raise ValueError('guidance correction strength must lie in [0, 1]')
        self.average = None
        self.previous_sigma = None

    def __call__(self, conditional, negative, scale, sigma, sample=None):
        c, n = conditional.float(), negative.float()
        delta = c-n
        o = self.options
        if scale == 1.:
            return c
        if self.mode in ('bandlimit','highpass','dc'):
            if sigma <= o['end']:
                return c+(scale-1.)*delta
            low = delta.mean(dim=(-2,-1),keepdim=True) if self.mode == 'dc' else spatial_lowpass(delta,o['kernel'])
            fraction = min(1., max(0., (o['start']-sigma)/(o['start']-o['end'])))
            amount = o['initial_high']+(1-o['initial_high'])*fraction
            delta = low+amount*(delta-low) if self.mode == 'bandlimit' else delta-(1-amount)*low
        elif self.mode == 'ema':
            if self.average is None:
                self.average = torch.zeros_like(delta)
                interval = o['initial_interval']
            else:
                interval = max(0., self.previous_sigma-sigma)
            alpha = -math.expm1(-interval/o['tau'])
            self.average = torch.lerp(self.average, delta, alpha)
            self.previous_sigma = sigma
            blend = min(1., max(0., sigma/o['release_sigma']))
            delta = torch.lerp(delta, self.average, blend)
        elif self.mode == 'pressure':
            ratio = o['ratio']
            correction = (scale-1.)*delta
            if o.get('local', False):
                cnorm = c.square().mean(1, keepdim=True).sqrt()
                dnorm = correction.square().mean(1, keepdim=True).sqrt()
            else:
                cnorm, dnorm = rms(c), rms(correction)
            delta = delta*(ratio*cnorm/dnorm.clamp_min(1e-8)).clamp(max=1.)
        elif self.mode == 'notch':
            if o['low'] < sigma <= o['high']:
                scale = o['scale']
        elif self.mode == 'orthogonal':
            dims = (-2,-1) if o.get('channelwise', False) else tuple(range(1,c.ndim))
            parallel = (delta*c).sum(dims,keepdim=True)/c.square().sum(dims,keepdim=True).clamp_min(1e-8)*c
            delta = delta-o['strength']*parallel
        elif self.mode == 'rescale':
            guided = c+(scale-1.)*delta
            dims = tuple(range(1,c.ndim))
            ratio = c.std(dims,keepdim=True,correction=0)/guided.std(dims,keepdim=True,correction=0).clamp_min(1e-8)
            return guided*((1-o['strength'])+o['strength']*ratio)
        elif self.mode == 'x0_moments':
            if sample is None or sigma <= 0:
                raise ValueError('x0 moment control needs the real FP32 latent and positive sigma')
            x0_c = sample.float()-sigma*c
            x0_g = x0_c-sigma*(scale-1.)*delta
            dims = (-2,-1)
            mc, mg = [z.mean(dims,keepdim=True) for z in (x0_c,x0_g)]
            sc, sg = [z.std(dims,keepdim=True,correction=0) for z in (x0_c,x0_g)]
            normalized = (x0_g-mg)*(sc/sg.clamp_min(1e-8))+mc
            return (sample.float()-torch.lerp(x0_g,normalized,o['strength']))/sigma
        return c+(scale-1.)*delta
