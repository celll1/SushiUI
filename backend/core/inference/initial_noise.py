"""Opt-in low-frequency perturbation of the txt2img starting noise."""
from contextvars import ContextVar
from functools import wraps
import hashlib
import math

import torch
from torch.nn import functional as F

from api.param_defaults import GENERATION_DEFAULTS

_POLICY = ContextVar("initial_noise_lowfreq", default=None)


def validate(strength, grid):
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength < 0:
        raise ValueError("initial_noise_lowfreq_strength must be a finite nonnegative number")
    if isinstance(grid, bool) or not isinstance(grid, int) or not 1 <= grid <= 16:
        raise ValueError("initial_noise_lowfreq_grid must be an integer from 1 to 16")


def policy(params):
    strength = params.get("initial_noise_lowfreq_strength", GENERATION_DEFAULTS["initial_noise_lowfreq_strength"])
    grid = params.get("initial_noise_lowfreq_grid", GENERATION_DEFAULTS["initial_noise_lowfreq_grid"])
    strength = 0.0 if strength is None else strength
    grid = GENERATION_DEFAULTS["initial_noise_lowfreq_grid"] if grid is None else grid
    validate(strength, grid)
    return (float(strength), int(grid)) if strength > 0 else None


def initial_noise_request(function):
    @wraps(function)
    def run(manager, params, *args, **kwargs):
        try:
            requested = policy(params)
        except ValueError as exc:
            from api.error_handlers import ValidationError
            raise ValidationError(str(exc)) from exc
        token = _POLICY.set(requested)
        try:
            return function(manager, params, *args, **kwargs)
        finally:
            _POLICY.reset(token)
    return run


def _seed(noise):
    # The field follows the generation seed through the noise it perturbs.
    sample = noise.detach().reshape(-1)[:64].float().cpu().numpy().tobytes()
    return int.from_bytes(hashlib.sha256(sample).digest()[:8], "little")


def perturb(noise, *, channel_dim=1, subpixels=1, scale=1.0):
    """Add a smooth per-channel field to noise of std ``scale`` whose last two dims are spatial.

    Strength is in units of the noise's own low-frequency amplitude at this grid,
    ``grid / sqrt(elements per field)``, so resolution and packing do not change its
    effect. ``subpixels`` consecutive channels share one field (channel-major 2x2
    patchified latents use 4).
    """
    policy = _POLICY.get()
    if policy is None:
        return noise
    strength, grid = policy
    channel_dim %= noise.ndim
    if channel_dim in (0, noise.ndim - 2, noise.ndim - 1):
        raise ValueError("initial noise channels must sit between batch and spatial dims")
    height, width = noise.shape[-2:]
    channels = noise.shape[channel_dim]
    if channels % subpixels:
        raise ValueError("initial noise channels are not whole patchified groups")
    generator = torch.Generator().manual_seed(_seed(noise))
    field = torch.randn(noise.shape[0], channels // subpixels, grid, grid, generator=generator)
    field = F.interpolate(field, size=(height, width), mode="bicubic", align_corners=False)
    spread = field.std()
    if spread > 0:
        field = field / spread
    field = field.repeat_interleave(subpixels, dim=1)
    shape = [1] * noise.ndim
    shape[0], shape[channel_dim], shape[-2], shape[-1] = noise.shape[0], channels, height, width
    amplitude = scale * strength * grid / math.sqrt(subpixels * height * width)
    return noise + amplitude * field.reshape(shape).to(device=noise.device, dtype=noise.dtype)


def perturb_tokens(tokens, height, width, *, subpixels, channel_major=True):
    """Token-sequence noise ``(B, height*width, C*subpixels)``."""
    if _POLICY.get() is None:
        return tokens
    batch, count, packed = tokens.shape
    if count != height * width:
        raise ValueError("initial noise token grid does not match its sequence")
    spatial = tokens.transpose(1, 2).reshape(batch, packed, height, width)
    if not channel_major:
        spatial = spatial.reshape(batch, subpixels, packed // subpixels, height, width).transpose(1, 2)
        spatial = spatial.reshape(batch, packed, height, width)
    spatial = perturb(spatial, subpixels=subpixels)
    if not channel_major:
        spatial = spatial.reshape(batch, packed // subpixels, subpixels, height, width).transpose(1, 2)
        spatial = spatial.reshape(batch, packed, height, width)
    return spatial.reshape(batch, packed, count).transpose(1, 2).contiguous()
