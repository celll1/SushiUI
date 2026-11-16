"""High-noise CFG controls: Euler displacement limit and guidance interval."""

import math

import torch


def validate_initial_cfg(params, arch="anima"):
    validate_guidance_interval(params, arch)
    if not params.get("cfg_initial_update_enabled", False):
        return
    if arch != "anima":
        raise ValueError("Initial CFG update limit currently supports Anima only")
    if params.get("sampler", "euler") != "euler":
        raise ValueError("Initial CFG update limit requires the Euler sampler")
    if params.get("spectrum_enable", False):
        raise ValueError("Initial CFG update limit requires branch predictions; disable Spectrum")
    for key in ("cfg_initial_update_max_rms", "cfg_initial_update_sigma_min"):
        from api.param_defaults import GENERATION_DEFAULTS
        value = float(params.get(key, GENERATION_DEFAULTS[key]))
        if not math.isfinite(value) or (value <= 0 if key.endswith("max_rms") else not 0 <= value <= 1):
            raise ValueError(f"Invalid {key}")


def validate_guidance_interval(params, arch="anima"):
    if not params.get("cfg_guidance_interval_enabled", False):
        return
    if arch != "anima":
        raise ValueError("CFG guidance interval currently supports Anima only")
    from api.param_defaults import GENERATION_DEFAULTS
    value = float(params.get("cfg_guidance_interval_sigma_max", GENERATION_DEFAULTS["cfg_guidance_interval_sigma_max"]))
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("Invalid cfg_guidance_interval_sigma_max")


def guidance_active(sigma, settings):
    """Kynkaanniemi et al. 2024 (arXiv:2404.07724): CFG=1 above the interval."""
    if not settings.get("cfg_guidance_interval_enabled", False):
        return True
    from api.param_defaults import GENERATION_DEFAULTS
    return sigma <= settings.get("cfg_guidance_interval_sigma_max", GENERATION_DEFAULTS["cfg_guidance_interval_sigma_max"])


def limit_initial_cfg(guided, conditional, unconditional, scale, sigma, dt,
                      settings, mask=None, collect_metrics=False):
    """Keep independent style guidance intact by correcting only prompt CFG."""
    if (not settings.get("cfg_initial_update_enabled", False)
            or unconditional is None or scale <= 1):
        return guided, None
    from api.param_defaults import GENERATION_DEFAULTS
    threshold = settings.get("cfg_initial_update_sigma_min", GENERATION_DEFAULTS["cfg_initial_update_sigma_min"])
    if sigma < threshold:
        return guided, None
    budget = settings.get("cfg_initial_update_max_rms", GENERATION_DEFAULTS["cfg_initial_update_max_rms"])
    delta = conditional.float() - unconditional.float()
    dims = tuple(range(1, delta.ndim))
    if mask is None:
        rms = delta.square().mean(dim=dims, keepdim=True).sqrt()
    else:
        weight = mask.float().expand_as(delta)
        rms = ((delta * weight).square().sum(dim=dims, keepdim=True)
               / weight.square().sum(dim=dims, keepdim=True).clamp_min(1)).sqrt()
    extra = abs(dt) * (scale - 1) * rms
    ratio = (budget / extra.clamp_min(torch.finfo(torch.float32).tiny)).clamp(max=1)
    effective = 1 + (scale - 1) * ratio
    # Preserve exact identity where no intervention is necessary, including mixed batches.
    corrected = torch.where(ratio < 1, guided.float() + (effective - scale) * delta, guided)
    metrics = None
    if collect_metrics:
        metrics = {
            "guidance_scale_requested": float(scale),
            "guidance_scale_effective": effective.flatten().tolist(),
            "cfg_extra_update_rms_before": extra.flatten().tolist(),
            "cfg_extra_update_rms_after": (extra * ratio).flatten().tolist(),
        }
    return corrected, metrics


def needs_cfg_branch(scale, settings):
    """Anima supports interpolation (including CFG=0), as well as extrapolation."""
    if settings.get("cfg_schedule_type", "constant") == "constant":
        return scale != 1
    end = settings.get("cfg_schedule_max")
    return scale != 1 or settings.get("cfg_schedule_min", 1) != 1 or (end is not None and end != 1)
