"""Shared CFG controls around the pinned native solver."""

import math
import torch

from .vendor.flow.solver import FlowDPMSolver

CONTROL_KEYS = (
    "cfg_schedule_type", "cfg_schedule_min", "cfg_schedule_max", "cfg_schedule_power",
    "cfg_rescale_snr_alpha", "dynamic_threshold_percentile", "dynamic_threshold_mimic_scale",
)


def resolve_guidance(params=None):
    from api.param_defaults import GENERATION_DEFAULTS
    controls = {key: GENERATION_DEFAULTS[key] for key in CONTROL_KEYS}
    if params:
        controls.update({key: params[key] for key in CONTROL_KEYS if key in params})
    kind = controls["cfg_schedule_type"]
    if kind not in ("constant", "linear", "quadratic", "cosine", "exponential", "snr_based"):
        raise ValueError("Unsupported Iris CFG schedule")
    for key in CONTROL_KEYS[1:]:
        value = controls[key]
        if key == "cfg_schedule_max" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Iris {key} must be finite")
        if value < 0:
            raise ValueError(f"Iris {key} must be nonnegative")
    if controls["cfg_schedule_power"] <= 0 or controls["dynamic_threshold_mimic_scale"] <= 0:
        raise ValueError("Iris CFG power and threshold mimic scale must be positive")
    if kind == "exponential" and controls["cfg_schedule_power"] > 700:
        raise ValueError("Iris exponential CFG power must not exceed 700")
    if controls["dynamic_threshold_percentile"] > 100:
        raise ValueError("Iris threshold percentile must be in [0,100]")
    return controls


def requires_negative(cfg_scale, controls):
    return cfg_scale != 1 or controls["cfg_schedule_type"] != "constant"


class GuidedSolver(FlowDPMSolver):
    def __init__(self, *args, controls=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.controls = resolve_guidance(controls)

    def _model_out(self, x, t, cond, uncond):
        controls = self.controls
        percentile = controls["dynamic_threshold_percentile"]
        if controls["cfg_schedule_type"] == "constant":
            out = super()._model_out(x, t, cond, uncond)
        elif uncond is None or not self.cfg_interval[0] < t < self.cfg_interval[1]:
            time = torch.full((x.shape[0],), t * self.num_timesteps,
                              device=x.device, dtype=torch.float32)
            out = self.model_fn(x, time, cond)
        else:
            from core.inference.custom_sampling import calculate_dynamic_cfg
            time = torch.full((x.shape[0],), t * self.num_timesteps,
                              device=x.device, dtype=torch.float32)
            unconditional, conditional = self.model_fn(
                torch.cat([x, x]), torch.cat([time, time]), torch.cat([uncond, cond])
            ).chunk(2)
            snr = None
            if controls["cfg_schedule_type"] == "snr_based":
                norm = torch.linalg.vector_norm(unconditional.float()).item()
                delta = torch.linalg.vector_norm((conditional - unconditional).float()).item()
                if norm > 1e-8:
                    snr = (delta / norm) ** 2
            scale = calculate_dynamic_cfg(
                float(t), 1.0, self.cfg_scale,
                **{key: controls[key] for key in CONTROL_KEYS[:5]}, snr=snr,
            )
            out = unconditional + scale * (conditional - unconditional)
        if percentile > 0:
            from core.inference.custom_sampling import dynamic_thresholding
            out = dynamic_thresholding(out, percentile,
                                       controls["dynamic_threshold_mimic_scale"])
        return out
