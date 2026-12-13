"""Flow-matching (Rectified Flow) scheduler for Anima.

Anima uses a discrete-time flow matching scheduler where:
  - sigmas: linearly spaced from 1.0 (pure noise) to 0.0 (clean) across N steps
  - x_t = (1 - sigma) * x_0 + sigma * noise
  - model predicts velocity v = noise - x_0
  - Euler update: x_{t-dt} = x_t - dt * v

The "shift" parameter modulates the sigma schedule to favor higher-noise or
lower-noise regions (timestep_shift in flux-style schedulers). shift=1.0
means uniform; values >1.0 push more steps toward high noise (recommended
for high-resolution inference).
"""

from typing import List, Optional, Tuple

import torch
import math
from api.param_defaults import GENERATION_DEFAULTS


ANIMA_SCHEDULE_TYPES = ("uniform", "adaptive_dual")
# Anchored at 1024x1024 (4096 patched tokens); calibrated so high-res layout and low-sigma detail coexist at fixed steps.
ADAPTIVE_DUAL_BASE_TOKENS = 4096.0
ADAPTIVE_DUAL_RESOLUTION_EXP = 0.35
ADAPTIVE_DUAL_MIN_SHIFT = 1.5
ADAPTIVE_DUAL_MAX_SHIFT = 5.5
ADAPTIVE_DUAL_LOW_POWER = 1.35


def validate_timestep_shift(value):
    if isinstance(value, bool):
        raise ValueError("Anima timestep shift must be finite and positive")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Anima timestep shift must be finite and positive")
    return value


def normalize_anima_schedule_type(value) -> str:
    if value is None or value == "":
        return "uniform"
    if not isinstance(value, str):
        raise ValueError("Anima schedule_type must be a string")
    key = value.strip().lower()
    if key in ("", "uniform", "flow", "karras", "exponential"):
        return "uniform"
    if key == "adaptive_dual":
        return "adaptive_dual"
    raise ValueError(f"Unsupported Anima schedule_type '{value}'. Supported: {', '.join(ANIMA_SCHEDULE_TYPES)}")


def resolve_anima_effective_shift(
    shift: float,
    schedule_type: str = "uniform",
    *,
    tokens: Optional[int] = None,
) -> float:
    shift = validate_timestep_shift(shift)
    mode = normalize_anima_schedule_type(schedule_type)
    if mode != "adaptive_dual":
        return shift
    if tokens is None:
        scale = 1.0
    else:
        if isinstance(tokens, bool) or not math.isfinite(float(tokens)) or float(tokens) <= 0:
            raise ValueError("Anima token count must be finite and positive")
        scale = (float(tokens) / ADAPTIVE_DUAL_BASE_TOKENS) ** ADAPTIVE_DUAL_RESOLUTION_EXP
    return min(ADAPTIVE_DUAL_MAX_SHIFT, max(ADAPTIVE_DUAL_MIN_SHIFT, shift * scale))


class AnimaFlowMatchScheduler:
    """Minimal flow-matching Euler scheduler for Anima."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = GENERATION_DEFAULTS["timestep_shift"]):
        self.num_train_timesteps = num_train_timesteps
        self.shift = validate_timestep_shift(shift)
        self.sigmas: Optional[torch.Tensor] = None
        self.timesteps: Optional[torch.Tensor] = None
        self.num_inference_steps: Optional[int] = None
        self.effective_shift: float = self.shift
        self.effective_schedule_type: str = "uniform"

    @staticmethod
    def time_shift(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
        # Used by flux-style schedulers. Reduces to identity when mu == 0.
        return mu * t / (1 + (mu - 1) * t) if mu != 1.0 else t

    def set_timesteps(self, num_inference_steps: int, device: torch.device,
                       shift: Optional[float] = None,
                       schedule_type: str = "uniform",
                       *, tokens: Optional[int] = None) -> None:
        if shift is None:
            shift = self.shift
        mode = normalize_anima_schedule_type(schedule_type)
        effective_shift = resolve_anima_effective_shift(shift, mode, tokens=tokens)
        self.effective_shift = effective_shift
        self.effective_schedule_type = mode
        # sigmas linear from 1.0 -> 0.0 across N+1 boundaries, drop final 0.
        sigmas = torch.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps, device=device, dtype=torch.float32)
        if mode == "adaptive_dual":
            up = sigmas.pow(ADAPTIVE_DUAL_LOW_POWER)
            sigmas = (effective_shift * up) / (effective_shift * up + (1.0 - sigmas))
        elif effective_shift != 1.0:
            sigmas = effective_shift * sigmas / (1 + (effective_shift - 1) * sigmas)
        # Append a final 0.0 so we can compute dt = sigmas[i] - sigmas[i+1]
        sigmas = torch.cat([sigmas, torch.zeros(1, device=device, dtype=torch.float32)])
        self.sigmas = sigmas
        # Anima expects the timestep to be the sigma value directly (range [0, 1]),
        # NOT sigma * num_train_timesteps — see sd-scripts anima_train_utils.sample().
        self.timesteps = sigmas[:-1].clone()
        self.num_inference_steps = num_inference_steps

    def scale_noise(self, sample: torch.Tensor, step_index: int, noise: torch.Tensor) -> torch.Tensor:
        """For img2img/inpaint init: x_t = (1 - sigma) * x_0 + sigma * noise."""
        sigma = self.sigmas[step_index].to(sample.dtype).to(sample.device)
        return (1.0 - sigma) * sample + sigma * noise

    def step(self, model_output: torch.Tensor, step_index: int, sample: torch.Tensor) -> torch.Tensor:
        """One Euler step: x_{t-1} = x_t - dt * v(x_t, t)."""
        sigma = self.sigmas[step_index]
        sigma_next = self.sigmas[step_index + 1]
        dt = (sigma_next - sigma).to(sample.dtype).to(sample.device)
        return sample + dt * model_output.to(sample.dtype)

    def get_timestep(self, step_index: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.timesteps[step_index].to(device=device, dtype=dtype)
