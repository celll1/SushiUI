"""Shifted flow-sigma grids; the uniform path preserves upstream arithmetic."""
import math
import torch
from api.param_defaults import GENERATION_DEFAULTS
from .vendor.flow.solver import FlowDPMSolver


def validate_schedule(choice):
    choice = GENERATION_DEFAULTS["schedule_type"] if choice is None else choice
    if not isinstance(choice, str) or choice not in ("uniform", "sgm_uniform", "karras", "exponential"):
        raise ValueError("Iris schedule_type requires uniform, karras or exponential (legacy sgm_uniform is uniform)")
    return choice


def time_grid(steps, shift, num_train_timesteps, choice=None):
    choice = validate_schedule(choice)
    if choice in ("uniform", "sgm_uniform"):
        return FlowDPMSolver.time_grid(steps, shift)
    native = FlowDPMSolver.time_grid(num_train_timesteps - 1, shift)
    maximum, minimum = native[0], native[-2]
    ramp = torch.linspace(0, 1, steps, dtype=torch.float64)
    if choice == "karras":
        # Match the common flow scheduler's fixed Karras rho.
        sigmas = (maximum**(1/7) + ramp * (minimum**(1/7) - maximum**(1/7)))**7
    else:
        sigmas = torch.exp(math.log(maximum) + ramp * (math.log(minimum) - math.log(maximum)))
    return sigmas.tolist() + [0.0]
