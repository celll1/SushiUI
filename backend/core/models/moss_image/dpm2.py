"""Finite native-flow midpoint and VE-ratio ancestral noise budgets."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class StepPlan:
    down:float
    midpoint:float|None
    scale:float
    noise_sigma:float


def plan(sigma,next_sigma,*,ancestral):
    from .flow_noise import split
    state=split(sigma,next_sigma,ancestral=ancestral)
    midpoint=None if state.down==0 else math.sqrt(float(sigma))*math.sqrt(state.down)
    return StepPlan(state.down,midpoint,state.scale,state.noise_sigma)
