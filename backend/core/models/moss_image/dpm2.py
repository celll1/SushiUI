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
    s,n=float(sigma),float(next_sigma)
    if not math.isfinite(s+n) or not 0<=n<s<=1:
        raise ValueError('MOSS DPM2 requires decreasing native sigmas in [0,1]')
    down,scale,noise=n,1.,0.
    if ancestral and n>0:
        ratio=n*(1-s)/(s*(1-n))
        scale=1-n+n*ratio
        down=n*ratio/scale
        noise=n*math.sqrt(((s-n)/(s*(1-n)))*(1+ratio))
    return StepPlan(down,None if down==0 else math.sqrt(s)*math.sqrt(down),scale,noise)
