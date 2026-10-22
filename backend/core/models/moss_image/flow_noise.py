"""Finite native-flow noise splits for ancestral integration and VP posteriors."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NoiseSplit:
    down:float
    scale:float
    noise_sigma:float


def split(sigma,next_sigma,*,ancestral):
    s,n=float(sigma),float(next_sigma)
    if not math.isfinite(s+n) or not 0<=n<s<=1:
        raise ValueError('MOSS sampling requires decreasing native sigmas in [0,1]')
    down,scale,noise=n,1.,0.
    if ancestral and n>0:
        ratio=n*(1-s)/(s*(1-n))
        scale=1-n+n*ratio
        down=n*ratio/scale
        noise=n*math.sqrt(((s-n)/(s*(1-n)))*(1+ratio))
    return NoiseSplit(down,scale,noise)


def vp_alpha(sigma):
    s=float(sigma)
    return ((1-s)/math.hypot(1-s,s))**2
