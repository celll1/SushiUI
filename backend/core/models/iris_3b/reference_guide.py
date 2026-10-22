"""Request-owned RGB reference trajectories blended after each native flow step."""
from contextlib import contextmanager
from dataclasses import dataclass
import math
import numpy as np
from PIL import Image
import torch
from api.param_defaults import REFERENCE_GUIDE_DEFAULTS
from api.controlnet_inputs import finite_number


@dataclass
class PreparedGuide:
    clean: torch.Tensor
    noise: torch.Tensor
    strength: float
    start: int
    end: int


def normalize_guides(entries):
    if entries is None:return []
    if not isinstance(entries,(list,tuple)):raise ValueError("Iris Reference Guides require an ordered list")
    result=[]
    for entry in entries:
        if not isinstance(entry,dict) or entry.get("is_reference_guide") is not True or not isinstance(entry.get("image"),Image.Image):
            raise ValueError("Iris Reference Guide requires a decoded RGB reference entry")
        strength=entry.get("strength",REFERENCE_GUIDE_DEFAULTS["strength"])
        start=entry.get("start_step",REFERENCE_GUIDE_DEFAULTS["start_step"])
        end=entry.get("end_step",REFERENCE_GUIDE_DEFAULTS["end_step"])
        if (type(strength) not in (int,float) or not finite_number(strength) or not -2<=strength<=2
                or type(start) is not int or type(end) is not int or not 0<=start<=end<=1000):
            raise ValueError("Iris Reference Guide requires strength in [-2,2] and ordered integer steps within 0..1000")
        result.append((entry["image"],float(strength),start,end))
    return result


class IrisGuideExecutor:
    def __init__(self,entries,*,width,height,seed,cancelled):
        self.guides=[];self.cancelled=cancelled;self.closed=False
        for index,(image,strength,start,end) in enumerate(normalize_guides(entries)):
            self.check_cancel()
            if strength==0:continue
            pixels=np.asarray(image.convert("RGB").resize((width,height),Image.Resampling.BILINEAR)).copy()
            clean=torch.from_numpy(pixels).permute(2,0,1).float().unsqueeze(0)/127.5-1
            generator=torch.Generator(device="cpu").manual_seed((seed+17011+index)%(2**63))
            noise=torch.randn(clean.shape,generator=generator,dtype=torch.float32)
            self.guides.append(PreparedGuide(clean,noise,strength,start,end))
        self.check_cancel()

    @property
    def enabled(self):return bool(self.guides)

    def check_cancel(self):
        if self.cancelled():
            from .runtime import IrisCancelled
            raise IrisCancelled("Iris generation cancelled during Reference Guide")

    def _active(self,index,total):
        if self.closed:raise RuntimeError("Iris Reference Guide executor is closed")
        if type(index) is not int or type(total) is not int or not 0<=index<total:
            raise ValueError("Invalid Iris Reference Guide step")
        progress=1000*index/max(total-1,1)
        return [guide for guide in self.guides if guide.start<=progress<=guide.end]

    def active(self,index,total):return bool(self._active(index,total))

    def blend(self,pixels,*,index,total,sigma):
        self.check_cancel()
        active=self._active(index,total)
        if not active:return pixels
        if type(sigma) not in (int,float) or not math.isfinite(sigma) or not 0<=sigma<=1:
            raise ValueError("Iris Reference Guide sigma must be finite within [0,1]")
        if pixels.ndim!=4 or pixels.shape[1]!=3 or not pixels.is_floating_point():
            raise ValueError("Iris Reference Guide requires floating RGB pixels")
        result=pixels
        for guide in active:
            self.check_cancel()
            if tuple(guide.clean.shape[1:])!=tuple(result.shape[1:]):
                raise ValueError("Iris Reference Guide must match the native canvas")
            guide.clean=guide.clean.to(result);guide.noise=guide.noise.to(result)
            reference=(1-sigma)*guide.clean+sigma*guide.noise
            result=(1-guide.strength)*result+guide.strength*reference
        if not torch.isfinite(result).all():raise ValueError("Iris Reference Guide produced nonfinite pixels")
        self.check_cancel()
        return result

    def close(self):self.guides.clear();self.closed=True


@contextmanager
def generation_guides(entries,*,width,height,seed,cancelled):
    executor=IrisGuideExecutor(entries,width=width,height=height,seed=seed,cancelled=cancelled)
    try:yield executor
    finally:executor.close()
