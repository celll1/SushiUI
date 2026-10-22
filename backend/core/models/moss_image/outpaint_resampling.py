"""Band-limited RePaint visits and whole-canvas forward transitions in native flow."""
from collections import Counter
import math
import torch
from diffusers.utils.torch_utils import randn_tensor
from api.param_defaults import OUTPAINT_DEFAULTS as D

KEYS=('outpaint_resample_count','outpaint_jump_length')


def settings(values):
    options={key:values.get(key,D[key]) for key in KEYS}
    if any(type(value) is not int or value<1 for value in options.values()):
        raise ValueError('MOSS outpaint resample count and jump length must be positive integers')
    return options


def plan(total,options):
    repeats,jump=(options[key] for key in KEYS)
    anchors=set(range(math.ceil(.15*total),math.floor(.70*total)+1,jump)) if repeats>1 else set()
    anchors={index for index in anchors if jump<=index<=total}
    visits=[]
    for index in range(total):
        visits.append((index,False))
        if index+1 in anchors:
            for _ in range(repeats-1):visits.extend((index+1-jump+k,k==0) for k in range(jump))
    return visits


def transition(low,high):
    low,high=float(low),float(high)
    if not math.isfinite(low+high) or not 0<=low<high<=1:
        raise ValueError('MOSS RePaint jumps require 0 <= low < high <= 1')
    gain=(1-high)/(1-low)
    variance=max(0.,high*high-gain*gain*low*low)
    return gain,math.sqrt(variance)


def describe(options):
    return dict(options=options,requested=options[KEYS[0]]>1,applied=False,reason='passthrough',
        coordinate_system='native_flow',band=[.15,.70],logical_steps=0,planned_visits=0,
        completed_visits=0,visit_counts=[],visits=[],jumps=[],solver_resets=0,cache_resets=0)


class Resampling:
    def __init__(self,options,record):self.options=options;self.record=record;self.counts=Counter()

    def prepare(self,total):
        visits=plan(total,self.options);self.counts=Counter(index for index,_ in visits)
        self.record.update(logical_steps=total,planned_visits=len(visits),
            visit_counts=[self.counts[index] for index in range(total)],
            reason='planned' if len(visits)>total else 'no_eligible_anchors' if self.record['requested'] else 'disabled')
        return visits

    def jump(self,value,low,high,*,generator,visit,from_index,to_index):
        gain,noise_sigma=transition(low,high)
        fresh=randn_tensor(value.shape,generator=generator,device=value.device,dtype=torch.float32)
        result=gain*value.float()+noise_sigma*fresh
        if not torch.isfinite(result).all():raise ValueError('MOSS RePaint produced nonfinite latents')
        self.record.update(applied=True,reason='applied')
        self.record['jumps'].append(dict(visit=visit,from_index=from_index,to_index=to_index,
            low_sigma=float(low),high_sigma=float(high),gain=gain,noise_sigma=noise_sigma))
        return result

    def completed(self,visit,index,jump,evaluations):
        self.record['completed_visits']+=1
        self.record['visits'].append(dict(visit=visit,index=index,jump=jump,model_evaluations=evaluations))
