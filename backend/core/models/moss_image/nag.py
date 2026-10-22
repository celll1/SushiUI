"""Paired joint-attention NAG with true per-branch text lengths and rotary positions."""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class JointNAG:
    lengths: tuple
    scale: float
    tau: float
    alpha: float

    @property
    def text_length(self):return max(self.lengths)

    def rope(self,model,height,width,device,dtype):
        rows=[]
        for length in self.lengths:
            value=model.rope(height,width,length,device).to(dtype)
            rows.append(F.pad(value,(0,0,0,self.text_length-length)))
        return torch.cat(rows)

    def at_prefix(self,prefix):
        if prefix<self.text_length or prefix%self.text_length:raise ValueError('MOSS NAG text copies must follow the parent lattice')
        copies=prefix//self.text_length
        return JointNAG(tuple(length*copies for length in self.lengths),self.scale,self.tau,self.alpha)

    def mask(self,output):
        images=output.shape[1]-self.text_length
        if images<1 or output.shape[0]!=2:raise ValueError('Invalid MOSS NAG joint sequence')
        positions=torch.arange(output.shape[1],device=output.device)
        ends=positions.new_tensor(self.lengths)+images
        return (positions[None,:]<ends[:,None])[:,None,None,:]

    def guide(self,output):
        from core.inference.nag_dit import nag_guidance
        images=output.shape[1]-self.text_length
        guided=nag_guidance(output[:1,:images],output[1:,:images],
            scale=self.scale,tau=self.tau,alpha=self.alpha,norm_p=2)
        return torch.cat((guided.expand(2,-1,-1),output[:,images:]),dim=1)


def prepare_joint(model,video,positive,negative,height,width,options):
    if model.training and torch.is_grad_enabled():raise ValueError('MOSS NAG is an inference/preview mechanism')
    for key in ('scale','tau','alpha'):
        value=options[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('MOSS NAG controls must be finite numbers')
    if options['scale']<0 or options['tau']<=0 or not 0<=options['alpha']<=1:
        raise ValueError('Invalid MOSS NAG scale/tau/alpha')
    lengths=(positive.shape[1],negative.shape[1])
    if min(lengths)<1:raise ValueError('MOSS NAG needs valid positive and negative text tokens')
    context=JointNAG(lengths,options['scale'],options['tau'],options['alpha'])
    rows=[]
    for index,(text,length) in enumerate(zip((positive,negative),lengths)):
        rope=model.rope(height,width,length,video.device).to(video.dtype)
        refined=model.text_embedder(text,rope[:,height*width:])
        rows.append(torch.cat((video[index:index+1],F.pad(refined,(0,0,0,context.text_length-length))),dim=1))
    return torch.cat(rows),context.rope(model,height,width,video.device,video.dtype),context


KEYS=('nag_enable','nag_scale','nag_tau','nag_alpha','nag_sigma_end','nag_negative_prompt')


def normalize_nag(values=None,*,training=False):
    from api.param_defaults import GENERATION_DEFAULTS,TRAINING_DEFAULTS
    defaults=TRAINING_DEFAULTS if training else GENERATION_DEFAULTS
    prefix='sample_' if training else ''
    values=values or {}
    result={key:values.get(prefix+key,defaults[prefix+key]) for key in KEYS}
    if type(result['nag_enable']) is not bool or not isinstance(result['nag_negative_prompt'],str):
        raise ValueError('MOSS NAG enable/prompt must be boolean/string')
    for key in KEYS[1:-1]:
        value=result[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f'MOSS {key} must be finite and nonnegative')
    if result['nag_tau']==0 or result['nag_alpha']>1:raise ValueError('MOSS NAG needs tau>0 and alpha in [0,1]')
    return result


def enabled(options):
    return options['nag_enable'] and abs(options['nag_scale']-1)>1e-5 and options['nag_alpha']>0


def native_cutoff(options):
    # x_flow/(1-sigma_flow) has VE noise scale sigma_flow/(1-sigma_flow).
    value=options['nag_sigma_end']
    return value/(1+value)


def pair_options(options):return {key:options['nag_'+key] for key in ('scale','tau','alpha')}
