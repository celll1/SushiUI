"""Named adaptive-clip continuation; probe and spike logs remain session-local."""
import math
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.optimizers.fused_grad_clip import _SCALE_DECAY

FORMAT='moss-gradient-clip-v1'
KEYS=('fused_grad_clip_factor','fused_grad_clip_warmup_steps','per_parameter_grad_probe','grad_spike_log_factor')


def option(config,key):
    value=config.get(key)
    return D[key] if value is None else value


def validate(config):
    for key in ('fused_grad_clip_factor','grad_spike_log_factor'):
        value=option(config,key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('MOSS '+key+' must be finite and nonnegative')
    warmup=option(config,'fused_grad_clip_warmup_steps')
    if type(warmup) is not int or warmup<1:raise ValueError('MOSS fused_grad_clip_warmup_steps must be a positive integer')
    if type(config.get('per_parameter_grad_probe',D['per_parameter_grad_probe'])) is not bool:
        raise ValueError('MOSS per_parameter_grad_probe must be boolean')


def recipe(trainer):
    config=getattr(trainer,'config',{})
    factor=option(config,'fused_grad_clip_factor')
    if factor<=0:return None
    return dict(format=FORMAT,algorithm='relative-zero-safe-cpu64-v1',factor=float(factor),warmup=option(config,'fused_grad_clip_warmup_steps'),decay=_SCALE_DECAY)


def ownership(trainer):
    from core.training.checkpoint_runtime import parameters
    params=parameters(trainer)
    return params,{name:dict(shape=list(p.shape),dtype=str(p.dtype)) for name,p in params.items()}


def capture(trainer):
    clipper=getattr(trainer,'_fused_grad_clipper',None);policy=recipe(trainer)
    if clipper is None:
        if policy is not None:raise ValueError('MOSS active gradient clip was not installed')
        return None
    if (clipper.monitor_only!=(policy is None) or clipper.decay!=_SCALE_DECAY
            or policy is not None and (clipper.factor!=policy['factor'] or clipper.warmup_steps!=policy['warmup'])):
        raise ValueError('MOSS gradient clip execution differs from its policy')
    params,owners=ownership(trainer);names={id(p):name for name,p in params.items()}
    if clipper._scale.keys()!=clipper._seen.keys() or clipper._scale.keys()-names.keys():
        raise ValueError('MOSS gradient clip state has foreign parameter ownership')
    values={names[key]:dict(scale=value.detach().to('cpu',copy=True),seen=clipper._seen[key],device=value.device.type)
        for key,value in clipper._scale.items()}
    state=dict(format=FORMAT,mode='probe' if clipper.monitor_only else 'clip',policy=policy,owners=owners,values=values)
    validated(trainer,state)
    return state


def validated(trainer,state):
    policy=recipe(trainer);clipper=getattr(trainer,'_fused_grad_clipper',None)
    if state is None:
        if policy is not None:raise ValueError('MOSS gradient clip checkpoint state is missing')
        return None
    if (not isinstance(state,dict) or set(state)!={'format','mode','policy','owners','values'}
            or state['format']!=FORMAT or state['mode'] not in ('probe','clip') or state['policy']!=policy
            or (state['mode']=='clip')!=(policy is not None)):
        raise ValueError('MOSS gradient clip checkpoint policy differs or is malformed')
    if clipper is None:
        if policy is not None:raise ValueError('MOSS active gradient clip was not installed')
        return None
    if (clipper.monitor_only!=(policy is None) or clipper.decay!=_SCALE_DECAY
            or policy is not None and (clipper.factor!=policy['factor'] or clipper.warmup_steps!=policy['warmup'])):
        raise ValueError('MOSS gradient clip execution differs from its policy')
    params,owners=ownership(trainer)
    if state['owners']!=owners:raise ValueError('MOSS gradient clip checkpoint ownership differs')
    values=state['values']
    if not isinstance(values,dict) or values.keys()-params.keys():raise ValueError('MOSS gradient clip checkpoint has foreign scales')
    for row in values.values():
        if not isinstance(row,dict) or set(row)!={'scale','seen','device'}:raise ValueError('MOSS gradient clip scale record is malformed')
        scale=row['scale']
        if (not isinstance(scale,torch.Tensor) or scale.shape!=torch.Size([]) or scale.dtype!=torch.float32
                or scale.device.type!='cpu' or not torch.isfinite(scale) or scale<0
                or type(row['seen']) is not int or row['seen']<1 or row['device'] not in ('cpu','cuda')
                or row['device']=='cuda' and torch.device(trainer.device).type!='cuda'):
            raise ValueError('MOSS gradient clip scale/count/device is invalid')
    return state


def restore(trainer,state):
    state=validated(trainer,state)
    if state is None:return
    params,_=ownership(trainer);clipper=trainer._fused_grad_clipper
    scales={id(params[name]):row['scale'].detach().to(device='cpu' if row['device']=='cpu' else trainer.device,copy=True)
        for name,row in state['values'].items()}
    seen={id(params[name]):row['seen'] for name,row in state['values'].items()}
    clipper._scale=scales;clipper._seen=seen
    clipper._observed.clear();clipper._clipped=clipper._worst_ratio=clipper._worst_index=None
