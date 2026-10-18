"""Non-reentrant checkpoint inputs on CPU, with optional pinned restoration."""
from contextlib import nullcontext
from api.param_defaults import TRAINING_DEFAULTS as D


def settings(config):
    flags=[config.get(key,D[key]) for key in ('cpu_offload_checkpointing','async_cpu_offload_checkpointing')]
    if any(type(value) is not bool for value in flags):
        raise ValueError('MOSS CPU checkpoint offload flags must be boolean')
    if any(flags) and config.get('gradient_checkpointing',D['gradient_checkpointing']) is not True:
        raise ValueError('MOSS CPU checkpoint offload requires gradient_checkpointing=true')
    return 'pinned' if flags[1] else 'cpu' if flags[0] else 'off'


def recipe(config):
    mode=settings(config)
    return None if mode=='off' else dict(format='moss-checkpoint-input-offload-v1',mode=mode,
        scope='joint-and-partition-inputs',save='blocking-cpu',restore='nonblocking-pinned' if mode=='pinned' else 'blocking')


def configure(trainer):
    config=dict(trainer.config,gradient_checkpointing=trainer.gradient_checkpointing)
    trainer.transformer._moss_checkpoint_input_offload=settings(config)


def checkpoint(model,function,*args,**kwargs):
    import torch
    from torch.autograd.graph import save_on_cpu
    from torch.utils.checkpoint import checkpoint as native_checkpoint
    mode=getattr(model,'_moss_checkpoint_input_offload','off')
    pinned=mode=='pinned' and any(isinstance(value,torch.Tensor) and value.is_cuda for value in args)
    context=nullcontext() if mode=='off' else save_on_cpu(pin_memory=pinned)
    with context:
        return native_checkpoint(function,*args,**kwargs)
