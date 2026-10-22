"""Checkpoint input storage with a bounded forward/backward transfer lease."""
from contextlib import nullcontext,contextmanager
from api.param_defaults import TRAINING_DEFAULTS as D


def budget(config):
    value=config.get('activation_offload_pinned_budget_mb',D['activation_offload_pinned_budget_mb'])
    if type(value) is not int or not 64<=value<=16384:
        raise ValueError('MOSS async checkpoint pinned budget must be an integer in [64,16384] MB')
    return value*1024**2


def settings(config):
    flags=[config.get(key,D[key]) for key in ('cpu_offload_checkpointing','async_cpu_offload_checkpointing')]
    if any(type(value) is not bool for value in flags):
        raise ValueError('MOSS CPU checkpoint offload flags must be boolean')
    if any(flags) and config.get('gradient_checkpointing',D['gradient_checkpointing']) is not True:
        raise ValueError('MOSS CPU checkpoint offload requires gradient_checkpointing=true')
    if flags[1]:budget(config)
    return 'pinned' if flags[1] else 'cpu' if flags[0] else 'off'


def recipe(config):
    mode=settings(config)
    if mode=='off':return None
    if mode=='pinned':
        return dict(format='moss-checkpoint-input-offload-v2',mode=mode,scope='joint-and-partition-inputs',
            save='event-ordered-bounded-cpu',restore='event-ordered',budget_bytes=budget(config),overflow='sync-pageable')
    return dict(format='moss-checkpoint-input-offload-v1',mode=mode,
        scope='joint-and-partition-inputs',save='blocking-cpu',restore='blocking')


def configure(trainer):
    config=dict(trainer.config,gradient_checkpointing=trainer.gradient_checkpointing)
    config['activation_offload_pinned_budget_mb']=getattr(trainer,'activation_offload_pinned_budget_mb',
        config.get('activation_offload_pinned_budget_mb',D['activation_offload_pinned_budget_mb']))
    from core.rewiring.checkpoint_policy import policy_value
    trainer.transformer._training_gradient_checkpointing_policy=policy_value(config)
    mode=settings(config)
    if mode=='pinned':trainer.config['activation_offload_pinned_budget_mb']=config['activation_offload_pinned_budget_mb']
    trainer.transformer._moss_checkpoint_input_offload=mode


def _cuda_execution(trainer):
    import torch
    return torch.device(trainer.device).type=='cuda'


@contextmanager
def execution(trainer,*,activation_stats=None):
    model=trainer.transformer
    if getattr(model,'_moss_checkpoint_input_offload','off')!='pinned' or not _cuda_execution(trainer):
        yield
        return
    from core.memory_management import AsyncActivationOffloader
    size=budget(trainer.config);engine=getattr(trainer,'_activation_async_offloader',None)
    if engine is None:
        engine=AsyncActivationOffloader(size);trainer._activation_async_offloader=engine
    if engine.budget_bytes!=size:raise ValueError('MOSS checkpoint and activation-dispatch pinned budgets differ')
    previous=getattr(model,'_moss_async_checkpoint_engine',None)
    previous_stats=getattr(model,'_moss_async_checkpoint_stats',None)
    stats=activation_stats if activation_stats is not None else {}
    if previous is not None and previous is not engine:raise RuntimeError('MOSS checkpoint transfer lease differs')
    borrowed=engine._active;trainer._moss_checkpoint_pool=engine
    try:
        if not borrowed:engine.begin(stats)
        model._moss_async_checkpoint_engine=engine
        model._moss_async_checkpoint_stats=stats
        yield
    finally:
        try:
            if not borrowed:engine.end()
        finally:
            if previous is None:model.__dict__.pop('_moss_async_checkpoint_engine',None)
            else:model._moss_async_checkpoint_engine=previous
            if previous_stats is None:model.__dict__.pop('_moss_async_checkpoint_stats',None)
            else:model._moss_async_checkpoint_stats=previous_stats
            trainer.moss_checkpoint_offload_report=dict(format='moss-checkpoint-transfer-v2',
                borrowed=borrowed,budget_bytes=size,stats=stats)


def close(trainer):
    engine=getattr(trainer,'_moss_checkpoint_pool',None)
    if engine is None:return
    try:engine.end()
    finally:
        if getattr(trainer,'_activation_async_offloader',None) is engine:trainer._activation_async_offloader=None
        trainer._moss_checkpoint_pool=None
        model=getattr(trainer,'transformer',None)
        if model is not None:
            model.__dict__.pop('_moss_async_checkpoint_engine',None)
            model.__dict__.pop('_moss_async_checkpoint_stats',None)


def checkpoint(model,function,*args,**kwargs):
    import torch
    from torch.autograd.graph import save_on_cpu
    from torch.utils.checkpoint import checkpoint as native_checkpoint
    mode=getattr(model,'_moss_checkpoint_input_offload','off')
    engine=getattr(model,'_moss_async_checkpoint_engine',None) if mode=='pinned' else None
    if engine is not None:
        from core.memory_management import offload_activations
        context=offload_activations(True,threshold_bytes=0,transfer_mode='async',async_engine=engine,
            stats=model._moss_async_checkpoint_stats,manage_engine=False,checkpoint_inputs=True)
    else:
        if mode=='pinned' and any(isinstance(value,torch.Tensor) and value.is_cuda for value in args):
            raise RuntimeError('MOSS async checkpoint storage requires its forward/backward lease')
        context=nullcontext() if mode=='off' else save_on_cpu(pin_memory=False)
    with context:
        return native_checkpoint(function,*args,**kwargs)
