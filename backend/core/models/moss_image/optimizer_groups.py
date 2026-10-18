"""Component-preserving optimizer partitions for mutable MOSS block streaming."""
from api.param_defaults import TRAINING_DEFAULTS as D


def validate(config):
    count=config.get('num_optimizer_groups',D['num_optimizer_groups'])
    if type(count) is not int or count<0:raise ValueError('MOSS num_optimizer_groups must be a nonnegative integer')
    if not count:return count
    if not config.get('blocks_to_swap',D['blocks_to_swap']) or config.get('block_swap_h2d_only',D['block_swap_h2d_only']):
        raise ValueError('MOSS optimizer groups require mutable Block Swap')
    if config.get('optimizer',D['optimizer']) not in ('adamw','adafactor'):
        raise ValueError('MOSS optimizer groups require CPU-compatible AdamW or Adafactor')
    if config.get('gradient_accumulation_steps',D['gradient_accumulation_steps'])!=1 or config.get('use_ema',D['use_ema']):
        raise ValueError('MOSS optimizer groups require GAS1 and no EMA')
    return count


def partitions(trainer,source):
    import math
    parameters=[p for group in source for p in group['params']]
    conductor=trainer.layer_offload_conductor
    owned={id(p) for p in parameters}
    owners={id(p):index for index in conductor.swappable for p in conductor.layers[index].parameters() if id(p) in owned}
    outside={id(p) for p in parameters if id(p) not in owners}
    blocks=sorted(set(owners.values()))
    count=trainer.num_optimizer_groups
    if count==1:bins=[{id(p) for p in parameters}]
    else:
        bins=[outside] if outside else []
        remaining=max(1,count-len(bins))
        width=max(1,math.ceil(len(blocks)/remaining))
        bins.extend({key for key,index in owners.items() if index in blocks[start:start+width]}
            for start in range(0,len(blocks),width))
    required=max((len({owners[key] for key in part if key in owners}) for part in bins),default=1)
    if required>conductor.ring_size:
        raise ValueError(f'MOSS optimizer grouping needs block_swap_ring_size>={required}; increase ring size or optimizer groups')
    shards=[]
    for part in bins:
        groups=[dict(group,params=[p for p in group['params'] if id(p) in part]) for group in source
            if any(id(p) in part for p in group['params'])]
        if groups:shards.append(groups)
    return shards


def setup(trainer,optimizer_type,total_steps,lr_scheduler_type):
    from core.training.optimizers.fused_optimizer_groups import create_optimizer_groups,FusedOptimizerGroups
    from core.training.base_trainer import (refuse_grad_scaler_under_fused_path,resolve_lr_group_specs,
        build_lr_scheduler,setup_fused_grad_norm,setup_fused_grad_clip)
    refuse_grad_scaler_under_fused_path(trainer,optimizer_type,'MOSS optimizer groups')
    hyper=trainer._resolved_optimizer_hyperparameters();optimizers=[]
    for groups in partitions(trainer,trainer.optimizer.param_groups):
        optimizers.extend(create_optimizer_groups(params=groups,optimizer_type=optimizer_type,
            num_groups=1,learning_rate=trainer.learning_rate,weight_decay=hyper['weight_decay'],
            betas=(hyper['beta1'],hyper['beta2']),eps=hyper['eps'],preserve_param_groups=True))
    trainer.optimizer=optimizers[0]
    trainer.fused_optimizer_groups=FusedOptimizerGroups(optimizers=optimizers,max_grad_norm=0.)
    trainer.lr_group_specs=resolve_lr_group_specs(trainer,trainer.lr_schedule_spec,total_steps)
    schedulers=[];offset=0
    for optimizer in optimizers:
        size=len(optimizer.param_groups)
        specs=None if trainer.lr_group_specs is None else trainer.lr_group_specs[offset:offset+size]
        schedulers.append(build_lr_scheduler(optimizer,trainer.lr_schedule_spec,trainer.lr_timeline,
            group_specs=specs,ungrouped_reason=trainer.lr_group_specs_ignored_reason))
        offset+=size
        if hasattr(optimizer,'train'):optimizer.train()
    trainer.lr_scheduler=schedulers[0];trainer.lr_schedulers=schedulers
    setup_fused_grad_norm(trainer,optimizers);setup_fused_grad_clip(trainer,optimizers)
    trainer.fused_optimizer_groups.register_hooks()


def recipe(trainer):
    config=getattr(trainer,'config',{})
    count=config.get('num_optimizer_groups',D['num_optimizer_groups'])
    if not count:return None
    from core.training.base_trainer import all_optimizers
    names=trainer._build_ema_param_name_map()
    layout=[]
    for optimizer in (opt for opt in all_optimizers(trainer) if opt is not None):
        groups=[]
        for group in optimizer.param_groups:
            parameters=[names[id(p)] for p in group['params']]
            groups.append(dict(component=group.get('component') or group.get('name'),parameters=parameters))
        layout.append(groups)
    return dict(format='moss-optimizer-groups-v1',requested=count,layout=layout,
        updates='per-backward',component_options='preserved')


def close(trainer):
    from .checkpointing import close as close_checkpointing
    try:close_checkpointing(trainer)
    finally:
        try:
            from .gradient_cosine import close as close_probe
            close_probe(trainer)
        finally:
            groups=getattr(trainer,'fused_optimizer_groups',None)
            if groups is not None and getattr(groups,'hook_handles',None):groups.remove_hooks()


RESET_KEY='moss_optimizer_groups_empty_reset'


def empty_reset_marker(trainer,step,states):
    if (len(states)<=1 or not getattr(trainer,'merge_count',0) or any(state['state'] for state in states)
        or getattr(trainer,'optimizer_reset_strategy',None)!='full_reset'
        or getattr(trainer,'_moss_relora_last_merge_step',None)!=step):return {}
    return {RESET_KEY:dict(format='moss-empty-group-reset-v1',step=step,merges=trainer.merge_count,optimizers=len(states))}


def restore_empty_reset(trainer,payload,states,optimizers):
    marker=payload.get(RESET_KEY)
    if marker is None:return False
    if (not isinstance(marker,dict) or set(marker)!={'format','step','merges','optimizers'}
        or marker['format']!='moss-empty-group-reset-v1' or type(marker['step']) is not int or marker['step']<1
        or type(marker['merges']) is not int or marker['merges']<1 or marker['merges']!=getattr(trainer,'merge_count',None)
        or type(marker['optimizers']) is not int or marker['optimizers']!=len(states) or len(states)!=len(optimizers)
        or getattr(trainer,'optimizer_reset_strategy',None)!='full_reset'):
        raise ValueError('MOSS empty grouped reset marker differs from this ReLoRA run')
    import re
    from pathlib import Path
    checkpoint=getattr(trainer,'_loaded_checkpoint_path',None)
    match=re.search(r'_step_(\d+)',Path(checkpoint).name) if checkpoint else None
    if len(states)<2 or match is None or int(match.group(1))!=marker['step']:
        raise ValueError('MOSS empty grouped reset step differs from the loaded checkpoint')
    names=trainer._build_ema_param_name_map()
    for state,optimizer in zip(states,optimizers):
        current=[[names[id(p)] for p in group['params']] for group in optimizer.param_groups]
        if (state.get('state')!={} or state.get('_sushi_param_names')!=current
            or state.get('_sushi_opt_class')!=type(optimizer).__name__):
            raise ValueError('MOSS empty grouped reset ownership differs from this run')
    for state,optimizer in zip(states,optimizers):
        optimizer.load_state_dict({key:value for key,value in state.items() if key!='_sushi_param_names'})
    trainer._empty_runtime_optimizer_verified=True
    return True
