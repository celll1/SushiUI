"""Accumulated MOSS ReLoRA cycles run only after successful updates."""
from api.param_defaults import TRAINING_DEFAULTS as D


def recipe(trainer):
    if not getattr(trainer,'is_moss_image',False) or not hasattr(trainer,'relora_merge_every'):return None
    count=getattr(trainer,'_grad_accum_steps',trainer.config.get('gradient_accumulation_steps',D['gradient_accumulation_steps']))
    if count<=1:return None
    settings={key:getattr(trainer,key,trainer.config.get(key,D[key])) for key in (
        'relora_merge_every','relora_merge_unit','restart_warmup_steps','optimizer_reset_strategy','optimizer_pruning_ratio')}
    return dict(format='optimizer-boundary-v1',gradient_accumulation_steps=count,**settings)


def should_merge(trainer,step,epoch):
    last=getattr(trainer,'_moss_relora_last_merge_step',0)
    if step<=last:return False
    if trainer.relora_merge_unit=='steps':return step//trainer.relora_merge_every>last//trainer.relora_merge_every
    return epoch//trainer.relora_merge_every>max(0,trainer._last_merge_epoch)//trainer.relora_merge_every


def capture(trainer):
    value=recipe(trainer)
    return None if value is None else dict(value,last_merge_step=getattr(trainer,'_moss_relora_last_merge_step',0))


def restore(trainer,state):
    live=recipe(trainer);saved=state.get('moss_relora_accumulation')
    if live is None:
        if saved is not None:raise ValueError('MOSS ReLoRA accumulation recipe changed')
        return
    if not isinstance(saved,dict) or set(saved)!=set(live)|{'last_merge_step'} or any(saved[key]!=value for key,value in live.items()):
        raise ValueError('MOSS ReLoRA accumulation state is missing or incompatible')
    step=saved['last_merge_step'];global_step=state.get('global_step');merges=trainer.merge_count
    if (type(step) is not int or type(global_step) is not int or type(merges) is not int or merges<0
            or not 0<=step<=global_step or step%live['gradient_accumulation_steps']
            or bool(step)!=bool(merges) or merges>step//live['gradient_accumulation_steps']):
        raise ValueError('MOSS ReLoRA last merge does not match the update boundary/count')
    events=state.get('lr_schedule_events')
    if merges and (not isinstance(events,list) or sum(isinstance(event,dict) and event.get('kind')=='restart' for event in events)<merges):
        raise ValueError('MOSS ReLoRA accumulation requires its recorded merge restart events')
    if live['relora_merge_unit']=='epochs':
        epoch=state.get('last_merge_epoch');current=state.get('epoch')
        if (type(epoch) is not int or type(current) is not int
                or (not merges and epoch!=-1) or (merges and not live['relora_merge_every']<=epoch<=current)):
            raise ValueError('MOSS ReLoRA accumulation epoch state is missing or inconsistent')
    trainer._moss_relora_last_merge_step=step
