"""MOSS Schedule-Free training mode and exact preview rollback."""
from contextlib import contextmanager
from functools import wraps
from types import MethodType
import math
import torch
from api.param_defaults import TRAINING_DEFAULTS as D

GROUP_STATE='_moss_sf_average_v2'


def selected(trainer):
    from core.training.base_trainer import all_optimizers
    return [optimizer for optimizer in all_optimizers(trainer) if getattr(optimizer,'schedule_free',False)]


def initialize(trainer):
    optimizers=selected(trainer)
    if optimizers:
        from .full_text import align_cpu_storage
        for name in ('transformer','text_encoder','vae'):
            module=getattr(trainer,name,None)
            if isinstance(module,torch.nn.Module):align_cpu_storage(module)
    for optimizer in optimizers:
        _install_group_averages(optimizer)
        if optimizer.train_mode:continue
        if optimizer.state or optimizer.k:
            raise ValueError('MOSS Schedule-Free initialization requires fresh optimizer state')
        optimizer.train()


def recipe(trainer):
    enabled=getattr(trainer,'optimizer_schedule_free',trainer.config.get('optimizer_schedule_free',D['optimizer_schedule_free']))
    if not enabled:return None
    from api.param_defaults import resolve_stochastic_rounding
    keys=('optimizer_beta1','optimizer_beta2','optimizer_schedule_free_r',
        'optimizer_schedule_free_weight_lr_power','optimizer_use_radam')
    values={key:getattr(trainer,key,trainer.config.get(key,D[key])) for key in keys}
    values={key:D[key] if value is None else value for key,value in values.items()}
    values['optimizer_warmup_steps']=getattr(trainer,'optimizer_warmup_steps',trainer.config.get('lr_warmup_steps',D['lr_warmup_steps']))
    values['optimizer_stochastic_rounding']=resolve_stochastic_rounding(getattr(trainer,'optimizer_stochastic_rounding',trainer.config.get('optimizer_stochastic_rounding')))
    return dict(format='moss-sf-group-average-train-y-preview-x-v2',**values)


@contextmanager
def evaluation(trainer):
    optimizers=selected(trainer)
    if not optimizers or getattr(trainer,'_moss_sf_evaluation',False):
        yield
        return
    if any(optimizer.train_mode is not True for optimizer in optimizers):
        raise ValueError('MOSS Schedule-Free preview requires training weights')
    from core.training.occurrence_checkpoint import named_parameters
    from core.training.ema_stash import EmaParameterStash
    parameters=named_parameters(trainer,optimizers)
    stash=EmaParameterStash(parameters.items())
    devices=sorted({p.device.index if p.device.index is not None else torch.cuda.current_device()
        for p in parameters.values() if p.device.type=='cuda'})
    try:
        stash.capture()
        with torch.random.fork_rng(devices=devices):
            stash.mutating=True
            trainer._moss_sf_evaluation=True
            try:
                for optimizer in optimizers:optimizer.eval()
                yield
            finally:
                try:
                    stash.restore()
                    for optimizer in optimizers:optimizer.train_mode=True
                finally:
                    trainer._moss_sf_evaluation=False
    finally:
        stash.close()


def _validated_average(value):
    if not isinstance(value,dict) or set(value)!={'weight_sum','lr_max'}:
        raise ValueError('MOSS Schedule-Free group average state is missing or incompatible')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in value.values()):
        raise ValueError('MOSS Schedule-Free group average state must be finite and nonnegative')
    return value


def _install_group_averages(optimizer):
    if getattr(optimizer,'_moss_sf_group_average',False):return
    if optimizer.state or optimizer.k:
        raise ValueError('MOSS Schedule-Free group averaging requires fresh optimizer setup')
    for group in optimizer.param_groups:group[GROUP_STATE]=dict(weight_sum=0.,lr_max=0.)
    original=optimizer.step
    @wraps(original)
    def step(self,closure=None):
        groups=self.param_groups
        averages=[_validated_average(group.get(GROUP_STATE)) for group in groups]
        loss=None
        if closure is not None:
            with torch.enable_grad():loss=closure()
        previous_step,previous_k=self.step_count,self.k
        try:
            for group,average in zip(groups,averages):
                self.param_groups=[group]
                self.step_count,self.k=previous_step,previous_k
                self.weight_sum,self.lr_max=average['weight_sum'],average['lr_max']
                original()
                average.update(weight_sum=self.weight_sum,lr_max=self.lr_max)
        finally:
            self.param_groups=groups
        return loss
    optimizer.step=MethodType(step,optimizer)
    optimizer._moss_sf_group_average=True


def validate_parameter_state(row,parameter=None,*,use_8bit,match_dtype=True):
    if row is None or row=={}:return
    if not isinstance(row,dict) or type(row.get('is_8bit')) is not bool:raise ValueError('Invalid MOSS Schedule-Free state layout')
    z,v=row.get('z'),row.get('exp_avg_sq')
    if not isinstance(z,torch.Tensor) or not isinstance(v,torch.Tensor) or z.shape!=v.shape:
        raise ValueError('MOSS Schedule-Free z/variance shape differs')
    if parameter is not None and z.numel()!=parameter.numel():raise ValueError('MOSS Schedule-Free state tensor differs')
    if row['is_8bit']:
        if not use_8bit or z.dtype!=torch.uint8 or v.dtype!=torch.uint8 or not z.is_contiguous() or not v.is_contiguous():raise ValueError('Invalid MOSS Schedule-Free packed state')
        for key in ('absmax_z','absmax2'):
            value=row.get(key)
            if (not isinstance(value,torch.Tensor) or value.dtype!=torch.float32 or value.numel()!=(z.numel()+255)//256 or not value.is_contiguous()
                    or not torch.isfinite(value).all() or (value<0).any()):raise ValueError('Invalid MOSS Schedule-Free quantization scale')
    elif (not z.is_floating_point() or z.dtype!=v.dtype or not torch.isfinite(z).all() or not torch.isfinite(v).all()
            or (v<0).any() or parameter is not None and (z.shape!=parameter.shape or match_dtype and z.dtype!=parameter.dtype)):
        raise ValueError('Invalid MOSS Schedule-Free floating state')


def validate_payload(trainer,payload):
    if recipe(trainer) is None:return
    groups=payload.get('param_groups')
    optimizers=selected(trainer)
    if len(optimizers)!=1 or not isinstance(groups,list) or len(groups)!=len(optimizers[0].param_groups):
        raise ValueError('MOSS Schedule-Free optimizer group layout differs')
    if payload.get('train_mode') is not True:
        raise ValueError('MOSS Schedule-Free continuation requires training-y optimizer state')
    for key in ('k','step_count'):
        if type(payload.get(key)) is not int or payload[key]<0:
            raise ValueError('MOSS Schedule-Free optimizer counter is invalid: '+key)
    if payload['k']!=payload['step_count']:
        raise ValueError('MOSS Schedule-Free optimizer counters disagree')
    if payload.get('_sushi_opt_class')!=type(optimizers[0]).__name__:
        raise ValueError('MOSS Schedule-Free optimizer class differs or is missing')
    names=trainer._build_ema_param_name_map()
    current_names=[[names[id(p)] for p in group['params']] for group in optimizers[0].param_groups]
    if payload.get('_sushi_param_names')!=current_names:
        raise ValueError('MOSS Schedule-Free named ownership differs or is missing')
    state=payload.get('state');seen=set()
    if not isinstance(state,dict):raise ValueError('MOSS Schedule-Free state must be a mapping')
    for group,current in zip(groups,optimizers[0].param_groups):
        if not isinstance(group,dict):raise ValueError('MOSS Schedule-Free group must be a mapping')
        _validated_average(group.get(GROUP_STATE))
        for key in ('schedule_free','betas','eps','weight_decay','use_radam','stochastic_rounding',
                'warmup_steps','r','weight_lr_power','use_8bit'):
            if group.get(key)!=current[key] or isinstance(current[key],bool) and type(group.get(key)) is not bool:
                raise ValueError('MOSS Schedule-Free saved group policy differs: '+key)
        numbers=group.get('params')
        if not isinstance(numbers,list) or len(numbers)!=len(current['params']):raise ValueError('MOSS Schedule-Free state ownership differs')
        for number,parameter in zip(numbers,current['params']):
            if type(number) is not int or number<0 or number in seen:raise ValueError('MOSS Schedule-Free optimizer IDs differ')
            seen.add(number)
            if number in state and not isinstance(state[number],dict):raise ValueError('Invalid MOSS Schedule-Free parameter state')
            validate_parameter_state(state.get(number),parameter,use_8bit=group['use_8bit'])
    if state.keys()-seen:raise ValueError('MOSS Schedule-Free has unowned parameter state')


def restore_group_averages(trainer,payload):
    if recipe(trainer) is None:return
    # Named loading rebuilds groups from live options; averaging clocks must survive.
    optimizer=selected(trainer)[0]
    for current,saved in zip(optimizer.param_groups,payload['param_groups']):
        current[GROUP_STATE]=dict(saved[GROUP_STATE])


def restore_empty(trainer,states,optimizers):
    if recipe(trainer) is None or len(states)!=1 or len(optimizers)!=1 or states[0].get('state'):return False
    optimizers[0].load_state_dict({key:value for key,value in states[0].items() if key!='_sushi_param_names'})
    return True
