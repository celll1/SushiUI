"""Validate the effective MOSS optimizer hyperparameters before loading weights."""
import math
from api.param_defaults import TRAINING_DEFAULTS as D

KEYS=('optimizer_beta1','optimizer_beta2','optimizer_epsilon','optimizer_weight_decay')


def validate(config):
    validate_advanced(config)
    for key in KEYS:
        value=config.get(key)
        value=D[key] if value is None else value
        beta=key in KEYS[:2]
        if (isinstance(value,bool) or not isinstance(value,(int,float))
                or not math.isfinite(value) or value<0 or beta and value>=1):
            raise ValueError(f'MOSS {key} must be finite and '+('[0,1)' if beta else 'nonnegative'))


ADVANCED_KEYS=('optimizer_cautious','optimizer_schedule_free','optimizer_schedule_free_r',
    'optimizer_schedule_free_weight_lr_power','optimizer_use_radam',
    'optimizer_stochastic_rounding','optimizer_state_host_resident')
RINGBUFFER=('adamw8bit_ringbuffer','lion8bit_ringbuffer')


def validate_advanced(config):
    values={key:D[key] if config.get(key) is None else config[key] for key in ADVANCED_KEYS}
    for key in ADVANCED_KEYS:
        value=values[key]
        if key in ('optimizer_schedule_free_r','optimizer_schedule_free_weight_lr_power'):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f'MOSS {key} must be finite')
        elif value is not None and type(value) is not bool:
            raise ValueError(f'MOSS {key} must be boolean')
    optimizer=config.get('optimizer') or D['optimizer']
    if not isinstance(optimizer,str):raise ValueError('MOSS optimizer must be a name')
    optimizer=optimizer.lower()
    for key in ('optimizer_cautious','optimizer_schedule_free','optimizer_use_radam','optimizer_state_host_resident'):
        if values[key] and optimizer not in RINGBUFFER:
            raise ValueError(f'MOSS {key} requires a RingBuffer optimizer')
    if values['optimizer_use_radam'] and not values['optimizer_schedule_free']:
        raise ValueError('MOSS optimizer_use_radam requires AdamW RingBuffer optimizer_schedule_free; ordinary updates do not consume it')
    if values['optimizer_schedule_free']:
        beta1=D['optimizer_beta1'] if config.get('optimizer_beta1') is None else config['optimizer_beta1']
        if isinstance(beta1,(int,float)) and not isinstance(beta1,bool) and beta1==0:
            raise ValueError('MOSS optimizer_beta1 must be positive for Schedule-Free evaluation')
        if values['optimizer_schedule_free_weight_lr_power']<0:
            raise ValueError('MOSS optimizer_schedule_free_weight_lr_power must be nonnegative for Schedule-Free zero learning rates')
        if optimizer=='lion8bit_ringbuffer':
            raise ValueError('MOSS optimizer_schedule_free requires adamw8bit_ringbuffer; Lion Schedule-Free corrupts weights')
        if values['optimizer_cautious']:
            raise ValueError('MOSS optimizer_cautious cannot combine with optimizer_schedule_free')


def validate_trainer(trainer,optimizer):
    values=dict(trainer.config,optimizer=optimizer)
    values.update({key:getattr(trainer,key,values.get(key,D[key])) for key in KEYS+ADVANCED_KEYS})
    validate_advanced(values)


def cautious_recipe(trainer):
    if not getattr(trainer,'optimizer_cautious',trainer.config.get('optimizer_cautious',D['optimizer_cautious'])):return None
    return dict(format='moss-cautious-update-v2',momentum='unmasked',
        adamw_normalization='per-256-valid-elements-clamp-1e-3',lion_zero='zero-update')
