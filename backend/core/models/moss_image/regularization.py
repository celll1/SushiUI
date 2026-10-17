"""MOSS wiring for shared normalized-latent SNR and energy penalties."""
import math
from api.param_defaults import TRAINING_DEFAULTS as D


def validate(config):
    value=config.get('regularization_type',D['regularization_type'])
    if value is not None and not isinstance(value,str):raise ValueError('MOSS regularization_type must be a string or null')
    kind=(value or 'none').strip().lower()
    if kind not in ('','none','snr','energy','both'):raise ValueError('MOSS regularization_type must be none, snr, energy or both')
    for name,modes in (('snr',('relu','abs')),('energy',('abs','under'))):
        if kind not in (name,'both'):continue
        key=name+'_regularization_weight';weight=config.get(key,D[key])
        if isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or weight<0:
            raise ValueError(f'MOSS {key} must be finite and nonnegative')
        key=name+'_penalty_mode'
        if config.get(key,D[key]) not in modes:raise ValueError(f'MOSS {key} must be one of {modes}')
        keys=[name+'_timestep_adaptive']+(['energy_normalize_by_pixels'] if name=='energy' else [])
        for key in keys:
            if type(config.get(key,D[key])) is not bool:raise ValueError(f'MOSS {key} must be boolean')
    return kind or 'none'


def configure(trainer,config):
    kind=validate(config)
    from core.training.losses.snr_regularization import SNRRegularizationLoss
    from core.training.losses.energy_regularization import EnergyRegularizationLoss
    trainer.regularization_type=kind
    trainer.snr_regularization_loss=None;trainer.energy_regularization_loss=None
    for name,cls in (('snr',SNRRegularizationLoss),('energy',EnergyRegularizationLoss)):
        weight=config.get(name+'_regularization_weight',D[name+'_regularization_weight'])
        if kind not in (name,'both') or weight==0:continue
        options=dict(weight=weight,timestep_adaptive=config.get(name+'_timestep_adaptive',D[name+'_timestep_adaptive']),
            penalty_mode=config.get(name+'_penalty_mode',D[name+'_penalty_mode']))
        if name=='energy':options['normalize_by_pixels']=config.get('energy_normalize_by_pixels',D['energy_normalize_by_pixels'])
        setattr(trainer,name+'_regularization_loss',cls(**options))
