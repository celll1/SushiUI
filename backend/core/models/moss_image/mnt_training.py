"""Bind MOSS MNT sampling semantics to batch-boundary continuation."""
from copy import deepcopy
from api.param_defaults import TRAINING_DEFAULTS as D


def validate(config):
    if type(config.get('stratified_timesteps',D['stratified_timesteps'])) is not bool:
        raise ValueError('MOSS stratified_timesteps must be boolean')


def configure(trainer,iterations,mode,alpha):
    validate(trainer.config)
    trainer._moss_mnt_recipe=None if iterations<=1 else dict(
        format='moss-mnt-sampling-v1',iterations=iterations,noise_mode=mode,
        stratified_timesteps=trainer.config.get('stratified_timesteps',D['stratified_timesteps']),
        **(dict(trajectory_blend_alpha=alpha) if mode=='trajectory' else {}))


def recipe(trainer):
    return deepcopy(getattr(trainer,'_moss_mnt_recipe',None))
