"""MOSS native Linear ownership shared by partial Full/ReLoRA FP8 storage."""
from api.param_defaults import TRAINING_DEFAULTS as D


def refiner_only(config):
    return config.get('latent_refiner',D['latent_refiner']) in ('attach','inherit') and config.get(
        'latent_refiner_training_mode',D['latent_refiner_training_mode'])=='refiner_only'


def float_paths(trainer,paths,method):
    if method not in ('full','full_finetune','relora'):return []
    if method in ('full','full_finetune') and getattr(trainer.transformer,'local_refiner_training_mode',None)=='refiner_only':return []
    from .owned_weights import owns_path
    config=dict(trainer.config,train_unet=getattr(trainer,'train_unet',trainer.config.get('train_unet',D['train_unet'])))
    return sorted(path for path in paths if owns_path(config,path,len(trainer.transformer.layers),adapter=method=='relora'))
