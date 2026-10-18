"""MOSS optimizer depth ownership and its Control continuation boundary."""
from api.param_defaults import TRAINING_DEFAULTS as D


def depth_blocks(trainer):
    layers=trainer.transformer.layers
    control=getattr(trainer,'controlnet',None)
    if control is None:return layers
    from .control import MossImageControl
    if not isinstance(control,MossImageControl):raise ValueError('MOSS depth mapping requires native Control blocks')
    if len(control.blocks)!=len(layers):raise ValueError('MOSS Control depth count differs from the DiT')
    return list(zip(layers,control.blocks))


def recipe(trainer):
    from .partition_offload import trainer_method
    factor=(getattr(trainer,'config',None) or {}).get('lr_layer_decay',D['lr_layer_decay'])
    factor=D['lr_layer_decay'] if factor is None else float(factor)
    if factor==1. or trainer_method(trainer)!='controlnet':return None
    return dict(format='moss-control-layer-lr-v1',factor=factor,scope='paired-joint-control-blocks',outside='unscaled')
