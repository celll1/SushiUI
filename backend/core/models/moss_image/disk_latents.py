"""Deterministic, pixel-policy-specific disk latents for native MOSS Control."""
import hashlib
import json
from pathlib import Path
import torch
from api.param_defaults import TRAINING_DEFAULTS as D

FORMAT='moss-control-disk-latents-v1'


def policy(trainer,*,mode=None):
    config=getattr(trainer,'config',{})
    mode=mode if mode is not None else getattr(trainer,'_latent_encoding_mode',config.get('latent_encoding_mode',D['latent_encoding_mode']))
    if not (getattr(trainer,'is_moss_image',False) and getattr(trainer,'use_condition_images',False) and mode=='pre_encoded_cache'):return None
    strategy=config.get('bucket_strategy',D['bucket_strategy'])
    if strategy not in ('resize','crop') or config.get('crop_augment_enable',D['crop_augment_enable']) or config.get('danbooru_aug_enable',D['danbooru_aug_enable']):
        raise ValueError('MOSS Control disk latents require offline resize or center crop without epoch crops')
    return dict(format=FORMAT,strategy=strategy,posterior='source-transform-seeded-v1',device=torch.device(trainer.device).type)


def namespace(trainer):
    value=policy(trainer)
    return '' if value is None else '__'+FORMAT+'-'+value['strategy']+'-'+value['device']


def encode(trainer,image,width,height):
    value=policy(trainer)
    if value is None:raise ValueError('MOSS Control disk producer requires its cache policy')
    source=hashlib.sha256(Path(image.filename).read_bytes()).hexdigest()
    payload=json.dumps([value,source,width,height],sort_keys=True).encode()
    seed=int.from_bytes(hashlib.sha256(payload).digest()[:8],'big')%(2**63)
    device=next(trainer.vae.parameters()).device
    if device.type!=value['device']:raise ValueError('MOSS disk producer device differs from its cache namespace')
    devices=[] if device.type!='cuda' else [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for index in devices:torch.cuda.default_generators[index].manual_seed(seed)
        return trainer.encode_image(image=image,target_width=width,target_height=height,bucket_strategy=value['strategy'])
