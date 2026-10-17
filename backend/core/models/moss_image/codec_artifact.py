"""Native FLUX.2 codec payloads retain BN statistics and FP32 weights."""
import torch
from core.models.common.single_file_format import build_component_metadata
from core.models.common.vae_source import content_hash_for_state_dict


def native_metadata(vae):
    from diffusers import AutoencoderKLFlux2
    if not isinstance(vae,AutoencoderKLFlux2):
        raise ValueError('MOSS native bundle requires AutoencoderKLFlux2')
    config=dict(vae.config,_class_name='AutoencoderKLFlux2')
    return build_component_metadata(vae_type='flux2',vae_channels=config['latent_channels'],
        vae_embedded=True,vae_prefix='vae.',vae_class='AutoencoderKLFlux2',vae_config=config,
        vae_scale_factor=8,vae_scale_temporal=1,vae_norm='batchnorm',vae_norm_pack=2,
        vae_hash=content_hash_for_state_dict(vae.state_dict()),
        vae_struct_native=True,vae_identity_native=True)


def is_native_bundle(declaration):
    if declaration.get('identity_native') is not True:return False
    expected=dict(embedded=True,prefix='vae.',norm='batchnorm',norm_pack=2,
        scale_factor=8,scale_temporal=1,struct_native=True)
    if any(declaration.get(key)!=value for key,value in expected.items()) or declaration.get('class')!='AutoencoderKLFlux2' or not declaration.get('hash'):
        raise ValueError('Invalid MOSS native codec declaration')
    config=declaration.get('config') or {}
    if not isinstance(config,dict):raise ValueError('Invalid MOSS native codec config')
    channels=config.get('latent_channels')
    if type(channels) is not int or channels<1 or str(channels)!=str(declaration.get('channels')):
        raise ValueError('MOSS native codec channel declaration mismatch')
    return True


def load_native_bundle(path,declaration):
    from core.models.common.vae_source import resolve_vae_source
    if not is_native_bundle(declaration):raise ValueError('Missing MOSS native codec declaration')
    resolved=resolve_vae_source('model:'+str(path),arch='moss_image',download=False,require_backbone=False)
    if resolved.content_hash!=declaration['hash']:
        raise ValueError('MOSS native codec weight identity mismatch')
    if str(resolved.latent_channels)!=str(declaration['channels']):
        raise ValueError('MOSS native codec channel geometry mismatch')
    if (resolved.vae_class,resolved.scale_factor,resolved.norm,resolved.norm_pack)!=(
            'AutoencoderKLFlux2',8,'batchnorm',2):
        raise ValueError('MOSS native codec geometry mismatch')
    from dataclasses import replace
    module=resolved.load_module(torch_dtype=torch.float32).eval()
    return module,replace(resolved,state_dict=None,struct_native=True,identity_native=True)
