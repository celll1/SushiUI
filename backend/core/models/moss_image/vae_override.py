"""Native generation VAE swaps with exact restoration and codec-contract guards."""
from pathlib import Path
import math
import torch


def validate_request(manager,path):
    components=getattr(manager,'moss_image_components',None)
    if not isinstance(components,dict) or components.get('transformer') is None or components.get('vae') is None:
        raise ValueError('Load a MOSS model before selecting a VAE override')
    model=components['transformer']
    if (components.get('codec_identity') is not None or components.get('declared_vae') is not None
            or getattr(model,'vae_latent_bridge',None) is not None or getattr(model,'_native_codec_io',None) is not None
            or getattr(model,'latent_detail_refiner',None) is not None):
        raise ValueError('This MOSS model owns a saved codec/refiner contract; clear the VAE override or export a decoder-only rebind')
    from api.generation_overrides import _vae_config_dir,_read_json
    candidate=Path(path)
    if not candidate.is_dir() and (not candidate.is_file() or candidate.suffix!='.safetensors'):
        raise ValueError('MOSS VAE override requires a local Diffusers directory or standalone safetensors with config.json')
    folder=_vae_config_dir(str(candidate.parent if candidate.is_file() else candidate))
    config=_read_json(str(Path(folder)/'config.json')) if folder else None
    if not config or config.get('_class_name')!='AutoencoderKLFlux2':
        raise ValueError('MOSS VAE override requires an AutoencoderKLFlux2 config.json')
    channels=config.get('latent_channels')
    if channels is not None and (type(channels) is not int or channels*4!=model.config.latent_channels):
        raise ValueError('MOSS VAE override packed latent channel width differs')
    for key in ('block_out_channels','decoder_block_out_channels','down_block_types','up_block_types'):
        blocks=config.get(key)
        if blocks is not None and (not isinstance(blocks,(list,tuple)) or len(blocks)!=4):
            raise ValueError('MOSS VAE override requires an 8x spatial codec')
        if blocks is not None and key.endswith('channels') and any(type(value) is not int or value<=0 for value in blocks):
            raise ValueError('MOSS VAE override requires positive block channels')
    for key in ('in_channels','out_channels'):
        if config.get(key,3)!=3:raise ValueError('MOSS VAE override requires RGB codec input/output')
    return candidate,Path(folder)


def compatibility(manager,path):
    _,folder=validate_request(manager,path)
    from api.generation_overrides import _read_json
    config=_read_json(str(folder/'config.json'))
    original=getattr(manager,'_original_vae',None) or manager.moss_image_components['vae']
    loaded=dict(arch='moss_image',latent_channels=original.config.latent_channels,
        vae_class=type(original).__name__,scale_spatial=2**(len(original.config.block_out_channels)-1),
        scale_temporal=None,latent_ndim=4,is_video=False,kind='autoencoder')
    blocks=config.get('block_out_channels')
    candidate=dict(arch=None,latent_channels=config.get('latent_channels'),vae_class=config['_class_name'],
        scale_spatial=2**(len(blocks)-1) if blocks else None,scale_temporal=None,latent_ndim=4,is_video=False,kind='autoencoder')
    return loaded,candidate


def validate_module(model,vae):
    from diffusers import AutoencoderKLFlux2
    if (not isinstance(vae,AutoencoderKLFlux2) or vae.config.latent_channels*4!=model.config.latent_channels
            or len(vae.config.block_out_channels)!=4 or vae.config.in_channels!=3 or vae.config.out_channels!=3):
        raise ValueError('MOSS VAE override runtime codec geometry differs')
    if (sum(bool(block.downsamplers) for block in vae.encoder.down_blocks)!=3
            or sum(bool(block.upsamplers) for block in vae.decoder.up_blocks)!=3):
        raise ValueError('MOSS VAE override runtime encoder/decoder stride differs')
    bn=vae.bn
    if (bn.running_mean.numel()!=model.config.latent_channels or bn.running_var.numel()!=model.config.latent_channels
            or not torch.isfinite(bn.running_mean).all() or not torch.isfinite(bn.running_var).all()
            or torch.any(bn.running_var<0) or not math.isfinite(bn.eps) or bn.eps<=0):
        raise ValueError('MOSS VAE override normalization is invalid')


def apply(manager,path):
    if not path:
        manager._restore_override_vae();return
    try:
        candidate,folder=validate_request(manager,path)
        selected=str(candidate.resolve())
        if getattr(manager,'_override_vae_path',None)==selected:return
        from diffusers import AutoencoderKLFlux2
        if candidate.is_file():
            from safetensors.torch import load_file
            from accelerate import init_empty_weights
            with init_empty_weights():replacement=AutoencoderKLFlux2.from_config(AutoencoderKLFlux2.load_config(folder))
            replacement.load_state_dict(load_file(str(candidate),device='cpu'),strict=True,assign=True)
            replacement=replacement.float()
        else:
            replacement=AutoencoderKLFlux2.from_pretrained(folder,torch_dtype=torch.float32,local_files_only=True)
        replacement=replacement.to('cpu').requires_grad_(False).eval()
        validate_module(manager.moss_image_components['transformer'],replacement)
        if getattr(manager,'_override_vae_path',None) is None:
            manager._original_vae=manager.moss_image_components['vae']
            manager._override_vae_targets=[('item',manager.moss_image_components,'vae')]
        manager.moss_image_components['vae']=replacement
        manager._override_vae_path=selected
    except Exception:
        manager._restore_override_vae()
        raise


def receipt(manager,params):
    components=manager.moss_image_components;vae=components['vae']
    active=getattr(manager,'_override_vae_path',None)
    return dict(requested_path=params.get('vae_path') or params.get('vae_override_path'),applied=active is not None,
        active_path=active or components.get('component_paths',{}).get('vae'),
        vae_class=type(vae).__name__,latent_channels=vae.config.latent_channels,precision=str(next(vae.parameters()).dtype))
