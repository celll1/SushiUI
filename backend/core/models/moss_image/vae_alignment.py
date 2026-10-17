"""Native target-codec geometry and calibrated BCHW flow boundaries."""
import torch
from core.models.components.vae_registry import _pack_2x2,_unpack_2x2


def latent_geometry(model):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None:return model.config.latent_channels,16
    from core.models.components.parent_grid import native_codec_declaration
    native_codec_declaration(pair.declaration)
    from core.models.components.latent_adapter import backbone_width
    if model.config.latent_channels!=backbone_width(pair.declaration)*4:
        raise ValueError('MOSS backbone width disagrees with its codec bridge')
    return pair.declaration['new_channels']*4,pair.declaration['new_scale']*2


def input_boundary(model,states,timestep):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None:return states,None
    from core.models.components.latent_adapter import uses_exposure_noise
    if uses_exposure_noise(pair.declaration):
        raise ValueError('MOSS codec boundaries require estimated-noise alignment')
    if not pair.ready:raise ValueError('MOSS codec alignment is not calibrated')
    channels,_=latent_geometry(model)
    if states.ndim!=4 or states.shape[1]!=channels or not torch.isfinite(states).all():
        raise ValueError('MOSS codec state must match its finite native packed BCHW grid')
    times=torch.as_tensor(timestep,device=states.device,dtype=torch.float32).reshape(-1)
    if times.numel()==1:times=times.expand(states.shape[0])
    if times.shape!=(states.shape[0],) or not torch.isfinite(times).all() or torch.any((times<0)|(times>1000)):
        raise ValueError('MOSS codec timestep must be scalar or [B] in [0,1000]')
    raw=_unpack_2x2(states)
    sigma=times/1000
    mapped=_pack_2x2(pair.flow_state(raw.to(dtype=pair.input.projection.weight.dtype),sigma))
    return mapped,(raw,sigma)


def output_boundary(model,prediction,context):
    if context is None:return prediction
    raw,sigma=context
    pair=model.vae_latent_bridge
    mapped=pair.flow_velocity(_unpack_2x2(prediction).to(dtype=pair.output.projection.weight.dtype),convention='eps_minus_x0',x_t=raw,sigma=sigma)
    return _pack_2x2(mapped)
