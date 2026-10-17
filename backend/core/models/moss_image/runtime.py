"""MOSS FP32 Euler/CFG runtime with shared cancellation and RGB-edit latent masks."""
from __future__ import annotations

import math
import torch
from diffusers.utils.torch_utils import randn_tensor

from .vendor.pipeline_moss_image import _validate_skip_layers


@torch.no_grad()
def sample_latents(model, scheduler, positive, positive_mask, *, negative, negative_mask,
                   height, width, steps, cfg, generator, uncond_skip_layers,
                   slg_layers, slg_scale, slg_start, slg_stop, source=None,
                   strength=None, mask=None, progress=None, cancel_check=None, before_step=None,
                   control=None,control_images=None,control_strength=1.0):
    from .vae_alignment import latent_geometry
    channels,stride=latent_geometry(model)
    if any(type(value) is not int or value < 1 for value in (height,width,steps)) or height%stride or width%stride:
        raise ValueError(f'MOSS dimensions/steps must be positive integers; dimensions aligned to {stride}')
    if isinstance(cfg,bool) or not isinstance(cfg,(int,float)) or not math.isfinite(cfg) or cfg<0:
        raise ValueError('MOSS CFG must be finite and nonnegative')
    if not math.isfinite(slg_scale) or slg_scale<0 or not 0<=slg_start<=slg_stop<=1:
        raise ValueError('Invalid MOSS skip guidance scale/window')
    uncond_skip_layers=_validate_skip_layers(uncond_skip_layers,len(model.layers),'uncond_skip_layers')
    slg_layers=_validate_skip_layers(slg_layers,len(model.layers),'slg_layers')
    device=positive.device
    control_kwargs={} if control is None and control_images is None else dict(
        control=control,control_images=control_images,control_strength=control_strength)
    shape=(positive.shape[0],channels,height//stride,width//stride)
    if cfg!=1 and negative is None:
        raise ValueError('MOSS CFG requires negative conditioning')
    if cancel_check is None:
        from core.inference.cancellation import raise_if_cancelled
        cancel_check=raise_if_cancelled
    cancel_check()
    if source is not None:
        if tuple(source.shape)!=shape or not torch.isfinite(source).all():
            raise ValueError('MOSS source latents have invalid shape/values')
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or not 0<=strength<=1:
            raise ValueError('MOSS source strength must be in [0,1]')
        source=source.to(device=device,dtype=torch.float32)
        if mask is not None:
            if mask.shape not in (source.shape,(shape[0],1,shape[2],shape[3])) or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
                raise ValueError('MOSS mask must be finite [B,1|C,H,W] in [0,1]')
            mask=mask.to(device=device,dtype=torch.float32)
        if strength==0 or (mask is not None and not torch.any(mask)):
            return source.clone()
    elif mask is not None or strength is not None:
        raise ValueError('MOSS mask/strength requires source latents')
    noise=randn_tensor(shape,generator=generator,device=device,dtype=torch.float32)
    scheduler.set_timesteps(steps,device=device)
    start=0 if source is None else min(len(scheduler.timesteps)-1,int(len(scheduler.timesteps)*(1-strength)))
    times=scheduler.timesteps[start:]
    sigmas=scheduler.sigmas[start:]
    if start:
        scheduler.set_begin_index(start)
    latents=noise if source is None else (1-sigmas[0])*source+sigmas[0]*noise
    for index,time in enumerate(times):
        cancel_check()
        if before_step is not None:before_step(index,len(times))
        fraction=(start+index)/len(scheduler.timesteps)
        active=slg_start<=fraction<slg_stop
        conditional=model(latents,time,positive,positive_mask,**control_kwargs).sample.float()
        prediction=conditional
        if cfg!=1:
            skipped=uncond_skip_layers if active else ()
            null=model(latents,time,negative,negative_mask,skip_layers=skipped,**control_kwargs).sample.float()
            prediction=null+cfg*(conditional-null)
        if slg_layers and slg_scale>0 and active:
            skipped=model(latents,time,positive,positive_mask,skip_layers=slg_layers,**control_kwargs).sample.float()
            if cfg==1:prediction=skipped
            prediction=prediction+slg_scale*(conditional-skipped)
        if not torch.isfinite(prediction).all():
            raise ValueError('MOSS denoising prediction is nonfinite')
        clean=latents-sigmas[index]*prediction
        latents=scheduler.step(prediction,time,latents,return_dict=False)[0].float()
        if source is not None and mask is not None:
            original=(1-sigmas[index+1])*source+sigmas[index+1]*noise
            latents=latents*mask+original*(1-mask)
            clean=clean*mask+source*(1-mask)
        if progress is not None:
            progress(index+1,len(times),clean)
    cancel_check()
    return latents
