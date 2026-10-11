"""Typed floating RGB hand-offs through the shared bounded CPU loop cache."""
import numpy as np
from PIL import Image
import torch
from api.error_handlers import APIError
from core.inference.latent_cache import get_latent, store_latent

KIND="iris_rgb_v1"


def invalid(message):
    return APIError(message,status_code=422,code="iris_loop_invalid")


def validate_pixels(pixels):
    if (not isinstance(pixels,torch.Tensor) or pixels.ndim!=4 or tuple(pixels.shape[:2])!=(1,3)
            or min(pixels.shape[-2:])<1 or not pixels.is_floating_point()
            or not torch.isfinite(pixels).all() or pixels.min()<-1 or pixels.max()>1):
        raise invalid("Iris loop cache requires finite clean RGB pixels within [-1,1]")


def store_pixels(pixels,*,seed):
    validate_pixels(pixels)
    from core.inference import latent_cache
    if pixels.numel()*4>latent_cache._MAX_BYTES:
        raise invalid("Iris RGB loop output exceeds the CPU cache byte limit")
    pixels=pixels.detach().to(device="cpu",dtype=torch.float32).clone()
    try:
        return store_latent(pixels,dict(kind=KIND,arch="iris_3b",width=pixels.shape[-1],height=pixels.shape[-2],seed=seed))
    except ValueError as exc:raise invalid(str(exc)) from exc


def load_pixels(identity,*,width,height,resampling_method):
    if not isinstance(identity,str) or not identity:raise invalid("Iris loop input requires an opaque cache id")
    entry=get_latent(identity)
    if entry is None:raise invalid("Iris loop input expired or missing; restart the loop")
    pixels,meta=entry
    if meta.get("kind")!=KIND or meta.get("arch")!="iris_3b":
        raise invalid("Iris loop input requires an Iris RGB entry, not a VAE latent")
    validate_pixels(pixels)
    if pixels.device.type!="cpu" or meta.get("width")!=pixels.shape[-1] or meta.get("height")!=pixels.shape[-2]:
        raise invalid("Iris loop cache geometry/device metadata disagrees with its pixels")
    filters={'lanczos':Image.Resampling.LANCZOS,'bicubic':Image.Resampling.BICUBIC,
             'bilinear':Image.Resampling.BILINEAR,'nearest':Image.Resampling.NEAREST}
    if resampling_method not in filters:raise invalid("Unsupported Iris loop RGB resampling method")
    if type(width) is not int or type(height) is not int or min(width,height)<1:
        raise invalid("Iris loop dimensions must be positive integers")
    if pixels.shape[-2:]==(height,width):return pixels.clone()
    array=pixels[0].float().numpy()
    resized=np.stack([np.asarray(Image.fromarray(channel).resize((width,height),filters[resampling_method])) for channel in array])
    return torch.from_numpy(resized.copy()).unsqueeze(0).clamp(-1,1)
