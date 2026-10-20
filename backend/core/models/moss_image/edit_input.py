"""MOSS edit resizing in pixels or the active codec's raw latent domain."""
import math

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

FILTERS = {name: getattr(Image.Resampling, name.upper())
           for name in ('lanczos', 'bicubic', 'bilinear', 'nearest')}


def validate(mode, method):
    if not isinstance(mode, str) or mode not in ('image', 'latent'):
        raise ValueError('MOSS resize_mode must be image or latent')
    if not isinstance(method, str) or method not in FILTERS:
        raise ValueError('MOSS resampling_method must be lanczos, bicubic, bilinear or nearest')


def _lanczos_weights(source, target, device):
    scale = max(1., source / target)
    centers = (torch.arange(target, device=device, dtype=torch.float32) + .5) * source / target - .5
    taps = math.ceil(6 * scale) + 1
    indices = torch.floor(centers - 3 * scale).long()[:, None] + torch.arange(taps, device=device)
    distance = (centers[:, None] - indices) / scale
    weights = torch.sinc(distance) * torch.sinc(distance / 3) * (distance.abs() < 3)
    weights /= weights.sum(1, keepdim=True)
    result = torch.zeros(target, source, device=device, dtype=torch.float32)
    return result.scatter_add_(1, indices.clamp(0, source - 1), weights)


def resize_raw(raw, size, method):
    if tuple(raw.shape[-2:]) == tuple(size):
        return raw
    value = raw.float()
    if method == 'lanczos':
        h = _lanczos_weights(raw.shape[-2], size[0], raw.device)
        w = _lanczos_weights(raw.shape[-1], size[1], raw.device)
        value = torch.einsum('oh,bchw->bcow', h, value)
        value = torch.einsum('pw,bcow->bcop', w, value)
    elif method == 'nearest':
        value = F.interpolate(value, size=size, mode=method)
    else:
        value = F.interpolate(value, size=size, mode=method, align_corners=False)
    return value.to(raw.dtype)


@torch.no_grad()
def latent_resize(image, vae, size, method, device):
    from .conditioning import codec_stride
    from core.models.components.latent_adapter import NormalizedImageVAE, codec_pixels
    wrapped = isinstance(vae, NormalizedImageVAE)
    alignment = vae.pixel_alignment(2) if wrapped else codec_stride(vae)
    encoder_size = tuple(max(alignment, n // alignment * alignment) for n in image.size)
    pixels = image.resize(encoder_size, FILTERS[method])
    tensor = torch.from_numpy(np.array(pixels, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    codec = vae.inner if wrapped else vae
    scale = vae.codec_declaration['new_scale'] if wrapped else codec_stride(vae) // 2
    declaration = vae.codec_declaration if wrapped else dict(ndim=4, input_channels=3)
    pixels = tensor.to(device=device, dtype=codec.dtype)
    if declaration['input_channels'] == 4:
        pixels = torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=1)
    pixels = codec_pixels(codec, pixels, encode=True)
    if declaration['ndim'] == 5:
        pixels = pixels.unsqueeze(2)
    raw = codec.encode(pixels).latent_dist.mode()
    if raw.ndim == 5 and raw.shape[2] == 1:
        raw = raw.squeeze(2)
    if raw.ndim != 4:
        raise ValueError('MOSS latent resize requires independent image codec latents')
    # Stay in raw codec space: normalization round-trips lose precision in BF16.
    raw = resize_raw(raw, (size[1] // scale, size[0] // scale), method)
    if declaration['ndim'] == 5:
        raw = raw.unsqueeze(2)
    decoded = codec.decode(raw.to(codec.dtype), return_dict=False)[0]
    if decoded.ndim == 5 and decoded.shape[2] == 1:
        decoded = decoded.squeeze(2)
    decoded = codec_pixels(codec, decoded, encode=False)[:, :3]
    if decoded.shape[-2:] != (size[1], size[0]):
        raise ValueError('MOSS latent resize decoder disagrees with target dimensions')
    pixels = ((decoded.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)[0].cpu().numpy()
    return Image.fromarray(pixels), list(encoder_size)
