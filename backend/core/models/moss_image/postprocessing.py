"""Decoded RGB correction with alpha and default quantization preserved."""
import torch


def validate_strength(value):
    if type(value) is not int or not 0<=value<=100:
        raise ValueError('MOSS Color Flatten strength must be an integer in [0,100]')
    return value


def to_uint8(decoded,strength,dc_bias=None):
    scaled=(decoded+1)*127.5
    if strength or dc_bias is not None:
        if decoded.ndim!=4 or decoded.shape[1] not in (3,4):
            raise ValueError('MOSS RGB postprocessing requires decoded BCHW RGB or RGBA')
        rgb=processed_rgb(decoded,strength,dc_bias)
        rgb=rgb*255
        scaled=torch.cat((rgb,scaled[:,3:]),dim=1)
    return scaled.round().byte().permute(0,2,3,1).cpu().numpy()


def validate_drift(value):
    if type(value) is not bool:
        raise ValueError('MOSS vae_drift_correction must be boolean')
    return value


def measure_dc_bias(reference,pixels):
    if (reference.ndim!=4 or reference.shape[0]!=1 or reference.shape[1] not in (3,4)
            or pixels.ndim!=4 or pixels.shape[0:2]!=(1,3) or reference.shape[-2:]!=pixels.shape[-2:]
            or not torch.isfinite(reference[:,:3]).all() or not torch.isfinite(pixels).all()):
        raise RuntimeError('MOSS VAE drift measurement requires finite matching single-source RGB images')
    ref_mean=(reference[:,:3].float()/2+.5).clamp(0,1).mean(dim=(0,2,3),keepdim=True)
    input_mean=(pixels.float()/2+.5).clamp(0,1).mean(dim=(0,2,3),keepdim=True)
    return ref_mean-input_mean


def processed_rgb(decoded,strength,dc_bias):
    rgb=(decoded[:,:3].float()+1)*.5
    if strength:
        from core.inference.color_flatten import flatten_chroma
        rgb=flatten_chroma(rgb,strength).clamp(0,1)
    if dc_bias is not None:rgb=(rgb-dc_bias.to(device=rgb.device,dtype=rgb.dtype)).clamp(0,1)
    return rgb
