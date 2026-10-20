"""Shared decoded RGB smoothing with untouched alpha and default quantization."""
import torch


def validate_strength(value):
    if type(value) is not int or not 0<=value<=100:
        raise ValueError('MOSS Color Flatten strength must be an integer in [0,100]')
    return value


def to_uint8(decoded,strength):
    scaled=(decoded+1)*127.5
    if strength:
        if decoded.ndim!=4 or decoded.shape[1] not in (3,4):
            raise ValueError('MOSS Color Flatten requires decoded BCHW RGB or RGBA')
        from core.inference.color_flatten import flatten_chroma
        rgb=flatten_chroma((decoded[:,:3]+1)*.5,strength).clamp(0,1)*255
        scaled=torch.cat((rgb,scaled[:,3:]),dim=1)
    return scaled.round().byte().permute(0,2,3,1).cpu().numpy()
