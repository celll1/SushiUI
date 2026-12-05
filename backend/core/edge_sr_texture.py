"""Coordinate-stable synthesis of directional luminance detail on Context v2."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from core.edge_sr import release_filenames


FORMAT = "sushi-edge-sr-texture-v3"
BASE_NAME = "EdgeSR-v2.edgesr.safetensors"
BASE_SHA256 = "44e6cf43a0e353c01bc01ea49ecba0cfc562cfc169706c90f5c0b9c345433f14"


def verified_base(directory):
    found = False
    for name in release_filenames(BASE_NAME):
        path = Path(directory) / name
        if path.is_file():
            found = True
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == BASE_SHA256:
                    return path
    if found:
        raise ValueError("Texture SR base checkpoint hash mismatch")
    raise ValueError(f"Texture SR requires {BASE_NAME} beside its weights")


def _grain_bank(size, seed):
    noise = np.random.default_rng(seed).standard_normal((size, size)).astype(np.float32)
    pad = 16
    wrapped = np.pad(noise, pad, mode="wrap")
    y, x = np.mgrid[-pad:pad+1, -pad:pad+1]
    waves = []
    for theta in np.arange(8) * np.pi / 8:
        along = x * np.cos(theta) + y * np.sin(theta)
        across = y * np.cos(theta) - x * np.sin(theta)
        line = np.exp(-0.5 * ((along / 7) ** 2 + (across / 0.60) ** 2))
        surround = np.exp(-0.5 * ((along / 7) ** 2 + (across / 2.1) ** 2))
        kernel = (line / line.sum() - surround / surround.sum()).astype(np.float32)
        wave = cv2.filter2D(wrapped, -1, kernel)[pad:-pad, pad:-pad]
        waves.append(wave / wave.std())
    high = (wrapped - cv2.GaussianBlur(wrapped, (5, 5), 0.85))[pad:-pad,pad:-pad]
    waves.append(high / high.std())
    return torch.from_numpy(np.stack(waves))


class DirectionalTexture(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_gain = 1.0
        self.local = nn.Sequential(nn.Conv2d(8, 32, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.SiLU())
        self.style = nn.Linear(33, 32)
        self.strength = nn.Sequential(nn.SiLU(), nn.Conv2d(32, 2, 3, padding=1))
        nn.init.constant_(self.strength[-1].bias, -1.5)
        angles = torch.arange(8) * (torch.pi / 4)
        for name, values in (("cos2", angles.cos()), ("sin2", angles.sin())):
            self.register_buffer(name, values.view(1, 8, 1, 1), persistent=False)
        # Coprime periods keep the combined field from repeating on a 4K or 8K canvas.
        self.register_buffer("first", _grain_bank(251, 227), persistent=False)
        self.register_buffer("second", _grain_bank(257, 593), persistent=False)

    def forward(self, base, rgb, context, factor, origin=(0, 0)):
        rgb, context = rgb.float(), context.float()
        lum = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:]
        border = F.pad(lum, (1, 1, 1, 1), mode="replicate")
        dx = (border[..., 1:-1, 2:] - border[..., 1:-1, :-2]) * 0.5
        dy = (border[..., 2:, 1:-1] - border[..., :-2, 1:-1]) * 0.5
        moments = F.avg_pool2d(F.pad(torch.cat((dx.square(), dy.square(), dx*dy), 1),
                                     (2, 2, 2, 2), mode="replicate"), 5, 1)
        xx, yy, xy = moments.chunk(3, dim=1)
        energy = xx + yy
        q, u = (xx-yy)/(energy+1e-7), 2*xy/(energy+1e-7)
        coherence = (q.square() + u.square()).clamp(0, 1).sqrt()
        slope = energy.sqrt()
        fine = (lum - F.avg_pool2d(border, 3, 1)).abs()
        desc = torch.cat((rgb-0.5, slope.mul(48).log1p(), fine.mul(48).log1p(),
                          coherence, q, u), 1)
        hidden = self.local(desc) + self.style(context)[:, :, None, None]
        strength = self.strength(hidden).sigmoid()
        # High-confidence line art uses the base reconstruction verbatim.
        photo = ((0.90-context[:, :1].sigmoid())/0.5).clamp(0, 1)[:, :, None, None]
        gain = strength * photo * (slope * 325).clamp(0, 1)
        direction = (-9 * (q*self.cos2 + u*self.sin2)).softmax(1)
        direction = F.normalize(direction, dim=1)
        mixing = torch.cat((direction * gain[:, :1] * coherence * 0.080,
                            gain[:, 1:] * 0.025), 1)
        mixing = F.interpolate(mixing, scale_factor=factor, mode="bilinear", align_corners=False)
        y = torch.arange(base.shape[-2], device=base.device) + origin[1]
        x = torch.arange(base.shape[-1], device=base.device) + origin[0]
        detail = 0
        for bank in (self.first, self.second):
            period = bank.shape[-1]
            pattern = bank[:, (y % period)[:, None], (x % period)[None, :]]
            detail = detail + (mixing * pattern).sum(dim=1, keepdim=True)
        return (base.float() + detail * ((2 ** -0.5) * self.output_gain)).clamp(0, 1)

    def apply_to_canvas(self, canvas, source, context, tile, gain, progress=None):
        factor = canvas.width // source.width
        device = context.device
        for y in range(0, source.height, tile):
            for x in range(0, source.width, tile):
                if progress:
                    progress()
                end_x, end_y = min(x+tile, source.width), min(y+tile, source.height)
                # Eight observed pixels cover the moment filters, CNN and bilinear support.
                l, t = max(0, x-8), max(0, y-8)
                box = (l, t, min(source.width, end_x+8), min(source.height, end_y+8))
                def rgb(im):
                    return torch.from_numpy(np.array(im.convert("RGB"))).to(device).permute(2, 0, 1)[None].float()/255
                obs = rgb(source.crop(box))
                base = rgb(canvas.crop(tuple(v*factor for v in box)))
                result = self(base, obs, context, factor, (l*factor, t*factor))
                core = torch.lerp(base, result, gain)[0, :, (y-t)*factor:(end_y-t)*factor, (x-l)*factor:(end_x-l)*factor]
                pixels = core.mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
                canvas.paste(Image.fromarray(pixels), (x*factor, y*factor))
