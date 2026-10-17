"""Saved parent/child token geometry for Anima's full-parameter VAE-swap U-Net."""
import torch
from torch import nn
from torch.nn import functional as F


NAME = 'token_lift_io'


def supported_alignment(config, alignment):
    if alignment is None:
        return False
    from core.models.components.latent_adapter import uses_exposure_noise
    return (alignment is not None and alignment.get('version') == 2
        and alignment.get('passthrough') == 'full' and not uses_exposure_noise(alignment)
        and config['patch_spatial'] == 2 and config['patch_temporal'] == 1
        and alignment['new_scale'] == 2*alignment['old_scale'])


def pool_rotary(rotary, old_height, old_width, height, width):
    if old_height % height or old_width % width or rotary.shape[0] != old_height*old_width:
        raise ValueError('Rotary pooling requires a divisible image grid')
    channels = rotary.shape[-1]
    grid = rotary.reshape(1, old_height, old_width, channels).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(grid, (old_height//height, old_width//width))
    return pooled.permute(0, 2, 3, 1).reshape(height*width, 1, 1, channels)


class ParentTokenLift(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.fine_input = nn.Linear(channels, width, bias=False)
        nn.init.zeros_(self.fine_input.weight)
        self.phase = nn.Parameter(torch.zeros(4, width))
        self.position_mix = nn.Parameter(torch.zeros(()))

    def forward(self, hidden, rotary, x_t, embedder, *, fps=None, box=None):
        b, frames, h, w, d = hidden.shape
        if frames != 1 or x_t.shape != (b, self.fine_input.in_features, 1, 2*h, 2*w):
            raise ValueError('Anima token lift requires a matching full-passthrough image grid')
        fine = hidden.repeat_interleave(2, 2).repeat_interleave(2, 3)
        phase = (torch.arange(2*h, device=x_t.device)[:, None] % 2)*2+torch.arange(2*w, device=x_t.device)[None, :] % 2
        local = self.fine_input(x_t[:, :, 0].permute(0, 2, 3, 1))[:, None]
        fine = fine+(local+self.phase[phase][None, None]).to(fine)
        parent = rotary.reshape(h, w, *rotary.shape[1:])
        parent = parent.repeat_interleave(2, 0).repeat_interleave(2, 1).reshape(-1, *rotary.shape[1:])
        origin = (0, 0) if box is None else (2*box.top, 2*box.left)
        full = embedder.generate_embeddings(fine.shape, fps=fps, spatial_origin=origin)
        return fine, parent+self.position_mix*(full-parent)

    def output(self, value, channels):
        b, frames, h, w, payload = value.shape
        if frames != 1 or h % 2 or w % 2 or payload != 4*channels:
            raise ValueError('Anima lifted head requires four native phase rows per child')
        phase = (torch.arange(h, device=value.device)[:, None] % 2)*2+torch.arange(w, device=value.device)[None, :] % 2
        index = phase[None, None, :, :, None, None].expand(b, frames, h, w, 1, channels)
        return value.reshape(b, frames, h, w, 4, channels).gather(4, index).squeeze(4).permute(0, 4, 1, 2, 3)


def refiner_context(model, hidden):
    if getattr(model, NAME, None) is None:
        return hidden
    b, frames, h, w, d = hidden.shape
    return hidden.reshape(b, frames, h//2, 2, w//2, 2, d).mean((3, 5))


def install(model, spec):
    active = spec is not None and spec.get('token_lift') is not None
    if not active:
        if hasattr(model, NAME):
            delattr(model, NAME)
        return
    from .residual_unet import native_config
    alignment = getattr(getattr(model, 'vae_latent_bridge', None), 'declaration', None)
    if not supported_alignment(native_config(model), alignment):
        raise ValueError('Anima token lift requires leak-free full-passthrough VAE alignment with doubled spatial compression')
    if getattr(model, NAME, None) is None:
        reference = next(model.parameters())
        module = ParentTokenLift(alignment['new_channels'], model.model_channels)
        model.add_module(NAME, module.to(device=reference.device, dtype=reference.dtype))


def hidden_stride(model):
    from .vae_alignment import generation_token_stride
    return generation_token_stride(model)//(2 if getattr(model, NAME, None) is not None else 1)


def parent_alignment(spec):
    from math import gcd
    from core.models.components.latent_adapter import topology_alignment
    h, w = topology_alignment(spec)
    return (h//gcd(h, 2), w//gcd(w, 2)) if (spec or {}).get('token_lift') else (h, w)
