"""Hidden parent/child geometry; diffusion stays on the replacement codec grid."""
from dataclasses import dataclass
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ParentGrid:
    source_stride: int
    target_stride: int
    dimensions: int = 2

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (self.source_stride, self.target_stride)):
            raise ValueError('Parent-grid strides must be positive integers')
        if type(self.dimensions) is not int or self.dimensions not in (1, 2):
            raise ValueError('Parent grids support one temporal or two spatial axes')

    @property
    def ratio(self):
        common = gcd(self.source_stride, self.target_stride)
        return self.target_stride//common, self.source_stride//common

    @property
    def factor(self):
        up, down = self.ratio
        if down != 1:
            raise ValueError('Exact parent duplication requires an integer target/source token stride')
        return up

    def declaration(self):
        value = dict(version=1, method='native_parent_v1', source_stride=self.source_stride,
                     target_stride=self.target_stride)
        if self.dimensions != 2:
            value['dimensions'] = self.dimensions
        return value

    @classmethod
    def read(cls, value):
        if (not isinstance(value, dict) or set(value)-{'dimensions'} != {'version', 'method', 'source_stride', 'target_stride'}
                or type(value['version']) is not int or value['version'] != 1 or value['method'] != 'native_parent_v1'):
            raise ValueError('Unsupported hidden parent-grid declaration')
        return cls(value['source_stride'], value['target_stride'], value.get('dimensions', 2))

    def shape(self, height, width):
        up, down = self.ratio
        if height*up % down or self.dimensions == 2 and width*up % down:
            raise ValueError('Canvas does not align with the original hidden token grid')
        return height*up//down, width*up//down if self.dimensions == 2 else width


def expand_grid(value, factors):
    return value.repeat_interleave(factors[0], -3).repeat_interleave(factors[1], -2)


def pool_grid(value, factors):
    b, frames, h, w, d = value.shape
    fh, fw = factors
    if h % fh or w % fw:
        raise ValueError('Hidden children do not align with their parent grid')
    return value.reshape(b, frames, h//fh, fh, w//fw, fw, d).mean((3, 5))


def phase_gain(phase, width):
    """A fixed nonzero-mean carrier lets zero-initialized duplicate children diverge."""
    channels = torch.arange(1, width+1, device=phase.device, dtype=torch.float32)
    return 1+.5*torch.sin((phase.float()[..., None]+1)*channels)


class ParentTokenLift(nn.Module):
    """Shared phase parameters and readout; the 2x2 layout preserves saved Anima weights."""
    def __init__(self, channels, width, *, factor=2, patch=2):
        super().__init__()
        if type(factor) is not int or factor < 1 or type(patch) is not int or patch < 1:
            raise ValueError('Parent lift requires positive integer factors')
        self.factor, self.patch = factor, patch
        self.fine_input = nn.Linear(channels, width, bias=False)
        nn.init.zeros_(self.fine_input.weight)
        self.phase = nn.Parameter(torch.zeros(factor**2, width))
        self.position_mix = nn.Parameter(torch.zeros(()))

    def lift(self, hidden, x_t):
        b, frames, h, w, _ = hidden.shape
        if x_t.shape[:3] != (b, self.fine_input.in_features, frames) or x_t.shape[-2:] != (h*self.patch, w*self.patch):
            raise ValueError('Parent lift requires the native target latent and matching patch grid')
        factor = self.factor
        fine = expand_grid(hidden, (factor, factor))
        phase = ((torch.arange(factor*h, device=x_t.device)[:, None] % factor)*factor
                 + torch.arange(factor*w, device=x_t.device)[None, :] % factor)
        # Keep the saved Anima image matmul layout.
        local = (self.fine_input(x_t[:, :, 0].permute(0, 2, 3, 1))[:, None] if frames == 1 else
                 self.fine_input(x_t.permute(0, 2, 3, 4, 1)))
        if factor != self.patch:
            local = local.permute(0, 1, 4, 2, 3).flatten(0, 1)
            local = F.interpolate(local, size=(factor*h, factor*w), mode='nearest')
            local = local.reshape(b, frames, -1, factor*h, factor*w).permute(0, 1, 3, 4, 2)
        return fine+(local+self.phase[phase][None, None]).to(fine)

    def output(self, value, channels, *, factor=None):
        b, frames, h, w, payload = value.shape
        factor, patch = self.factor if factor is None else factor, self.patch
        if h % factor or w % factor or payload != patch**2*channels:
            raise ValueError('Lifted head disagrees with native patch rows')
        if factor == patch:
            phase = ((torch.arange(h, device=value.device)[:, None] % patch)*patch
                     + torch.arange(w, device=value.device)[None, :] % patch)
            index = phase[None, None, :, :, None, None].expand(b, frames, h, w, 1, channels)
            return value.reshape(b, frames, h, w, patch**2, channels).gather(4, index).squeeze(4).permute(0, 4, 1, 2, 3)
        cells = value.reshape(b, frames, h//factor, factor, w//factor, factor, patch, patch, channels)
        rows = []
        for y in range(patch):
            for x in range(patch):
                ys, ye = y*factor//patch, max(y*factor//patch+1, (y+1)*factor//patch)
                xs, xe = x*factor//patch, max(x*factor//patch+1, (x+1)*factor//patch)
                rows.append(cells[:, :, :, ys:ye, :, xs:xe, y, x].mean((3, 5)))
        result = torch.stack(rows, dim=-2).reshape(b, frames, h//factor, w//factor, patch, patch, channels)
        return result.permute(0, 6, 1, 2, 4, 3, 5).reshape(b, channels, frames, h//factor*patch, w//factor*patch)


def native_codec_declaration(declaration):
    if declaration.get('grid_transport') is not None or declaration.get('video_transport') is not None:
        raise ValueError('v3 source-grid artifacts require conversion to native codec latents before training or generation')
    return declaration
