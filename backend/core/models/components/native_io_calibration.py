"""Codec-independent patch readout calibration on normalized native latents."""
from dataclasses import dataclass
import math

import torch


class RidgeProjection:
    """Stream normal equations; ridge is relative to mean feature energy."""
    def __init__(self):
        self.gram = self.rhs = None
        self.samples = 0

    @torch.no_grad()
    def add(self, features, target):
        x, y = features.reshape(-1, features.shape[-1]).double(), target.reshape(-1, target.shape[-1]).double()
        if not len(x) or x.shape[0] != y.shape[0] or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError('Invalid native IO calibration sample')
        if self.gram is not None and (x.shape[1] != self.gram.shape[0] or y.shape[1] != self.rhs.shape[1]):
            raise ValueError('Native IO calibration dimensions changed between samples')
        gram, rhs = x.T @ x, x.T @ y
        if self.gram is None:
            self.gram, self.rhs = gram, rhs
        else:
            self.gram.add_(gram)
            self.rhs.add_(rhs)
        self.samples += x.shape[0]

    @torch.no_grad()
    def finish(self, ridge):
        if self.gram is None or not 0 < ridge <= 1:
            raise ValueError('Native IO calibration requires samples and a positive bounded ridge')
        scale = self.gram.diag().mean()
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError('Native IO calibration has no feature energy')
        regularized = self.gram + torch.eye(self.gram.shape[0], device=self.gram.device, dtype=self.gram.dtype)*(scale*ridge)
        result = torch.linalg.solve(regularized, self.rhs).T
        if not torch.isfinite(result).all():
            raise ValueError('Native IO calibration produced nonfinite coefficients')
        return result


def output_features(value, patch=2, *, channel_order='inner'):
    if type(patch) is not int or patch < 1 or channel_order not in ('inner', 'outer'):
        raise ValueError('Native readout requires a positive patch and declared channel order')
    if value.ndim == 5 and value.shape[2] == 1:
        value = value[:, :, 0]
    if value.ndim != 4:
        raise ValueError('Native output calibration requires independent image latents')
    b, c, h, w = value.shape
    if h % patch or w % patch:
        raise ValueError('Native output calibration requires patch-aligned image latents')
    packed = value.reshape(b,c,h//patch,patch,w//patch,patch).permute(0,2,4,3,5,1)
    if channel_order == 'outer':
        packed = packed.permute(0,1,2,5,3,4)
    return packed.reshape(-1,patch*patch*c)


def _fraction(value, state):
    result = torch.as_tensor(value,device=state.device,dtype=torch.float32)
    if result.numel() not in (1,state.shape[0]) or not torch.isfinite(result).all():
        raise ValueError('Calibration requires a finite scalar or one coefficient per image')
    return result.reshape(-1,*([1]*(state.ndim-1)))


def clean_from_prediction(state, prediction, sigma, *, kind, alpha=None):
    """Convert an offline source prediction; teacher clean/noise is never an input."""
    if state.shape != prediction.shape or not torch.isfinite(state).all() or not torch.isfinite(prediction).all():
        raise ValueError('Source predictions must match finite native noisy states')
    state, prediction = state.float(), prediction.float()
    s = _fraction(sigma,state)
    if (s < 0).any():
        raise ValueError('Noise coefficients cannot be negative')
    if kind in ('sample','x0'):
        return prediction
    if kind in ('eps_minus_x0','x0_minus_eps'):
        if alpha is not None and not torch.allclose(_fraction(alpha,state),1-s):
            raise ValueError('Flow velocity calibration requires alpha=1-sigma')
        return state-s*prediction if kind == 'eps_minus_x0' else state+s*prediction
    if alpha is None:
        raise ValueError('Epsilon and VP-v calibration require the actual alpha coefficient')
    a = _fraction(alpha,state)
    if kind == 'epsilon':
        if (a == 0).any():
            raise ValueError('Epsilon-to-clean calibration is undefined at alpha=0')
        return (state-s*prediction)/a
    if kind == 'v':
        denominator = a.square()+s.square()
        if (denominator == 0).any():
            raise ValueError('VP-v calibration requires a nonzero diffusion state')
        return (a*state-s*prediction)/denominator
    raise ValueError('Unknown source prediction convention')


@dataclass(frozen=True)
class NativeImageReadout:
    channels: int
    scale: int
    patch: int
    channel_order: str
    norm_pack: int = 1

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.channels,self.scale,self.patch,self.norm_pack)):
            raise ValueError('Native readout geometry requires positive integer dimensions')
        if self.channel_order not in ('inner','outer'):
            raise ValueError('Native readout requires an explicit patch channel order')

    @classmethod
    def from_alignment(cls, declaration, *, patch, channel_order):
        from .latent_adapter import validate_declaration
        from .grid_transport import native_declaration
        value = native_declaration(validate_declaration(declaration))
        return cls(value['new_channels'],value['new_scale'],patch,channel_order,value['norm_pack'])

    @property
    def features(self):
        return self.channels*self.patch**2

    def state_shape(self, height, width, *, batch=1):
        alignment = self.scale*math.lcm(self.patch,self.norm_pack)
        if any(type(n) is not int or n < 1 for n in (height,width,batch)) or height%alignment or width%alignment:
            raise ValueError('Image size must match native codec, normalization and patch compression')
        return batch,self.channels,1,height//self.scale,width//self.scale

    def pack(self, state):
        if state.ndim not in (4,5) or state.shape[1] != self.channels:
            raise ValueError('Calibration state channels disagree with the replacement codec')
        return output_features(state,self.patch,channel_order=self.channel_order)


class CleanReadoutCalibration:
    def __init__(self, layout):
        self.layout = layout
        self.fit = RidgeProjection()

    @torch.no_grad()
    def add(self, hidden, state, prediction, sigma, *, kind, alpha=None):
        if hidden.shape[0] != state.shape[0] or hidden.ndim < 3:
            raise ValueError('Clean readout features must share the native state batch')
        clean = clean_from_prediction(state,prediction,sigma,kind=kind,alpha=alpha)
        target = self.layout.pack(clean)
        fraction = _fraction(sigma,hidden)
        features = torch.cat((hidden,fraction*hidden),-1)
        self.fit.add(features,target)

    def finish(self, ridge):
        return self.fit.finish(ridge)
