"""Fold spatial codec maps into native target-channel patch projections."""
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

POLICY = 'target_channels_v1'
OFFSETS = tuple((y, x) for y in range(-1, 2) for x in range(-1, 2) if (y, x) != (0, 0))


def predicts_clean(model):
    model=getattr(model,'module',model)
    return getattr(getattr(model,'vae_latent_bridge',None),'declaration',{}).get('output_prediction')=='sample_v1'


def velocity_from_clean(prediction,state,sigma,*,diagnostic=False):
    if prediction.shape!=state.shape or state.ndim<1:
        raise ValueError('Clean prediction and noisy state must share their shape')
    fraction=torch.as_tensor(sigma,device=state.device,dtype=torch.float32)
    if fraction.numel() not in (1,len(state)) or not torch.isfinite(fraction).all() or (fraction<0).any() or not diagnostic and (fraction==0).any():
        raise ValueError('Clean-to-velocity inference requires finite positive scalar or per-image sigma')
    fraction=fraction.reshape(-1,*([1]*(state.ndim-1)))
    positive=fraction>0
    result=(state.float()-prediction.float())/torch.where(positive,fraction,torch.ones_like(fraction))
    return torch.where(positive,result,torch.zeros_like(result))


def shifted(value, y, x):
    h, w = value.shape[-2:]
    return F.pad(value, (1, 1, 1, 1))[..., 1+y:1+y+h, 1+x:1+x+w]


def fold_input(weight, mapping, patch):
    """Compose conv3 -> patch projection, including the halo across patch edges."""
    d, channels, _, _ = weight.shape
    target = mapping.shape[1]
    result = weight.new_zeros(d, target, patch+2, patch+2)
    for y in range(patch):
        for x in range(patch):
            result[:, :, y:y+3, x:x+3] += torch.einsum('dc,coij->doij', weight[:, :, y, x], mapping)
    return result



class TargetChannelIO(nn.Module):
    """All learned input/output coordinates have the replacement codec's width."""
    def __init__(self, declaration, hidden, patch=2):
        super().__init__()
        from .latent_adapter import validate_declaration
        self.declaration = dict(validate_declaration(declaration))
        self.channels, self.hidden, self.patch = declaration['new_channels'], hidden, patch
        c, d, p = self.channels, hidden, patch
        self.input_halo = nn.Parameter(torch.zeros(d, c, p+2, p+2))
        self.input_bias = nn.Parameter(torch.zeros(d))
        self.output_halo = nn.Parameter(torch.zeros(8, p*p*c, d))
        self.output_bias = nn.Parameter(torch.zeros(c))
        if declaration.get('output_prediction')=='sample_v1':
            self.output_time=nn.Parameter(torch.zeros(p*p*c,d))
        if declaration.get('noise_policy') is not None:
            self.input_noise = nn.Parameter(torch.zeros(d, c, p+2, p+2))
            if not declaration.get('output_noise_disabled'):
                self.output_noise = nn.Parameter(torch.zeros(c, c, 3, 3))
            from .noise_prior import RadialNoisePrior
            self.noise_prior = RadialNoisePrior(c)
        digest = hashlib.sha256(json.dumps(declaration, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).digest()
        self._identity = list(digest)
        self.register_buffer('identity', torch.tensor(self._identity, dtype=torch.uint8))
        self.register_buffer('calibrated', torch.tensor(False))
        self._ready = False
        self.register_load_state_dict_post_hook(self._restore)

    def _apply(self, fn, recurse=True):
        precise = {name:self._parameters[name].detach() for name in ('input_noise','output_noise','parent_input_noise')
                   if name in self._parameters}
        super()._apply(fn,recurse)
        # Retain the original alignment's FP32 noise convention in mixed precision.
        for name,value in precise.items():
            parameter=self._parameters[name]
            parameter.data=value.to(device=parameter.device,dtype=torch.float32)
            if parameter.grad is not None:
                parameter.grad.data=parameter.grad.data.float()
        return self

    def _restore(self, module, incompatible):
        if self.identity.cpu().tolist() != self._identity:
            raise ValueError('Target-channel initialization identity differs from its codec declaration')
        if not all(torch.isfinite(p).all() for p in self.parameters() if p.device.type != 'meta'):
            raise ValueError('Target-channel projection contains nonfinite coefficients')
        self._ready = bool(self.calibrated)

    @property
    def ready(self):
        return (self._ready and not any(p.device.type=='meta' for p in self.parameters())
                and (not getattr(self, '_pending_clean_initialization', False)
                     or getattr(self, '_calibrating_velocity', False))
                and (not hasattr(self, 'noise_prior') or self.noise_prior._ready))

    @torch.no_grad()
    def restore_calibration(self,source):
        if getattr(self,'_pending_clean_initialization',False):
            before={key:value for key,value in self.declaration.items()
                    if key not in ('output_prediction','output_noise_disabled')}
            if before!=source.declaration:
                raise ValueError('Fresh clean calibration changed the codec declaration')
            destination=self.state_dict()
            for name,value in source.state_dict().items():
                if name not in ('identity','output_noise'):
                    destination[name].copy_(value)
            if hasattr(source,'output_noise'):
                self._clean_source_residual=source.output_noise.detach().float().cpu().clone()
            self._ready=True
        else:
            if self.declaration!=source.declaration:
                raise ValueError('Preallocated target-channel declaration differs from calibration')
            self.load_state_dict(source.state_dict(),strict=True)
        return self

    @torch.no_grad()
    def remove_output_noise(self):
        """Commit an offline anneal at zero; saved inference has no output R tensor."""
        from .latent_adapter import validate_declaration
        if not hasattr(self, 'output_noise') or not self.ready:
            raise ValueError('Output R removal requires calibrated target-channel noise coefficients')
        if self.output_noise.requires_grad or self.output_noise.grad is not None or torch.count_nonzero(self.output_noise):
            raise ValueError('Output R must be zero and frozen with no pending gradient before removal')
        declaration = dict(validate_declaration(dict(self.declaration, output_noise_disabled=True)))
        digest = hashlib.sha256(json.dumps(declaration,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()).digest()
        del self.output_noise
        self.declaration = declaration
        self._identity = list(digest)
        self.identity.copy_(self.identity.new_tensor(self._identity))

    @torch.no_grad()
    def rebind_hidden_grid(self, declaration):
        from .latent_adapter import validate_declaration
        declaration = dict(validate_declaration(declaration))
        geometry = ('hidden_grid', 'source_token_stride')
        before = {k:v for k,v in self.declaration.items() if k not in geometry}
        after = {k:v for k,v in declaration.items() if k not in geometry}
        if before != after:
            raise ValueError('Hidden-grid rebinding cannot change the native codec or prediction contract')
        digest = hashlib.sha256(json.dumps(declaration, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).digest()
        self.declaration = declaration
        self._identity = list(digest)
        self.identity.copy_(self.identity.new_tensor(self._identity))

    def estimate(self, value, sigma, estimate=None):
        if not hasattr(self, 'noise_prior'):
            return None
        result = self.noise_prior.estimate(value, torch.as_tensor(sigma).reshape(-1)) if estimate is None else estimate
        return result[:, :, 0] if result.ndim == 5 else result

    def embed(self, value, sigma, estimate=None):
        if not self.ready:
            raise RuntimeError('Target-channel projections require completed paired calibration')
        if sigma is None:
            raise ValueError('Target-channel patch initialization requires the actual diffusion timestep')
        if value.ndim != 5 or value.shape[1:3] != (self.channels, 1):
            raise ValueError('Target-channel patch input requires the native single-frame codec state')
        image = value[:, :, 0]
        fraction = torch.as_tensor(sigma, device=image.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
        halo = F.conv2d(image.to(self.input_halo), self.input_halo, stride=self.patch, padding=1)
        halo = halo.float() + (1-fraction)*self.input_bias.float()[None, :, None, None]
        if hasattr(self, 'input_noise'):
            noise = self.estimate(image, sigma, estimate)
            delta = F.conv2d(noise.to(self.input_noise), self.input_noise, stride=self.patch, padding=1)
            halo = halo + fraction*delta.float()
        return halo.to(image.dtype).permute(0, 2, 3, 1)[:, None]

    def readout(self, center, hidden, unpack, *, x_t, sigma, estimate=None, project=None, return_clean=False):
        if not self.ready:
            raise RuntimeError('Target-channel projections require completed paired calibration')
        result = center.float()
        for weight, (y, x) in zip(self.output_halo, OFFSETS):
            pixels = project(weight) if project is not None else unpack(F.linear(hidden.to(weight), weight))
            result = result + shifted(pixels[:, :, 0].float(), y, x)[:, :, None]
        result = result - self.output_bias.float()[None, :, None, None, None]
        if hasattr(self, 'output_time') and not getattr(self, '_calibrating_velocity', False):
            fraction = torch.as_tensor(sigma,device=result.device,dtype=torch.float32).reshape(-1,1,1,1,1)
            pixels = project(self.output_time) if project is not None else unpack(F.linear(hidden.to(self.output_time),self.output_time))
            result = result + fraction*pixels.float()
            if return_clean:
                return result
            return velocity_from_clean(result,x_t,sigma)
        if return_clean:
            raise ValueError('Clean output requires a declared sample prediction head')
        if hasattr(self, 'output_noise'):
            noise = self.estimate(x_t[:, :, 0], sigma, estimate)
            with torch.autocast(device_type=noise.device.type,enabled=False):
                residual = F.conv2d(noise.float(), self.output_noise.float(), padding=1)
            result = result + residual.float()[:, :, None]
        elif getattr(self, '_calibrating_velocity', False) and hasattr(self, '_clean_source_residual'):
            noise = self.estimate(x_t[:, :, 0], sigma, estimate)
            with torch.autocast(device_type=noise.device.type,enabled=False):
                residual = F.conv2d(noise.float(), self._clean_source_residual.to(noise.device), padding=1)
            result = result + residual[:, :, None]
        return result.to(self.output_bias.dtype)
