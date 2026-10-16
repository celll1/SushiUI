"""Original-token-grid initialization probes; not a training/generation port."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .vae_alignment import AffineMap, fit_orthogonal, pack, rows, unpack


@dataclass(frozen=True)
class TokenGeometry:
    source_channels: int
    source_scale: int
    source_patch: int
    target_channels: int
    target_scale: int
    hidden_width: int

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in vars(self).values()):
            raise ValueError("Token geometry requires positive integer dimensions")
        if self.token_stride % self.target_scale:
            raise ValueError("This probe requires an integer target patch on the original token grid")

    @property
    def token_stride(self):
        return self.source_scale * self.source_patch

    @property
    def target_patch(self):
        return self.token_stride // self.target_scale

    @property
    def source_payload(self):
        return self.source_channels * self.source_patch**2

    @property
    def target_payload(self):
        return self.target_channels * self.target_patch**2

    def token_shape(self, height, width):
        if any(type(n) is not int or n < 1 or n % self.token_stride for n in (height, width)):
            raise ValueError("Image dimensions must align with the original token grid")
        return height // self.token_stride, width // self.token_stride


class OrthogonalTokenCoordinates(nn.Module):
    """Row-vector clean map source = target @ weight + bias, with exact inverse."""

    def __init__(self, weight, bias):
        super().__init__()
        weight, bias = weight.detach().double().cpu(), bias.detach().double().cpu()
        if (weight.ndim != 2 or weight.shape[0] != weight.shape[1]
                or bias.shape != (weight.shape[1],) or not weight.shape[0]
                or not torch.isfinite(weight).all() or not torch.isfinite(bias).all()):
            raise ValueError("Coordinates require a finite square map and matching bias")
        identity = torch.eye(len(bias), dtype=weight.dtype)
        if not torch.allclose(weight.T @ weight, identity, atol=1e-6, rtol=1e-6):
            raise ValueError("Token coordinates must preserve unit Gaussian noise")
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    def _values(self, value):
        if value.ndim != 4 or value.shape[1] != len(self.bias):
            raise ValueError("Expected BCHW tokens with the declared payload")
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        return value.to(dtype), self.weight.to(value.device, dtype), self.bias.to(value.device, dtype)[None, :, None, None]

    @staticmethod
    def _coefficient(coefficient, value):
        result = torch.as_tensor(coefficient, device=value.device, dtype=value.dtype)
        if result.ndim == 1 and result.shape == (value.shape[0],):
            result = result[:, None, None, None]
        elif result.ndim != 0:
            raise ValueError("Coefficient must be scalar or one value per batch item")
        if not torch.isfinite(result).all():
            raise ValueError("Coefficient must be finite")
        return result

    def state(self, target_state, *, clean_coefficient):
        value, weight, bias = self._values(target_state)
        coefficient = self._coefficient(clean_coefficient, value)
        with torch.autocast(device_type=value.device.type, enabled=False):
            return F.conv2d(value, weight.T[:, :, None, None]) + coefficient*bias

    def prediction(self, source_prediction, *, kind, noise_coefficient=None, clean_derivative=None):
        value, weight, bias = self._values(source_prediction)
        if kind == "epsilon":
            offset = 0
        elif kind in ("x0", "x0_minus_eps"):
            offset = -bias
        elif kind == "eps_minus_x0":
            offset = bias
        elif kind == "v" and noise_coefficient is not None:
            offset = self._coefficient(noise_coefficient, value)*bias
        elif kind == "trajectory" and clean_derivative is not None:
            offset = -self._coefficient(clean_derivative, value)*bias
        else:
            raise ValueError("Prediction requires a supported kind and its physical coefficients")
        with torch.autocast(device_type=value.device.type, enabled=False):
            return F.conv2d(value + offset, weight[:, :, None, None])

    def flow_state(self, target_state, sigma):
        return self.state(target_state, clean_coefficient=1-sigma), sigma

    def flow_prediction(self, source_prediction, target_state, sigma):
        return self.prediction(source_prediction, kind="eps_minus_x0")


class SimilarityTokenCoordinates(nn.Module):
    """Scaled clean alignment with unit source noise and an explicit changed clock."""

    def __init__(self, weight, bias, gain):
        super().__init__()
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
            raise ValueError("Clean alignment gain must be finite and positive")
        self.rotation = OrthogonalTokenCoordinates(weight, bias)
        self.gain = float(gain)

    @property
    def weight(self):
        return self.rotation.weight

    @property
    def bias(self):
        return self.rotation.bias

    def clean_map(self):
        return AffineMap(self.gain*self.weight.detach().cpu(), self.bias.detach().cpu())

    def flow_state(self, target_state, sigma):
        value, weight, bias = self.rotation._values(target_state)
        s = self.rotation._coefficient(sigma, value)
        if bool(((s < 0) | (s > 1)).any()):
            raise ValueError("Flow sigma must be in [0,1]")
        denominator = 1-s+self.gain*s
        with torch.autocast(device_type=value.device.type, enabled=False):
            mapped = (self.gain*F.conv2d(value, weight.T[:, :, None, None])+(1-s)*bias)/denominator
        source_sigma = self.gain*s/denominator
        return mapped, source_sigma.expand(value.shape[0], 1, 1, 1).flatten()

    def flow_prediction(self, source_prediction, target_state, sigma):
        value, weight, bias = self.rotation._values(source_prediction)
        state = target_state.to(value)
        if state.shape != value.shape:
            raise ValueError("Flow prediction requires the current target state")
        s = self.rotation._coefficient(sigma, value)
        if bool(((s < 0) | (s > 1)).any()):
            raise ValueError("Flow sigma must be in [0,1]")
        denominator = 1-s+self.gain*s
        with torch.autocast(device_type=value.device.type, enabled=False):
            return (F.conv2d(value+bias, weight[:, :, None, None])+(self.gain-1)*state)/denominator

    def vp_state(self, target_state, alpha, sigma):
        value, weight, bias = self.rotation._values(target_state)
        a, s = (self.rotation._coefficient(c, value) for c in (alpha, sigma))
        if not torch.allclose(a*a+s*s, torch.ones_like(a*a+s*s)):
            raise ValueError("VP coefficients must satisfy alpha^2+sigma^2=1")
        denominator = (a*a+self.gain**2*s*s).sqrt()
        with torch.autocast(device_type=value.device.type, enabled=False):
            mapped = (self.gain*F.conv2d(value, weight.T[:, :, None, None])+a*bias)/denominator
        return mapped, a/denominator, self.gain*s/denominator

    def vp_prediction(self, source_prediction, target_state, alpha, sigma):
        value, weight, bias = self.rotation._values(source_prediction)
        if target_state.shape != value.shape:
            raise ValueError("VP prediction requires the current target state")
        a, s = (self.rotation._coefficient(c, value) for c in (alpha, sigma))
        norm = a*a+s*s
        if not torch.allclose(norm, torch.ones_like(norm)):
            raise ValueError("VP coefficients must satisfy alpha^2+sigma^2=1")
        denominator_squared = a*a+self.gain**2*s*s
        with torch.autocast(device_type=value.device.type, enabled=False):
            rotated = norm*F.conv2d(value, weight[:, :, None, None])/denominator_squared.sqrt()
            offset = norm*F.conv2d(bias, weight[:, :, None, None])*self.gain*s/denominator_squared
            return rotated+a*s*(self.gain**2-1)*target_state.to(value)/denominator_squared+offset


def fit_similarity(target, source):
    orthogonal = fit_orthogonal(target, source)
    x, y = rows(target).double(), rows(source).double()
    xm, ym = x.mean(0), y.mean(0)
    x, y = x-xm, y-ym
    gain = float(((x @ orthogonal.weight)*y).sum()/x.square().sum())
    bias = ym-gain*xm @ orthogonal.weight
    return SimilarityTokenCoordinates(orthogonal.weight, bias, gain)


class RidgeHeadCalibration:
    """Fit a head delta around pretrained weights using frozen, current-state features."""

    def __init__(self, weight, bias, *, ridge):
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Head calibration ridge must be positive")
        self.weight, self.bias = weight.detach().double().cpu(), bias.detach().double().cpu()
        if self.weight.ndim != 2 or self.bias.shape != (self.weight.shape[0],):
            raise ValueError("Head calibration prior shape mismatch")
        self.ridge, self.count = ridge, 0
        width = self.weight.shape[1]+1
        self.xx = torch.zeros(width, width, dtype=torch.float64)
        self.xr = torch.zeros(width, self.weight.shape[0], dtype=torch.float64)

    def add(self, features, targets, *, row_scale=1.):
        if (features.ndim != 2 or features.shape[1] != self.weight.shape[1]
                or targets.shape != (features.shape[0], self.weight.shape[0]) or not len(features)):
            raise ValueError("Head calibration feature/target shape mismatch")
        with torch.no_grad():
            x, y = features.detach().double(), targets.detach().to(features.device, torch.float64)
            scale = torch.as_tensor(row_scale, device=x.device, dtype=x.dtype)
            if scale.ndim == 1 and scale.shape == (len(x),):
                scale = scale[:, None]
            elif scale.ndim != 0:
                raise ValueError("Head row scale must be scalar or one value per row")
            if not all(torch.isfinite(v).all() for v in (x, y, scale)) or (scale <= 0).any():
                raise ValueError("Head calibration requires finite values and positive row scales")
            residual = y-F.linear(x, self.weight.to(x.device), self.bias.to(x.device))
            x = torch.cat((x, torch.ones_like(x[:, :1])), 1)*scale
            self.xx.add_((x.T @ x).cpu())
            self.xr.add_((x.T @ (residual*scale)).cpu())
            self.count += len(x)

    def finish(self):
        if not self.count:
            raise ValueError("Head calibration requires observations")
        gram = self.xx/self.count
        penalty = self.ridge*gram.diag()[:-1].mean().clamp_min(1e-12)
        diagonal = torch.full((len(gram),), float(penalty), dtype=gram.dtype)
        diagonal[-1] = 0
        delta = torch.linalg.solve(gram+torch.diag(diagonal), self.xr/self.count)
        return self.weight+delta[:-1].T, self.bias+delta[-1]


def fold_anima_io(input_weight, output_weight, coordinates, geometry):
    """Fold data columns/head rows; retain independent native padding-mask phases."""
    payload, phases = geometry.source_payload, geometry.source_patch**2
    if (geometry.source_payload != geometry.target_payload
            or input_weight.shape != (geometry.hidden_width, payload+phases)
            or output_weight.shape != (payload, geometry.hidden_width)):
        raise ValueError("Anima IO shapes disagree with the original token payload")
    w, b = coordinates.weight.double().cpu(), coordinates.bias.double().cpu()
    if len(b) != payload:
        raise ValueError("Coordinate payload disagrees with Anima IO")
    image, mask = input_weight.detach().double().cpu().split((payload, phases), dim=1)
    # Native input is channel-major; native output is phase-major.
    permutation = torch.arange(payload).reshape(phases, geometry.source_channels).T.flatten()
    head = output_weight.detach().double().cpu()[permutation]
    return dict(input_weight=image @ w.T, input_clean_bias=image @ b,
                mask_weight=mask, output_weight=w @ head, output_flow_bias=w @ b)


class CanonicalAnimaProbe(nn.Module):
    """Lossless packing around an unchanged native backbone; image-flow probe only."""

    def __init__(self, backbone, coordinates, geometry):
        super().__init__()
        if (geometry.source_payload != geometry.target_payload
                or geometry.source_payload != len(coordinates.bias)
                or backbone.in_channels != geometry.source_channels
                or backbone.patch_spatial != geometry.source_patch
                or backbone.model_channels != geometry.hidden_width
                or getattr(backbone, "vae_latent_bridge", None) is not None
                or getattr(backbone, "latent_detail_refiner", None) is not None):
            raise ValueError("Probe requires a native backbone and equal token payloads")
        self.backbone, self.coordinates, self.geometry = backbone, coordinates, geometry

    def forward(self, x, timesteps, context, **kwargs):
        g = self.geometry
        if x.ndim != 5 or x.shape[1] != g.target_channels or x.shape[2] != 1:
            raise ValueError("Probe requires target image latents with a singleton frame")
        if timesteps.shape != (x.shape[0],):
            raise ValueError("Probe requires one physical flow sigma per batch item")
        tokens = pack(x.squeeze(2), g.target_patch)
        mapped, source_sigma = self.coordinates.flow_state(tokens, timesteps)
        native = unpack(mapped, g.source_patch).unsqueeze(2).to(x.dtype)
        result = self.backbone(native, source_sigma.to(native), context, **kwargs)
        packed = pack(result.squeeze(2), g.source_patch)
        prediction = self.coordinates.flow_prediction(packed, tokens, timesteps)
        return unpack(prediction, g.target_patch).unsqueeze(2)
