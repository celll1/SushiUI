"""Codec-independent alignment on a declared native or reversible codec grid."""

from dataclasses import dataclass
import hashlib
import inspect
import json
from math import lcm
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from diffusers.utils.accelerate_utils import apply_forward_hook

from .vae_alignment import SpatialLatentBridge, SpatialBridgeCalibrator
from .vae_registry import normalize, denormalize


def topology_alignment(spec):
    factors, height, width = {}, 1, 1
    for region in (spec or {}).get("regions", []):
        ph, pw = factors.get(region["parent"], (1, 1))
        h, w = region["down_factor"]
        factors[region["id"]] = ph*h, pw*w
        height, width = lcm(height, ph*h), lcm(width, pw*w)
    return height, width


def model_grid_alignment(model, patch_size):
    """Token boundaries must preserve both codec phases and pooled regions."""
    spec = getattr(model, '_residual_unet_spec', None)
    height, width = topology_alignment(spec)
    from math import gcd
    from .parent_grid import ParentGrid
    parent = (spec or {}).get('parent_grid')
    if parent is not None:
        contract = ParentGrid.read(parent)
        up, down = contract.ratio
        height = down*height//gcd(up, down*height)
        width = down*width//gcd(up, down*width) if contract.dimensions == 2 else width
    elif (spec or {}).get('token_lift'):
        height, width = height // gcd(height, 2), width // gcd(width, 2)
    pair = getattr(model, 'vae_latent_bridge', None)
    declaration = {} if pair is None else pair.declaration
    grid = declaration.get('grid_transport')
    if grid is not None:
        from math import gcd
        from .grid_transport import SpatialGridTransport
        phase = SpatialGridTransport.from_declaration(grid).packing[1]
        multiple = phase // gcd(phase, patch_size)
        height, width = lcm(height, multiple), lcm(width, multiple)
    if getattr(model,'_block_operator_architecture',None)=='moss_image':
        from core.models.moss_image.spatial_operators import alignment
        ah,aw=alignment(model);height,width=lcm(height,ah),lcm(width,aw)
    return height, width


@dataclass(frozen=True)
class ImageCodecContract:
    latent_channels: int
    spatial_scale: int
    latent_rank: int
    normalization: str
    normalization_pack: int
    pixel_channels: int

    @classmethod
    def from_resolved(cls, resolved):
        config = resolved.config
        value = cls(resolved.latent_channels, resolved.scale_factor, resolved.ndim,
                    resolved.norm, resolved.norm_pack,
                    config.get("in_channels", config.get("input_channels", 3)))
        if value.latent_rank not in (4, 5) or value.pixel_channels not in (3, 4):
            raise ValueError("Spatial swap requires a codec that encodes individual RGB/RGBA images")
        if any(type(n) is not int or n < 1 for n in
               (value.latent_channels, value.spatial_scale, value.normalization_pack)):
            raise ValueError("Image codec geometry is missing")
        if value.normalization not in ("identity", "shift_scale", "per_channel", "batchnorm"):
            raise ValueError("Image codec normalization is unsupported")
        return value

    def declaration(self, *, source, source_identity, target_identity, old_channels, old_scale, passthrough=None):
        value = dict(version=1, method="paired_spatial", token_policy="target_native",
            source=source, source_identity=source_identity, target_identity=target_identity,
            old_channels=old_channels, old_scale=old_scale, new_channels=self.latent_channels,
            new_scale=self.spatial_scale, ndim=self.latent_rank, norm=self.normalization,
            norm_pack=self.normalization_pack, input_channels=self.pixel_channels)
        if passthrough is not None:
            value["passthrough"] = passthrough
        return dict(validate_declaration(value))


def backbone_width(declaration):
    """Resolve target-channel IO or the retained legacy boundary width."""
    old, new = declaration["old_channels"], declaration["new_channels"]
    if declaration.get('channel_io') in ('target_channels_v1','native_channel_basis_v1'):
        return new
    return old + new if declaration.get("passthrough") == "full" else max(old, new)


from .noise_prior import POLICY as NOISE_ESTIMATE
NOISE_OUTPUT_ESTIMATE = "estimated_residual_v1"


def leaks_exposure_noise(declaration):
    """Legacy wide inputs expose the noise beside x_t (VAE_SWAP_NOISE_LEAK.md)."""
    return (declaration.get("noise_policy") is not None
            and declaration.get("noise_estimate") is None
            and backbone_width(declaration) > declaration["old_channels"])


def uses_exposure_noise(declaration):
    """Legacy Gaussian and patch contracts require noise unavailable from the current x_t."""
    return ((declaration.get("noise_policy") is not None and
             (declaration.get("noise_estimate") is None or
              declaration.get("noise_output") != NOISE_OUTPUT_ESTIMATE)) or
            (declaration.get("patch_noise") is not None and
             declaration.get("patch_noise_estimate") != NOISE_ESTIMATE))


def validate_declaration(value):
    if not isinstance(value, dict) or value.get("version") not in (1, 2, 3) or value.get("method") != "paired_spatial":
        raise ValueError("Unsupported VAE alignment declaration")
    expected_policy = 'source_grid_v1' if value['version'] == 3 else 'target_native'
    if value.get("token_policy") != expected_policy:
        raise ValueError("VAE alignment token policy disagrees with its version")
    if 'moss_parent_input' in value and (value['moss_parent_input']!='spatial_v1' or value.get('channel_io')!='target_channels_v1'):
        raise ValueError('Spatial MOSS Parent input requires target-channel IO')
    if value.get('channel_io') not in (None, 'target_channels_v1', 'native_channel_basis_v1'):
        raise ValueError('Unknown target-channel projection format')
    if 'output_noise_disabled' in value and (value['output_noise_disabled'] is not True
            or value.get('channel_io') != 'target_channels_v1' or value.get('noise_policy') is None):
        raise ValueError('Disabled output noise requires target-channel Gaussian IO')
    if 'output_prediction' in value and (value['output_prediction'] != 'sample_v1'
            or value.get('channel_io') != 'target_channels_v1'
            or value.get('noise_policy') is not None and not value.get('output_noise_disabled')):
        raise ValueError('Clean prediction requires target-channel IO without output R')
    if value.get('channel_io') is not None and (value.get('grid_transport') is not None or
            value.get('channel_io')=='target_channels_v1' and value.get('patch_noise') is not None):
        raise ValueError('Target-channel projections require native image codec grids')
    if value.get('channel_io') is not None and value.get('passthrough') is not None:
        raise ValueError('Target-channel projections cannot append legacy latent channels')
    if value.get('channel_io') is not None and value.get('noise_policy') is not None and (
            value.get('noise_estimate') != NOISE_ESTIMATE or value.get('noise_output') != NOISE_OUTPUT_ESTIMATE):
        raise ValueError('Target-channel noise corrections require estimated input and output noise')
    stride=value.get('source_token_stride')
    if stride is not None and (type(stride) is not int or stride<1 or stride%value.get('old_scale',1)):
        raise ValueError('Source token stride must match the original codec scale')
    if value.get('hidden_grid') is not None:
        from .parent_grid import ParentGrid
        grid = ParentGrid.read(value['hidden_grid'])
        if stride is not None and grid.source_stride!=stride:
            raise ValueError('Hidden parent grid disagrees with the saved source token stride')
        if (value['version'] == 3 or grid.dimensions != 2 or
                grid.target_stride % value.get('new_scale', 1) or grid.source_stride % value.get('old_scale', 1)):
            raise ValueError('Hidden parent grid requires native replacement-codec geometry')
    if (value['version'] == 3) != (value.get('grid_transport') is not None):
        raise ValueError('Source-grid alignment requires its versioned reversible transport')
    if value['version'] == 3 and any(value.get(key) is not None for key in ('noise_policy','noise_estimate','noise_output','patch_noise')):
        raise ValueError('Source-grid diffusion samples its own noise without exposure-noise corrections')
    if value.get("grid_transport") is not None:
        from .grid_transport import SpatialGridTransport
        transport = SpatialGridTransport.from_declaration(value["grid_transport"])
        channels = transport.model_channels
        if value.get("video_transport") is not None:
            from .grid_transport import VideoGridTransport
            channels = VideoGridTransport.from_declaration(value).model_channels
        if (value.get("new_channels"), value.get("new_scale")) != (channels, transport.model_scale):
            raise ValueError("VAE alignment disagrees with its source-grid view")
    from .gaussian_alignment import POLICY
    if value.get("noise_policy") not in (None, POLICY):
        raise ValueError("Unsupported spatial VAE noise policy")
    if value.get("noise_estimate") not in (None, NOISE_ESTIMATE) or (
            value.get("noise_estimate") is not None and value.get("noise_policy") is None):
        raise ValueError("A noise estimate requires the Gaussian noise policy")
    if value.get("noise_output") not in (None, NOISE_OUTPUT_ESTIMATE) or (
            value.get("noise_output") is not None and value.get("noise_estimate") is None):
        raise ValueError("Estimated output noise requires a calibrated noise estimate")
    if value.get("noise_output") is not None and value["version"] != 2:
        raise ValueError("Estimated output noise requires alignment version 2")
    if value["version"] == 2 and value.get("noise_output") != NOISE_OUTPUT_ESTIMATE:
        raise ValueError("Unsupported VAE alignment version 2 noise contract")
    for key in ("old_channels", "new_channels", "old_scale", "new_scale", "input_channels", "norm_pack"):
        if type(value.get(key)) is not int or value[key] < 1:
            raise ValueError(f"Invalid VAE alignment {key}")
    patch_noise = value.get("patch_noise")
    if value.get('patch_noise_estimate') not in (None, NOISE_ESTIMATE) or (
            value.get('patch_noise_estimate') is not None and patch_noise is None):
        raise ValueError('Estimated patch noise requires its captured patch correction')
    source_stride = value.get("patch_noise_source_stride")
    if source_stride is not None and (patch_noise is None or type(source_stride) is not int or source_stride < 1):
        raise ValueError("Patch noise source stride requires captured patch noise and a positive integer")
    if patch_noise is not None:
        from .patch_noise_alignment import validate_declaration as validate_patch_noise
        validate_patch_noise(patch_noise)
        if value.get("noise_policy") is not None:
            raise ValueError("Patch and grid noise policies cannot be combined")
        width=(value.get('new_channels') if value.get('channel_io')=='native_channel_basis_v1'
               else max(value.get('old_channels',0),value.get('new_channels',0)))
        if (patch_noise.get("channels") != value.get("new_channels") or
                patch_noise.get("bridge_channels") != width):
            raise ValueError("Patch noise geometry disagrees with the codec declaration")
    passthrough = value.get("passthrough")
    if passthrough not in (None, "full"):
        raise ValueError("Unsupported spatial VAE passthrough")
    if passthrough == "full" and (patch_noise is not None or value['version'] != 3 and value["new_channels"] <= value["old_channels"]):
        raise ValueError("Full passthrough requires more target than source channels and no patch noise")
    if value["input_channels"] not in (3, 4) or value.get("ndim") not in (4, 5):
        raise ValueError("Spatial alignment requires an RGB/RGBA image-capable codec")
    if value.get('noise_policy') is not None and value['version'] == 1 and value["old_scale"] % value["new_scale"] and value["new_scale"] % value["old_scale"]:
        raise ValueError("VAE alignment needs integer spatial packing")
    if not isinstance(value.get("source"), str) or not value["source"]:
        raise ValueError("VAE alignment source identity is missing")
    if value.get("norm") not in ("shift_scale", "per_channel", "batchnorm", "identity"):
        raise ValueError("VAE alignment normalization is missing")
    if value["norm_pack"] not in (1, 2) or (value["norm_pack"] != 1 and value["norm"] != "batchnorm"):
        raise ValueError("Only BatchNorm codecs use the supported 2x2 normalization packing")
    source_hash = value.get("rewiring_source_config_sha256")
    if source_hash is not None and (not isinstance(source_hash,str) or len(source_hash)!=64
                                  or any(c not in "0123456789abcdef" for c in source_hash)):
        raise ValueError("Invalid VAE alignment source topology identity")
    return value


@dataclass(frozen=True)
class SpatialSwapPlan:
    external_channels: int
    backbone_channels: int
    spatial_scale: int
    pixel_alignment: int

    @classmethod
    def build(cls, declaration, *, patch_size, downsample_factors=()):
        value = validate_declaration(declaration)
        factors = (patch_size, *downsample_factors)
        if any(type(n) is not int or n < 1 for n in factors):
            raise ValueError("Patch/downsample factors must be positive integers")
        # Factors are cumulative grid divisors, not stage-local reductions.
        divisor = lcm(1, *downsample_factors)
        from .grid_transport import native_declaration
        native = native_declaration(value)
        alignment = lcm(value["new_scale"]*patch_size*divisor, native["new_scale"]*value["norm_pack"])
        return cls(value["new_channels"], backbone_width(value), value["new_scale"], alignment)


class SpatialAlignmentPair(nn.Module):
    def __init__(self, declaration):
        super().__init__()
        self.declaration = dict(validate_declaration(declaration))
        old, new = declaration["old_channels"], declaration["new_channels"]
        width = backbone_width(self.declaration)
        phase = 1
        if declaration.get('grid_transport') is not None:
            from .grid_transport import SpatialGridTransport
            phase = SpatialGridTransport.from_declaration(declaration['grid_transport']).packing[1]
        self.input = SpatialLatentBridge(new, width, source_pack=phase, target_pack=phase)
        self.output = SpatialLatentBridge(width, new, source_pack=phase, target_pack=phase)
        if declaration.get("noise_policy") is not None:
            from .gaussian_alignment import GaussianNoiseAlignment
            self.noise_alignment = GaussianNoiseAlignment(self.declaration)
        if declaration.get("noise_estimate") is not None or declaration.get('patch_noise_estimate') is not None:
            from .noise_prior import RadialNoisePrior
            self.noise_prior = RadialNoisePrior(new)
        if declaration.get("patch_noise") is not None:
            from .patch_noise_alignment import PatchNoiseAlignment
            self.patch_noise = PatchNoiseAlignment(declaration["patch_noise"])

    @property
    def ready(self):
        noise = getattr(self, "noise_alignment", None)
        patch = getattr(self, "patch_noise", None)
        prior = getattr(self, "noise_prior", None)
        return (self.input._ready and self.output._ready and (noise is None or noise._ready)
                and (patch is None or patch._ready) and (prior is None or prior._ready))

    def flow_state(self, value, sigma, *, noise=None, estimate=None):
        mapped = self.input.flow_state(value, sigma)
        return self._correct_input_noise(mapped,value,sigma,noise,estimate=estimate)

    def diffusion_state(self, value, *, alpha, sigma=None, noise=None):
        mapped = self.input.diffusion_state(value,alpha=alpha)
        return self._correct_input_noise(mapped,value,sigma,noise,alpha=alpha)

    def _correct_input_noise(self, mapped, value, sigma, noise, *, alpha=None, estimate=None):
        correction = getattr(self, "noise_alignment", None)
        if correction is None:
            return mapped
        if sigma is None:
            raise ValueError("Gaussian alignment requires the actual diffusion noise coefficient")
        if self.declaration.get("noise_estimate") is not None:
            noise = estimate if estimate is not None else self.noise_prior.estimate(value, sigma, alpha=alpha)
        self._check_noise(value, noise)
        delta = correction.input_delta(noise)
        padded = torch.zeros_like(mapped, dtype=torch.float32)
        padded[:, :correction.old_channels] = delta
        fraction = self.input._sigma(sigma, mapped).float()
        return (mapped.float() + fraction * padded).to(mapped.dtype)

    def _output_noise(self, mapped, noise, *, x_t, sigma, alpha=None, estimate=None):
        if self.declaration.get("noise_output") == NOISE_OUTPUT_ESTIMATE:
            if estimate is not None:
                self._check_noise(mapped, estimate)
                return estimate
            if x_t is None or sigma is None:
                raise ValueError("Estimated output noise requires the current external x_t and noise coefficient")
            self._check_noise(mapped, x_t)
            noise = estimate if estimate is not None else self.noise_prior.estimate(x_t, sigma, alpha=alpha)
        self._check_noise(mapped, noise)
        return noise

    def prediction(self, value, *, kind, sigma=None, alpha=None, noise=None, x_t=None):
        mapped = self.output.prediction(value,kind=kind,sigma=sigma)
        correction = getattr(self,"noise_alignment",None)
        if correction is None or kind=="x0":
            return mapped
        if (self.declaration.get("noise_output") == NOISE_OUTPUT_ESTIMATE and
                kind in ("epsilon", "v") and alpha is None):
            raise ValueError("Estimated diffusion output noise requires the actual clean coefficient")
        noise = self._output_noise(mapped, noise, x_t=x_t, sigma=sigma, alpha=alpha)
        residual = correction.residual(noise)
        if kind=="v":
            if alpha is None:
                raise ValueError("Gaussian VP v prediction requires the actual clean coefficient")
            residual = self.output._sigma(alpha,mapped).float()*residual
        elif kind=="x0_minus_eps":
            residual = -residual
        return (mapped.float()+residual).to(mapped.dtype)

    def flow_velocity(self, value, *, convention, noise=None, x_t=None, sigma=None, estimate=None):
        mapped = self.output.flow_velocity(value, convention=convention)
        correction = getattr(self, "noise_alignment", None)
        if correction is None:
            return mapped
        noise = self._output_noise(mapped, noise, x_t=x_t, sigma=sigma, estimate=estimate)
        residual = correction.residual(noise)
        sign = 1 if convention == "eps_minus_x0" else -1
        return (mapped.float() + sign * residual).to(mapped.dtype)

    def correct_diffusion_velocity(self, mapped, *, noise_derivative, noise=None,
                                   x_t=None, sigma=None, alpha=None):
        correction = getattr(self, "noise_alignment", None)
        if correction is None:
            return mapped
        if self.declaration.get("noise_output") == NOISE_OUTPUT_ESTIMATE and alpha is None:
            raise ValueError("Estimated diffusion output noise requires the actual clean coefficient")
        noise = self._output_noise(mapped, noise, x_t=x_t, sigma=sigma, alpha=alpha)
        coefficient = self.output._sigma(noise_derivative, mapped).float()
        return (mapped.float() + coefficient * correction.residual(noise)).to(mapped.dtype)

    def _check_noise(self, value, noise):
        if (noise is None or noise.ndim != value.ndim or noise.shape[0] != value.shape[0] or
                noise.shape[1] != self.declaration["new_channels"] or noise.shape[2:] != value.shape[2:]):
            raise ValueError("Aligned flow requires matching noise/state on this exposure's external grid")

    @torch.no_grad()
    def untrained_flow_noise_residual(self, noise, *, convention):
        """Calibrated noise complement for frozen original-channel heads; not a sampler policy."""
        if convention not in ("eps_minus_x0", "x0_minus_eps"):
            raise ValueError("Noise residual requires an explicit flow velocity convention")
        incoming = self.input.epsilon(noise.to(self.input.projection.weight.dtype))
        if self.declaration.get('channel_io') != 'native_channel_basis_v1':
            incoming[:, self.declaration["old_channels"]:] = 0
        projected = self.output.epsilon(incoming.to(self.output.projection.weight.dtype))
        residual = noise.float() - projected.float()
        if convention == "x0_minus_eps":
            residual = -residual
        return residual

    @torch.no_grad()
    def initialize_from_pair(self, incoming, outgoing):
        if not incoming._ready or not outgoing._ready:
            raise ValueError("Both calibration directions must be fitted before installation")
        if self.declaration.get('channel_io') == 'native_channel_basis_v1':
            from .native_channel_basis import initialize_pair
            return initialize_pair(self,incoming,outgoing)
        old, new = self.declaration["old_channels"], self.declaration["new_channels"]
        if (incoming.source_channels, incoming.target_channels, outgoing.source_channels, outgoing.target_channels) != (new, old, old, new):
            raise ValueError("Calibration directions disagree with the alignment declaration")
        pack = self.input.source_pack
        if any(bridge.source_pack != pack or bridge.target_pack != pack for bridge in (incoming, outgoing)):
            raise ValueError("Calibration phase packing differs from its saved codec-grid view")
        width = backbone_width(self.declaration)
        phases = pack**2
        iw = incoming.projection.weight.new_zeros(width*phases, new*phases, 3, 3)
        ow = outgoing.projection.weight.new_zeros(new*phases, width*phases, 3, 3)
        ib = incoming.projection.bias.new_zeros(width*phases)
        iw[:old*phases], ib[:old*phases] = incoming.projection.weight, incoming.projection.bias
        ow[:, :old*phases] = outgoing.projection.weight
        # Full passthrough gives every target channel its own gain-1 path; the legacy
        # layout copies only target channels with index >= old.
        offset = old if self.declaration.get("passthrough") == "full" else 0
        for c in range(old, width):
            for phase in range(phases):
                iw[c*phases+phase, (c-offset)*phases+phase, 1, 1] = ow[(c-offset)*phases+phase, c*phases+phase, 1, 1] = 1
        self.input.initialize(iw.flatten(1).T, ib)
        self.output.initialize(ow.flatten(1).T, outgoing.projection.bias)
        noise = getattr(self, "noise_alignment", None)
        if noise is not None:
            noise.capture(self.input, self.output)


class SpatialFlowNoiseSnapshot(nn.Module):
    """Frozen calibration noise projection; buffers cannot join the training optimizer."""
    def __init__(self, declaration):
        super().__init__()
        self.declaration = dict(validate_declaration(declaration))
        old, new = self.declaration["old_channels"], self.declaration["new_channels"]
        if self.declaration.get('channel_io')=='native_channel_basis_v1':old=new
        self.register_buffer("input_weight", torch.zeros(old,new,3,3))
        self.register_buffer("output_weight", torch.zeros(new,old,3,3))
        digest = hashlib.sha256(json.dumps(self.declaration,sort_keys=True,
            separators=(",",":"),allow_nan=False).encode()).digest()
        self._expected_identity = torch.tensor(list(digest),dtype=torch.uint8)
        self.register_buffer("snapshot_identity", self._expected_identity.clone())
        self.register_buffer("calibrated", torch.tensor(False))
        self._ready = False
        self.register_load_state_dict_post_hook(self._restore_ready)

    def _restore_ready(self, module, incompatible_keys):
        if not torch.equal(self.snapshot_identity.cpu(),self._expected_identity):
            raise ValueError("Flow noise snapshot codec identity differs")
        self._ready = bool(self.calibrated)

    @classmethod
    @torch.no_grad()
    def capture(cls, pair):
        if not pair.ready:
            raise ValueError("Flow noise snapshot requires paired calibration")
        old = pair.declaration['new_channels'] if pair.declaration.get('channel_io')=='native_channel_basis_v1' else pair.declaration["old_channels"]
        result = cls(pair.declaration).to(pair.input.projection.weight)
        result.input_weight.copy_(pair.input.projection.weight[:old])
        result.output_weight.copy_(pair.output.projection.weight[:,:old])
        result.calibrated.fill_(True)
        result._ready = True
        return result

    @torch.no_grad()
    def velocity_residual(self, noise, *, convention):
        if convention not in ("eps_minus_x0","x0_minus_eps"):
            raise ValueError("Noise snapshot requires an explicit flow velocity convention")
        if not self._ready:
            raise RuntimeError("Flow noise snapshot has no paired calibration")
        if noise.ndim not in (4,5) or noise.shape[1]!=self.declaration["new_channels"]:
            raise ValueError("Flow noise snapshot requires the declared external grid")
        value = noise
        if noise.ndim==5:
            b,c,frames,h,w = noise.shape
            value = noise.permute(0,2,1,3,4).reshape(b*frames,c,h,w)
        incoming = F.conv2d(value.to(self.input_weight),self.input_weight,padding=1)
        projected = F.conv2d(incoming,self.output_weight,padding=1)
        residual = value.float()-projected.to(device=value.device,dtype=torch.float32)
        if noise.ndim==5:
            residual = residual.reshape(b,frames,c,h,w).permute(0,2,1,3,4)
        return residual if convention=="eps_minus_x0" else -residual


def calibration_source_side(side, declaration):
    if type(side) is not int or side < 1:
        raise ValueError("Calibration image side must be a positive integer")
    if declaration.get("grid_transport") is not None:
        return side
    old, new = declaration["old_scale"], declaration["new_scale"]
    if any(type(scale) is not int or scale < 1 for scale in (old, new)):
        raise ValueError("Calibration requires positive codec scales")
    # Encode a smaller teacher image instead of pooling nonlinear VAE features.
    if 1 < old < new and side % new == 0:
        return side // new * old
    return side


def calibration_canvas_side(side, declaration, *, source_pack=1):
    from .grid_transport import native_declaration
    native = native_declaration(declaration)
    multiple = lcm(declaration['old_scale']*source_pack, declaration['new_scale'],
                   native['new_scale']*native['norm_pack'])
    return (side + multiple - 1)//multiple*multiple


def calibration_grid(latent, shape):
    """Resample the teacher only; runtime never reconstructs its larger grid."""
    if latent.ndim not in (4, 5) or len(shape) != 2 or any(n < 1 for n in shape):
        raise ValueError("Calibration requires BCHW or independent-frame BCFHW latents")
    original = latent.shape
    if latent.ndim == 5:
        b, c, frames, h, w = original
        latent = latent.permute(0, 2, 1, 3, 4).reshape(b * frames, c, h, w)
    if tuple(shape) != tuple(latent.shape[-2:]):
        if all(n <= old for n, old in zip(shape, latent.shape[-2:])):
            latent = F.interpolate(latent.float(), size=shape, mode="area")
        else:
            latent = F.interpolate(latent.float(), size=shape, mode="bilinear", align_corners=False)
    if len(original) == 5:
        latent = latent.reshape(b, frames, c, *shape).permute(0, 2, 1, 3, 4)
    return latent


class PairedSpatialCalibration:
    def __init__(self, alignment, *, ridge):
        self.alignment = alignment
        d = alignment.declaration
        # Fitted scratch kernels must not advance the training RNG.
        with torch.random.fork_rng(devices=[]):
            pack = alignment.input.source_pack if hasattr(alignment, 'input') else 1
            self.incoming = SpatialLatentBridge(d["new_channels"], d["old_channels"], source_pack=pack, target_pack=pack)
            self.outgoing = SpatialLatentBridge(d["old_channels"], d["new_channels"], source_pack=pack, target_pack=pack)
        self.input_fit = SpatialBridgeCalibrator(self.incoming, ridge=ridge)
        self.output_fit = SpatialBridgeCalibrator(self.outgoing, ridge=ridge)

    def add(self, source, target):
        source = calibration_grid(source, target.shape[-2:])
        self.input_fit.add(target, source)
        self.output_fit.add(source, target)

    def finish(self):
        self.input_fit.finish()
        self.output_fit.finish()
        self.alignment.initialize_from_pair(self.incoming, self.outgoing)


class _Config(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
    __setattr__ = dict.__setitem__


class _FramePosterior:
    def __init__(self, distributions, codec, spatial_shape):
        self.distributions, self.codec = distributions, codec
        self.spatial_shape = spatial_shape

    def _value(self, method, **kwargs):
        frames = []
        for distribution in self.distributions:
            raw = getattr(distribution, method)(**kwargs)
            if raw.ndim == 5:
                if raw.shape[2] != 1:
                    raise ValueError("Image codec changed the independent frame count")
                raw = raw.squeeze(2)
            if raw.ndim != 4 or raw.shape[1] != self.codec.codec_declaration["new_channels"]:
                raise ValueError("Image codec output disagrees with its declared latent channels")
            if raw.shape[-2:] != self.spatial_shape:
                raise ValueError('Image codec output disagrees with its declared native W/H compression')
            frames.append(normalize(raw, self.codec.inner, self.codec.norm_spec))
        value = torch.stack(frames, dim=2)
        return value if self.codec.grid_transport is None else self.codec.grid_transport.encode(value)

    def mode(self):
        return self._value("mode")

    def sample(self, generator=None):
        return self._value("sample", generator=generator)


class NormalizedFrameVAE(nn.Module):
    """Expose normalized independent RGBA frames from RGB/RGBA image codecs."""
    def __init__(self, module, declaration):
        super().__init__()
        self.declaration = dict(validate_declaration(declaration))
        from .parent_grid import native_codec_declaration
        native_codec_declaration(self.declaration)
        self.inner = module
        decode = module.decode
        # Diffusers' offload decorator omits __wrapped__ and hides native keywords.
        if decode.__module__ == apply_forward_hook.__module__ and decode.__name__ == "wrapper":
            decode = inspect.getclosurevars(decode).nonlocals["method"]
        parameters = inspect.signature(decode).parameters
        self._decode_accepts_generator = "generator" in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
        self.norm_spec = SimpleNamespace(vae_norm=declaration["norm"], vae_norm_pack=declaration["norm_pack"])
        from .grid_transport import SpatialGridTransport, native_declaration
        self.codec_declaration = native_declaration(declaration)
        self.grid_transport = (SpatialGridTransport.from_declaration(declaration["grid_transport"])
                               if declaration.get("grid_transport") is not None else None)
        self.spatial_scale_factor = declaration["new_scale"]
        self.input_channels = 4
        channels = declaration["new_channels"]
        self.config = _Config(dict(module.config), input_channels=4, z_dim=channels, latent_channels=channels,
            scaling_factor=1.0, shift_factor=0.0, temperal_downsample=[],
            latents_mean=[0.] * channels, latents_std=[1.] * channels)

    @property
    def device(self):
        return next(self.inner.parameters()).device

    def pixel_alignment(self, patch):
        native = self.codec_declaration
        return lcm(self.spatial_scale_factor*patch, native["new_scale"]*native["norm_pack"])

    @property
    def dtype(self):
        return next(self.inner.parameters()).dtype

    def enable_tiling(self, *args, **kwargs):
        return self.inner.enable_tiling(*args, **kwargs)

    def disable_tiling(self):
        return self.inner.disable_tiling()

    @apply_forward_hook
    def encode(self, pixels, **kwargs):
        if pixels.ndim != 5 or pixels.shape[1] != 4 or pixels.shape[2] < 1:
            raise ValueError("Aligned image VAE requires independent RGBA frames")
        scale = self.codec_declaration['new_scale']
        if any(size % scale for size in pixels.shape[-2:]):
            raise ValueError('Image canvas must align with the native VAE W/H compression')
        spatial_shape = tuple(size//scale for size in pixels.shape[-2:])
        distributions = []
        for frame in pixels.unbind(2):
            frame = frame[:, :self.declaration["input_channels"]]
            frame = codec_pixels(self.inner, frame, encode=True)
            if self.declaration["ndim"] == 5:
                frame = frame.unsqueeze(2)
            distributions.append(self.inner.encode(frame, **kwargs).latent_dist)
        return SimpleNamespace(latent_dist=_FramePosterior(distributions, self, spatial_shape))

    @apply_forward_hook
    def decode(self, latents, return_dict=True, **kwargs):
        if latents.ndim != 5 or latents.shape[1] != self.declaration["new_channels"] or latents.shape[2] < 1:
            raise ValueError("Aligned image decode requires declared independent-frame latents")
        if self.grid_transport is not None:
            latents = self.grid_transport.decode(latents)
        # Diffusers image pipelines pass this even to deterministic frame codecs.
        if not self._decode_accepts_generator:
            kwargs.pop("generator", None)
        decoded = []
        for frame in latents.unbind(2):
            raw = denormalize(frame, self.inner, self.norm_spec)
            if self.declaration["ndim"] == 5:
                raw = raw.unsqueeze(2)
            result = self.inner.decode(raw, return_dict=False, **kwargs)[0]
            if result.ndim == 5:
                if result.shape[2] != 1:
                    raise ValueError("Image codec changed the independent frame count")
                result = result.squeeze(2)
            result = codec_pixels(self.inner, result, encode=False)
            if result.shape[-2:] != tuple(size*self.codec_declaration['new_scale'] for size in latents.shape[-2:]):
                raise ValueError('Image decoder output disagrees with its declared native W/H compression')
            if result.shape[1] == 3:
                result = torch.cat((result, torch.ones_like(result[:, :1])), dim=1)
            if result.shape[1] != 4:
                raise ValueError("Aligned image decoder must return RGB or RGBA")
            decoded.append(result)
        value = torch.stack(decoded, dim=2)
        return SimpleNamespace(sample=value) if return_dict else (value,)

    def save_pretrained(self, path, **kwargs):
        return self.inner.save_pretrained(path, **kwargs)


def codec_pixels(module, pixels, *, encode):
    codec_class = module.config.get("_class_name") or type(module).__name__
    if codec_class == "AutoencoderKLMiniMaxH3":
        from core.models.minimax_h3.vae_contract import transform_pixels
        return transform_pixels(pixels, encode=encode)
    return pixels


class _ImagePosterior:
    def __init__(self, frames):
        self.frames = frames

    def mode(self):
        return self.frames.mode().squeeze(2)

    @property
    def mean(self):
        return self.mode()

    def sample(self, generator=None):
        return self.frames.sample(generator=generator).squeeze(2)


class NormalizedImageVAE(NormalizedFrameVAE):
    """BCHW/RGB boundary for backbones that do not expose a frame axis."""
    def __init__(self, module, declaration):
        super().__init__(module, declaration)
        self.config.input_channels = self.config.in_channels = 3
        self.input_channels = 3
        scale = self.spatial_scale_factor
        if scale & (scale - 1) == 0:
            # Diffusers pipelines infer the spatial ratio from this configuration.
            self.config.block_out_channels = [1] * scale.bit_length()

    def encode(self, pixels, **kwargs):
        if pixels.ndim != 4 or pixels.shape[1] not in (3, 4):
            raise ValueError("Aligned image VAE requires BCHW RGB/RGBA pixels")
        if pixels.shape[1] == 3:
            pixels = torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=1)
        result = super().encode(pixels.unsqueeze(2), **kwargs)
        return SimpleNamespace(latent_dist=_ImagePosterior(result.latent_dist))

    def decode(self, latents, return_dict=True, **kwargs):
        if latents.ndim != 4:
            raise ValueError("Aligned image VAE decode requires BCHW latents")
        result = super().decode(latents.unsqueeze(2), return_dict=False, **kwargs)[0]
        rgb = result[:, :3, 0]
        return SimpleNamespace(sample=rgb) if return_dict else (rgb,)
