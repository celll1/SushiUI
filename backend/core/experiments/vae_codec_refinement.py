"""Experimental clean-codec readout and current-state-only input correction."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .vae_alignment import pack, unpack
from .vae_token_initialization import CanonicalAnimaProbe, SimilarityTokenCoordinates


class LocalCodecMap(nn.Module):
    """A spatial regression prior plus a zero-initialized nonlinear correction."""

    def __init__(self, weight, bias, input_mean, input_std, output_std, *, width=128,
                 depth=3, conditioned=False):
        super().__init__()
        if (weight.ndim != 4 or weight.shape[2] != weight.shape[3]
                or weight.shape[2] % 2 != 1 or bias.shape != (weight.shape[0],)
                or input_mean.shape != (weight.shape[1],)
                or input_std.shape != input_mean.shape
                or output_std.shape != bias.shape
                or any(type(n) is not int or n < 1 for n in (width, depth))):
            raise ValueError("Invalid local codec map geometry")
        if not all(torch.isfinite(value).all() for value in
                   (weight, bias, input_mean, input_std, output_std)):
            raise ValueError("Codec map parameters must be finite")
        if (input_std <= 0).any() or (output_std <= 0).any():
            raise ValueError("Codec map scales must be positive")
        self.width, self.depth, self.conditioned = width, depth, bool(conditioned)
        for name, value in dict(prior_weight=weight, prior_bias=bias,
                                input_mean=input_mean, input_std=input_std,
                                output_std=output_std).items():
            self.register_buffer(name, value.detach().float().clone())
        self.input = nn.Conv2d(weight.shape[1], width, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1)) for _ in range(depth)])
        self.output = nn.Conv2d(width, weight.shape[0], 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if conditioned:
            self.time = nn.Sequential(nn.Linear(17, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, value, sigma=None):
        if value.ndim != 4 or value.shape[1] != self.prior_weight.shape[1]:
            raise ValueError("Codec map requires BCHW values with matching channels")
        if self.conditioned:
            if sigma is None or sigma.shape != (value.shape[0],):
                raise ValueError("Conditioned codec map requires one sigma per item")
            if not torch.isfinite(sigma).all() or ((sigma < 0) | (sigma > 1)).any():
                raise ValueError("Codec map sigma must be in [0,1]")
        with torch.autocast(device_type=value.device.type, enabled=False):
            prior = F.conv2d(value.float(), self.prior_weight, self.prior_bias,
                             padding=self.prior_weight.shape[-1]//2)
            normalized = (value.float()-self.input_mean[None, :, None, None])/self.input_std[None, :, None, None]
        hidden = self.input(normalized)
        if self.conditioned:
            frequencies = 2**torch.arange(8, device=value.device, dtype=torch.float32)*math.pi
            phase = sigma.float()[:, None]*frequencies
            embedding = torch.cat((sigma.float()[:, None], phase.sin(), phase.cos()), dim=1)
            hidden = hidden+self.time(embedding)[:, :, None, None]
        for block in self.blocks:
            hidden = hidden+block(hidden)/math.sqrt(self.depth)
        return prior+self.output(F.silu(hidden)).float()*self.output_std[None, :, None, None]

    def artifact(self):
        return dict(width=self.width, depth=self.depth, conditioned=self.conditioned,
                    state_dict={key: value.detach().cpu().clone() for key, value in self.state_dict().items()})

    @classmethod
    def from_artifact(cls, value):
        state = value['state_dict']
        result = cls(state['prior_weight'], state['prior_bias'], state['input_mean'],
                     state['input_std'], state['output_std'], width=value['width'],
                     depth=value['depth'], conditioned=value['conditioned'])
        result.load_state_dict(state, strict=True)
        return result


class RefinedAnimaProbe(CanonicalAnimaProbe):
    """Native head, learned codec residual, and independent clean/noise readouts."""

    def __init__(self, backbone, coordinates, geometry, input_residual, clean_readout):
        if not isinstance(coordinates, SimilarityTokenCoordinates):
            raise ValueError("Refined probe requires explicit similarity clock coordinates")
        super().__init__(backbone, coordinates, geometry)
        for module, conditioned, inputs, outputs in (
                (input_residual, True, geometry.target_payload, geometry.source_payload),
                (clean_readout, False, geometry.source_payload, geometry.target_payload)):
            if isinstance(module, LocalCodecMap) and (
                    module.conditioned != conditioned
                    or module.prior_weight.shape[:2] != (outputs, inputs)):
                raise ValueError("Codec map contract disagrees with probe geometry")
        self.input_residual, self.clean_readout = input_residual, clean_readout

    def forward(self, x, timesteps, context, **kwargs):
        g = self.geometry
        if (x.ndim != 5 or x.shape[1] != g.target_channels or x.shape[2] != 1
                or timesteps.shape != (x.shape[0],)):
            raise ValueError("Refined probe requires target image state and one physical sigma per item")
        tokens = pack(x.squeeze(2), g.target_patch).float()
        mapped, source_sigma = self.coordinates.flow_state(tokens, timesteps)
        u = source_sigma[:, None, None, None]
        if self.input_residual is not None:
            mapped = mapped+(1-u)*self.input_residual(tokens, timesteps)
        native = unpack(mapped, g.source_patch).unsqueeze(2).to(x.dtype)
        result = self.backbone(native, source_sigma.to(native), context, **kwargs)
        velocity = pack(result.squeeze(2), g.source_patch).float()
        source_clean = mapped-u*velocity
        clean = self.clean_readout(source_clean)
        s = timesteps.float()[:, None, None, None]
        # Independent clean readouts must still reconstruct the current external state.
        prediction = (tokens-clean)/torch.where(s > 0, s, torch.ones_like(s))
        if bool((s == 0).any()):
            source_noise = mapped+(1-u)*velocity
            noise = self.coordinates.rotation.prediction(source_noise, kind='epsilon')
            prediction = torch.where(s > 0, prediction, noise-clean)
        return unpack(prediction, g.target_patch).unsqueeze(2)
