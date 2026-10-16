"""Codec correction endpoint, independent coordinate and restoration oracles."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from core.experiments.vae_alignment import pack
from core.experiments.vae_codec_refinement import LocalCodecMap, RefinedAnimaProbe
from core.experiments.vae_token_initialization import (
    CanonicalAnimaProbe, SimilarityTokenCoordinates, TokenGeometry,
)


class Backbone(nn.Module):
    in_channels, patch_spatial, model_channels = 2, 2, 24

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.2))

    def forward(self, x, timesteps, context, **kwargs):
        self.last_input = x.detach().clone()
        return self.scale*x.sin()+timesteps[:, None, None, None, None]+context.mean()


class InverseClean(nn.Module):
    def __init__(self, coordinates):
        super().__init__()
        self.coordinates = coordinates

    def forward(self, value):
        c = self.coordinates
        return c.rotation.prediction(value-c.bias.float()[None, :, None, None], kind='epsilon')/c.gain


class ConstantResidual(nn.Module):
    def forward(self, value, sigma):
        return torch.full_like(value, 123.)


def coordinates():
    generator = torch.Generator().manual_seed(731)
    q = torch.linalg.qr(torch.randn(8, 8, generator=generator).double())[0]
    return SimilarityTokenCoordinates(q, torch.randn(8, generator=generator).double(), .3)


@pytest.mark.parametrize('sigma', [0., .25, .8, 1.])
def test_exact_inverse_readout_recovers_existing_coordinate_velocity(sigma):
    c, native = coordinates(), Backbone()
    geometry = TokenGeometry(2, 8, 2, 8, 16, 24)
    reference = CanonicalAnimaProbe(deepcopy(native), c, geometry)
    refined = RefinedAnimaProbe(native, c, geometry, None, InverseClean(c))
    x, t, context = torch.randn(2, 8, 1, 3, 5), torch.full((2,), sigma), torch.randn(2, 4, 12)
    expected = reference(x, t, context)
    actual = refined(x, t, context)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=4e-6)


def test_input_correction_vanishes_at_noise_endpoint_and_preserves_packed_noise():
    c, native = coordinates(), Backbone()
    geometry = TokenGeometry(2, 8, 2, 8, 16, 24)
    no_correction = RefinedAnimaProbe(native, c, geometry, None, InverseClean(c))
    corrected = RefinedAnimaProbe(deepcopy(native), c, geometry, ConstantResidual(), InverseClean(c))
    x, t, context = torch.randn(2, 8, 1, 3, 5), torch.ones(2), torch.randn(2, 4, 12)
    torch.testing.assert_close(corrected(x, t, context), no_correction(x, t, context), rtol=0, atol=0)
    actual = pack(corrected.backbone.last_input[:, :, 0], 2)
    expected = F.conv2d(x[:, :, 0], c.weight.T.float()[:, :, None, None])
    torch.testing.assert_close(actual, expected)


def test_local_map_preserves_spatial_prior_at_initialization_and_restores_arbitrary_width():
    torch.manual_seed(731)
    weight, bias = torch.randn(3, 5, 3, 3), torch.randn(3)
    model = LocalCodecMap(weight, bias, torch.randn(5), torch.ones(5), torch.ones(3),
                          width=13, depth=2, conditioned=True)
    x, s = torch.randn(2, 5, 6, 8), torch.tensor([0., 1.])
    torch.testing.assert_close(model(x, s), F.conv2d(x, weight, bias, padding=1), rtol=0, atol=0)
    with torch.no_grad():
        model.output.weight.normal_(std=.03)
    artifact = model.artifact()
    restored = LocalCodecMap.from_artifact(artifact)
    torch.testing.assert_close(restored(x, s), model(x, s), rtol=0, atol=0)
    with torch.no_grad():
        model.output.weight.zero_()
    assert artifact['state_dict']['output.weight'].abs().sum() > 0
    assert restored.output.weight.abs().sum() > 0
    with pytest.raises(ValueError, match='one sigma'):
        restored(x)
    with pytest.raises(ValueError, match=r'\[0,1\]'):
        restored(x, torch.tensor([-.1, 1.]))


def test_target_loss_backpropagates_through_both_codec_paths_and_native_backbone():
    c, native = coordinates(), Backbone()
    model_args = (torch.zeros(8, 8, 3, 3), torch.zeros(8), torch.zeros(8), torch.ones(8), torch.ones(8))
    readout = LocalCodecMap(*model_args, width=12, depth=1)
    readout.prior_weight[:, :, 1, 1].copy_(torch.eye(8))
    residual = LocalCodecMap(*model_args, width=12, depth=1, conditioned=True)
    probe = RefinedAnimaProbe(native, c, TokenGeometry(2, 8, 2, 8, 16, 24), residual, readout)
    output = probe(torch.randn(2, 8, 1, 3, 5), torch.tensor([.25, .8]), torch.randn(2, 3, 12))
    loss = (output-torch.randn_like(output)).square().mean()
    loss.backward()
    for gradient in (native.scale.grad, readout.output.weight.grad, residual.output.weight.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_bad_codec_scales_are_rejected_before_forward():
    with pytest.raises(ValueError, match='positive'):
        LocalCodecMap(torch.zeros(3, 5, 3, 3), torch.zeros(3), torch.zeros(5),
                      torch.zeros(5), torch.ones(3))


def test_independent_clean_readout_lands_on_its_prediction_at_final_euler_step():
    c, native = coordinates(), Backbone()
    geometry = TokenGeometry(2, 8, 2, 8, 16, 24)

    class NonlinearReadout(nn.Module):
        def forward(self, value):
            return value.tanh()+.1*value.square()

    probe = RefinedAnimaProbe(native, c, geometry, ConstantResidual(), NonlinearReadout())
    x, s, text = torch.randn(2, 8, 1, 3, 5), torch.tensor([.2, .8]), torch.randn(2, 3, 12)
    predicted = probe(x, s, text)
    from core.experiments.vae_alignment import unpack
    mapped, u = c.flow_state(x[:, :, 0], s)
    mapped = mapped+(1-u[:, None, None, None])*123
    native_state = unpack(mapped, 2)[:, :, None]
    source_v = .2*native_state.sin()+u[:, None, None, None, None]+text.mean()
    source_clean = mapped-u[:, None, None, None]*pack(source_v[:, :, 0], 2)
    expected = source_clean.tanh()+.1*source_clean.square()
    landed = x-s[:, None, None, None, None]*predicted
    torch.testing.assert_close(landed[:, :, 0], expected, rtol=1e-5, atol=1e-5)
