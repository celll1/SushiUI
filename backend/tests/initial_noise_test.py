import math

import pytest
import torch

from core.inference import initial_noise as N


def run(params, function, *args):
    return N.initial_noise_request(lambda manager, params: function(*args))(None, params)


def test_off_returns_noise_unchanged():
    noise = torch.randn(1, 16, 1, 24, 32)
    assert run({}, N.perturb, noise) is noise
    assert run({"initial_noise_lowfreq_strength": 0}, N.perturb, noise) is noise


def test_amplitude_is_relative_to_the_noise_low_frequency_scale():
    noise = torch.randn(2, 16, 1, 48, 64)
    out = run({"initial_noise_lowfreq_strength": 2.0, "initial_noise_lowfreq_grid": 3}, N.perturb, noise)
    field = out - noise
    assert torch.allclose(field.std(), torch.tensor(2.0 * 3 / math.sqrt(48 * 64)), rtol=1e-3)
    assert torch.equal(out, run({"initial_noise_lowfreq_strength": 2.0}, N.perturb, noise))


def test_channel_dim_and_patchified_groups_share_one_field():
    noise = torch.randn(1, 1, 8, 20, 20)
    field = run({"initial_noise_lowfreq_strength": 1.0}, lambda x: N.perturb(x, channel_dim=2), noise) - noise
    assert field.shape == noise.shape and field[0, 0, 0].std() > 0
    packed = torch.randn(1, 32, 20, 20)
    field = run({"initial_noise_lowfreq_strength": 1.0}, lambda x: N.perturb(x, subpixels=4), packed) - packed
    groups = field.reshape(1, 8, 4, 20, 20)
    assert torch.allclose(groups, groups[:, :, :1].expand_as(groups), atol=1e-6)


@pytest.mark.parametrize("channel_major", [True, False])
def test_token_sequences_match_their_spatial_layout(channel_major):
    h, w, c = 6, 10, 8
    tokens = torch.randn(1, h * w, c * 4)
    params = {"initial_noise_lowfreq_strength": 1.5}
    out = run(params, lambda x: N.perturb_tokens(x, h, w, subpixels=4, channel_major=channel_major), tokens)
    field = (out - tokens).reshape(1, h, w, *((c, 4) if channel_major else (4, c)))
    field = field if channel_major else field.transpose(-1, -2)
    assert torch.allclose(field, field[..., :1].expand_as(field), atol=1e-6)
    assert field[..., 0].std() > 0


def test_invalid_values_are_validation_errors():
    from api.error_handlers import ValidationError
    for params in ({"initial_noise_lowfreq_strength": -1}, {"initial_noise_lowfreq_strength": 1, "initial_noise_lowfreq_grid": 0},
                   {"initial_noise_lowfreq_strength": float("nan")}):
        with pytest.raises(ValidationError):
            run(params, N.perturb, torch.randn(1, 4, 8, 8))
