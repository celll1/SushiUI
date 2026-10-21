"""Small-dataset controls must not confound image identity with noise or head phase."""
from types import SimpleNamespace
import pytest
import torch
from examples.anima_smallset_head_support import (
    schedule, phase_rows, apply_coefficients, validate_selection, error_metrics,
    state_fingerprint,
)


def test_every_image_visits_every_sigma_bin_with_balanced_exposures():
    rows = schedule(8, 64)
    assert rows == schedule(8, 64)
    assert rows != schedule(8, 64, 2)
    for image in range(8):
        own = [r for r in rows if r['image'] == image]
        assert len(own) == 8
        assert {int(r['sigma'] * 8) for r in own} == set(range(8))
    for start in range(0, 64, 8):
        assert {r['image'] for r in rows[start:start + 8]} == set(range(8))


@pytest.mark.parametrize('phase', range(4))
def test_phase_pairing_matches_exact_physical_target_positions(phase):
    hidden = torch.arange(1 * 1 * 4 * 6 * 3).reshape(1, 1, 4, 6, 3).float()
    target = torch.arange(1 * 2 * 1 * 4 * 6).reshape(1, 2, 1, 4, 6).float()
    a, b = phase_rows(hidden, target, phase, .25)
    y, x = divmod(phase, 2)
    assert torch.equal(a[:, :3], hidden[0, 0, y::2, x::2].reshape(-1, 3))
    assert torch.equal(a[:, 3:], a[:, :3] * .25)
    assert torch.equal(b, target[0, :, 0, y::2, x::2].permute(1, 2, 0).reshape(-1, 2))


def test_constant_only_fit_preserves_sigma_head_and_rejects_wrong_channels():
    model = SimpleNamespace(model_channels=3, final_layer=SimpleNamespace(linear=torch.nn.Linear(3, 256, bias=False)),
        vae_latent_bridge=SimpleNamespace(output_time=torch.nn.Parameter(torch.randn(256, 3))))
    before = model.vae_latent_bridge.output_time.detach().clone()
    apply_coefficients(model, [torch.full((64, 3), float(p)) for p in range(4)], timed=False)
    assert torch.equal(before, model.vae_latent_bridge.output_time)
    assert model.final_layer.linear.weight[128:192].eq(2).all()
    with pytest.raises(ValueError):
        apply_coefficients(model, [torch.zeros(80, 3)] * 4, timed=False)


def selection():
    rows = [dict(rating='general', caption='unique image' + str(i), source_sha256=str(i),
        group=str(i), rois=dict(face=[1, 2, 30, 40])) for i in range(12)]
    return dict(train=rows[:8], unseen=rows[8:])


@pytest.mark.parametrize('mutation', ['rating', 'hash', 'folder', 'roi'])
def test_selection_rejects_conflicts_and_split_leakage(mutation):
    value = selection()
    validate_selection(value)
    if mutation == 'rating':
        value['train'][0]['rating'] = 'sensitive'
    elif mutation == 'hash':
        value['unseen'][0]['source_sha256'] = value['train'][0]['source_sha256']
    elif mutation == 'folder':
        value['unseen'][0]['group'] = value['train'][0]['group']
    else:
        value['train'][0]['rois']['face'] = [0, 0, 1025, 10]
    with pytest.raises(ValueError):
        validate_selection(value)


def test_high_frequency_measure_does_not_mislabel_constant_bias_as_block_artifact():
    target = torch.zeros(1, 2, 1, 6, 6)
    constant = error_metrics(target + .5, target)
    blocks = target.clone()
    blocks[..., ::2, ::2] = .5
    assert constant['clean_mse'] > 0 and constant['high_frequency_mse'] == 0
    assert error_metrics(blocks, target)['high_frequency_mse'] > 0


def test_shared_regression_transfers_across_images_and_retains_phase_identity():
    from core.models.components.native_io_calibration import RidgeProjection
    generator = torch.Generator().manual_seed(913)
    coefficients = [torch.randn(2, 6, generator=generator) for _ in range(4)]
    fits = [RidgeProjection() for _ in range(4)]
    def sample():
        hidden = torch.randn(1, 1, 8, 8, 3, generator=generator)
        target = torch.zeros(1, 2, 1, 8, 8)
        sigma = float(torch.rand((), generator=generator))
        for phase in range(4):
            features, _ = phase_rows(hidden, target, phase, sigma)
            y, x = divmod(phase, 2)
            target[:, :, :, y::2, x::2] = (features @ coefficients[phase].T).reshape(1, 1, 4, 4, 2).movedim(-1, 1)
        return hidden, target, sigma
    for _ in range(8):
        hidden, target, sigma = sample()
        for phase, fit in enumerate(fits):
            a, b = phase_rows(hidden, target, phase, sigma)
            fit.add(a, b)
    heldout_hidden, heldout_target, sigma = sample()
    for phase, fit in enumerate(fits):
        a, b = phase_rows(heldout_hidden, heldout_target, phase, sigma)
        torch.testing.assert_close(a.double() @ fit.finish(1e-9).T, b.double(), atol=2e-6, rtol=2e-6)


def test_frozen_fingerprint_includes_scalar_buffers_but_excludes_only_fitted_parameters():
    net = torch.nn.Linear(3, 4)
    net.register_buffer('scalar_float', torch.tensor(1.25))
    net.register_buffer('scalar_bool', torch.tensor(True))
    net.register_buffer('empty', torch.empty(0))
    original = state_fingerprint(net, exclude=('weight',))
    with torch.no_grad():
        net.weight.add_(1)
    assert state_fingerprint(net, exclude=('weight',)) == original
    net.scalar_float.add_(.25)
    assert state_fingerprint(net, exclude=('weight',)) != original
    net.scalar_float.sub_(.25)
    net.scalar_bool.logical_not_()
    assert state_fingerprint(net, exclude=('weight',)) != original
