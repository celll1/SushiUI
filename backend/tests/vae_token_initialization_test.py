"""Noise, prediction, phase and native-forward oracles for original-grid probes."""
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from core.experiments.vae_alignment import pack, unpack
from core.experiments.vae_token_initialization import (
    CanonicalAnimaProbe, OrthogonalTokenCoordinates, SimilarityTokenCoordinates,
    RidgeHeadCalibration, TokenGeometry, fit_similarity, fold_anima_io,
)


def coordinates(width=8):
    generator = torch.Generator().manual_seed(731)
    weight = torch.linalg.qr(torch.randn(width, width, generator=generator).double())[0]
    bias = torch.randn(width, generator=generator).double()
    return OrthogonalTokenCoordinates(weight, bias)


def test_geometry_preserves_original_grid_and_rejects_fractional_patches():
    g = TokenGeometry(16, 8, 2, 64, 16, 2048)
    assert g.source_payload == g.target_payload == 64
    assert g.target_patch == 1 and g.token_shape(896, 1472) == (56, 92)
    with pytest.raises(ValueError, match="integer target patch"):
        TokenGeometry(16, 8, 2, 64, 32, 2048)
    with pytest.raises(ValueError, match="align"):
        g.token_shape(897, 1472)


@pytest.mark.parametrize("sigma", [0., .2, .8, 1.])
def test_flow_mapping_commutes_with_corruption_and_preserves_all_channels(sigma):
    m = coordinates()
    clean, noise = torch.randn(2, 8, 3, 5).double(), torch.randn(2, 8, 3, 5).double()
    mapped_clean = m.state(clean, clean_coefficient=1.)
    mapped_noise = m.state(noise, clean_coefficient=0.)
    xt = (1-sigma)*clean+sigma*noise
    torch.testing.assert_close(m.state(xt, clean_coefficient=1-sigma),
                               (1-sigma)*mapped_clean+sigma*mapped_noise)
    torch.testing.assert_close(m.prediction(mapped_noise-mapped_clean, kind="eps_minus_x0"), noise-clean)
    torch.testing.assert_close(m.prediction(mapped_clean-mapped_noise, kind="x0_minus_eps"), clean-noise)
    torch.testing.assert_close(m.prediction(mapped_clean, kind="x0"), clean)
    torch.testing.assert_close(mapped_noise.square().sum(1), noise.square().sum(1))
    torch.testing.assert_close(m.prediction(mapped_noise, kind="epsilon"), noise)


def test_vp_and_general_trajectory_bias_use_physical_coefficients():
    m = coordinates()
    clean, noise = torch.randn(2, 8, 3, 5).double(), torch.randn(2, 8, 3, 5).double()
    a, s = torch.tensor([.6, .8]).double(), torch.tensor([.8, .6]).double()
    native_clean, native_noise = m.state(clean, clean_coefficient=1), m.state(noise, clean_coefficient=0)
    vp = a[:, None, None, None]*native_noise-s[:, None, None, None]*native_clean
    torch.testing.assert_close(m.prediction(vp, kind="v", noise_coefficient=s),
                               a[:, None, None, None]*noise-s[:, None, None, None]*clean)
    adot, sdot = torch.tensor([-.7, -.3]), torch.tensor([.2, .9])
    trajectory = adot[:, None, None, None]*native_clean+sdot[:, None, None, None]*native_noise
    torch.testing.assert_close(m.prediction(trajectory, kind="trajectory", clean_derivative=adot),
                               adot[:, None, None, None]*clean+sdot[:, None, None, None]*noise)
    with pytest.raises(ValueError, match="physical coefficients"):
        m.prediction(vp, kind="v")


def test_noise_coloring_and_batch_broadcast_are_rejected():
    with pytest.raises(ValueError, match="Gaussian"):
        OrthogonalTokenCoordinates(torch.eye(8)*.8, torch.zeros(8))
    with pytest.raises(ValueError, match="per batch"):
        coordinates().state(torch.randn(2, 8, 3, 5), clean_coefficient=torch.ones(3))


@pytest.mark.parametrize('gain', [.2, 1., 3.])
def test_similarity_changes_clock_and_keeps_flow_noise_and_velocity_exact(gain):
    rotation = coordinates()
    m = SimilarityTokenCoordinates(rotation.weight, rotation.bias, gain)
    clean, noise = torch.randn(3, 8, 3, 5).double(), torch.randn(3, 8, 3, 5).double()
    sigma = torch.tensor([0., .4, 1.]).double()
    s = sigma[:, None, None, None]
    source_clean = torch.einsum('bihw,ij->bjhw', clean, m.weight)*gain+m.bias[None, :, None, None]
    source_noise = torch.einsum('bihw,ij->bjhw', noise, m.weight)
    xt = (1-s)*clean+s*noise
    native, source_sigma = m.flow_state(xt, sigma)
    u = source_sigma[:, None, None, None]
    torch.testing.assert_close(native, (1-u)*source_clean+u*source_noise)
    torch.testing.assert_close(m.flow_prediction(source_noise-source_clean, xt, sigma), noise-clean)
    assert source_sigma[0] == 0 and source_sigma[-1] == 1
    torch.testing.assert_close(native[-1].square().sum(0), noise[-1].square().sum(0))


@pytest.mark.parametrize('gain', [.2, 1., 3.])
def test_similarity_vp_mapping_uses_vp_normalization(gain):
    rotation = coordinates()
    m = SimilarityTokenCoordinates(rotation.weight, rotation.bias, gain)
    clean, noise = torch.randn(3, 8, 3, 5).double(), torch.randn(3, 8, 3, 5).double()
    alpha = torch.tensor([1., .6, 0.]).double()
    sigma = torch.tensor([0., .8, 1.]).double()
    a, s = alpha[:, None, None, None], sigma[:, None, None, None]
    old_clean = torch.einsum('bihw,ij->bjhw', clean, m.weight)*gain+m.bias[None, :, None, None]
    old_noise = torch.einsum('bihw,ij->bjhw', noise, m.weight)
    xt = a*clean+s*noise
    native, old_a, old_s = m.vp_state(xt, alpha, sigma)
    torch.testing.assert_close(native, old_a*old_clean+old_s*old_noise)
    torch.testing.assert_close(old_a.square()+old_s.square(), torch.ones_like(old_a))
    torch.testing.assert_close(m.vp_prediction(old_a*old_noise-old_s*old_clean, xt, alpha, sigma), a*noise-s*clean)


def test_similarity_fit_recovers_known_scale_rotation_and_offset():
    rotation = coordinates()
    x = torch.randn(8, 8, 4, 6).double()
    y = .35*torch.einsum('bihw,ij->bjhw', x, rotation.weight)+rotation.bias[None, :, None, None]
    fitted = fit_similarity(x, y)
    assert fitted.gain == pytest.approx(.35, abs=1e-12)
    torch.testing.assert_close(fitted.weight, rotation.weight)
    torch.testing.assert_close(fitted.bias, rotation.bias)


def test_frozen_feature_head_calibration_recovers_linear_oracle_and_keeps_exact_prior():
    x = torch.randn(600, 12).double()
    truth, bias = torch.randn(4, 12).double(), torch.randn(4).double()
    prior = torch.randn_like(truth)
    fit = RidgeHeadCalibration(prior, torch.zeros_like(bias), ridge=1e-10)
    fit.add(x[:300], F.linear(x[:300], truth, bias), row_scale=.3)
    fit.add(x[300:], F.linear(x[300:], truth, bias), row_scale=torch.linspace(.5, 1., 300))
    weight, actual_bias = fit.finish()
    torch.testing.assert_close(weight, truth, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(actual_bias, bias, atol=1e-8, rtol=1e-8)
    fit = RidgeHeadCalibration(truth, bias, ridge=.1)
    fit.add(x, F.linear(x, truth, bias))
    weight, actual_bias = fit.finish()
    torch.testing.assert_close(weight, truth, rtol=0, atol=0)
    torch.testing.assert_close(actual_bias, bias, rtol=0, atol=0)


def test_input_head_fold_preserves_phase_order_masks_and_time_scaled_bias():
    g, m = TokenGeometry(2, 8, 2, 8, 16, 24), coordinates()
    win, wout = torch.randn(24, 12).double(), torch.randn(8, 24).double()
    folded = fold_anima_io(win, wout, m, g)
    x, masks = torch.randn(2, 8, 3, 5).double(), torch.randn(2, 4, 3, 5).double()
    alpha = torch.tensor([0., .7]).double()[:, None, None, None]
    old_input = torch.cat((m.state(x, clean_coefficient=alpha.flatten()), masks), 1)
    expected = F.conv2d(old_input, win[:, :, None, None])
    actual = F.conv2d(x, folded['input_weight'][:, :, None, None])
    actual += F.conv2d(masks, folded['mask_weight'][:, :, None, None])
    actual += alpha*folded['input_clean_bias'][None, :, None, None]
    torch.testing.assert_close(actual, expected)
    h = torch.randn(2, 24, 3, 5).double()
    native_head = F.conv2d(h, wout[:, :, None, None])
    canonical_head = native_head.reshape(2, 4, 2, 3, 5).transpose(1, 2).reshape(2, 8, 3, 5)
    expected = m.prediction(canonical_head, kind="eps_minus_x0")
    actual = F.conv2d(h, folded['output_weight'][:, :, None, None])+folded['output_flow_bias'][None, :, None, None]
    torch.testing.assert_close(actual, expected)


def test_native_anima_original_token_count_forward_and_backward():
    from core.models.anima.anima_models import Anima
    model = Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=2, out_channels=2,
        model_channels=24, num_blocks=2, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    native = deepcopy(model)
    m = coordinates()
    probe = CanonicalAnimaProbe(model, m, TokenGeometry(2, 8, 2, 8, 16, 24))
    x, t, text = torch.randn(2, 8, 1, 4, 6), torch.tensor([.2, .8]), torch.randn(2, 3, 12)
    mask = torch.zeros(2, 1, 8, 12)
    source = unpack(m.state(x.squeeze(2), clean_coefficient=1-t), 2).unsqueeze(2)
    expected_source = native(source, t, text, padding_mask=mask)
    expected = m.prediction(pack(expected_source.squeeze(2), 2), kind="eps_minus_x0").unsqueeze(2)
    result = probe(x, t, text, padding_mask=mask)
    torch.testing.assert_close(result, expected)
    assert native.prepare_embedded_sequence(source, padding_mask=mask)[0].shape[2:4] == (4, 6)
    result.square().mean().backward()
    assert model.x_embedder.proj[1].weight.grad.abs().sum() > 0
    assert model.final_layer.linear.weight.grad.abs().sum() > 0


def test_original_grid_probe_reuses_existing_unet_with_dense_endpoints():
    from core.models.anima.anima_models import Anima
    from core.models.anima.residual_unet import native_config, restore_topology
    from core.rewiring.spec import OPERATORS, build_spec
    model = Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=2, out_channels=2,
        model_channels=24, num_blocks=4, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    region = dict(id='middle', stream='main', parent=None, start_block=1, end_block=3,
                  down_factor=[2, 2], **OPERATORS)
    restore_topology(model, build_spec('anima', [dict(name='main', block_count=4)], [region], native_config(model)))
    model.enable_gradient_checkpointing()
    rotation = coordinates()
    probe = CanonicalAnimaProbe(model, SimilarityTokenCoordinates(rotation.weight, rotation.bias, .3),
                               TokenGeometry(2, 8, 2, 8, 16, 24))
    counts = []
    hooks = [block.register_forward_pre_hook(lambda module, args: counts.append(args[0].shape[2]*args[0].shape[3]))
             for block in model.blocks]
    try:
        result = probe(torch.randn(1, 8, 1, 8, 12), torch.tensor([.4]), torch.randn(1, 3, 12),
                       padding_mask=torch.zeros(1, 1, 16, 24))
    finally:
        for hook in hooks:
            hook.remove()
    assert counts == [96, 24, 24, 96]
    assert result.shape == (1, 8, 1, 8, 12)
    result.square().mean().backward()
    assert torch.isfinite(model.x_embedder.proj[1].weight.grad).all()
