"""Wide VAE swaps must not feed the exposure noise to the backbone input (VAE_SWAP_NOISE_LEAK.md)."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.models.components.gaussian_alignment import POLICY
from core.models.components.latent_adapter import (
    NOISE_ESTIMATE, NOISE_OUTPUT_ESTIMATE, SpatialAlignmentPair, backbone_width,
    leaks_exposure_noise, uses_exposure_noise, validate_declaration)
from core.models.components.noise_prior import RadialNoisePrior


def _declaration(old, new, *, noise, passthrough=None, estimate=False, output_estimate=False):
    value = dict(version=1, method="paired_spatial", token_policy="target_native", old_channels=old,
                 new_channels=new, old_scale=8, new_scale=16, input_channels=3, norm_pack=1, ndim=4,
                 source="test", norm="per_channel")
    if noise:
        value["noise_policy"] = POLICY
    if estimate:
        value["noise_estimate"] = NOISE_ESTIMATE
    if output_estimate:
        value["noise_output"] = NOISE_OUTPUT_ESTIMATE
        value["version"] = 2
    if passthrough:
        value["passthrough"] = passthrough
    return dict(validate_declaration(value))


@pytest.mark.parametrize("old,new,passthrough,leaks", [
    (16, 64, "full", True), (16, 64, None, True), (16, 16, None, False)])
def test_exposure_noise_leaks_only_beside_a_second_view_of_x_t(old, new, passthrough, leaks):
    declaration = _declaration(old, new, noise=True, passthrough=passthrough)
    assert backbone_width(declaration) > old or not leaks
    assert leaks_exposure_noise(declaration) is leaks
    assert not leaks_exposure_noise(_declaration(old, new, noise=False, passthrough=passthrough))
    if new > old:
        assert not leaks_exposure_noise(_declaration(old, new, noise=True, passthrough=passthrough, estimate=True))


def test_noise_estimate_requires_the_gaussian_policy():
    with pytest.raises(ValueError, match="noise estimate"):
        _declaration(16, 64, noise=False, passthrough="full", estimate=True)


def _smooth_latents(count, channels=4, side=32):
    """Latents with a falling spectrum, like a VAE's, and a per-channel offset."""
    raw = torch.randn(count, channels, side, side)
    smooth = torch.nn.functional.avg_pool2d(raw, 5, stride=1, padding=2) * 3
    return smooth + torch.arange(channels).view(1, -1, 1, 1) * .5


def test_wiener_prior_beats_the_flat_prior_and_sees_only_x_t():
    torch.manual_seed(0)
    prior = RadialNoisePrior(4)
    prior.capture([_smooth_latents(64)])
    x0 = _smooth_latents(32)
    for s in (.3, .5, .7):
        eps = torch.randn_like(x0)
        x_t = (1 - s) * x0 + s * eps
        sigma = torch.full((32,), s)
        estimate = prior.estimate(x_t, sigma)
        flat = s / ((1 - s) ** 2 + s ** 2) * x_t
        assert (estimate - eps).square().mean() < .6 * (flat - eps).square().mean()
    assert torch.equal(prior.estimate(x_t, sigma), estimate)


def test_noise_prior_survives_a_state_dict_round_trip_and_needs_calibration():
    with pytest.raises(RuntimeError):
        RadialNoisePrior(4).estimate(torch.zeros(1, 4, 8, 8), torch.tensor([.5]))
    prior = RadialNoisePrior(4)
    prior.capture([_smooth_latents(8, side=16), _smooth_latents(8, side=24)])
    restored = RadialNoisePrior(4)
    restored.load_state_dict(prior.state_dict())
    x_t = torch.randn(2, 4, 1, 20, 20)
    torch.testing.assert_close(restored.estimate(x_t, torch.tensor([.4, .8])), prior.estimate(x_t, torch.tensor([.4, .8])))


def test_a_wide_pair_with_an_estimate_owns_a_noise_prior():
    pair = SpatialAlignmentPair(_declaration(16, 64, noise=True, passthrough="full", estimate=True))
    assert isinstance(pair.noise_prior, RadialNoisePrior)


@pytest.mark.parametrize("old,new,passthrough", [(2, 2, None), (2, 4, "full")])
def test_input_only_and_unestimated_contracts_remain_inference_only(old, new, passthrough):
    for estimate in (False, True):
        assert uses_exposure_noise(_declaration(old, new, noise=True,
            passthrough=passthrough, estimate=estimate))
    assert not uses_exposure_noise(_declaration(old, new, noise=True,
        passthrough=passthrough, estimate=True, output_estimate=True))
    assert not uses_exposure_noise(_declaration(old, new, noise=False, passthrough=passthrough))
    with pytest.raises(ValueError, match="output noise"):
        _declaration(old, new, noise=True, passthrough=passthrough, output_estimate=True)
    with pytest.raises(ValueError, match="version 2"):
        validate_declaration(dict(_declaration(old, new, noise=True,
            passthrough=passthrough, estimate=True, output_estimate=True), version=1))


def _estimated_pair(old=1, new=2, *, output_estimate=True, codec_identities=None):
    from core.models.components.vae_alignment import SpatialLatentBridge
    declaration = _declaration(old, new, noise=True, passthrough="full",
        estimate=True, output_estimate=output_estimate)
    declaration.update(codec_identities or {})
    pair = SpatialAlignmentPair(declaration)
    def identity(source, target):
        bridge = SpatialLatentBridge(source, target)
        weight = torch.zeros(source * 9, target)
        for c in range(min(source, target)):
            weight[c * 9 + 4, c] = 1
        bridge.initialize(weight, torch.zeros(target))
        return bridge
    pair.initialize_from_pair(identity(new, old), identity(old, new))
    assert not pair.ready
    pair.noise_prior.load_state_dict(dict(mean=torch.zeros(new),
        power=torch.ones(new, 48), calibrated=torch.tensor(True)))
    assert pair.ready
    return pair


@pytest.mark.parametrize("frame", [False, True])
def test_input_and_final_prediction_ignore_exposure_noise(frame):
    pair = _estimated_pair()
    shape = (2, 2, 1, 8, 12) if frame else (2, 2, 8, 12)
    x_t, noise_a, noise_b = (torch.randn(shape) for _ in range(3))
    sigma = torch.tensor([.2, .8])
    native = torch.randn(2, 3, *shape[2:])
    torch.testing.assert_close(pair.flow_state(x_t, sigma, noise=noise_a),
        pair.flow_state(x_t, sigma, noise=noise_b), rtol=0, atol=0)
    expected = pair.flow_velocity(native, convention="eps_minus_x0", x_t=x_t, sigma=sigma)
    for noise in (noise_a, noise_b):
        torch.testing.assert_close(pair.flow_velocity(native, convention="eps_minus_x0",
            noise=noise, x_t=x_t, sigma=sigma), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="current external x_t"):
        pair.flow_velocity(native, convention="eps_minus_x0", noise=noise_a)
    with pytest.raises(ValueError, match="external grid"):
        pair.flow_velocity(native, convention="eps_minus_x0", x_t=x_t[:, :1], sigma=sigma)
    original = {key: value.clone() for key, value in pair.noise_prior.state_dict().items()}
    pair.bfloat16().float()
    for key, value in original.items():
        torch.testing.assert_close(pair.noise_prior.state_dict()[key], value, rtol=0, atol=0)
    restored = SpatialAlignmentPair(pair.declaration)
    restored.load_state_dict(pair.state_dict(), strict=True)
    assert restored.ready
    torch.testing.assert_close(restored.flow_velocity(native, convention="eps_minus_x0",
        x_t=x_t, sigma=sigma), expected, rtol=0, atol=0)


def test_vp_prior_and_prediction_use_actual_alpha_and_sigma():
    pair = _estimated_pair()
    prior = pair.noise_prior
    prior.mean.copy_(torch.tensor([.5, -.3]))
    prior.power.fill_(2.)
    x_t = torch.randn(2, 2, 8, 12)
    sigma = torch.tensor([.2, .8])
    alpha = (1 - sigma.square()).sqrt()
    a, s = alpha[:, None, None, None], sigma[:, None, None, None]
    expected = s / (a.square() * 2 + s.square()) * (x_t - a * prior.mean[None, :, None, None])
    torch.testing.assert_close(prior.estimate(x_t, sigma, alpha=alpha), expected)
    native = torch.randn(2, 3, 8, 12)
    for kind in ("epsilon", "v"):
        result = pair.prediction(native, kind=kind, sigma=sigma, alpha=alpha, x_t=x_t)
        torch.testing.assert_close(pair.prediction(native, kind=kind, sigma=sigma,
            alpha=alpha, x_t=x_t, noise=torch.randn_like(x_t)), result, rtol=0, atol=0)
        with pytest.raises(ValueError, match="clean coefficient"):
            pair.prediction(native, kind=kind, sigma=sigma, x_t=x_t)
    torch.testing.assert_close(pair.diffusion_state(x_t, alpha=alpha, sigma=sigma),
        pair.diffusion_state(x_t, alpha=alpha, sigma=sigma, noise=torch.randn_like(x_t)), rtol=0, atol=0)


def test_input_only_checkpoint_keeps_legacy_inference_residual():
    pair = _estimated_pair(output_estimate=False)
    restored = SpatialAlignmentPair(pair.declaration)
    restored.load_state_dict(pair.state_dict())
    assert uses_exposure_noise(restored.declaration)
    native, noise = torch.randn(2, 3, 8, 12), torch.randn(2, 2, 8, 12)
    expected = pair.output.flow_velocity(native, convention="eps_minus_x0") + pair.noise_alignment.residual(noise)
    torch.testing.assert_close(restored.flow_velocity(native, convention="eps_minus_x0", noise=noise), expected)


@pytest.mark.parametrize("order", ["outer", "inner"])
def test_packed_estimated_output_uses_the_saved_external_state(order):
    from core.models.components.spatial_swap import map_packed_image
    pair = _estimated_pair()
    x_t, native = torch.randn(2, 2, 8, 12), torch.randn(2, 3, 8, 12)
    sigma = torch.tensor([.2, .8])
    def pack(x):
        x = x.reshape(2, x.shape[1], 4, 2, 6, 2).permute(0, 2, 4, 1, 3, 5)
        if order == "inner":
            x = x.permute(0, 1, 2, 4, 5, 3)
        return x.reshape(2, 24, -1)
    actual = map_packed_image(pair, pack(native), (4, 6), output=True,
        x_t=pack(x_t), sigma=sigma, channel_order=order)
    torch.testing.assert_close(actual, pack(pair.flow_velocity(native,
        convention="eps_minus_x0", x_t=x_t, sigma=sigma)))
    with pytest.raises(ValueError, match="external image grid"):
        map_packed_image(pair, pack(native), (4, 6), output=True,
            x_t=pack(x_t)[:, :23], sigma=sigma, channel_order=order)


def test_gaussian_mse_oracle_recovers_target_variance_with_estimated_output():
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        variances = {}
        for estimated in (False, True):
            pair = _estimated_pair(output_estimate=estimated)
            noise = torch.ones(1, 2, 1, 1)
            x_t = noise.clone()
            scheduler = AnimaFlowMatchScheduler()
            scheduler.set_timesteps(200, torch.device("cpu"))
            with torch.no_grad():
                for i in range(200):
                    sigma = scheduler.sigmas[i]
                    denominator = (1 - sigma).square() + sigma.square()
                    native = torch.zeros(1, 3, 1, 1)
                    native[:, 0] = (2 * sigma - 1) / denominator * x_t[:, 0]
                    # The extra channel's MSE optimum after subtracting R eps.
                    native[:, 2] = -(1 - sigma) / denominator * x_t[:, 1]
                    prediction = pair.flow_velocity(native, convention="eps_minus_x0",
                        noise=noise, x_t=x_t, sigma=sigma)
                    x_t = scheduler.step(prediction, i, x_t)
            variances[estimated] = float(x_t[0, 1, 0, 0].square())
        assert .20 < variances[False] < .28
        assert abs(variances[True] - 1.) < .02
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("partition", [False, True])
@pytest.mark.parametrize("rewired", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_real_anima_output_and_global_input_depend_only_on_current_state(partition, rewired, training):
    from unittest.mock import patch
    with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
         patch.object(torch.cuda, "_lazy_init", return_value=None), \
         patch.object(torch._C, "_cuda_init", return_value=None):
        from core.models.anima.anima_models import Anima
        from core.models.anima.partition_global import AnimaPartitionGlobalAdapter
        from core.models.anima.vae_alignment import noise_kwargs
        from core.training.partition import PartitionBox
        torch.manual_seed(152)
        model = Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=6, out_channels=6,
            model_channels=24, num_blocks=3, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
            use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
        for p in model.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, std=.02)
        model.add_module("vae_latent_bridge", _estimated_pair(2, 4))
        if rewired:
            from core.models.anima.residual_unet import native_config, restore_topology
            from core.rewiring.spec import build_spec, OPERATORS
            restore_topology(model, build_spec("anima", [{"name": "main", "block_count": 3}],
                [dict(id="s", stream="main", parent=None, start_block=1, end_block=2,
                      down_factor=[2, 2], **OPERATORS)], native_config(model)))
        global_adapter = AnimaPartitionGlobalAdapter(6, 24, rank=4, summary_tokens=2)
        torch.nn.init.normal_(global_adapter.out.weight, std=.02)
        model.add_module("anima_partition_global_adapter", global_adapter)
        model.train(training)
        full = torch.randn(2, 4, 1, 16, 24)
        x_t = full[..., :8, :12] if partition else full
        sigma, text = torch.tensor([.2, .8]), torch.randn(2, 3, 12)
        globals_seen = []
        global_adapter.register_forward_pre_hook(lambda m, args: globals_seen.append(args[0].detach().clone()))
        kwargs = dict(partition_box=PartitionBox(0, 0, 4, 6), partition_full_latents=full) if partition else {}
        def forward(noise, full_noise):
            return model(x_t, sigma, text, padding_mask=torch.zeros(2, 1, *x_t.shape[-2:]),
                alignment_noise=noise, partition_full_noise=full_noise, **kwargs)
        result = forward(None, None)
        for _ in range(2):
            torch.testing.assert_close(forward(torch.randn_like(x_t), torch.randn_like(full)),
                result, rtol=0, atol=0)
        if partition:
            for seen in globals_seen[1:]:
                torch.testing.assert_close(seen, globals_seen[0], rtol=0, atol=0)
        assert noise_kwargs(model, None) == {}
        result.square().mean().backward()
        for bridge in (model.vae_latent_bridge.input, model.vae_latent_bridge.output):
            assert bridge.projection.weight.grad.abs().sum() > 0
        assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('channel_layout', ['legacy', 'target'])
def test_real_anima_partition_tile_uses_the_cropped_full_canvas_estimate(channel_layout):
    from unittest.mock import patch
    with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
         patch.object(torch.cuda, "_lazy_init", return_value=None), \
         patch.object(torch._C, "_cuda_init", return_value=None):
        from core.models.anima.anima_models import Anima
        from core.training.partition import PartitionBox
        torch.manual_seed(153)
        model = Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=6, out_channels=6,
            model_channels=24, num_blocks=2, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
            use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
        pair = _estimated_pair(2, 4)
        model.add_module("vae_latent_bridge", pair)
        if channel_layout == 'target':
            from core.models.anima.target_channel_io import fuse
            pair=fuse(model,pair)
        full = torch.randn(2, 4, 1, 16, 24)
        box, sigma = PartitionBox(2, 3, 6, 9), torch.tensor([.3, .9])
        crop = (..., slice(4, 12), slice(6, 18))
        expected = pair.noise_prior.estimate(full, sigma)[crop].squeeze(2)
        assert not torch.allclose(expected, pair.noise_prior.estimate(full[crop].squeeze(2), sigma))
        seen = []
        for name in (("estimate",) if channel_layout == 'target' else ("flow_state", "flow_velocity")):
            original = getattr(pair, name)
            def spy(*args, _original=original, **kw):
                result=_original(*args, **kw)
                seen.append(result if channel_layout == 'target' else kw["estimate"])
                return result
            setattr(pair, name, spy)
        x_t = full[crop]
        model(x_t, sigma, torch.randn(2, 3, 12), padding_mask=torch.zeros(2, 1, 8, 12),
              partition_box=box, partition_full_latents=full)
        assert len(seen) == 2
        for estimate in seen:
            torch.testing.assert_close(estimate, expected, rtol=0, atol=0)
