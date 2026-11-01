from copy import deepcopy

import pytest
import torch

from core.inference.sd_partition import SDPartitionUNet, generation_unet, validate_request


def tiny_models(dtype=torch.float32, *, xl=False):
    from diffusers import ControlNetModel, UNet2DConditionModel
    extra = dict(addition_embed_type="text_time", addition_time_embed_dim=4,
        projection_class_embeddings_input_dim=32) if xl else {}
    unet = UNet2DConditionModel(sample_size=16, in_channels=4, out_channels=4,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        block_out_channels=(8, 16), layers_per_block=1, cross_attention_dim=12,
        attention_head_dim=2, norm_num_groups=4, **extra).eval()
    control = ControlNetModel.from_unet(unet, conditioning_embedding_out_channels=(4, 8, 16, 16)).eval()
    for layer in [*control.controlnet_down_blocks, control.controlnet_mid_block, control.controlnet_cond_embedding.conv_out]:
        torch.nn.init.normal_(layer.weight, std=.05)
    return unet.to(dtype=dtype), control.to(dtype=dtype)


def settings(**extra):
    return dict(mode="manual", halo_tokens=2,
        layout=dict(axis="x", ratio=.5, first=None, second=None)) | extra


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("xl", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
def test_real_controlnet_unet_crops_share_coordinates_and_condition_both_cfg_rows(dtype, xl, batch):
    unet, control = tiny_models(dtype, xl=xl)
    x = torch.randn(batch, 4, 16, 24).to(dtype)
    image = torch.randn(1, 3, 128, 192).to(dtype)
    kwargs = dict(encoder_hidden_states=torch.randn(batch, 4, 12).to(dtype))
    if xl:
        kwargs["added_cond_kwargs"] = dict(text_embeds=torch.randn(batch, 8).to(dtype), time_ids=torch.ones(batch, 6))
    calls = []
    hook = control.register_forward_pre_hook(lambda m, args, kw: calls.append((args[0].clone(), kw["controlnet_cond"].clone())), with_kwargs=True)
    record = {}
    model = SDPartitionUNet(unet, settings(), record=record, pixel_stride=8)
    provider = model.conditioning(control, [image], [.7], [0.], [1.], index=0, total=2, shape=x.shape[-2:])
    try:
        state = torch.get_rng_state().clone()
        value = model(x, 500, **kwargs, down_block_additional_residuals=provider).sample
        assert torch.isfinite(value).all() and value.shape == x.shape and not value.requires_grad
        assert len(calls) == 2
        for (actual, condition), region in zip(calls, record["sd_partition_actual"]["regions"]):
            box = region["input"]
            expected = x[..., box["top"]:box["bottom"], box["left"]:box["right"]]
            assert torch.equal(actual, expected)
            expected_condition = image[...,box["top"]*8:box["bottom"]*8,box["left"]*8:box["right"]*8].expand(batch,-1,-1,-1)
            assert torch.equal(condition, expected_condition) and actual.shape[-1] < x.shape[-1]
        assert torch.equal(state, torch.get_rng_state())
        empty = model.conditioning(control, [torch.zeros_like(image)], [.7], [0.], [1.], index=0, total=2, shape=x.shape[-2:])
        without = model(x, 500, **kwargs, down_block_additional_residuals=empty).sample
        assert not torch.equal(value, without)
    finally:
        hook.remove()


def test_auto_replans_odd_and_even_canvases_and_clears_full_frame_receipts():
    unet, _ = tiny_models()
    records = {}
    model = SDPartitionUNet(unet, dict(mode="auto", max_target_tokens=128, halo_tokens=0), record=records)
    text = torch.randn(1, 3, 12)
    for height, width, split in [(8, 12, False), (16, 24, True), (17, 25, True), (8, 12, False)]:
        x = torch.randn(1, 4, height, width)
        value = model(x, 500, encoder_hidden_states=text).sample
        assert value.shape == x.shape and torch.isfinite(value).all()
        assert ("sd_partition_actual" in records) == split
        if split:
            assert records["sd_partition_actual"]["largest_input_tokens"] <= 128
        else:
            with torch.no_grad():
                assert torch.equal(value, unet(x, 500, encoder_hidden_states=text).sample)


def test_multiple_controls_windows_gate_and_off_identity():
    unet, control = tiny_models()
    other = deepcopy(control)
    x, text = torch.randn(1, 4, 16, 24), torch.randn(1, 3, 12)
    image = torch.randn(1, 3, 128, 192)
    model = SDPartitionUNet(unet, settings())
    assert generation_unet(unet, None) is None
    calls = []
    hook = other.register_forward_pre_hook(lambda *args: calls.append(True))
    try:
        control_set = model.conditioning([control, other], [image, image], [1., .5], [0., .5], [1., 1.], index=0, total=4, shape=x.shape[-2:])
        guided = model(x, 500, encoder_hidden_states=text, down_block_additional_residuals=control_set).sample
        assert not calls
        gated = model(x, 500, encoder_hidden_states=text, down_block_additional_residuals=control_set.with_gate(torch.zeros(1,1,128,192))).sample
        baseline = model(x, 500, encoder_hidden_states=text).sample
        torch.testing.assert_close(gated, baseline, rtol=0, atol=0)
        assert not torch.equal(guided, baseline)
        active = model.conditioning([control, other], [image, image], [1., .5], [0., .5], [1., 1.], index=3, total=4, shape=x.shape[-2:])
        model(x, 500, encoder_hidden_states=text, down_block_additional_residuals=active)
        assert len(calls) == 2
    finally:
        hook.remove()


def test_wrong_architecture_and_unvalidated_execution_modes_refuse_before_staging():
    from api.param_defaults import GENERATION_DEFAULTS
    from api.routes import GenerationParams, _parse_sd_partition
    from fastapi import HTTPException
    assert GenerationParams(prompt="synthetic").sd_partition == GENERATION_DEFAULTS["sd_partition"]
    for architecture in ("sd15", "sdxl"):
        validate_request(dict(sd_partition=settings()), architecture)
        assert _parse_sd_partition(settings(), arch=architecture)["mode"] == "manual"
    with pytest.raises(HTTPException):
        _parse_sd_partition(settings(), arch="anima")
    for flag in ("spectrum_enable", "fbcache_enable", "nag_enable", "use_torch_compile"):
        with pytest.raises(ValueError, match=flag):
            validate_request(dict(sd_partition=settings()) | {flag: True}, "sdxl")


@pytest.mark.parametrize("lllite",[False,True])
def test_unsupported_or_missing_controlnet_fails_partition_request_without_silent_fallback(monkeypatch,lllite):
    from types import SimpleNamespace
    from core.pipeline import DiffusionPipelineManager
    from core.extensions.controlnet_manager import controlnet_manager
    from api.error_handlers import ValidationError
    monkeypatch.setattr(controlnet_manager,"is_lllite_model",lambda _:lllite)
    calls=[]
    monkeypatch.setattr(controlnet_manager,"load_controlnet",lambda *a,**kw:calls.append(True))
    with pytest.raises(ValidationError,match="LLLite|Could not load"):
        DiffusionPipelineManager._apply_controlnets(SimpleNamespace(device="cpu"),SimpleNamespace(),
            [{"model_path":"synthetic"}],128,128,True,partitioned=True)
    assert bool(calls)==(not lllite)
