"""negative_attention_routing on Krea 2: packed single-stream forward, sampling loop, encoding and refusals."""
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from api.param_defaults import GENERATION_DEFAULTS


GPU = os.environ.get("SUSHI_NEGATIVE_ATTENTION_GPU") == "1"


@pytest.fixture(autouse=True)
def no_cuda(request):
    if request.node.get_closest_marker("cuda"):
        yield
        return
    with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
         patch.object(torch.cuda, "_lazy_init", return_value=None), \
         patch.object(torch._C, "_cuda_init", return_value=None):
        yield


def _tiny(layers=2, dtype=torch.float32, head_dim=12):
    from core.models.krea2.vendor.transformer import Krea2Transformer2DModel
    torch.manual_seed(41)
    axes = (4, (head_dim - 4) // 2, (head_dim - 4) // 2)
    model = Krea2Transformer2DModel(
        in_channels=4, num_layers=layers, attention_head_dim=head_dim, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=32, timestep_embed_dim=8, text_hidden_dim=12, num_text_layers=2,
        text_num_attention_heads=2, text_num_key_value_heads=1, text_intermediate_size=16,
        num_layerwise_text_blocks=1, num_refiner_text_blocks=1, axes_dims_rope=axes).eval()
    with torch.no_grad():
        # Zero-initialized gates/modulation tables would make identity checks vacuous.
        for name, parameter in model.named_parameters():
            parameter.normal_(0, 0.5 if "scale_shift_table" in name else 0.3)
    return model.to(dtype)


def _text(length, valid, scale=1.0, dtype=torch.float32):
    """Krea layout: prompt tokens, padding, then the always-valid template suffix."""
    mask = torch.zeros(1, length, dtype=torch.bool)
    mask[0, :valid - 2] = True
    mask[0, -2:] = True
    return (torch.randn(1, length, 2, 12) * scale).to(dtype), mask


def _inputs(dtype=torch.float32, device="cpu"):
    from core.models.krea2.krea2_pipeline_ops import prepare_position_ids
    torch.manual_seed(7)
    image = torch.randn(1, 16, 4).to(device, dtype)
    texts = [tuple(value.to(device) for value in text)
             for text in (_text(9, 6, dtype=dtype), _text(12, 4, 3.0, dtype), _text(5, 2, dtype=dtype))]
    return image, *texts, lambda text: prepare_position_ids(text[0].shape[1], 4, 4, device)


def _run(model, image, text, positions, routed=None, sigma=0.6):
    timestep = torch.tensor([sigma], dtype=image.dtype)
    with torch.no_grad():
        if routed is None:
            return model(image, text[0], timestep, positions(text), text[1], return_dict=False)[0]
        with routed.armed(model):
            return model(image, text[0], timestep, positions(text), text[1], return_dict=False)[0]


def _routed(negative, null, alpha):
    from core.models.krea2.negative_attention import RoutedText
    return RoutedText(*negative, *null, alpha)


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 2e-5), (torch.bfloat16, 3e-2)])
def test_routed_forward_identities(dtype, tolerance):
    model = _tiny(dtype=dtype)
    image, positive, negative, null, positions = _inputs(dtype)
    plain = _run(model, image, positive, positions)
    unscaled = _run(model, image, positive, positions, _routed(negative, null, 0.0))
    identity = _run(model, image, positive, positions, _routed(null, null, 1.0))
    moved = _run(model, image, positive, positions, _routed(negative, null, 1.0))
    torch.testing.assert_close(unscaled, plain, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(identity, plain, atol=tolerance, rtol=tolerance)
    assert (moved.float() - plain.float()).abs().max() > 20 * tolerance
    assert getattr(model, "_krea2_negative_attention", None) is None
    assert all(block.attn._negative_attention is None for block in model.transformer_blocks)


def test_first_layer_text_segments_match_their_own_forwards():
    model = _tiny(layers=1)
    image, positive, negative, null, positions = _inputs()
    captured = []
    model.transformer_blocks[0].register_forward_hook(lambda _module, _args, output: captured.append(output))
    routed = _routed(negative, null, 0.7)
    _run(model, image, positive, positions, routed)
    for text in (positive, negative, null):
        _run(model, image, text, positions)
    packed, *own = captured
    assert [e - s for s, e in routed.segments] == [int(text[1].sum()) for text in (positive, negative, null)]
    for (start, end), text, output in zip(routed.segments, (positive, negative, null), own):
        valid = text[1][0].nonzero().squeeze(-1)
        torch.testing.assert_close(packed[:, start:end], output[:, valid], atol=1e-4, rtol=1e-4)
    plain_image = own[0][:, positive[0].shape[1]:]
    assert not torch.allclose(packed[:, routed.segments[-1][1]:], plain_image, atol=1e-4)

    zero = _routed(negative, null, 0.0)
    captured.clear()
    _run(model, image, positive, positions, zero)
    torch.testing.assert_close(captured[0][:, zero.segments[-1][1]:], plain_image, atol=1e-4, rtol=1e-4)


def test_style_reference_keys_are_image_keys():
    from core.inference.reference_style import StyleContext, StyleTransferConfig
    model = _tiny()
    image, positive, negative, null, positions = _inputs()
    config = StyleTransferConfig(block_range=(0, 1), adain_strength=0.5)
    config.axes_dims = (4, 4, 4)
    capture = StyleContext(mode="capture", config=config)
    model._style_ctx = capture
    _run(model, torch.randn(1, 16, 4), positive, positions)

    def styled(routed):
        model._style_ctx = StyleContext(mode="inject", config=config, store=capture.store, progress=0.3)
        try:
            return _run(model, image, positive, positions, routed)
        finally:
            model._style_ctx = None

    plain = styled(None)
    assert not torch.allclose(plain, _run(model, image, positive, positions), atol=1e-4)
    torch.testing.assert_close(styled(_routed(negative, null, 0.0)), plain, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(styled(_routed(null, null, 1.0)), plain, atol=2e-5, rtol=2e-5)
    assert not torch.allclose(styled(_routed(negative, null, 1.0)), plain, atol=1e-4)


@pytest.mark.parametrize("guidance", [0.0, 2.0])
def test_sampling_loop_routes_positive_forwards_only(guidance):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from core.inference.reference_style import StyleTransferConfig
    from core.models.krea2.krea2_pipeline_ops import denoise_loop
    model = _tiny()
    _, positive, negative, null, _ = _inputs()
    config = StyleTransferConfig(block_range=(0, 1), style_guidance_scale=1.5)
    config.axes_dims = (4, 4, 4)
    routed = _routed(negative, null, 0.5)
    seen = []
    original = model.forward

    def spy(*args, **kwargs):
        style = getattr(model, "_style_ctx", None)
        seen.append((kwargs["encoder_hidden_states"] is positive[0], style is not None and style.mode == "capture",
                     getattr(model, "_krea2_negative_attention", None) is routed))
        return original(*args, **kwargs)

    model.forward = spy
    latents = denoise_loop(
        model, FlowMatchEulerDiscreteScheduler(), torch.randn(1, 16, 4), *positive,
        *(null if guidance else (None, None)), guidance, 2, 4, 4, 2, False, "cpu",
        style_cfg=config, style_ref_x0=torch.randn(1, 16, 4), style_eps_ref=torch.randn(1, 16, 4),
        negative_attention=routed)
    assert torch.isfinite(latents).all()
    assert all(is_routed == (is_positive and not is_capture) for is_positive, is_capture, is_routed in seen)
    # Per step: capture, styled cond, CFG uncond, then the style-guidance cond without style.
    assert len(seen) == 2 * (4 if guidance else 2)
    assert sum(routed_ for *_, routed_ in seen) == 2 * (2 if guidance else 1)
    assert getattr(model, "_krea2_negative_attention", None) is None
    assert all(block.attn._negative_attention is None for block in model.transformer_blocks)


def test_runtime_refusals():
    model = _tiny()
    image, positive, negative, null, positions = _inputs()
    routed = _routed(negative, null, 0.5)
    timestep = torch.tensor([0.5])
    with routed.armed(model), pytest.raises(ValueError, match="inference-only"):
        model(image, positive[0], timestep, positions(positive), positive[1])
    model.train()
    with torch.no_grad(), routed.armed(model), pytest.raises(ValueError, match="inference-only"):
        model(image, positive[0], timestep, positions(positive), positive[1])
    model.eval()
    for name, value in (("_residual_unet_spec", {"spec": 1}), ("_block_operators", [{"block": 0}])):
        setattr(model, name, value)
        try:
            with pytest.raises(ValueError, match="cannot be combined"):
                _run(model, image, positive, positions, routed)
        finally:
            delattr(model, name)
    batch = (positive[0].expand(2, -1, -1, -1), torch.stack((positive[1][0], ~positive[1][0])))
    with pytest.raises(ValueError, match="whole batch"):
        _run(model, image.expand(2, -1, -1), batch, positions, routed)


class _Backend:
    def __init__(self):
        from core.pipeline_backends.krea2 import Krea2Mixin
        self.mixin = type("Harness", (Krea2Mixin,), {})()
        self.mixin.krea2_components = dict(
            vae_scale_factor=8, patch_size=2, is_distilled=False, text_encoder=_Encoder(), tokenizer=None,
            text_encoder_select_layers=[1, 2], transformer=SimpleNamespace(config={"in_channels": 64}))


class _Encoder:
    pass


def test_backend_params_move_the_negative_out_of_cfg():
    harness = _Backend().mixin
    base = dict(prompt="fox", negative_prompt="hat", cfg_scale=4.5)
    off = harness._krea2_common_params(base, 64, 64)
    assert off["negative_prompt"] == "hat" and off["routed_negative_prompt"] is None
    on = harness._krea2_common_params(base | dict(negative_attention_routing=True, negative_attention_scale=1.5), 64, 64)
    assert on["negative_prompt"] == "" and on["routed_negative_prompt"] == "hat"
    assert on["negative_attention_alpha"] == 0.75
    default_scale = harness._krea2_common_params(base | dict(negative_attention_routing=True), 64, 64)
    assert default_scale["negative_attention_alpha"] == 0.5 * GENERATION_DEFAULTS["negative_attention_scale"]
    dropped = harness._krea2_common_params(base | dict(negative_attention_routing=True, negative_attention_scale=0), 64, 64)
    assert dropped["negative_prompt"] == "" and dropped["routed_negative_prompt"] is None


@pytest.mark.parametrize("cfg_scale", [1.0, 4.5])
def test_backend_encodes_routed_negative_and_null(cfg_scale):
    from core.inference.prompt_embedding_cache import generation_prompt_cache
    harness = _Backend().mixin
    cfg = harness._krea2_common_params(dict(prompt="fox", negative_prompt="hat", cfg_scale=cfg_scale,
                                            negative_attention_routing=True), 64, 64)
    calls = []

    def encode(_te, _tok, prompt, *_args):
        calls.append(prompt)
        return torch.full((1, 3, 2, 12), float(len(calls))), torch.ones(1, 3, dtype=torch.bool)

    generation_prompt_cache.clear()
    with patch("core.models.krea2.krea2_pipeline_ops.encode_prompt", encode), \
         patch.object(torch.cuda, "is_available", return_value=False):
        _, _, cfg_negative, cfg_mask, routed = harness._krea2_encode("fox", cfg["negative_prompt"], cfg, "cpu",
                                                                     torch.float32)
    generation_prompt_cache.clear()
    if cfg_scale > 1:
        assert calls == ["fox", "", "hat"] and routed[2] is cfg_negative and routed[3] is cfg_mask
    else:
        assert calls == ["fox", "hat", ""] and cfg_negative is None
    assert routed[0][0, 0, 0, 0] == calls.index("hat") + 1


def test_backend_refuses_unsupported_topologies():
    from api.error_handlers import ValidationError
    from core.pipeline_backends.krea2 import Krea2Mixin
    model = _tiny()
    _, _, negative, null, _ = _inputs()
    cfg = dict(negative_attention_alpha=0.5)
    assert Krea2Mixin._krea2_negative_attention(cfg, None, model) is None
    assert Krea2Mixin._krea2_negative_attention(cfg, (*negative, *null), model).routing.alpha == 0.5
    for name, value in (("_residual_unet_spec", {"spec": 1}), ("_block_operators", [{"block": 0}])):
        setattr(model, name, value)
        try:
            with pytest.raises(ValidationError, match="cannot be combined"):
                Krea2Mixin._krea2_negative_attention(cfg, (*negative, *null), model)
        finally:
            delattr(model, name)


@pytest.mark.cuda
@pytest.mark.skipif(not GPU, reason="set SUSHI_NEGATIVE_ATTENTION_GPU=1 to run the CUDA bf16 check")
def test_cuda_bf16_routed_forward_identities():
    # head_dim 16 reaches the CUDA log-sum-exp kernels and the fused merge.
    model = _tiny(dtype=torch.bfloat16, head_dim=16).cuda()
    image, positive, negative, null, positions = _inputs(torch.bfloat16, "cuda")
    plain = _run(model, image, positive, positions)
    torch.testing.assert_close(_run(model, image, positive, positions, _routed(negative, null, 0.0)), plain,
                               atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(_run(model, image, positive, positions, _routed(null, null, 1.0)), plain,
                               atol=3e-2, rtol=3e-2)
