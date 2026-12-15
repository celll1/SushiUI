"""Lens negative attention routing on a tiny randomly initialised transformer (CPU, no weights)."""
import pytest
import torch

_saved_cuda = (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init)
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
try:
    from diffusers import FlowMatchEulerDiscreteScheduler
    from core.models.lens import lens_pipeline_ops as ops
    from core.models.lens.negative_attention import ATTRIBUTE, RoutedText, validate
    from core.models.lens.vendor.transformer import LensTransformer2DModel
    from core.inference.negative_attention import NegativeAttention, joint_routed_output
    from core.prompts.prompt_schedule import StepSchedule
finally:
    torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init = _saved_cuda

IMAGE_SHAPE = (1, 3, 4)
IMAGE_TOKENS = 12


@pytest.fixture(autouse=True)
def _no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: None)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda *a, **k: None)


def _model(seed=7):
    torch.manual_seed(seed)
    model = LensTransformer2DModel(
        patch_size=1, in_channels=8, out_channels=8, num_layers=3,
        attention_head_dim=8, num_attention_heads=2, enc_hidden_dim=12,
        axes_dims_rope=(2, 2, 4), multi_layer_encoder_feature=True, selected_layer_index=(0, 1),
    ).eval()
    with torch.no_grad():
        # Visible gates and modulation, so the routed text and image paths cannot pass vacuously.
        for block in model.transformer_blocks:
            for mod in (block.img_mod[1], block.txt_mod[1]):
                mod.weight.normal_(0, 0.5)
                mod.bias.normal_(0, 0.5)
    return model


def _text(length, seed):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(1, length, 12, generator=generator) for _ in range(2)]


def _inputs(seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, IMAGE_TOKENS, 8, generator=generator), torch.tensor([0.6])


POSITIVE = _text(6, 11)
POSITIVE_MASK = torch.tensor([[True, True, True, True, False, False]])
NEGATIVE = _text(4, 22)


@torch.no_grad()
def _forward(model, text, mask, routed=None):
    hidden, timestep = _inputs()
    def call():
        return model(hidden_states=hidden, encoder_hidden_states=text, encoder_hidden_states_mask=mask,
                     timestep=timestep, img_shapes=[IMAGE_SHAPE])
    if routed is None:
        return call()
    with routed.armed(model):
        return call()


def _first_block(model, text, mask, routed=None):
    captured = {}
    handle = model.transformer_blocks[0].register_forward_hook(
        lambda _module, _args, output: captured.setdefault("out", output))
    try:
        _forward(model, text, mask, routed)
    finally:
        handle.remove()
    return captured["out"]


def test_alpha_zero_routed_forward_equals_plain_positive_forward():
    model = _model()
    plain = _forward(model, POSITIVE, POSITIVE_MASK)
    routed = _forward(model, POSITIVE, POSITIVE_MASK, RoutedText(NEGATIVE, 0.0))
    torch.testing.assert_close(routed, plain, rtol=1e-5, atol=1e-5)
    assert ATTRIBUTE not in model.__dict__
    assert all(ATTRIBUTE not in block.attn.__dict__ for block in model.transformer_blocks)


def test_negative_equal_to_null_subtracts_nothing():
    torch.manual_seed(3)
    query, image_k, image_v = (torch.randn(1, IMAGE_TOKENS, 2, 8) for _ in range(3))
    text_k, text_v = torch.randn(1, 6, 2, 8), torch.randn(1, 6, 2, 8)
    # A context without keys is Lens's empty prompt.
    out = joint_routed_output(query, image_k, image_v, [(text_k, text_v, POSITIVE_MASK), None, None],
                              NegativeAttention(None, None, 2.0))
    keys = torch.cat((image_k, text_k[:, :4]), 1).transpose(1, 2)
    values = torch.cat((image_v, text_v[:, :4]), 1).transpose(1, 2)
    expected = torch.nn.functional.scaled_dot_product_attention(query.transpose(1, 2), keys, values).transpose(1, 2)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_negative_changes_the_output():
    model = _model()
    plain = _forward(model, POSITIVE, POSITIVE_MASK)
    first = _forward(model, POSITIVE, POSITIVE_MASK, RoutedText(NEGATIVE, 1.0))
    second = _forward(model, POSITIVE, POSITIVE_MASK, RoutedText(_text(3, 33), 1.0))
    assert (first - plain).abs().max() > 1e-3
    assert (first - second).abs().max() > 1e-3


def test_first_block_text_segments_equal_their_own_forwards():
    model = _model()
    routed = RoutedText(NEGATIVE, 1.0)
    packed_text, packed_image = _first_block(model, POSITIVE, POSITIVE_MASK, routed)
    positive_text, positive_image = _first_block(model, POSITIVE, POSITIVE_MASK)
    negative_text, _ = _first_block(model, NEGATIVE, torch.ones(1, 4, dtype=torch.bool))
    assert packed_text.shape[1] == 10
    torch.testing.assert_close(packed_text[:, :6], positive_text, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(packed_text[:, 6:], negative_text, rtol=1e-5, atol=1e-5)
    assert (packed_image - positive_image).abs().max() > 1e-3
    # The negative's own forward as a CFG row is right-padded; padding must not move its RoPE.
    padded = [torch.cat((feature, torch.zeros(1, 2, 12)), 1) for feature in NEGATIVE]
    padded_text, _ = _first_block(model, padded, torch.tensor([[True] * 4 + [False] * 2]))
    torch.testing.assert_close(packed_text[:, 6:], padded_text[:, :4], rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_image_queries_equal_subtraction_of_three_full_attentions():
    model = _model()
    alpha = 1.5
    attention = model.transformer_blocks[0].attn
    generator = torch.Generator().manual_seed(5)
    hidden = torch.randn(1, IMAGE_TOKENS, 16, generator=generator)
    text = torch.randn(1, 10, 16, generator=generator)
    captured = []
    handle = attention.to_out[0].register_forward_hook(lambda _m, args, _out: captured.append(args[0]))

    def image_attention(text_part, mask):
        rope = model.pos_embed([IMAGE_SHAPE], [text_part.shape[1]], device=hidden.device)
        attention(hidden_states=hidden, encoder_hidden_states=text_part, image_rotary_emb=rope,
                  attention_mask=model._build_joint_attention_mask(mask, IMAGE_TOKENS))
        return captured.pop()

    try:
        z_pos = image_attention(text[:, :6], POSITIVE_MASK)
        z_neg = image_attention(text[:, 6:], torch.ones(1, 4, dtype=torch.bool))
        # Lens's empty prompt: zero features with every text key masked.
        z_null = image_attention(torch.zeros(1, 6, 16), torch.zeros(1, 6, dtype=torch.bool))
        routed = RoutedText(NEGATIVE, alpha)
        routed.lengths, routed.positive_valid = (6, 4), POSITIVE_MASK
        image_freqs, text_freqs = model.pos_embed([IMAGE_SHAPE], [6], device=hidden.device)
        attention._negative_attention = routed
        attention(hidden_states=hidden, encoder_hidden_states=text,
                  image_rotary_emb=(image_freqs, torch.cat((text_freqs[:6], text_freqs[:4]))))
        z_routed = captured.pop()
    finally:
        handle.remove()
        attention.__dict__.pop(ATTRIBUTE, None)
    expected = NegativeAttention(None, None, alpha).subtract(z_pos, z_neg, z_null)
    assert (expected - z_pos).abs().max() > 1e-3
    torch.testing.assert_close(z_routed, expected, rtol=1e-5, atol=1e-5)


def test_negpip_weights_pack_positive_row_then_negative():
    routed = RoutedText(NEGATIVE, 1.0, negative_weights=torch.tensor([-1., 2., 1., 1.]))
    routed.lengths = (6, 4)
    weights = routed.text_weights(torch.tensor([[3.] * 5, [7.] * 5]))
    assert weights.tolist() == [[3.] * 5 + [1.] + [-1., 2., 1., 1.]]
    plain = RoutedText(NEGATIVE, 1.0)
    plain.lengths = (6, 4)
    assert plain.text_weights(torch.tensor([[3.] * 6, [7.] * 6])).tolist() == [[3.] * 6 + [1.] * 4]


def test_negpip_composes_with_the_negative_own_forward():
    from core.inference.negpip_lens import install_negpip, restore_negpip
    model = _model()
    negative_weights = torch.tensor([-1., 2., 1., 0.5])
    modules = install_negpip(model, torch.tensor([[1., -2., 1., 1., 1., 1.], [1.] * 6]))
    try:
        packed_text, _ = _first_block(model, POSITIVE, POSITIVE_MASK, RoutedText(NEGATIVE, 1.0, negative_weights))
        positive_text, _ = _first_block(model, POSITIVE, POSITIVE_MASK)
        for module in modules:
            module._negpip_weights = negative_weights[None]
        negative_text, _ = _first_block(model, NEGATIVE, torch.ones(1, 4, dtype=torch.bool))
    finally:
        restore_negpip(modules)
    torch.testing.assert_close(packed_text[:, :6], positive_text, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(packed_text[:, 6:], negative_text, rtol=1e-5, atol=1e-5)


def _cfg_conditioning(positive, positive_mask, negative):
    features = [torch.cat((feature, torch.zeros_like(feature))) for feature in positive]
    mask = torch.cat((positive_mask, torch.zeros_like(positive_mask)))
    return features, mask, None, None, negative


def _run_loop(model, negative_attention, schedule=None, spectrum_params=None):
    calls = []

    def record(module, _args, kwargs):
        calls.append(dict(batch=kwargs["hidden_states"].shape[0],
                          text=kwargs["encoder_hidden_states_mask"].sum(-1).tolist(),
                          routed=module.__dict__.get(ATTRIBUTE),
                          fbcache=getattr(module, "_fbcache", None)))

    handle = model.register_forward_pre_hook(record, with_kwargs=True)
    features, mask, *_ = _cfg_conditioning(POSITIVE, POSITIVE_MASK, None)
    try:
        latents = ops.denoise_loop(
            transformer=model, scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
            latents=_inputs()[0], encoder_features=features, encoder_mask=mask, guidance_scale=3.0,
            num_inference_steps=4, latent_h=3, latent_w=4, spectrum_params=spectrum_params,
            conditioning_schedule=schedule, negative_attention=negative_attention)
    finally:
        handle.remove()
    return latents, calls


def test_sampling_routes_only_positive_forwards_and_splits_cfg_pairs():
    model = _model()
    fbcache = dict(fbcache_enable=True, fbcache_threshold=0.5, fbcache_warmup_steps=0)
    plain, plain_calls = _run_loop(model, None, spectrum_params=fbcache)
    assert [call["batch"] for call in plain_calls] == [2] * 4
    assert all(call["routed"] is None for call in plain_calls)

    routed, calls = _run_loop(model, dict(alpha=1.0, negative=NEGATIVE), spectrum_params=fbcache)
    assert len(calls) == 8
    for uncond, cond in zip(calls[::2], calls[1::2]):
        assert (uncond["batch"], uncond["text"], uncond["routed"]) == (1, [0], None)
        assert (cond["batch"], cond["text"]) == (1, [4]) and cond["routed"] is not None
        assert uncond["fbcache"] is not None and cond["fbcache"] is not None
        assert uncond["fbcache"] is not cond["fbcache"]
    assert (routed - plain).abs().max() > 1e-4
    assert ATTRIBUTE not in model.__dict__ and model._fbcache is None

    zero, _ = _run_loop(model, dict(alpha=0.0, negative=NEGATIVE))
    reference, _ = _run_loop(model, None)
    torch.testing.assert_close(zero, reference, rtol=1e-4, atol=1e-4)


def test_scheduled_negative_rebuilds_or_drops_routing():
    model = _model()
    first = _cfg_conditioning(POSITIVE, POSITIVE_MASK, NEGATIVE)
    last = _cfg_conditioning(POSITIVE, POSITIVE_MASK, None)
    _, calls = _run_loop(model, dict(alpha=1.0, negative=NEGATIVE), schedule=StepSchedule((2, 4), (first, last)))
    assert [call["batch"] for call in calls] == [1, 1, 1, 1, 2, 2]
    assert [call["routed"] is not None for call in calls] == [False, True, False, True, False, False]


def test_runtime_guards_refuse_inexact_compositions():
    model = _model()
    for kwargs, message in ((dict(nag=True, style=False), "NAG"), (dict(nag=False, style=True), "style")):
        with pytest.raises(ValueError, match=message):
            validate(model, **kwargs)
    model._residual_unet_spec = {"streams": []}
    with pytest.raises(ValueError, match="residual U-Net"):
        with RoutedText(NEGATIVE, 1.0).armed(model):
            pass
    del model._residual_unet_spec
    routed = RoutedText(NEGATIVE, 1.0)
    hidden, timestep = _inputs()
    with routed.armed(model), pytest.raises(ValueError, match="inference-only"):
        model(hidden_states=hidden, encoder_hidden_states=POSITIVE, encoder_hidden_states_mask=POSITIVE_MASK,
              timestep=timestep, img_shapes=[IMAGE_SHAPE])
    with torch.no_grad(), routed.armed(model.train()):
        model(hidden_states=hidden, encoder_hidden_states=POSITIVE, encoder_hidden_states_mask=POSITIVE_MASK,
              timestep=timestep, img_shapes=[IMAGE_SHAPE])
    model.eval()
    with pytest.raises(ValueError, match="NAG"):
        ops._lens_routed_text(model, dict(alpha=1.0), NEGATIVE, None, None, nag=True, style=False)


def _manager(transformer=None):
    from core.pipeline_backends.lens import LensMixin
    manager = LensMixin()
    manager.lens_components = {"transformer": transformer if transformer is not None else torch.nn.Linear(1, 1)}
    return manager


def _params(**extra):
    return dict(negative_attention_routing=True, negative_attention_scale=2.0, negative_prompt="hat", **extra)


def test_backend_preflight_refuses_and_resolves_alpha():
    from api.error_handlers import ValidationError
    manager = _manager()
    assert manager._lens_negative_attention_preflight(_params()) == 1.0
    assert manager._lens_negative_attention_preflight(dict(_params(), negative_attention_scale=0.0)) is None
    assert manager._lens_negative_attention_preflight(dict(_params(), negative_prompt="  ")) is None
    assert manager._lens_negative_attention_preflight(dict(_params(), negative_attention_routing=False)) is None
    for extra, message in ((dict(nag_enable=True, nag_scale=3.0), "NAG"),
                           (dict(style_transfer={"image": object()}), "style transfer"),
                           (dict(dit_rewiring_actual={"spec": {}}), "residual U-Net")):
        with pytest.raises(ValidationError, match=message):
            manager._lens_negative_attention_preflight(_params(**extra))
    assert manager._lens_negative_attention_preflight(_params(nag_enable=True, nag_scale=1.0)) == 1.0
    topology = torch.nn.Linear(1, 1)
    topology._residual_unet_spec = {}
    with pytest.raises(ValidationError, match="residual U-Net"):
        _manager(topology)._lens_negative_attention_preflight(_params())
    with pytest.raises(ValidationError):
        manager._lens_negative_attention_preflight(dict(_params(), negative_attention_scale=-1.0))
    with pytest.raises(ValidationError):
        manager._lens_negative_attention_preflight(dict(_params(), negative_attention_routing="yes"))


def test_encoding_moves_the_negative_out_of_cfg(monkeypatch):
    from core.inference.prompt_embedding_cache import generation_prompt_cache
    from core.pipeline_backends import lens as backend

    generation_prompt_cache.clear()
    manager = _manager()
    manager.lens_components.update(text_encoder=torch.nn.Linear(1, 1), tokenizer=object())
    manager._lens_move = lambda name, _device, *_args: manager.lens_components[name]
    manager._lens_release_text_encoder = lambda: None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = []
    monkeypatch.setattr(ops, "encode_prompt", lambda _te, _tok, prompt, negative, **kwargs:
                        seen.append(("cfg", prompt, negative)) or ([torch.ones(2, 3, 12)], torch.ones(2, 3, dtype=torch.bool)))
    monkeypatch.setattr(ops, "encode_routed_negative", lambda _te, _tok, negative, **kwargs:
                        seen.append(("routed", negative)) or [torch.ones(1, 2, 12)])
    args = ("positive", "(hat:-1)", "cpu", "cpu", torch.float32, 32, "model", False, None)
    result = manager._lens_encode_conditioning(_params(), *args)
    assert seen == [("cfg", "positive", ""), ("routed", "(hat:-1)")]
    assert result[4][0].shape == (1, 2, 12)
    assert result[3]["negative_prompt"] == "" and result[3]["routed_negative_prompt"] == "(hat:-1)"
    seen.clear()
    plain = manager._lens_encode_conditioning(dict(_params(), negative_attention_routing=False), *args)
    assert seen == [("cfg", "positive", "(hat:-1)")] and plain[4] is None
    seen.clear()
    manager._lens_encode_conditioning(dict(_params(), negative_attention_scale=0.0), *args)
    assert seen == [("cfg", "positive", "")]
    assert backend.LensMixin._lens_negpip_params("a", "", "", 8, None) is None
