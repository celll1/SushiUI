"""Z-Image negative attention routing on tiny random transformers (CPU, GQA 4:2)."""
import os
from types import SimpleNamespace

import pytest
import torch

_saved_cuda = (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init)
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
try:
    from diffusers import FlowMatchEulerDiscreteScheduler
    from api.error_handlers import ValidationError
    from core.inference.negative_attention import null_centered_subtract
    from core.models.zimage_negative_attention import ATTRIBUTE, RoutedCaptions
    from core.pipeline_backends.zimage import ZImageMixin
    from core.prompts.prompt_schedule import StepSchedule
finally:
    torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init = _saved_cuda

TIME = torch.tensor([.6])


@pytest.fixture(autouse=True)
def _no_cuda(request, monkeypatch):
    if request.node.name.startswith("test_cuda_"):
        return
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: None)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda *a, **k: None)


def _tiny(n_layers=2, refiners=2):
    from core.models.zimage_transformer import ZImageTransformer2DModel
    torch.manual_seed(0)
    model = ZImageTransformer2DModel(in_channels=4, dim=48, n_layers=n_layers, n_refiner_layers=refiners,
                                     n_heads=4, n_kv_heads=2, cap_feat_dim=16, axes_dims=[4, 4, 4],
                                     axes_lens=[512, 64, 64]).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0, .1)
    return model


def _captions():
    torch.manual_seed(3)
    # Padded lengths 64 / 96 / 32: the negative and empty captions sit at frame shifts -32 and +32.
    return torch.randn(40, 16), torch.randn(70, 16) * 2, torch.randn(5, 16)


def _image(padded):
    torch.manual_seed(4)
    # 6x5 = 30 tokens carry two image pad tokens; 8x8 = 64 carry none.
    return torch.randn(4, 1, 12, 10) if padded else torch.randn(4, 1, 16, 16)


def _run(model, image, text, routed=None):
    time = TIME.to(image.device)
    with torch.no_grad():
        if routed is None:
            return model([image], time, [text])[0][0]
        with routed.armed(model):
            return model([image], time, [text])[0][0]


@pytest.mark.parametrize("padded", [False, True])
def test_identities_and_effect(padded):
    model = _tiny()
    positive, negative, empty = _captions()
    image = _image(padded)
    plain = _run(model, image, positive)
    torch.testing.assert_close(_run(model, image, positive, RoutedCaptions([negative], [empty], 0.)), plain,
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(_run(model, image, positive, RoutedCaptions([empty], [empty], 1.)), plain,
                               atol=1e-5, rtol=1e-5)
    assert not torch.allclose(_run(model, image, positive, RoutedCaptions([negative], [empty], 1.)), plain, atol=1e-3)
    assert getattr(model, ATTRIBUTE, None) is None
    assert all(layer.attention._negative_attention is None for layer in model.layers)


def _layer_output(model, image, text, routed=None):
    captured = []
    handle = model.layers[0].register_forward_hook(lambda _m, _a, output: captured.append(output))
    try:
        _run(model, image, text, routed)
    finally:
        handle.remove()
    return captured[0]


@pytest.mark.parametrize("padded", [False, True])
def test_first_layer_caption_segments_match_their_own_forward(padded):
    model = _tiny(n_layers=1)
    if padded:
        # The noise refiner sees image pad tokens at caption-dependent distances.
        model.noise_refiner = torch.nn.ModuleList()
    positive, negative, empty = _captions()
    image = _image(padded)
    weights = torch.ones(70)
    weights[3:9], weights[20:24] = -1., .5
    routed = RoutedCaptions([negative], [empty], 1., negative_weights=[weights])
    packed = _layer_output(model, image, positive, routed)
    row = routed.rows[0]
    for (start, end), text, rows in zip(row.texts, (positive, negative, empty), (None, [weights], None)):
        model._negpip_request = None if rows is None else {"weight_rows": rows}
        try:
            own = _layer_output(model, image, text)
        finally:
            model._negpip_request = None
        torch.testing.assert_close(packed[:, start:end], own[:, row.image_end:row.image_end + end - start],
                                   atol=1e-5, rtol=1e-5)


def test_image_queries_read_each_caption_at_its_own_distance():
    model = _tiny(n_layers=1)
    attention = model.layers[0].attention
    with torch.no_grad():
        attention.to_out[0].weight.copy_(torch.eye(48))
    positive, negative, empty = _captions()
    routed = RoutedCaptions([negative], [empty], .7)
    captured = []
    handle = attention.register_forward_hook(
        lambda _m, args, kwargs, output: captured.append((args[0], output)), with_kwargs=True)
    try:
        _run(model, _image(True), positive, routed)
    finally:
        handle.remove()
    hidden, routed_out = captured[0]
    row = routed.rows[0]
    real, end = row.real, row.image_end
    length = row.texts[0][1] - row.texts[0][0]
    assert (real, end) == (30, 32)

    def ids(image_frame, pad_frame, text_frame, count):
        grid = model.create_coordinate_grid((1, 6, 5), start=(image_frame, 0, 0)).flatten(0, 2).long()
        pad = torch.tensor([[pad_frame, 0, 0]]).repeat(end - real, 1)
        frames = torch.arange(text_frame, text_frame + count)
        return torch.cat([grid, pad, torch.stack([frames, 0 * frames, 0 * frames], -1)])

    offset, z = 64, []
    with torch.no_grad():
        for start, stop in row.texts:
            count = stop - start
            context = torch.cat([hidden[:, :end], hidden[:, start:stop]], 1)
            # Real image queries: the whole own-forward layout moved by one frame offset.
            real_out = attention(context, freqs_cis=model.rope_embedder(
                ids(length + 1 + offset, offset, length - count + 1 + offset, count))[None])
            pad_out = attention(context, freqs_cis=model.rope_embedder(ids(length + 1, 0, 1, count))[None])
            z.append(torch.cat([real_out[:, :real], pad_out[:, real:end]], 1))
    torch.testing.assert_close(routed_out[:, :end], null_centered_subtract(*z, .7), atol=1e-5, rtol=1e-5)


def test_negpip_weights_extend_over_the_negative_caption():
    weights = torch.tensor([-1., 2.])
    routed = RoutedCaptions([torch.zeros(2, 16)], [torch.zeros(1, 16)], 1., negative_weights=[weights])
    request = routed.negpip_request({"weight_rows": [torch.tensor([.5])]}, [32])
    assert torch.equal(request["weight_rows"][0], torch.cat([torch.tensor([.5]), torch.ones(31), weights]))
    assert routed.negpip_request(None, [32])["weight_rows"][0][:32].eq(1).all()
    assert RoutedCaptions([torch.zeros(2, 16)], [torch.zeros(1, 16)], 1.).negpip_request(None, [32]) is None


def _owner():
    owner = ZImageMixin()
    owner.device = "cpu"
    owner.cancel_requested = False
    owner.zimage_components = {"vae": SimpleNamespace(spatial_scale_factor=8)}
    return owner


def _loop(owner, model, schedule, cfg=2., **kwargs):
    return owner._zimage_denoising_loop(
        model, FlowMatchEulerDiscreteScheduler(), schedule.values[0][0], schedule.values[0][1], 64, 64, 4, cfg,
        cfg != 1., torch.Generator().manual_seed(1), None, None, conditioning_schedule=schedule, **kwargs)


def test_sampling_routes_positive_forwards_only_and_splits_cfg_pairs():
    model = _tiny()
    positive, negative, empty = _captions()
    seen = []
    original = model.forward

    def spy(x, t, captions, **kwargs):
        seen.append((len(x), getattr(model, ATTRIBUTE, None) is not None, torch.equal(captions[0], positive)))
        return original(x, t, captions, **kwargs)

    model.forward = spy
    first = ([positive], [empty], True, None, None, ([negative], [empty], None))
    last = ([positive], [empty], True, None, None, None)
    _loop(_owner(), model, StepSchedule((2, 4), (first, last)), nag_params={})
    # CFG pairs run as one plain forward and one positive forward; segment two is unrouted.
    assert seen == [(1, True, True), (1, False, False)] * 2 + [(1, False, True), (1, False, False)] * 2
    seen.clear()
    _loop(_owner(), model, StepSchedule((4,), (first,)), cfg=1., nag_params={})
    assert seen == [(1, True, True)] * 4
    assert getattr(model, ATTRIBUTE, None) is None
    assert all(layer.attention._negative_attention is None for layer in model.layers)


def test_sampling_with_zero_alpha_matches_batched_cfg():
    model = _tiny()
    positive, negative, empty = _captions()
    plain = ([positive], [empty], True, None, None)
    routed = plain + (([negative], [empty], None),)
    expected = _loop(_owner(), model, StepSchedule((4,), (plain,)), nag_params={})
    actual = _loop(_owner(), model, StepSchedule((4,), (routed,)),
                   nag_params={"negative_attention_routing": True, "negative_attention_scale": 0.})
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_encoding_moves_the_negative_out_of_cfg(monkeypatch):
    import core.vram_optimization as vram
    from core.inference.prompt_embedding_cache import generation_prompt_cache
    monkeypatch.setattr(vram, "move_zimage_text_encoder_to_gpu", lambda module, *_a, **_k: module)
    monkeypatch.setattr(vram, "move_zimage_text_encoder_to_cpu", lambda module: None)
    owner = _owner()
    owner.zimage_components = {"text_encoder": torch.nn.Linear(1, 1)}
    calls = []

    def encode_single(_encoder, _tokenizer, prompts, *_args, **_kwargs):
        calls.append(prompts)
        return [torch.randn(len(prompts[0]) + 1, 4) for _ in prompts]

    owner._zimage_encode_single = encode_single
    tokenizer = SimpleNamespace()

    def encode(cfg, **params):
        generation_prompt_cache.clear()
        calls.clear()
        return owner._zimage_encode_conditioning(owner.zimage_components["text_encoder"], tokenizer,
                                                 params, "fox", "hat", cfg, 32, None, "model", False)

    off = encode(3.)
    assert calls == [["fox"], ["hat"]] and off[4] is None
    on = encode(3., negative_attention_routing=True)
    assert calls == [["fox"], [""], ["hat"]] and on[4][1] is on[1]
    no_cfg = encode(1., negative_attention_routing=True)
    assert calls == [["fox"], ["hat"], [""]] and no_cfg[1] == []
    zero = encode(3., negative_attention_routing=True, negative_attention_scale=0.)
    assert calls == [["fox"], [""]] and zero[4] is None


def test_schedule_carries_routed_captions_and_their_negpip_weights():
    owner = _owner()
    routed_rows = ([torch.ones(3, 4)], [torch.zeros(2, 4)])
    owner._zimage_encode_conditioning = lambda *_args: (
        [torch.ones(5, 4)], [torch.zeros(2, 4)], True, None, routed_rows, "encoder", False)
    seen = []

    def negpip_rows(_tokenizer, texts, *groups):
        seen.append((tuple(texts), len(groups)))
        return ([torch.ones(5)], [torch.ones(2)], None, [torch.full((3,), -1.)])

    owner._zimage_negpip_rows = negpip_rows
    params = dict(negative_attention_routing=True)
    schedule, first = owner._zimage_encode_schedule(4, "encoder", None, params, "fox", "(hat:-1)", 3., 32,
                                                    None, "model", False)
    assert seen == [(("fox", "", "", "(hat:-1)"), 4)]
    value = schedule.values[0]
    assert len(value[4]) == 3 and value[5][:2] == routed_rows and torch.equal(value[5][2][0], torch.full((3,), -1.))
    assert len(first) == 6
    with pytest.raises(ValueError, match="single prompt"):
        owner._zimage_encode_schedule(4, "encoder", None, params, ["fox"], "hat", 3., 32, None, "model", False)


def test_preflight_refusals():
    owner = _owner()
    owner.zimage_components = {"transformer": SimpleNamespace(_residual_unet_spec=None)}
    base = dict(negative_prompt="hat", negative_attention_routing=True, attention_type="normal")
    owner._zimage_negative_attention_preflight(base)
    owner._zimage_negative_attention_preflight(base | dict(negative_attention_routing=False, nag_enable=True))
    owner._zimage_negative_attention_preflight(base | dict(negative_prompt=" ", nag_enable=True))
    for extra, name in ((dict(nag_enable=True, nag_scale=2.), "NAG"),
                        (dict(style_transfer={"image": "x"}), "style transfer"),
                        (dict(attention_type="sla"), "SLA attention")):
        with pytest.raises(ValidationError, match=name):
            owner._zimage_negative_attention_preflight(base | extra)
    owner.zimage_components["transformer"]._residual_unet_spec = object()
    with pytest.raises(ValidationError, match="residual U-Net"):
        owner._zimage_negative_attention_preflight(base)


def test_runtime_refusals():
    model = _tiny(n_layers=1)
    positive, negative, empty = _captions()
    image = _image(False)
    routed = RoutedCaptions([negative], [empty], 1.)
    with routed.armed(model), pytest.raises(ValueError, match="inference-only"):
        model([image], TIME, [positive])
    _run(model.train(), image, positive, routed)
    model.eval()
    for setup, message in ((lambda: setattr(model, "_nag_request", {}), "NAG"),
                           (lambda: setattr(model.layers[0].attention, "_attention_backend", "sla"), "SLA")):
        setup()
        try:
            with pytest.raises(ValueError, match=message):
                _run(model, image, positive, routed)
        finally:
            model.eval()
            model._nag_request = None
            model.layers[0].attention.__dict__.pop("_attention_backend", None)
    assert getattr(model, ATTRIBUTE, None) is None
    first = ([positive], [empty], True, [negative], None, ([negative], [empty], None))
    with pytest.raises(ValueError, match="NAG"):
        _loop(_owner(), model, StepSchedule((4,), (first,)), nag_negative_embeds_list=[negative],
              nag_params={"nag_enable": True, "nag_scale": 2.})


@pytest.mark.skipif(os.environ.get("SUSHI_NEGATIVE_ATTENTION_GPU") != "1" or not torch.cuda.is_available(),
                    reason="set SUSHI_NEGATIVE_ATTENTION_GPU=1 on a CUDA host")
def test_cuda_bf16_identities():
    model = _tiny().to("cuda", torch.bfloat16)
    positive, negative, empty = (text.to("cuda", torch.bfloat16) for text in _captions())
    image = _image(True).to("cuda", torch.bfloat16)
    plain = _run(model, image, positive).float()
    for routed in (RoutedCaptions([negative], [empty], 0.), RoutedCaptions([empty], [empty], 1.)):
        torch.testing.assert_close(_run(model, image, positive, routed).float(), plain, atol=3e-2, rtol=3e-2)
