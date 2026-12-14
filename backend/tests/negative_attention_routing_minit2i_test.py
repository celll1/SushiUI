"""negative_attention_routing on MiniT2I: packed texts, routed joint attention, sampling loop and refusals."""
from types import SimpleNamespace

import pytest
import torch

from api.param_defaults import GENERATION_DEFAULTS

TXT = 16
ATTRIBUTE = "_minit2i_negative_attention"


@pytest.fixture(autouse=True)
def _no_cuda(monkeypatch):
    # Importing the attention conduit would otherwise create a CUDA context.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: None)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda *a, **k: None)


def RoutedText(*args, **kwargs):
    from core.models.minit2i.negative_attention import ATTRIBUTE as attribute, RoutedText as routed_text
    assert attribute == ATTRIBUTE
    return routed_text(*args, **kwargs)


def _tiny(depth=2):
    from core.models.minit2i.vendor.transformer import MiniT2IMMJiTModel
    torch.manual_seed(7)
    # head_dim 12 exercises the LSE head-dim padding (l16 pads 52 -> 56).
    model = MiniT2IMMJiTModel(image_size=16, patch_size=2, in_channels=4, hidden_size=48, txt_hidden_size=48,
                              cond_vec_size=48, depth_double=depth, num_heads=4, head_dim=12, pca_channels=8,
                              prompt_length=6, txt_input_size=TXT, txt_preamble_depth=1, vae_type="sdxl").eval()
    with torch.no_grad():
        model.model.net.mask_token.normal_()  # zero-init would make the empty prompt vacuous
    return model


def _text(length, valid, scale=1.0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(1, length, TXT, generator=generator) * scale,
            torch.tensor([[1.0] * valid + [0.0] * (length - valid)]))


POSITIVE, NEGATIVE = _text(6, 5, seed=1), _text(4, 3, 3.0, seed=2)
IMAGE, TIME = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(3)), torch.tensor([0.4])


def _run(model, text=POSITIVE, routed=None):
    with torch.no_grad():
        if routed is None:
            return model(IMAGE, TIME, *text)
        with routed.armed(model.model.net):
            return model(IMAGE, TIME, *text)


def test_unarmed_identity_and_negative_changes_output():
    model = _tiny()
    plain = _run(model)
    torch.testing.assert_close(_run(model, routed=RoutedText(0.0, *NEGATIVE)), plain, atol=1e-5, rtol=1e-5)
    # A blank segment routes the empty prompt as the negative.
    torch.testing.assert_close(_run(model, routed=RoutedText(1.0, None, None)), plain, atol=1e-5, rtol=1e-5)
    null = (torch.randn(1, 6, TXT), torch.zeros(1, 6))
    torch.testing.assert_close(_run(model, routed=RoutedText(2.0, *null)), plain, atol=1e-5, rtol=1e-5)
    assert (_run(model, routed=RoutedText(1.0, *NEGATIVE)) - plain).abs().max() > 1e-3
    net = model.model.net
    assert ATTRIBUTE not in net.__dict__ and all(ATTRIBUTE not in block.__dict__ for block in net.double_blocks)


def _first_block_text(model, text, routed=None, weights=None):
    from core.inference.negpip_minit2i import MiniT2INegPipWrapper
    captured = []
    handle = model.model.net.double_blocks[0].register_forward_hook(
        lambda _module, _args, output: captured.append(output[1]))
    try:
        if weights is None:
            _run(model, text, routed)
        else:
            wrapper = MiniT2INegPipWrapper(model, weights)
            try:
                with torch.no_grad():
                    wrapper(IMAGE, TIME, *text)
            finally:
                wrapper.restore()
    finally:
        handle.remove()
    return captured[0]


@pytest.mark.parametrize("negpip", [False, True])
def test_each_packed_text_matches_its_own_forward(negpip):
    model = _tiny(depth=1)
    null = (torch.zeros(1, 6, TXT), torch.zeros(1, 6))
    weights = (torch.tensor([1.0, -1.0, 1.5, 1.0, 1.0, 1.0]), torch.tensor([-0.5, 1.0, 1.0, 2.0])) if negpip else (None, None)
    routed = RoutedText(1.0, *NEGATIVE, weights=(*weights, None) if negpip else None)
    packed = _first_block_text(model, POSITIVE, routed)
    assert packed.shape[1] == 6 + 4 + 6
    for text, (start, end), row in ((POSITIVE, (0, 6), weights[0]), (NEGATIVE, (6, 10), weights[1]),
                                    (null, (10, 16), None)):
        own = _first_block_text(model, text, weights=row)
        torch.testing.assert_close(packed[:, start:end], own, atol=1e-5, rtol=1e-5)
    if negpip:
        # alpha 0 leaves the image exactly on the positive's own NegPip forward.
        from core.inference.negpip_minit2i import MiniT2INegPipWrapper
        wrapper = MiniT2INegPipWrapper(model, weights[0])
        try:
            with torch.no_grad():
                expected = wrapper(IMAGE, TIME, *POSITIVE)
        finally:
            wrapper.restore()
        torch.testing.assert_close(_run(model, routed=RoutedText(0.0, *NEGATIVE, weights=(*weights, None))),
                                   expected, atol=1e-5, rtol=1e-5)


def _spy(model, seen):
    net = model.model.net
    original = model.forward

    def forward(x, t, text, mask):
        routed = net.__dict__.get(ATTRIBUTE)
        seen.append(dict(rows=x.shape[0], routed=routed is not None, positive=bool(mask.sum() > 0),
                         negative=None if routed is None or routed.negative is None else routed.negative[0],
                         bank=getattr(net, "_fbcache", None)))
        return original(x, t, text, mask)

    model.forward = forward


def test_sampling_routes_positive_forwards_only_and_splits_cfg_pairs():
    from core.models.minit2i.minit2i_pipeline_ops import denoise_loop
    from core.prompts.prompt_schedule import StepSchedule
    model, seen = _tiny(), []
    _spy(model, seen)
    other = _text(4, 2, 2.0, seed=9)
    schedule = StepSchedule((1, 3), tuple(((*POSITIVE, *neg, None, None), None) for neg in (NEGATIVE, other)))
    routed = RoutedText(0.5, *NEGATIVE)
    denoise_loop(model, *POSITIVE, 16, 16, 3, 3.0, (0.0, 1.0), "cpu", torch.float32, seed=4, channels=4,
                 noise_scale=1.0, clamp_output=False, conditioning_schedule=schedule, negative_attention=routed,
                 spectrum_params=dict(fbcache_enable=True, fbcache_threshold=0.5, fbcache_warmup_steps=1))
    assert len(seen) == 6 and all(call["rows"] == 1 and call["routed"] == call["positive"] for call in seen)
    assert [call["positive"] for call in seen] == [True, False] * 3
    assert [call["negative"] is NEGATIVE[0] for call in seen if call["routed"]] == [True, False, False]
    positive_banks = {id(call["bank"]) for call in seen if call["positive"]}
    plain_banks = {id(call["bank"]) for call in seen if not call["positive"]}
    assert len(positive_banks) == len(plain_banks) == 1 and positive_banks != plain_banks
    assert None not in [call["bank"] for call in seen] and getattr(model.model.net, "_fbcache", None) is None

    seen.clear()
    denoise_loop(model, *POSITIVE, 16, 16, 2, 1.0, (0.0, 1.0), "cpu", torch.float32, seed=4, channels=4,
                 noise_scale=1.0, clamp_output=False, negative_attention=RoutedText(0.5, *NEGATIVE))
    assert [(call["rows"], call["routed"]) for call in seen] == [(1, True), (1, True)]


def test_runtime_refusals():
    from core.inference.negpip_minit2i import MiniT2INegPipWrapper
    from core.models.minit2i.minit2i_pipeline_ops import denoise_loop
    model = _tiny()
    net = model.model.net

    def sample(**kwargs):
        args = dict(seed=4, channels=4, noise_scale=1.0, clamp_output=False, negative_attention=RoutedText(0.5, *NEGATIVE))
        denoise_loop(model, *POSITIVE, 16, 16, 1, 3.0, (0.0, 1.0), "cpu", torch.float32, **(args | kwargs))

    with pytest.raises(ValueError, match="NAG"):
        sample(nag_wrapper=object())
    with pytest.raises(ValueError, match="style transfer"):
        sample(style_cfg=object(), style_ref_x0=IMAGE, style_eps_ref=IMAGE)
    with pytest.raises(ValueError, match="NegPip"):
        sample(negpip_wrapper=object())
    with pytest.raises(ValueError, match="empty prompt"):
        sample(neg_text=NEGATIVE[0], neg_mask=NEGATIVE[1])
    net._residual_unet_spec = {}
    with pytest.raises(ValueError, match="residual U-Net"):
        sample()
    del net._residual_unet_spec
    model.train()
    sample()
    model.eval()
    with pytest.raises(ValueError, match="inference-only"), torch.enable_grad():
        with RoutedText(0.5, *NEGATIVE).armed(net):
            pass
    wrapper = MiniT2INegPipWrapper(model, torch.ones(6))
    try:
        with pytest.raises(ValueError, match="patched joint block"), torch.no_grad():
            with RoutedText(0.5, *NEGATIVE).armed(net):
                pass
    finally:
        wrapper.restore()
    # A restored block keeps the original bound forward in its instance dict.
    _run(model, routed=RoutedText(0.5, *NEGATIVE))


def _mixin(transformer=None):
    from core.pipeline_backends.minit2i import MiniT2IMixin
    backend = MiniT2IMixin()
    backend.minit2i_components = {"transformer": transformer or SimpleNamespace(), "tokenizer": None}
    return backend


def _params(**overrides):
    return dict(prompt="fox", negative_prompt="hat", negative_attention_routing=True,
                negative_attention_scale=GENERATION_DEFAULTS["negative_attention_scale"], nag_enable=False,
                nag_scale=GENERATION_DEFAULTS["nag_scale"], nag_negative_prompt="") | overrides


def test_backend_preflight_refusals():
    from api.error_handlers import ValidationError
    backend = _mixin()
    backend._minit2i_routing_preflight(_params())
    backend._minit2i_routing_preflight(_params(nag_enable=True))  # blank NAG text runs no NAG
    backend._minit2i_routing_preflight(_params(nag_enable=True, nag_negative_prompt="x", negative_attention_scale=0.0))
    backend._minit2i_routing_preflight(_params(nag_enable=True, nag_negative_prompt="x", negative_attention_routing=False))
    for overrides, match in ((dict(nag_enable=True, nag_negative_prompt="red"), "NAG"),
                             (dict(style_transfer={"image": object()}), "style transfer"),
                             (dict(style_transfers=[{}, {"image": object()}]), "style transfer"),
                             (dict(dit_rewiring_actual={}), "residual U-Net")):
        with pytest.raises(ValidationError, match=match):
            backend._minit2i_routing_preflight(_params(**overrides))
    with pytest.raises(ValidationError, match="residual U-Net"):
        _mixin(SimpleNamespace(_residual_unet_spec={}))._minit2i_routing_preflight(_params())


def test_backend_moves_the_negative_out_of_cfg():
    backend = _mixin()
    calls = []

    def encode(positive, negative, *args, **kwargs):
        calls.append(negative)
        neg = (NEGATIVE if negative.strip() else (None, None))
        return (*POSITIVE, *neg, None, None)

    backend._minit2i_encode = encode
    cfg = dict(prompt="fox", negative_prompt="hat", prompt_length=6)

    def conditioning(**overrides):
        params = _params(**overrides)
        schedule = backend._minit2i_encode_schedule(params, cfg, 4, "cpu", torch.float32, None, False)
        return schedule, backend._minit2i_negative_attention(params, schedule, "cpu")

    schedule, routed = conditioning()
    assert calls[-1] == "hat" and torch.equal(routed.negative[0], NEGATIVE[0])
    assert routed.alpha == 0.5 * GENERATION_DEFAULTS["negative_attention_scale"]
    _, routed = conditioning(negative_attention_scale=0.0)
    assert calls[-1] == "" and routed is None
    _, routed = conditioning(negative_attention_routing=False)
    assert calls[-1] == "hat" and routed is None
