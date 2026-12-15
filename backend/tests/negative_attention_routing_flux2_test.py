"""FLUX.2 negative attention routing on tiny random Flux2 transformers (CPU)."""
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from PIL import Image

_saved_cuda = (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init)
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
try:
    from api.error_handlers import ValidationError
    from core.inference.negative_attention_flux2 import Flux2NegativeAttention
    from core.pipeline_backends import flux2 as backend
finally:
    torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init = _saved_cuda

TOL = dict(atol=1e-5, rtol=1e-5)


@pytest.fixture(autouse=True)
def _no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: None)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda *a, **k: None)


def _model(dual=2, single=2, conduit=True):
    from diffusers import Flux2Transformer2DModel
    from core.attention import AttentionMode
    from core.inference.conduit_flux2 import ConduitFlux2AttnProcessor, ConduitFlux2ParallelSelfAttnProcessor
    torch.manual_seed(11)
    model = Flux2Transformer2DModel(num_layers=dual, num_single_layers=single, in_channels=8, num_attention_heads=2,
                                    attention_head_dim=8, axes_dims_rope=(2, 2, 2, 2), joint_attention_dim=12,
                                    timestep_guidance_channels=8, mlp_ratio=1, guidance_embeds=False).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, .3)
    if conduit:
        for block in model.transformer_blocks:
            block.attn.set_processor(ConduitFlux2AttnProcessor("native", AttentionMode.INFERENCE))
        for block in model.single_transformer_blocks:
            block.attn.set_processor(ConduitFlux2ParallelSelfAttnProcessor("native", AttentionMode.INFERENCE))
    return model


def _text_ids(text):
    return backend.Flux2Mixin._flux2_prepare_text_ids(None, text)


def _image(reference=False):
    torch.manual_seed(3)
    grid = torch.cartesian_prod(torch.tensor([0]), torch.arange(3), torch.arange(4), torch.tensor([0]))
    if reference:
        grid = torch.cat([grid, torch.cartesian_prod(torch.tensor([10]), torch.arange(2), torch.arange(2),
                                                     torch.tensor([0]))])
    return torch.randn(1, grid.shape[0], 8), grid[None]


def _texts():
    torch.manual_seed(5)
    return torch.randn(1, 5, 12), torch.randn(1, 7, 12) * 2, torch.randn(1, 3, 12)


def _call(model):
    def call(**kwargs):
        with torch.no_grad():
            return model(return_dict=False, **kwargs)[0]
    return call


def _plain(model, text, image, image_ids, time=.6):
    return _call(model)(hidden_states=image, encoder_hidden_states=text, timestep=torch.tensor([time]),
                        img_ids=image_ids, txt_ids=_text_ids(text), guidance=None)


def _entry(negative, null, weights=(None, None)):
    return dict(negative=(negative, _text_ids(negative)), null=(null, _text_ids(null)), weights=weights)


def _routed(model, positive, entry, alpha, image, image_ids, time=.6):
    driver = Flux2NegativeAttention(model, {}, alpha)
    try:
        driver.set_segment(entry)
        return driver.predict(_call(model), image, torch.tensor([time]), image_ids, positive, _text_ids(positive),
                              None, None, 1.)
    finally:
        driver.restore()


def _processors(model):
    return [type(block.attn.processor) for block in (*model.transformer_blocks, *model.single_transformer_blocks)]


@pytest.mark.parametrize("conduit", [True, False])
@pytest.mark.parametrize("reference", [False, True])
def test_routing_identity_cases_and_effect(conduit, reference):
    model = _model(conduit=conduit)
    image, image_ids = _image(reference)
    positive, negative, null = _texts()
    base = _processors(model)
    plain = _plain(model, positive, image, image_ids)

    torch.testing.assert_close(_routed(model, positive, _entry(negative, null), 0., image, image_ids), plain, **TOL)
    torch.testing.assert_close(_routed(model, positive, _entry(null, null), 1., image, image_ids), plain, **TOL)
    moved = _routed(model, positive, _entry(negative, null), 1., image, image_ids)
    assert not torch.allclose(moved, plain, atol=1e-3)

    driver = Flux2NegativeAttention(model, {}, 1.)
    driver.set_segment(_entry(negative, null))
    assert torch.equal(_plain(model, positive, image, image_ids), plain)  # unarmed forwards run the base processors
    driver.restore()
    assert _processors(model) == base and torch.equal(_plain(model, positive, image, image_ids), plain)


@pytest.mark.parametrize("dual", [1, 0])
def test_each_packed_text_matches_its_own_forward_in_the_first_block(dual):
    model = _model(dual=dual, single=1)
    block = model.transformer_blocks[0] if dual else model.single_transformer_blocks[0]
    captured = []
    block.register_forward_hook(lambda _module, _args, output: captured.append(output[0] if dual else output))
    image, image_ids = _image()
    texts = _texts()
    _routed(model, texts[0], _entry(*texts[1:]), 1., image, image_ids)
    for text in texts:
        _plain(model, text, image, image_ids)
    routed, owns = captured[0], captured[1:]
    start = 0
    for text, own in zip(texts, owns):
        length = text.shape[1]
        torch.testing.assert_close(routed[:, start:start + length], own[:, :length], **TOL)
        start += length


def test_signed_weights_follow_each_text_as_negpip_does():
    from core.inference.negpip_flux2 import Flux2NegPipWrapper
    model = _model(dual=1, single=1, conduit=False)
    captured = []
    model.transformer_blocks[0].register_forward_hook(lambda _module, _args, output: captured.append(output[0]))
    image, image_ids = _image()
    positive, negative, null = _texts()
    signed = (torch.tensor([1., -1., 1., 1.5, 1.]), torch.tensor([1., 1., -1., 1., 1., 1., 1.]))

    def negpip(text, weights):
        wrapper = Flux2NegPipWrapper(model, weights[None])
        try:
            return _call(wrapper)(hidden_states=image, encoder_hidden_states=text, timestep=torch.tensor([.6]),
                                  img_ids=image_ids, txt_ids=_text_ids(text), guidance=None)
        finally:
            wrapper.restore()

    own_positive = negpip(positive, signed[0])
    negpip(negative, signed[1])
    torch.testing.assert_close(_routed(model, positive, _entry(negative, null, signed), 0., image, image_ids),
                               own_positive, **TOL)
    _routed(model, positive, _entry(negative, null, signed), 1., image, image_ids)
    torch.testing.assert_close(captured[-1][:, 5:12], captured[1], **TOL)


def test_cfg_branches_run_apart_with_their_own_fbcache_banks():
    from core.inference.fbcache import FirstBlockCache
    from core.models.flux2_block_swap_wrapper import Flux2BlockSwapWrapper
    model = _model()
    target = Flux2BlockSwapWrapper(model, block_offloader=None)
    cache = FirstBlockCache(10., warmup_steps=1)
    target._fbcache = cache
    driver = Flux2NegativeAttention(model, {}, 1., fbcache_target=target, fbcache=cache)
    image, image_ids = _image()
    positive, negative, null = _texts()
    driver.set_segment(_entry(negative, null))
    seen = []

    def call(**kwargs):
        seen.append((kwargs["encoder_hidden_states"].shape[1], driver.frame is not None, target._fbcache))
        with torch.no_grad():
            return target(return_dict=False, **kwargs)[0]

    for step in range(3):
        target._fbcache_step = step
        prediction = driver.predict(call, image, torch.tensor([.6]), image_ids, positive, _text_ids(positive),
                                    (null, _text_ids(null)), 3., 1.)
        assert torch.isfinite(prediction).all()
    driver.restore()
    assert [(length, armed) for length, armed, _ in seen] == [(3, False), (15, True)] * 3
    banks = {armed: bank for _, armed, bank in seen}
    assert banks[True] is cache and banks[False] is not cache
    assert all(bank.n_hits + bank.n_miss == 3 for bank in banks.values()) and cache.n_hits > 0


def test_refusals():
    model = _model()
    nag = dict(nag_enable=True, nag_scale=2.)
    with pytest.raises(ValueError, match="NAG"):
        Flux2NegativeAttention(model, nag, .5)
    with pytest.raises(ValueError, match="style transfer"):
        Flux2NegativeAttention(model, dict(style_transfers=[dict(image=object())]), .5)
    positive, negative, null = _texts()
    image, image_ids = _image()
    model.train()
    _routed(model, positive, _entry(negative, null), .5, image, image_ids)
    driver = Flux2NegativeAttention(model, {}, .5)
    try:
        driver.set_segment(_entry(negative, null))
        with pytest.raises(ValueError, match="inference-only"):
            driver.predict(lambda **kwargs: model(return_dict=False, **kwargs)[0], image, torch.tensor([.6]),
                           image_ids, positive, _text_ids(positive), None, None, 1.)
    finally:
        driver.restore()
    model.eval()
    model._residual_unet_spec = {}
    with pytest.raises(ValueError, match="residual U-Net"):
        Flux2NegativeAttention(model, {}, .5)
    del model._residual_unet_spec
    from core.inference.nag_flux2 import Flux2NAGWrapper
    wrapper = Flux2NAGWrapper(model, nag_scale=2.)
    with pytest.raises(ValueError, match="default attention processors"):
        Flux2NegativeAttention(model, {}, .5)
    wrapper.restore()
    driver = Flux2NegativeAttention(model, {}, .5)
    with pytest.raises(ValueError, match="routed conditioning"):
        driver.set_segment(None)
    driver.restore()


# --------------------------------------------------------------- production loops

ROUTED = dict(negative_attention_routing=True, negative_attention_scale=2.)


class SyntheticVAE(torch.nn.Linear):
    dtype = torch.float32
    spatial_scale_factor = 16

    def __init__(self):
        from types import SimpleNamespace
        super().__init__(1, 1)
        self.config = SimpleNamespace(latent_channels=2)

    def encode(self, pixels):
        from types import SimpleNamespace
        latent = torch.full((1, 2, pixels.shape[-2] // 16, pixels.shape[-1] // 16), .25)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    def decode(self, latent, return_dict=False):
        return (torch.nn.functional.interpolate(latent[:, :1].expand(-1, 3, -1, -1), scale_factor=16),)


class RoutedOwner(backend.Flux2Mixin):
    device = torch.device("cpu")
    cancel_requested = False

    def __init__(self):
        from diffusers import FlowMatchEulerDiscreteScheduler
        self.flux2_components = dict(transformer=_model(conduit=False), vae=SyntheticVAE(),
                                     text_encoder=torch.nn.Linear(12, 12), tokenizer=None,
                                     scheduler=FlowMatchEulerDiscreteScheduler(), config={})
        self.encoded = []

    def _load_lora_flux2(self, *args): pass
    def _flux2_rewiring_metadata(self, *args): pass
    def _flux2_te_quantization_with_lora(self, value): return value
    def _flux2_runtime_int8(self, params, transformer, **kwargs): return transformer
    def _flux2_build_fbcache(self, *args, **kwargs): return None
    def _apply_vae_tiling(self, *args): pass

    def _flux2_encode_conditioning(self, *args):
        positive, negative, routed = args[2], args[3], args[6].get("_resolved_routed_prompt")
        self.encoded.append((positive, negative, routed))

        def text(value, length):
            embeds = torch.full((1, length, 12), value)
            return embeds, _text_ids(embeds)

        result = (*text(float(len(positive)), 3), *text(float(len(negative)), 3), None, None)
        if routed is not None:
            result += ((*text(float(len(routed)), 4), *text(0., 2)),)
        return result, False, False, ""


def _generate(owner, route, params, record):
    with ExitStack() as stack:
        stack.enter_context(patch.object(backend, "_aligned_forward", side_effect=record))
        stack.enter_context(patch.object(backend, "set_flux2_attention_backend"))
        for name in ("_vae_normalize", "_vae_denormalize"):
            stack.enter_context(patch.object(backend, name, side_effect=lambda x, vae: x))
        stack.enter_context(patch("core.vram_optimization.move_flux2_transformer_to_gpu",
                                  side_effect=lambda model, *a, **kw: model))
        image = Image.new("RGB", (96, 64))
        if route == "txt2img":
            return owner._generate_txt2img_flux2(params)
        if route == "img2img":
            return owner._generate_img2img_flux2(params, image)
        return owner._generate_inpaint_flux2(params, image, Image.new("L", image.size, 255))


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
@pytest.mark.parametrize("cfg", [1., 3.])
def test_production_loop_routes_positive_forwards_only(route, cfg):
    owner = RoutedOwner()
    transformer = owner.flux2_components["transformer"]
    base = _processors(transformer)
    seen = []
    real = backend._aligned_forward

    def record(driver, noise, **kwargs):
        frame = owner._flux2_active_negative_attention.frame
        text = kwargs["encoder_hidden_states"]
        seen.append((text.shape[0], text.shape[1], None if frame is None else frame.lengths,
                     text[0, 0, 0].item(), text[0, -1, 0].item(), text[0, 3, 0].item() if frame else None))
        return real(driver, noise, **kwargs)

    # img2img/inpaint keep only the last two steps, so their schedule never reaches the edit.
    expected = ["hat", "dark clothes"] if route == "txt2img" else ["hat"]
    params = dict(prompt="fox", negative_prompt="[hat:dark clothes:2]", height=64, width=96, steps=4, cfg_scale=cfg,
                  seed=7, ancestral_seed=7, denoising_strength=.5, attention_type="native", **ROUTED)
    _generate(owner, route, params, record)
    assert [entry for entry in owner.encoded] == [("fox", "", routed) for routed in expected]
    conditional = [entry for entry in seen if entry[2] is not None]
    unconditional = [entry for entry in seen if entry[2] is None]
    assert all(rows == 1 for rows, *_ in seen) and conditional
    assert all(length == 9 and lengths == (3, 4, 2) and (first, last) == (3., 0.)
               for _, length, lengths, first, last, _ in conditional)
    assert {negative for *_, negative in conditional} == {float(len(text)) for text in expected}
    if cfg > 1:
        assert [entry[2] is not None for entry in seen] == [False, True] * len(conditional)
        assert all(length == 3 and (first, last) == (0., 0.) for _, length, _, first, last, _ in unconditional)
    else:
        assert not unconditional
    assert owner._flux2_active_negative_attention is None and _processors(transformer) == base


def test_blank_negative_segment_runs_plain_positive_forwards():
    owner = RoutedOwner()
    seen = []
    real = backend._aligned_forward

    def record(driver, noise, **kwargs):
        seen.append((kwargs["encoder_hidden_states"].shape[1], owner._flux2_active_negative_attention.frame))
        return real(driver, noise, **kwargs)

    params = dict(prompt="fox", negative_prompt="[hat::2]", height=64, width=96, steps=4, cfg_scale=1.,
                  seed=7, ancestral_seed=7, attention_type="native", **ROUTED)
    _generate(owner, "txt2img", params, record)
    assert [length for length, _ in seen] == [9, 9, 3, 3]
    assert seen[0][1] is not None and seen[-1][1] is None


def test_routing_off_or_unscaled_keeps_the_plain_loop():
    for extra, negative in ((dict(negative_attention_routing=False), "hat"),
                            (dict(negative_attention_routing=True, negative_attention_scale=0.), "")):
        owner = RoutedOwner()
        seen = []
        real = backend._aligned_forward
        params = dict(prompt="fox", negative_prompt="hat", height=64, width=96, steps=2, cfg_scale=3.,
                      seed=7, ancestral_seed=7, attention_type="native", **extra)
        _generate(owner, "txt2img", params,
                  lambda driver, noise, **kw: seen.append(kw["encoder_hidden_states"].shape) or real(driver, noise, **kw))
        assert owner.encoded == [("fox", negative, None)]
        assert seen == [torch.Size([2, 3, 12])] * 2


@pytest.mark.parametrize("extra, message", [
    (dict(nag_enable=True, nag_scale=2.), "NAG"),
    (dict(style_transfer=dict(image=object())), "style transfer"),
    (dict(negative_attention_scale=-1.), "negative_attention_scale"),
])
def test_backend_preflight_refuses_before_loading(extra, message):
    owner = RoutedOwner()
    with pytest.raises(ValidationError, match=message):
        _generate(owner, "txt2img", dict(prompt="fox", negative_prompt="hat", **ROUTED | extra), None)
    assert owner.encoded == []


def test_backend_preflight_refuses_residual_topology_and_allows_unrouted_conflicts():
    owner = RoutedOwner()
    owner.flux2_components["transformer"]._residual_unet_spec = {}
    with pytest.raises(ValidationError, match="residual U-Net topology"):
        owner._flux2_negative_attention_preflight(dict(negative_prompt="hat", **ROUTED))
    nag = dict(nag_enable=True, nag_scale=2.)
    owner._flux2_negative_attention_preflight(dict(negative_prompt=" ", **ROUTED, **nag))
    owner._flux2_negative_attention_preflight(dict(negative_prompt="hat", **ROUTED | dict(negative_attention_scale=0.)))
    owner._flux2_negative_attention_preflight(dict(negative_prompt="hat", negative_attention_routing=False, **nag))


def test_encoding_moves_the_negative_out_of_cfg(monkeypatch):
    import core.vram_optimization as vram
    from core.inference.prompt_embedding_cache import generation_prompt_cache
    generation_prompt_cache.clear()
    manager = backend.Flux2Mixin()
    manager.device = torch.device("cpu")
    encoder = torch.nn.Linear(1, 1)
    manager.flux2_components = {"text_encoder": encoder}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(vram, "move_flux2_text_encoder_to_gpu", lambda module, *_a, **_k: module)
    monkeypatch.setattr("core.inference.negpip_flux2.build_flux2_signed_weight_vector",
                        lambda text, length, *_a, **_k: torch.full((length,), float(len(text))))
    forwards = []

    def encode(_encoder, _tokenizer, prompt, _length, **kwargs):
        forwards.append((prompt, kwargs["skip_emphasis"]))
        return torch.full((1, 2, 2), float(len(prompt))), torch.zeros(1, 2, 4)

    manager._flux2_encode_prompt = encode

    def run(negative, cfg, **extra):
        forwards.clear()
        schedule, _, _ = manager._flux2_encode_schedule(
            2, encoder, object(), "fox", negative, 32, cfg, dict(negative_prompt=negative, **extra), "model", False, None)
        return schedule.values[0]

    embeds, weights, routed = run("hat", True, **ROUTED)
    assert [prompt for prompt, _ in forwards] == ["fox", "", "hat"] and weights is None
    assert routed["null"][0] is embeds[2] and routed["negative"][0][0, 0, 0] == 3.
    assert routed["weights"] == (None, None)

    _, _, routed = run("hat", False, **ROUTED)
    assert [prompt for prompt, _ in forwards] == ["fox", "hat", ""] and routed["null"][0][0, 0, 0] == 0.

    _, _, routed = run("(hat:-1)", True, **ROUTED)
    assert all(skip for _, skip in forwards)
    assert routed["weights"][0][0] == 3. and routed["weights"][1][0] == 8.

    embeds, weights, routed = run("hat", True)
    assert [prompt for prompt, _ in forwards] == ["fox", "hat"] and routed is None and len(embeds) == 6

    _, _, routed = run("hat", True, negative_attention_routing=True, negative_attention_scale=0.)
    assert [prompt for prompt, _ in forwards] == ["fox", ""] and routed is None
