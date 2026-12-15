import os

import pytest
import torch

_saved_cuda = (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init)
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
try:
    from diffusers import FlowMatchEulerDiscreteScheduler
    from core.models.ideogram4 import ideogram4_pipeline_ops as ops
    from core.models.ideogram4.negative_attention import build_request, routed_cond_pass, text_segment
finally:
    torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init = _saved_cuda

MAX_TEXT, GRID, FEATURES = 7, (2, 3), 12


@pytest.fixture(autouse=True)
def _no_cuda(request, monkeypatch):
    if request.node.name.startswith("test_cuda_"):
        return
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: None)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda *a, **k: None)


def _tiny(layers=2, seed=11):
    from core.models.ideogram4.vendor.transformer import Ideogram4Transformer2DModel
    torch.manual_seed(seed)
    model = Ideogram4Transformer2DModel(in_channels=8, num_layers=layers, attention_head_dim=12,
                                        num_attention_heads=2, intermediate_size=32, adaln_dim=8,
                                        llm_features_dim=FEATURES, mrope_section=(2, 2, 2)).eval()
    assert all(block.adaln_modulation.weight.abs().sum() > 0 for block in model.layers)
    return model


def _encoded(length, scale=1.0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    positions, segments, indicator = ops._prepare_ids([length], *GRID, MAX_TEXT, "cpu")
    images = GRID[0] * GRID[1]
    text = torch.zeros(1, MAX_TEXT, FEATURES)
    text[:, MAX_TEXT - length:] = torch.randn(1, length, FEATURES, generator=generator) * scale
    llm = torch.cat([text, torch.zeros(1, images, FEATURES)], 1)
    return dict(llm_features=llm, position_ids=positions, segment_ids=segments, indicator=indicator,
                neg_llm_features=torch.zeros(1, images, FEATURES), neg_position_ids=positions[:, MAX_TEXT:],
                neg_segment_ids=segments[:, MAX_TEXT:], neg_indicator=indicator[:, MAX_TEXT:],
                max_text_tokens=MAX_TEXT, batch_size=1)


def _texts():
    return _encoded(5, seed=1), _encoded(3, 3.0, seed=2), _encoded(2, seed=3)


def _routed(cond, negative, null, alpha, positive_weights=None, negative_weights=None):
    return {**cond, "negative_attention": build_request(
        cond, text_segment(negative, negative_weights), text_segment(null), alpha, positive_weights)}


def _latents(seed=4):
    return torch.randn(1, GRID[0] * GRID[1], 8, generator=torch.Generator().manual_seed(seed))


T = torch.tensor([0.6])


def _velocity(model, cond, latents):
    with torch.no_grad():
        return ops._ideogram4_cond_pass(model, latents, cond, T.to(latents.device, model.dtype))


def test_routing_identity_and_moves_output():
    model, latents = _tiny(), _latents()
    positive, negative, null = _texts()
    plain = _velocity(model, positive, latents)
    torch.testing.assert_close(_velocity(model, _routed(positive, negative, null, 0.0), latents), plain,
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(_velocity(model, _routed(positive, null, null, 1.0), latents), plain,
                               atol=1e-5, rtol=1e-5)
    assert not torch.allclose(_velocity(model, _routed(positive, negative, null, 1.0), latents), plain, atol=1e-3)
    assert all(type(block.attention.processor).__name__ == "Ideogram4AttnProcessor" for block in model.layers)


@pytest.mark.parametrize("negpip", [False, True])
def test_first_layer_alignment_with_each_texts_own_forward(negpip):
    from core.inference.negpip_ideogram4 import install_negpip
    model, latents = _tiny(layers=1), _latents()
    positive, negative, null = _texts()
    images = GRID[0] * GRID[1]
    weights = {}
    if negpip:
        weights = dict(positive_weights=torch.tensor([1., 1., 1., 1., 1., -1., 1.3]),
                       negative_weights=torch.tensor([1., 1., 1., 1., -1., 1., 0.7]))
    captured = []
    model.layers[0].register_forward_hook(lambda _module, _args, output: captured.append(output))

    def run(cond, text_weights=None):
        handle = None
        if text_weights is not None:
            handle = install_negpip(model, torch.cat([text_weights, torch.ones(images)]))
        try:
            _velocity(model, cond, latents)
        finally:
            if handle is not None:
                handle["restore"]()
        return captured.pop()

    routed = run(_routed(positive, negative, null, 0.0, **weights), weights.get("positive_weights"))
    spans = ((positive, 0, 5, weights.get("positive_weights")), (negative, 5, 8, weights.get("negative_weights")),
             (null, 8, 10, None))
    for cond, start, end, text_weights in spans:
        own = run(cond, text_weights)
        torch.testing.assert_close(routed[:, start:end], own[:, MAX_TEXT - (end - start):MAX_TEXT], atol=1e-5, rtol=1e-5)
    own = run(positive, weights.get("positive_weights"))
    torch.testing.assert_close(routed[:, 10:], own[:, MAX_TEXT:], atol=1e-5, rtol=1e-5)


def test_sampling_loop_routes_conditional_forwards_only():
    model, uncond = _tiny(), _tiny(seed=12)
    positive, negative, null = _texts()
    routed = _routed(positive, negative, null, 0.5)
    seen = []

    def spy(target, label):
        original = target.forward

        def forward(**kwargs):
            processor = type(target.layers[0].attention.processor).__name__
            seen.append((label, kwargs["hidden_states"].shape[:2], processor))
            return original(**kwargs)

        target.forward = forward

    spy(model, "cond")
    spy(uncond, "uncond")
    from core.prompts.prompt_schedule import StepSchedule
    schedule = StepSchedule((2, 4), ((routed, None, None), (positive, None, None)))
    for spectrum in (None, dict(fbcache_enable=True, fbcache_threshold=0.05)):
        seen.clear()
        ops.denoise_loop(transformer=model, unconditional_transformer=uncond, scheduler=FlowMatchEulerDiscreteScheduler(),
                         latents=_latents(), cond=routed, guidance_scale=3.0, num_inference_steps=4,
                         grid_h=GRID[0], grid_w=GRID[1], height=32, width=48, spectrum_params=spectrum,
                         conditioning_schedule=schedule)
        cond_calls = [(shape, processor) for label, shape, processor in seen if label == "cond"]
        uncond_calls = [(shape, processor) for label, shape, processor in seen if label == "uncond"]
        assert cond_calls[:2] == [((1, 10 + 6), "Ideogram4RoutedAttnProcessor")] * 2
        assert cond_calls[2:] == [((1, MAX_TEXT + 6), "Ideogram4AttnProcessor")] * 2
        assert uncond_calls == [((1, 6), "Ideogram4AttnProcessor")] * 4
    assert type(model.layers[0].attention.processor).__name__ == "Ideogram4AttnProcessor"


def test_runtime_refusals():
    from core.inference.nag_ideogram4 import Ideogram4NAGWrapper
    from core.models.ideogram4.style_ideogram4 import (install_ideogram4_style_processors,
                                                       restore_ideogram4_style_processors)
    model, latents = _tiny(), _latents()
    positive, negative, null = _texts()
    routed = _routed(positive, negative, null, 0.5)
    wrapper = Ideogram4NAGWrapper(model, nag_scale=2.)
    with torch.no_grad(), pytest.raises(ValueError, match="NAG"):
        routed_cond_pass(wrapper, latents, routed, T)
    wrapper.restore()
    with torch.no_grad(), pytest.raises(ValueError, match="NAG"):
        routed_cond_pass(model, latents, {**routed, "nag_conditioning": {}}, T)
    with pytest.raises(ValueError, match="inference-only"):
        routed_cond_pass(model, latents, routed, T)
    with torch.no_grad():
        routed_cond_pass(model.train(), latents, routed, T)
    model.eval()
    model._residual_unet_spec = object()
    with torch.no_grad(), pytest.raises(ValueError, match="residual U-Net"):
        routed_cond_pass(model, latents, routed, T)
    del model._residual_unet_spec
    _processors, saved = install_ideogram4_style_processors(model)
    try:
        with torch.no_grad(), pytest.raises(ValueError, match="style transfer"):
            routed_cond_pass(model, latents, routed, T)
        with pytest.raises(ValueError, match="style transfer"):
            ops._run_loop(model, _tiny(seed=12), FlowMatchEulerDiscreteScheduler(), latents, routed, [], [], 1000,
                          style_processors=_processors, style_cfg=object(), style_ref_x0=latents, style_eps_ref=latents)
    finally:
        restore_ideogram4_style_processors(saved)
    assert all(type(block.attention.processor).__name__ == "Ideogram4AttnProcessor" for block in model.layers)


def test_backend_preflight_refusals():
    from api.error_handlers import ValidationError
    from core.pipeline_backends.ideogram4 import Ideogram4Mixin
    owner = Ideogram4Mixin()
    base = dict(negative_prompt="hat", negative_attention_routing=True, negative_attention_scale=1.0)
    owner._ideogram4_negative_attention_preflight(base)
    for extra, message in ((dict(nag_enable=True, nag_scale=3.0), "NAG"),
                           (dict(style_transfer={"image": object()}), "style transfer"),
                           (dict(style_transfers=[{"image": object()}]), "style transfer"),
                           (dict(dit_rewiring_actual={"spec": {}}), "residual U-Net")):
        with pytest.raises(ValidationError, match=message):
            owner._ideogram4_negative_attention_preflight({**base, **extra})
        for inactive in (dict(negative_attention_routing=False), dict(negative_attention_scale=0.0),
                         dict(negative_prompt="  ")):
            owner._ideogram4_negative_attention_preflight({**base, **extra, **inactive})
    owner._ideogram4_negative_attention_preflight({**base, "nag_enable": True, "nag_scale": 1.0})


class _Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "<" + messages[0]["content"][0]["text"] + ">"

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        return {"input_ids": torch.tensor([[ord(char) for char in text]])}


def test_backend_encodes_routed_negative_and_empty_per_segment(monkeypatch):
    from core.inference.prompt_embedding_cache import generation_prompt_cache
    from core.pipeline_backends.ideogram4 import Ideogram4Mixin

    calls = []

    def encode_prompt(_encoder, tokenizer, prompt, grid_h, grid_w, max_sequence_length, device):
        calls.append(prompt)
        length = len(tokenizer(tokenizer.apply_chat_template([{"content": [{"text": prompt}]}]))["input_ids"][0])
        positions, segments, indicator = ops._prepare_ids([length], grid_h, grid_w, max_sequence_length, device)
        llm = torch.zeros(1, max_sequence_length + grid_h * grid_w, 4)
        llm[:, max_sequence_length - length:max_sequence_length] = len(prompt) + 1.0
        return dict(llm_features=llm, position_ids=positions, segment_ids=segments, indicator=indicator,
                    neg_llm_features=torch.zeros(1, grid_h * grid_w, 4), max_text_tokens=max_sequence_length)

    monkeypatch.setattr(ops, "encode_prompt", encode_prompt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    generation_prompt_cache.clear()
    owner = Ideogram4Mixin()
    owner.ideogram4_components = {"text_encoder": torch.nn.Linear(1, 1), "tokenizer": _Tokenizer()}
    moves = []
    owner._ideogram4_move = lambda name, device: moves.append((name, device))
    cfg = dict(prompt="fox", grid_h=2, grid_w=3, max_sequence_length=24)
    params = dict(prompt="fox", negative_prompt="[hat:cap:0.5], (dark:-1)", negative_attention_routing=True,
                  negative_attention_scale=1.5)

    def encode(extra):
        calls.clear()
        generation_prompt_cache.clear()
        encoded, _ = owner._ideogram4_encode_schedule({**params, **extra}, cfg, 4, "cpu", torch.float32, "m",
                                                      False, False)
        return encoded

    encoded = encode({})
    assert calls == ["hat, dark", "", "fox", "cap, dark"] and moves[-1] == ("text_encoder", "cpu")
    for index, word in ((0, "hat, dark"), (1, "cap, dark")):
        cond, _, rows = encoded.values[index]
        request = cond["negative_attention"]
        assert rows is None and request["alpha"] == 0.75 and request["positive"] == dict(length=5, weights=None)
        negative, null = request["negative"], request["null"]
        assert negative["features"].shape[1] == len(word) + 2 and null["features"].shape[1] == 2
        assert torch.equal(negative["positions"][0, :, 0], torch.arange(len(word) + 2))
        assert null["weights"] is None and negative["weights"][-5:-1].tolist() == [-1.] * 4
        assert bool((negative["weights"][:-5] == 1).all())
    for extra in (dict(negative_attention_scale=0.0), dict(negative_attention_routing=False)):
        encoded = encode(extra)
        assert calls == ["fox"] and "negative_attention" not in encoded.values[0][0]


@pytest.mark.skipif(os.environ.get("SUSHI_NEGATIVE_ATTENTION_GPU") != "1",
                    reason="set SUSHI_NEGATIVE_ATTENTION_GPU=1 to run the CUDA routed-attention check")
def test_cuda_routed_identity_matches_plain_pass():
    from core.inference.prompt_embedding_cache import move_conditioning
    model, latents = _tiny().to("cuda", torch.bfloat16), _latents().cuda()
    positive, negative, null = ({**move_conditioning(text, "cuda"), "llm_features": text["llm_features"].to("cuda", torch.bfloat16)}
                                for text in _texts())
    plain = _velocity(model, positive, latents)
    for routed in (_routed(positive, negative, null, 0.0), _routed(positive, null, null, 1.0)):
        torch.testing.assert_close(_velocity(model, routed, latents), plain, atol=3e-2, rtol=3e-2)
    assert not torch.allclose(_velocity(model, _routed(positive, negative, null, 1.0), latents), plain, atol=3e-2)
