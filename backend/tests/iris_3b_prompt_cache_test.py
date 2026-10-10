"""Iris cache ownership, conditioning changes and native sampling parity."""

import gc
from dataclasses import replace
import weakref

import pytest
import torch
from PIL import Image

from core.inference.prompt_embedding_cache import generation_prompt_cache
from core.models.iris_3b.conditioning import encode_conditioning
from core.models.iris_3b.guidance import resolve_guidance
from core.models.iris_3b.nag import resolve_nag
from iris_3b_generation_test import manager, request, Encoder


@pytest.fixture(autouse=True)
def clean_cache():
    generation_prompt_cache.clear()
    yield
    generation_prompt_cache.clear()


class CountingEncoder(Encoder):
    def __init__(self, positive, negative):
        super().__init__(positive, negative)
        self.calls = []
        self._prefix_ids = torch.tensor([1, 2])
        self._suffix_ids = torch.tensor([3])
        self._pad_id = 0

    def encode(self, prompts):
        self.calls.append(("positive", tuple(prompts)))
        return super().encode(prompts)

    def null(self, prompt):
        self.calls.append(("negative", prompt))
        return super().null(prompt)


def setup():
    instance = manager()
    previous = instance.iris_3b_components["text_encoder"]
    encoder = CountingEncoder(previous.positive, previous.negative)
    instance.iris_3b_components["text_encoder"] = encoder
    return instance, encoder


def conditions(instance, params=None, device="cpu", model_key="model-a", cfg=None):
    from api.param_defaults import image_defaults_for_arch
    values = image_defaults_for_arch("iris_3b") | request() | (params or {})
    guidance = resolve_guidance(values) | resolve_nag(values)
    return encode_conditioning(instance.iris_3b_components["text_encoder"],
        cfg or instance.iris_3b_components["config"].text_encoder,
        values, guidance, device, model_key)


def test_cached_tensors_are_cpu_owned_and_independent_of_both_callers():
    instance, encoder = setup()
    first = conditions(instance)
    original = first[0].embeddings.clone()
    first[0].embeddings.add_(100)
    first[0].mask.zero_()
    encoder.moves.clear()
    second = conditions(instance)
    assert encoder.moves == [] and len(encoder.calls) == 2
    assert second[0].embeddings.device.type == "cpu"
    assert torch.equal(second[0].embeddings, original)
    assert second[0].mask.any()
    second[0].embeddings.zero_()
    third = conditions(instance)
    assert torch.equal(third[0].embeddings, original)


@pytest.mark.parametrize("change", [
    {"prompt": "new prompt"}, {"negative_prompt": "new negative"},
    {"cfg_scale": 1.},
    {"nag_enable": True, "nag_scale": 2., "nag_negative_prompt": "bad"},
    {"cpu_text_encoding": False},
])
def test_conditioning_inputs_and_encoding_device_invalidate(change):
    instance, encoder = setup()
    conditions(instance)
    before = len(encoder.calls)
    device = "cuda:2" if "cpu_text_encoding" in change else "cpu"
    conditions(instance, change, device=device)
    assert len(encoder.calls) > before
    assert encoder.moves[-1] == "cpu"
    assert device in encoder.moves


def test_cfg_schedule_needs_null_at_unit_cfg_and_nag_fallback_is_keyed():
    instance, encoder = setup()
    assert conditions(instance, {"cfg_scale": 1.})[1] is None
    result = conditions(instance, {"cfg_scale": 1., "cfg_schedule_type": "linear"})
    assert result[1] is not None
    values = {"nag_enable": True, "nag_scale": 2., "negative_prompt": "fallback"}
    assert conditions(instance, values)[2] is not None
    before = len(encoder.calls)
    conditions(instance, values | {"negative_prompt": "changed"})
    assert len(encoder.calls) == before + 3
    assert encoder.calls[-1] == ("negative", "changed")


@pytest.mark.parametrize("kind", ["model", "length", "layers", "dtype", "template", "pad"])
def test_encoder_contract_and_model_identity_invalidate(kind):
    instance, encoder = setup()
    cfg = instance.iris_3b_components["config"].text_encoder
    conditions(instance)
    if kind == "template":
        encoder._prefix_ids[0] = 99
    elif kind == "pad":
        encoder._pad_id = 99
    changes = {"length": {"max_length": cfg.max_length + 1},
               "layers": {"hidden_layers": [1]}, "dtype": {"dtype": "float32"}}
    conditions(instance, cfg=replace(cfg, **changes.get(kind, {})),
               model_key="model-b" if kind == "model" else "model-a")
    assert len(encoder.calls) == 4


def test_inactive_branches_and_sampler_settings_reuse_conditioning():
    instance, encoder = setup()
    values = {"cfg_scale": 1., "negative_prompt": "unused"}
    conditions(instance, values)
    conditions(instance, values | {"negative_prompt": "still unused", "seed": 44,
        "width": 16, "steps": 5, "sampler": "heun", "nag_negative_prompt": "disabled"})
    assert len(encoder.calls) == 1


def test_live_encoder_replacement_and_collection_clear_ownership():
    instance, encoder = setup()
    conditions(instance)
    reference = weakref.ref(encoder)
    replacement = CountingEncoder(encoder.positive, encoder.negative)
    instance.iris_3b_components["text_encoder"] = replacement
    conditions(instance)
    assert len(replacement.calls) == 2 and len(generation_prompt_cache) == 2
    del encoder
    gc.collect()
    assert reference() is None and len(generation_prompt_cache) == 1


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
@pytest.mark.parametrize("mode", ["txt2img", "img2img", "inpaint"])
def test_native_sampling_matches_cache_miss_without_reencoding(sampler, mode):
    instance, encoder = setup()
    params = request() | {"sampler": sampler}
    source = Image.new("RGB", (8, 12), (70, 120, 190))
    mask = Image.new("L", (8, 12), 128)
    def generate():
        if mode == "txt2img":
            return instance._generate_txt2img_iris_3b(params)
        if mode == "img2img":
            return instance._generate_img2img_iris_3b(params, source)
        return instance._generate_inpaint_iris_3b(params, source, mask)
    first = generate()
    before = len(encoder.calls)
    second = generate()
    assert first[0].tobytes() == second[0].tobytes()
    assert first[1:] == second[1:] and len(encoder.calls) == before
    assert next(instance.iris_3b_components["transformer"].parameters()).device.type == "cpu"


def test_encoding_failure_offloads_and_does_not_publish_partial_cache():
    instance, encoder = setup()
    def fail(prompt):
        raise RuntimeError("encoder failed")
    encoder.null = fail
    with pytest.raises(RuntimeError, match="encoder failed"):
        conditions(instance)
    assert encoder.moves[-1] == "cpu" and len(generation_prompt_cache) == 0


@pytest.mark.parametrize("extra", [
    {"cfg_scale": 1., "cfg_schedule_type": "linear"},
    {"nag_enable": True, "nag_scale": 2., "nag_negative_prompt": "bad fox"},
])
def test_native_guidance_branches_match_cached_output(extra):
    instance, encoder = setup()
    params = request() | extra
    first = instance._generate_txt2img_iris_3b(params)
    before = len(encoder.calls)
    second = instance._generate_txt2img_iris_3b(params)
    assert first[0].tobytes() == second[0].tobytes()
    assert len(encoder.calls) == before


def test_cached_generation_cancel_restores_model_and_can_retry():
    from core.models.iris_3b.runtime import IrisCancelled
    instance, encoder = setup()
    expected = instance._generate_txt2img_iris_3b(request())[0]
    before = len(encoder.calls)
    def stop(*args):
        instance.cancel_requested = True
    with pytest.raises(IrisCancelled):
        instance._generate_txt2img_iris_3b(request(), step_callback=stop)
    assert len(encoder.calls) == before and encoder.moves[-1] == "cpu"
    assert next(instance.iris_3b_components["transformer"].parameters()).device.type == "cpu"
    instance.cancel_requested = False
    result = instance._generate_txt2img_iris_3b(request())[0]
    assert result.tobytes() == expected.tobytes() and len(encoder.calls) == before


def test_tokenizer_metadata_change_invalidates():
    from types import SimpleNamespace
    instance, encoder = setup()
    encoder.tokenizer = SimpleNamespace(name_or_path="local", vocab_size=100)
    conditions(instance)
    encoder.tokenizer.vocab_size = 101
    conditions(instance)
    assert len(encoder.calls) == 4


def test_adapter_cache_identity_and_bypass_keep_base_entry_independent():
    instance, encoder = setup()
    from api.param_defaults import image_defaults_for_arch
    values = image_defaults_for_arch("iris_3b") | request()
    guidance = resolve_guidance(values) | resolve_nag(values)
    cfg = instance.iris_3b_components["config"].text_encoder
    def run(**kwargs):
        return encode_conditioning(encoder, cfg, values, guidance, "cpu", "model-a", **kwargs)[0].embeddings
    baseline = run().clone()
    encoder.positive.embeddings.add_(1)
    adapted = run(cache_identity=("adapter-digest", .5, True)).clone()
    assert not torch.equal(adapted, baseline)
    encoder.positive.embeddings.add_(1)
    assert torch.equal(run(cache_identity=("adapter-digest", .5, True)), adapted)
    live = run(cache_enabled=False).clone()
    assert not torch.equal(live, adapted)
    encoder.positive.embeddings.add_(1)
    assert not torch.equal(run(cache_enabled=False), live)
    assert torch.equal(run(), baseline)
    assert torch.equal(run(cache_identity=("adapter-digest", .5, True)), adapted)
    assert encoder.moves[-1] == "cpu"
