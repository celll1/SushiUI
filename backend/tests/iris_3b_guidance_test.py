"""Independent raw-velocity CFG oracles and native sampling parity."""

import math
import pytest
import torch

from core.models.iris_3b.guidance import GuidedSolver, resolve_guidance, requires_negative
from core.models.iris_3b.vendor.flow.solver import FlowDPMSolver


@pytest.mark.parametrize("kind", ["constant", "linear", "quadratic", "cosine", "exponential", "snr_based"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("base", [0., .5, 1., 3.])
def test_guided_output_matches_independent_formula(kind, dtype, base):
    x = torch.zeros(2, 3, 4, 4, dtype=dtype)
    u = torch.linspace(-2, 2, x.numel()).reshape_as(x).to(dtype).float()
    c = u * .5 + .75
    calls = []
    cond, uncond = torch.ones(2, 1), torch.zeros(2, 1)
    def predict(values, time, text):
        calls.append((values.shape[0], time.clone(), text.clone()))
        return c if text is cond else torch.cat([u, c])
    controls = resolve_guidance(dict(cfg_schedule_type=kind, cfg_schedule_min=.25,
        cfg_schedule_max=4., cfg_schedule_power=2.5, cfg_rescale_snr_alpha=.7))
    solver = GuidedSolver(predict, cfg_scale=base, controls=controls)
    out = solver._model_out(x, .6, cond, uncond)
    if kind == "constant":
        scale = base
        expected = c if base == 1 else u + scale * (c-u)
    else:
        progress = .4
        weights = {"linear": progress, "quadratic": progress ** 2.5,
                   "cosine": .5-.5*math.cos(math.pi*progress),
                   "exponential": math.expm1(2.5*progress)/math.expm1(2.5)}
        if kind == "snr_based":
            ratio = torch.linalg.vector_norm(c-u).item()/torch.linalg.vector_norm(u).item()
            scale = max(.25, min(4., base/(1+.7*ratio)))
        else:
            scale = .25 + 3.75 * weights[kind]
        expected = u + scale * (c-u)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert calls[0][0] == (2 if kind == "constant" and base == 1 else 4)
    assert calls[0][1].dtype == torch.float32
    assert requires_negative(base, controls) == (base != 1 or kind != "constant")


@pytest.mark.parametrize("percentile", [0., 50., 100.])
def test_threshold_per_sample_and_native_interval(percentile):
    cond, uncond = torch.ones(2, 1), torch.zeros(2, 1)
    out = torch.tensor([[-8., -2., 1., 4.], [-1., 0., 2., 16.]]).reshape(2,1,2,2)
    calls = []
    def predict(x, time, text):
        calls.append(x.shape[0])
        return out if text is cond else torch.cat([out, out])
    solver = GuidedSolver(predict, cfg_scale=3, controls=dict(
        cfg_schedule_type="linear", dynamic_threshold_percentile=percentile,
        dynamic_threshold_mimic_scale=2.))
    result = solver._model_out(torch.zeros_like(out), 1., cond, uncond)
    assert calls == [2]
    expected = out
    if percentile:
        threshold = torch.quantile(out.abs().flatten(1), percentile/100, dim=1).clamp_min(2).view(2,1,1,1)
        expected = torch.minimum(torch.maximum(out, -threshold), threshold)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_zero_unconditional_snr_uses_shared_fallback():
    solver = GuidedSolver(lambda x,t,y: torch.cat([torch.zeros(1,1,2,2), torch.ones(1,1,2,2)]),
        cfg_scale=3, controls=dict(cfg_schedule_type="snr_based", cfg_schedule_min=.25,
                                  cfg_rescale_snr_alpha=.7))
    result = solver._model_out(torch.zeros(1,1,2,2), .5, torch.ones(1,1), torch.zeros(1,1))
    assert torch.equal(result, torch.full_like(result, .25))


@pytest.mark.parametrize("params", [
    {"cfg_schedule_type":"bad"}, {"cfg_schedule_min":float("nan")},
    {"cfg_schedule_max":float("inf")}, {"cfg_schedule_power":0},
    {"cfg_schedule_type":"exponential", "cfg_schedule_power":701},
    {"cfg_rescale_snr_alpha":-1}, {"dynamic_threshold_percentile":101},
    {"dynamic_threshold_mimic_scale":0}, {"cfg_schedule_min":True},
])
def test_invalid_guidance_fails_before_text_encoder(params):
    from iris_3b_generation_test import manager, request
    instance = manager()
    with pytest.raises(ValueError):
        instance._generate_txt2img_iris_3b(request() | params)
    assert instance.iris_3b_components["text_encoder"].moves == []


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
@pytest.mark.parametrize("scale", [0., .5, 1., 3.])
def test_default_sampling_is_bit_exact_to_native_solver(monkeypatch, sampler, scale):
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b import runtime
    model, cfg, positive, negative = fixture_model()
    kwargs = dict(height=12, width=8, steps=4, cfg_scale=scale, seed=12,
                  device="cpu", sampler=sampler)
    actual = runtime.sample(model, cfg, positive, negative, **kwargs)
    class Native(FlowDPMSolver):
        def __init__(self, *args, controls=None, **kwargs):
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(runtime, "GuidedSolver", Native)
    expected = runtime.sample(model, cfg, positive, negative, **kwargs)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
def test_dynamic_pipeline_encodes_negative_at_unit_base(sampler):
    from iris_3b_generation_test import manager, request
    instance = manager()
    encoder = instance.iris_3b_components["text_encoder"]
    original = encoder.null
    nulls = []
    def null(prompt):
        nulls.append(prompt)
        return original(prompt)
    encoder.null = null
    steps = []
    image, seed, _ = instance._generate_txt2img_iris_3b(request() | dict(
        cfg_scale=1., cfg_schedule_type="linear", cfg_schedule_min=0.,
        cfg_schedule_max=.5, dynamic_threshold_percentile=50., sampler=sampler),
        step_callback=lambda i,n: steps.append((i,n)))
    assert len(nulls) == 1 and image.size == (8,12) and seed == 14
    assert steps == [(0,3), (1,3), (2,3)]
    assert encoder.moves[-1] == "cpu"


def test_generation_capabilities_open_while_training_sample_stays_gated():
    from api.arch_capabilities import ARCH_UNSUPPORTED, TRAINING_SAMPLE_SUPPORTED_PARAMS
    assert "cfg_schedule" not in ARCH_UNSUPPORTED["iris_3b"]
    assert "advanced_cfg" not in ARCH_UNSUPPORTED["iris_3b"]
    assert "sample_cfg_schedule_type" not in TRAINING_SAMPLE_SUPPORTED_PARAMS["iris_3b"]


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
def test_scheduled_inpaint_preserves_known_region_and_cancels(sampler):
    import numpy as np
    from PIL import Image
    from iris_3b_generation_test import manager, request
    from core.models.iris_3b.runtime import IrisCancelled
    instance = manager()
    source = Image.fromarray(np.arange(12*8*3, dtype=np.uint8).reshape(12,8,3))
    mask = np.zeros((12,8), dtype=np.uint8)
    mask[:,4:] = 255
    params = request() | dict(sampler=sampler, denoising_strength=.6,
        cfg_scale=1., cfg_schedule_type="cosine", cfg_schedule_min=.25,
        cfg_schedule_max=2., dynamic_threshold_percentile=90.)
    steps = []
    image, _, _ = instance._generate_inpaint_iris_3b(params, source, Image.fromarray(mask),
        step_callback=lambda i,n: steps.append((i,n)))
    assert np.array_equal(np.asarray(image)[:,:4], np.asarray(source)[:,:4])
    assert steps == [(0,2), (1,2)]
    def cancel(*args):
        instance.cancel_requested = True
    with pytest.raises(IrisCancelled):
        instance._generate_inpaint_iris_3b(params, source, Image.fromarray(mask),
                                          progress_callback=cancel)
    assert instance.iris_3b_components["text_encoder"].moves[-1] == "cpu"
    assert next(instance.iris_3b_components["transformer"].parameters()).device.type == "cpu"
