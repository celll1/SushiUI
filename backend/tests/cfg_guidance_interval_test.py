"""Opt-in Anima guidance interval: CFG=1 and no negative forward above sigma_max."""
import asyncio
import inspect
from pathlib import Path

import pytest
import torch
import yaml

from api.param_defaults import GENERATION_DEFAULTS
from core.inference.initial_cfg import guidance_active, validate_initial_cfg
from core.models.anima import anima_pipeline_ops as ops
from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler

KEYS = ("cfg_guidance_interval_enabled", "cfg_guidance_interval_sigma_max")


def settings(**extra):
    return {**GENERATION_DEFAULTS, "cfg_guidance_interval_enabled": True, **extra}


def _sigmas(steps):
    scheduler = AnimaFlowMatchScheduler()
    scheduler.set_timesteps(steps, torch.device("cpu"), shift=GENERATION_DEFAULTS["timestep_shift"])
    return scheduler.sigmas[:-1].tolist()


@pytest.mark.parametrize("route,strength", [("txt2img", 1), ("img2img", 1), ("img2img", .5), ("inpaint", 1)])
def test_sampler_skips_negative_forward_only_above_interval(route, strength):
    cond = dict(prompt_embeds=torch.tensor(1.), t5_input_ids=None, t5_attn_mask=None, source_mask=None)
    uncond = dict(cond, prompt_embeds=torch.tensor(0.))
    contexts = []

    class Denoiser:
        in_channels = 4
        patch_spatial = 2

        def modules(self):
            return ()

        def __call__(self, *, x, context, **kw):
            contexts.append(context.item())
            return torch.full_like(x, context.item())

    base = dict(transformer=Denoiser(), cond_embeds=cond, uncond_embeds=uncond, num_inference_steps=20,
                guidance_scale=7, device="cpu", dtype=torch.bfloat16, spectrum_params={},
                timestep_shift=GENERATION_DEFAULTS["timestep_shift"])
    if route == "txt2img":
        base.update(height=32, width=32)
    else:
        base.update(init_latents=torch.zeros(1, 4, 1, 4, 4), denoising_strength=strength)
    if route == "inpaint":
        base["mask_latents"] = torch.ones(1, 1, 1, 4, 4)

    def run(**cfg):
        contexts.clear()
        out = getattr(ops, "sample_" + route)(**base, scheduler=AnimaFlowMatchScheduler(),
            generator=torch.Generator().manual_seed(42), advanced_cfg={**GENERATION_DEFAULTS, **cfg})
        return out, list(contexts)

    plain, plain_calls = run()
    full, full_calls = run(cfg_guidance_interval_enabled=True, cfg_guidance_interval_sigma_max=1.0)
    assert torch.equal(plain, full) and full_calls == plain_calls
    interval, calls = run(cfg_guidance_interval_enabled=True, cfg_guidance_interval_sigma_max=.95)
    skipped = plain_calls.count(0.) - calls.count(0.)
    assert calls.count(1.) == plain_calls.count(1.)
    if strength == 1:
        assert skipped == sum(s > .95 for s in _sigmas(20)) > 0
        assert not torch.equal(plain, interval) and torch.isfinite(interval).all()
    else:
        assert skipped == 0 and torch.equal(plain, interval)


def test_threshold_is_inclusive_and_disabled_is_always_active():
    assert guidance_active(.95, settings(cfg_guidance_interval_sigma_max=.95))
    assert not guidance_active(.951, settings(cfg_guidance_interval_sigma_max=.95))
    assert guidance_active(1, {**GENERATION_DEFAULTS})


@pytest.mark.parametrize("value", [0, -.1, 1.01, float("nan"), float("inf")])
def test_rejects_invalid_sigma(value):
    with pytest.raises(ValueError):
        validate_initial_cfg(settings(cfg_guidance_interval_sigma_max=value))


def test_rejects_other_architectures_and_interactive_preview():
    from api.routes import TrainingPreviewRequest
    with pytest.raises(ValueError):
        validate_initial_cfg(settings(), "sdxl")
    validate_initial_cfg({**GENERATION_DEFAULTS}, "sdxl")
    with pytest.raises(ValueError, match="periodic samples"):
        TrainingPreviewRequest(prompt="test", cfg_guidance_interval_enabled=True)


def test_defaults_spec_forms_and_sample_yaml():
    from api import routes
    from core.training.training_config import _build_sample_section
    from core.training.arch.base_arch import SampleContext
    from core.training.base_trainer import BaseTrainer
    spec = yaml.safe_load((Path(__file__).resolve().parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    schemas = spec["components"]["schemas"]
    for key in KEYS:
        default = GENERATION_DEFAULTS[key]
        assert routes.GenerationParams.model_fields[key].default == default
        assert routes.TrainingRunCreateRequest.model_fields["sample_" + key].default == default
        assert schemas["GenerationParams"]["properties"][key]["default"] == default
        assert schemas["GuidancePreviewRequest"]["properties"][key]["default"] == default
        for name in ("generate_txt2img", "generate_img2img", "generate_inpaint", "generate_outpaint"):
            assert inspect.signature(getattr(routes, name)).parameters[key].default.default == default
        assert inspect.signature(BaseTrainer._dispatch_sample).parameters[key].default == default
        assert SampleContext.__dataclass_fields__[key].default == default
    section = _build_sample_section({"sample_" + KEYS[0]: True}, [], "anima")
    assert section[KEYS[0]] is True
    assert all(key not in _build_sample_section({}, [], "sdxl") for key in KEYS)


def test_preview_marks_steps_without_cfg():
    from api.schema_routes import GuidancePreviewRequest, preview_guidance
    request = GuidancePreviewRequest(steps=20, cfg_scale=5, cfg_guidance_interval_enabled=True,
                                     cfg_guidance_interval_sigma_max=.95)
    points = asyncio.run(preview_guidance(request))["points"]
    assert [p["guidance_off"] for p in points] == [s > .95 for s in _sigmas(20)]
    assert all(p["cfg"] == (1 if p["guidance_off"] else 5) for p in points)


@pytest.mark.parametrize("enabled", [False, True])
def test_png_and_gallery_metadata_retain_the_same_settings(tmp_path, monkeypatch, enabled):
    from PIL import Image
    from utils import image_utils
    from database.models import GeneratedImage
    values = {KEYS[0]: enabled, KEYS[1]: GENERATION_DEFAULTS[KEYS[1]]}
    monkeypatch.setattr(image_utils.settings, "outputs_dir", str(tmp_path))
    filename = image_utils.save_image_with_metadata(Image.new("RGB", (2, 2)), values)
    with Image.open(tmp_path / filename) as image:
        for key in KEYS:
            assert image.info[key] == str(values[key])
    result = GeneratedImage(parameters=values).to_dict()
    for key in KEYS:
        assert result[key] == str(values[key])
