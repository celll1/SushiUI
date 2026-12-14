"""Public generation partitions, target-boundary estimates and one refiner per CFG side."""
from pathlib import Path

import pytest
import torch
import yaml

from core.models.anima.partition_generation import AnimaPartitionExecutor, generation_model, normalize_partition_config
from anima_local_refiner_test import tiny, equip


def settings(halo=0):
    return dict(mode="manual", halo_tokens=halo,
                layout=dict(axis="x", ratio=.5, first=None, second=None))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("refiner", [False, True])
def test_partition_assembles_target_prediction_and_hidden_before_refining(dtype, refiner):
    from core.inference.qwen_image_21_partition import resolve_partition_plan
    from core.training.partition import PartitionBox
    model = tiny(dtype).eval()
    if refiner:
        equip(model)
        torch.nn.init.normal_(model.latent_detail_refiner.out.weight, std=.02)
    x, t, text = torch.randn(2, 4, 1, 14, 22).to(dtype), torch.tensor([.2, .8]).to(dtype), torch.randn(2, 3, 12).to(dtype)
    mask = x.new_zeros(2, 1, 14, 22)
    options = dict(anima_partition=settings())
    state = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        expected, hidden = torch.empty_like(x), None
        plan = resolve_partition_plan(settings(), 7, 11, grid_multiple=1)
        for core, box in zip(plan.cores, plan.inputs):
            ys, xs = slice(box.top*2, box.bottom*2), slice(box.left*2, box.right*2)
            value = model(x[..., ys, xs], t, text, padding_mask=mask[..., ys, xs],
                partition_box=PartitionBox(box.top, box.left, box.bottom, box.right),
                partition_full_latents=x, return_refiner_inputs=refiner)
            if refiner:
                value, features = value
                if hidden is None:
                    hidden = features.new_empty(2, 1, 7, 11, 24)
                hidden[:, :, core.top:core.bottom, core.left:core.right] = features
            expected[..., core.top*2:core.bottom*2, core.left*2:core.right*2] = value
        if refiner:
            from core.models.anima.local_refiner import refine
            expected = refine(model, x, expected, hidden, t)
        actual = AnimaPartitionExecutor(model, settings(), options=options)(x, t, text, padding_mask=mask,
            alignment_noise=torch.randn_like(x))
    torch.testing.assert_close(actual, expected)
    assert options["anima_partition_actual"]["patch_stride"] == 2
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in state.items())


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
@pytest.mark.parametrize("refiner", [False, True])
def test_public_sampling_runs_partition_for_each_cfg_side(route, refiner):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    model = tiny().eval()
    if refiner:
        equip(model)
        torch.nn.init.normal_(model.latent_detail_refiner.out.weight, std=.01)
    calls = []
    model.register_forward_pre_hook(lambda _model, args, kwargs: calls.append((args[0].shape, kwargs["partition_box"])), with_kwargs=True)
    cond = dict(prompt_embeds=torch.randn(1, 3, 12), t5_input_ids=None, t5_attn_mask=None, source_mask=None)
    uncond = dict(cond, prompt_embeds=torch.zeros(1, 3, 12))
    options = dict(anima_partition=settings())
    reported = []
    def callback(*args):
        pass
    callback.set_anima_partition = lambda value: reported.append(value)
    kwargs = dict(transformer=model, scheduler=AnimaFlowMatchScheduler(), cond_embeds=cond,
        uncond_embeds=uncond, num_inference_steps=2, guidance_scale=3., spectrum_params=options,
        generator=torch.Generator().manual_seed(7), device="cpu", dtype=torch.float32, step_callback=callback)
    if route == "txt2img":
        kwargs.update(height=224, width=352)
    else:
        kwargs.update(init_latents=torch.zeros(1, 4, 1, 14, 22), denoising_strength=1.)
    if route == "inpaint":
        kwargs["mask_latents"] = torch.ones(1, 1, 1, 14, 22)
    value = getattr(ops, "sample_"+route)(**kwargs)
    assert value.shape == (1, 4, 1, 14, 22) and torch.isfinite(value).all()
    assert len(calls) == 8
    assert options["anima_partition_actual"]["regions"]
    assert all(shape[-1] in (10, 12) for shape, _ in calls)
    assert len(reported) == 2 and all(value == options["anima_partition_actual"] for value in reported)


def test_off_identity_fallback_refusals_and_cancel():
    model = equip(tiny()).eval()
    assert generation_model(model, {}) is model
    for extra in (dict(wrapped=True),):
        with pytest.raises(ValueError):
            generation_model(model, dict(anima_partition=settings()), **extra)
    with pytest.raises(ValueError, match="caches"):
        AnimaPartitionExecutor(model, settings(), options=dict(spectrum_enable=True))
    def cancel():
        raise InterruptedError("cancelled")
    executor = AnimaPartitionExecutor(model, settings(), cancelled=cancel)
    with pytest.raises(InterruptedError):
        executor(torch.randn(1, 4, 1, 14, 22), torch.tensor([.4]), torch.randn(1, 3, 12))
    with pytest.raises(ValueError):
        normalize_partition_config(dict(halo_tokens=1))


def test_generation_uses_full_canvas_noise_estimate_on_both_boundaries_and_keeps_cfg_context_separate():
    from core.inference.qwen_image_21_partition import resolve_partition_plan
    model = equip(tiny()).eval()
    torch.nn.init.normal_(model.latent_detail_refiner.out.weight, std=.02)
    x, time, text = torch.randn(2, 4, 1, 20, 28), torch.tensor([.2, .9]), torch.randn(2, 3, 12)
    pair = model.vae_latent_bridge
    full_estimate = pair.noise_prior.estimate(x, time).squeeze(2)
    seen = []
    for name in ("flow_state", "flow_velocity"):
        original = getattr(pair, name)
        def capture(*args, _original=original, **kw):
            seen.append(kw["estimate"].clone())
            return _original(*args, **kw)
        setattr(pair, name, capture)
    executor = AnimaPartitionExecutor(model, settings(2))
    mask = x.new_zeros(2, 1, 20, 28)
    first = executor(x, time, text, padding_mask=mask, alignment_noise=torch.randn_like(x))
    plan = resolve_partition_plan(settings(2), 10, 14, grid_multiple=1)
    assert len(seen) == len(plan.cores)*2
    for i, box in enumerate(plan.inputs):
        expected = full_estimate[..., box.top*2:box.bottom*2, box.left*2:box.right*2]
        assert torch.equal(seen[2*i], expected) and torch.equal(seen[2*i+1], expected)
    second = executor(x, time, text, padding_mask=mask, alignment_noise=torch.randn_like(x)*9)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    uncond = executor(x, time, torch.zeros_like(text), padding_mask=mask)
    assert not torch.equal(first, uncond)


def test_api_defaults_openapi_forms_and_wrong_architecture_refusal():
    from api.param_defaults import GENERATION_DEFAULTS, OUTPAINT_DEFAULTS
    from api.routes import GenerationParams, _parse_anima_partition
    from fastapi import HTTPException
    assert GenerationParams.model_fields["anima_partition"].default == GENERATION_DEFAULTS["anima_partition"]
    assert OUTPAINT_DEFAULTS["anima_partition"] == GENERATION_DEFAULTS["anima_partition"]
    request = GenerationParams(prompt="test", anima_partition=settings())
    assert request.anima_partition["mode"] == "manual"
    with pytest.raises(HTTPException):
        _parse_anima_partition(settings(), arch="ming_image_01")
    root = Path(__file__).resolve().parents[2]
    schema = yaml.safe_load((root/"openapi.yaml").read_text(encoding="utf-8"))
    assert schema["components"]["schemas"]["GenerationParams"]["properties"]["anima_partition"]["default"] == GENERATION_DEFAULTS["anima_partition"]
    source = (root/"backend/api/routes.py").read_text(encoding="utf-8")
    assert source.count('anima_partition: str = Form(') == 4
    assert source.count('"anima_partition": _parse_anima_partition(anima_partition)') == 4


def test_backend_preflight_refuses_incompatible_paths_before_gpu_staging():
    from core.pipeline_backends.anima import AnimaMixin
    from api.error_handlers import ValidationError
    mixin = AnimaMixin()
    mixin.anima_components = dict(transformer=tiny())
    mixin._anima_partition_preflight({})
    for extra in (dict(spectrum_enable=True),
                  dict(controlnet_images=[{"is_reference_guide": True}]),
                  dict(controlnet_images=[{"is_reference_guide": False}]),
                  dict(nag_enable=True, nag_scale=3., negative_prompt="negative")):
        with pytest.raises(ValidationError):
            mixin._anima_partition_preflight(dict(anima_partition=settings(), **extra))
    # Plain NegPip is supported in partitioned generation via _NegPipPartitionDriver.
    mixin._anima_partition_preflight(dict(anima_partition=settings(), prompt="(negative: -1)"))
    source = (Path(__file__).resolve().parents[1]/"core/pipeline_backends/anima.py").read_text(encoding="utf-8")
    assert source.count("self._anima_partition_preflight(params, prompt_schedule)") == 3


def test_auto_replans_for_loop_canvas_and_preserves_installed_lora():
    from core.adapters.composite import CompositeAdapterLayer
    from core.adapters.layers import LoRALinearLayer
    model = tiny().eval()
    base = model.final_layer.linear
    branch = LoRALinearLayer(base, rank=2, alpha=2, lora_name="synthetic")
    torch.nn.init.normal_(branch.lora_up.weight, std=.1)
    composite = CompositeAdapterLayer.attach(model.final_layer, "linear")
    composite.add_branch("synthetic", branch, strength=1.)
    options = dict(anima_partition=dict(mode="auto", max_target_tokens=64, halo_tokens=0))
    executor = generation_model(model, options)
    time, text = torch.tensor([.4]), torch.randn(1, 3, 12)
    for height, width, split in [(16, 16, False), (16, 32, True), (16, 16, False)]:
        x = torch.randn(1, 4, 1, height, width)
        baseline = executor(x, time, text, padding_mask=x.new_zeros(1, 1, height, width))
        assert ("anima_partition_actual" in options) == split
        if split:
            actual = options["anima_partition_actual"]
            assert actual["patch_height"] == 8 and actual["patch_width"] == 16
            assert actual["largest_input_tokens"] <= 64 and len(actual["regions"]) == 2
        branch.scale = 0.
        without = executor(x, time, text, padding_mask=x.new_zeros(1, 1, height, width))
        branch.scale = 1.
        assert not torch.equal(baseline, without)
        assert torch.isfinite(baseline).all()
        assert model.final_layer.linear is composite


@pytest.mark.parametrize("split", [False, True])
def test_outpaint_persists_executed_geometry_and_clears_old_geometry(split):
    import inspect
    from PIL import Image
    from api.param_defaults import OUTPAINT_DEFAULTS
    from core.pipeline import DiffusionPipelineManager
    actual = dict(patch_height=2, patch_width=2, regions=[dict(core=dict(top=0, left=0, bottom=2, right=1)),
        dict(core=dict(top=0, left=1, bottom=2, right=2))])
    class Harness:
        is_moss_image_model = is_ming_image_01_model = False
        def _validate_ming_partition_arch(self, params):
            pass
        def generate_inpaint(self, work, canvas, mask, **kwargs):
            if split:
                work["anima_partition_actual"] = actual
            else:
                work.pop("anima_partition_actual", None)
            return canvas, 7, 9
    params = dict(OUTPAINT_DEFAULTS, canvas_width=32, canvas_height=32,
        place_x=8, place_y=8, place_width=16, place_height=16, mask_blur=0,
        outpaint_preserve_mode="exact", outpaint_seam_fix=False, anima_partition_actual={"stale": True})
    image, seed, ancestral_seed = inspect.unwrap(DiffusionPipelineManager.generate_outpaint)(
        Harness(), params, Image.new("RGB", (16, 16)))
    assert image.size == (32, 32) and (seed, ancestral_seed) == (7, 9)
    assert params.get("anima_partition_actual") == (actual if split else None)
    assert "_outpaint_noise_init" not in params


@pytest.mark.parametrize("split", [False, True])
def test_outpaint_persists_executed_geometry_and_clears_old_geometry(split):
    import inspect
    from PIL import Image
    from api.param_defaults import OUTPAINT_DEFAULTS
    from core.pipeline import DiffusionPipelineManager
    actual = dict(patch_height=2, patch_width=2, regions=[dict(core=dict(top=0, left=0, bottom=2, right=1)),
        dict(core=dict(top=0, left=1, bottom=2, right=2))])
    class Harness:
        is_moss_image_model = is_ming_image_01_model = False
        def _validate_ming_partition_arch(self, params):
            pass
        def generate_inpaint(self, work, canvas, mask, **kwargs):
            if split:
                work["anima_partition_actual"] = actual
            else:
                work.pop("anima_partition_actual", None)
            return canvas, 7, 9
    params = dict(OUTPAINT_DEFAULTS, canvas_width=32, canvas_height=32,
        place_x=8, place_y=8, place_width=16, place_height=16, mask_blur=0,
        outpaint_preserve_mode="exact", outpaint_seam_fix=False, anima_partition_actual={"stale": True})
    image, seed, ancestral_seed = inspect.unwrap(DiffusionPipelineManager.generate_outpaint)(
        Harness(), params, Image.new("RGB", (16, 16)))
    assert image.size == (32, 32) and (seed, ancestral_seed) == (7, 9)
    assert params.get("anima_partition_actual") == (actual if split else None)
    assert "_outpaint_noise_init" not in params
