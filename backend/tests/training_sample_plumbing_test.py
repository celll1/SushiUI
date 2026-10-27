"""Regression coverage for common in-training sample defaults and plumbing."""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.param_defaults import (
    SENSENOVA_GENERATION_DEFAULTS,
    TRAINING_DEFAULTS,
    TRAINING_GUIDANCE_LOSS_DEFAULTS_BY_ARCH,
    TRAINING_SAMPLE_DEFAULTS_BY_ARCH,
    resolve_training_guidance_loss_defaults,
)
from api.routes import TrainingRunCreateRequest, get_training_defaults
from core.training.arch import ARCH_REGISTRY
from core.training.arch.base_arch import SampleContext
from core.training.arch.krea2 import Krea2ArchHandler
from core.training.arch.lens import LensArchHandler
from core.training.arch.minit2i import MiniT2IArchHandler
from core.training.arch.sd15 import SD15ArchHandler
from core.training.arch.sdxl import SDXLArchHandler
from core.training.arch.sensenova import SenseNovaArchHandler
from core.training.base_trainer import BaseTrainer
from core.training.controlnet_trainer import ControlNetTrainer
from core.training.train_runner import _resolve_training_sample_config
from core.training.training_config import TrainingConfigGenerator


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_KEYS = (
    "sample_every",
    "sample_prompts",
    "sample_width",
    "sample_height",
    "sample_steps",
    "sample_cfg_scale",
    "sample_sampler",
    "sample_schedule_type",
    "sample_cfg_schedule_type",
    "sample_cfg_schedule_min",
    "sample_cfg_schedule_max",
    "sample_cfg_schedule_power",
    "sample_cfg_rescale_snr_alpha",
    "sample_dynamic_threshold_percentile",
    "sample_dynamic_threshold_mimic_scale",
    "sample_nag_enable",
    "sample_nag_scale",
    "sample_nag_tau",
    "sample_nag_alpha",
    "sample_nag_sigma_end",
    "sample_nag_negative_prompt",
    "sample_seed",
    "sensenova_sample_timestep_shift",
    "sensenova_sample_img_cfg_scale",
    "sensenova_sample_cfg_norm",
)


class _ConcreteTrainer(BaseTrainer):
    def setup_trainable_parameters(self):
        return []

    def save_checkpoint(self, *args, **kwargs):
        raise NotImplementedError

    def load_checkpoint(self, *args, **kwargs):
        raise NotImplementedError


def test_training_request_sample_defaults_match_ssot():
    request = TrainingRunCreateRequest(training_method="lora", base_model_path="model")
    for key in SAMPLE_KEYS:
        assert getattr(request, key) == TRAINING_DEFAULTS[key], key

    request.sample_prompts[0]["positive"] = "mutated"
    fresh = TrainingRunCreateRequest(training_method="lora", base_model_path="model")
    assert fresh.sample_prompts == TRAINING_DEFAULTS["sample_prompts"]


@pytest.mark.parametrize(
    "generator",
    [
        TrainingConfigGenerator.generate_lora_config,
        TrainingConfigGenerator.generate_relora_config,
        TrainingConfigGenerator.generate_full_finetune_config,
        TrainingConfigGenerator.generate_controlnet_config,
    ],
)
def test_generated_sample_sections_use_ssot_defaults(generator):
    text = generator(
        {"total_steps": 1},
        run_name="sample-defaults",
        base_model_path="model.safetensors",
        output_dir="output",
        dataset_path="dataset",
    )
    sample = yaml.safe_load(text)["config"]["process"][0]["sample"]
    expected = {
        "sample_every": TRAINING_DEFAULTS["sample_every"],
        "prompts": TRAINING_DEFAULTS["sample_prompts"],
        "width": TRAINING_DEFAULTS["sample_width"],
        "height": TRAINING_DEFAULTS["sample_height"],
        "sample_steps": TRAINING_DEFAULTS["sample_steps"],
        "guidance_scale": TRAINING_DEFAULTS["sample_cfg_scale"],
        "sampler": TRAINING_DEFAULTS["sample_sampler"],
        "schedule_type": TRAINING_DEFAULTS["sample_schedule_type"],
        "cfg_schedule_type": TRAINING_DEFAULTS["sample_cfg_schedule_type"],
        "cfg_schedule_min": TRAINING_DEFAULTS["sample_cfg_schedule_min"],
        "cfg_schedule_max": TRAINING_DEFAULTS["sample_cfg_schedule_max"],
        "cfg_schedule_power": TRAINING_DEFAULTS["sample_cfg_schedule_power"],
        "cfg_rescale_snr_alpha": TRAINING_DEFAULTS["sample_cfg_rescale_snr_alpha"],
        "dynamic_threshold_percentile": TRAINING_DEFAULTS["sample_dynamic_threshold_percentile"],
        "dynamic_threshold_mimic_scale": TRAINING_DEFAULTS["sample_dynamic_threshold_mimic_scale"],
        "nag_enable": TRAINING_DEFAULTS["sample_nag_enable"],
        "nag_scale": TRAINING_DEFAULTS["sample_nag_scale"],
        "nag_tau": TRAINING_DEFAULTS["sample_nag_tau"],
        "nag_alpha": TRAINING_DEFAULTS["sample_nag_alpha"],
        "nag_sigma_end": TRAINING_DEFAULTS["sample_nag_sigma_end"],
        "nag_negative_prompt": TRAINING_DEFAULTS["sample_nag_negative_prompt"],
        "seed": TRAINING_DEFAULTS["sample_seed"],
        "sensenova_timestep_shift": TRAINING_DEFAULTS["sensenova_sample_timestep_shift"],
        "sensenova_img_cfg_scale": TRAINING_DEFAULTS["sensenova_sample_img_cfg_scale"],
        "sensenova_cfg_norm": TRAINING_DEFAULTS["sensenova_sample_cfg_norm"],
    }
    for key, value in expected.items():
        assert sample[key] == value, key


def test_runner_resolves_and_preserves_sampler_and_schedule():
    resolved = _resolve_training_sample_config(
        {"sample": {
            "sampler": "dpmpp_2m", "schedule_type": "karras",
            "cfg_schedule_type": "cosine", "cfg_schedule_min": 1.25,
            "cfg_schedule_max": 6.5, "cfg_schedule_power": 3.0,
            "cfg_rescale_snr_alpha": 0.4, "dynamic_threshold_percentile": 99.5,
            "dynamic_threshold_mimic_scale": 6.0, "nag_enable": True,
            "nag_scale": 4.0, "nag_tau": 3.0, "nag_alpha": 0.5,
            "nag_sigma_end": 2.0, "nag_negative_prompt": "artifact",
        }}
    )
    assert resolved["sampler"] == "dpmpp_2m"
    assert resolved["schedule_type"] == "karras"
    assert resolved["cfg_schedule_type"] == "cosine"
    assert resolved["cfg_schedule_max"] == 6.5
    assert resolved["dynamic_threshold_percentile"] == 99.5
    assert resolved["nag_enable"] is True
    assert resolved["nag_negative_prompt"] == "artifact"
    assert resolved["seed"] == TRAINING_DEFAULTS["sample_seed"]
    assert resolved["prompts"] == TRAINING_DEFAULTS["sample_prompts"]
    assert resolved["sensenova_timestep_shift"] == TRAINING_DEFAULTS["sensenova_sample_timestep_shift"]
    assert resolved["sensenova_img_cfg_scale"] == TRAINING_DEFAULTS["sensenova_sample_img_cfg_scale"]
    assert resolved["sensenova_cfg_norm"] == TRAINING_DEFAULTS["sensenova_sample_cfg_norm"]


def test_runner_resolves_legacy_sensenova_yaml_with_arch_defaults():
    resolved = _resolve_training_sample_config({"sample": {}}, "sensenova")
    assert resolved["sample_steps"] == SENSENOVA_GENERATION_DEFAULTS["steps"]
    assert resolved["guidance_scale"] == SENSENOVA_GENERATION_DEFAULTS["cfg_scale"]

    explicit = _resolve_training_sample_config(
        {"sample": {"sample_steps": 12, "guidance_scale": 2.0}}, "sensenova"
    )
    assert explicit["sample_steps"] == 12
    assert explicit["guidance_scale"] == 2.0


def test_all_training_method_calls_forward_sampler_and_schedule():
    source = (ROOT / "backend/core/training/train_runner.py").read_text(encoding="utf-8")
    assert source.count("sample_sampler=sample_sampler") == 4
    assert source.count("sample_schedule_type=sample_schedule_type") == 4
    assert source.count("sensenova_sample_timestep_shift=sensenova_sample_timestep_shift") == 4
    assert source.count("sensenova_sample_img_cfg_scale=sensenova_sample_img_cfg_scale") == 4
    assert source.count("sensenova_sample_cfg_norm=sensenova_sample_cfg_norm") == 4


def test_base_trainer_sample_defaults_match_ssot():
    parameters = inspect.signature(BaseTrainer.train).parameters
    assert parameters["sample_every_n_steps"].default == TRAINING_DEFAULTS["sample_every"]
    assert parameters["sample_guidance_scale"].default == TRAINING_DEFAULTS["sample_cfg_scale"]
    assert parameters["sample_steps"].default == TRAINING_DEFAULTS["sample_steps"]
    assert parameters["sample_width"].default == TRAINING_DEFAULTS["sample_width"]
    assert parameters["sample_height"].default == TRAINING_DEFAULTS["sample_height"]
    assert parameters["sample_seed"].default == TRAINING_DEFAULTS["sample_seed"]
    assert parameters["sample_sampler"].default == TRAINING_DEFAULTS["sample_sampler"]
    assert parameters["sample_schedule_type"].default == TRAINING_DEFAULTS["sample_schedule_type"]
    assert parameters["sensenova_sample_timestep_shift"].default == TRAINING_DEFAULTS["sensenova_sample_timestep_shift"]
    assert parameters["sensenova_sample_img_cfg_scale"].default == TRAINING_DEFAULTS["sensenova_sample_img_cfg_scale"]
    assert parameters["sensenova_sample_cfg_norm"].default == TRAINING_DEFAULTS["sensenova_sample_cfg_norm"]


def test_sensenova_omitted_sample_defaults_use_generation_defaults():
    text = TrainingConfigGenerator.generate_lora_config(
        {"total_steps": 1, "_explicit_fields": ["total_steps"]},
        run_name="sensenova-sample-defaults",
        base_model_path="SenseNova-U1.5.safetensors",
        output_dir="output",
        dataset_path="dataset",
    )
    sample = yaml.safe_load(text)["config"]["process"][0]["sample"]
    assert sample["sample_steps"] == SENSENOVA_GENERATION_DEFAULTS["steps"]
    assert sample["guidance_scale"] == SENSENOVA_GENERATION_DEFAULTS["cfg_scale"]
    assert sample["sensenova_timestep_shift"] == SENSENOVA_GENERATION_DEFAULTS["timestep_shift"]
    assert sample["sensenova_img_cfg_scale"] == SENSENOVA_GENERATION_DEFAULTS["img_cfg_scale"]
    assert sample["sensenova_cfg_norm"] == SENSENOVA_GENERATION_DEFAULTS["cfg_norm"]


def test_sensenova_explicit_sample_steps_and_cfg_are_preserved():
    text = TrainingConfigGenerator.generate_full_finetune_config(
        {
            "total_steps": 1,
            "sample_steps": 9,
            "sample_cfg_scale": 2.5,
            "_explicit_fields": ["total_steps", "sample_steps", "sample_cfg_scale"],
        },
        run_name="sensenova-explicit-sample",
        base_model_path="SenseNova-U1.5.safetensors",
        output_dir="output",
        dataset_path="dataset",
    )
    sample = yaml.safe_load(text)["config"]["process"][0]["sample"]
    assert sample["sample_steps"] == 9
    assert sample["guidance_scale"] == 2.5


def test_training_defaults_schema_serves_sample_overlay():
    import asyncio

    payload = asyncio.run(get_training_defaults())
    assert payload["_sample_defaults_by_arch"] == TRAINING_SAMPLE_DEFAULTS_BY_ARCH
    assert payload["_guidance_loss_defaults_by_arch"] == TRAINING_GUIDANCE_LOSS_DEFAULTS_BY_ARCH


def test_qwen_guidance_default_and_explicit_ordinary_loss():
    params = TrainingRunCreateRequest(
        training_method="lora", base_model_path=r"M:\model\qwen21\original"
    )
    resolved = resolve_training_guidance_loss_defaults(
        params.model_dump(), params.model_fields_set, "qwen_image_21"
    )
    assert resolved["guidance_loss_weight"] == 1.0
    assert resolve_training_guidance_loss_defaults(
        params.model_dump(), params.model_fields_set, "sdxl"
    )["guidance_loss_weight"] == 0.0

    for key in ("guidance_loss_weight", "qwen_guidance_loss_weight"):
        explicit = TrainingRunCreateRequest(
            training_method="lora", base_model_path=r"M:\model\qwen21\original", **{key: 0.0},
        )
        assert resolve_training_guidance_loss_defaults(
            explicit.model_dump(), explicit.model_fields_set, "qwen_image_21"
        )["guidance_loss_weight"] == 0.0


def test_legacy_guidance_keys_alias_and_conflict():
    request = TrainingRunCreateRequest(
        training_method="lora", base_model_path="offline",
        qwen_guidance_loss_scale=5.0, qwen_guidance_loss_mix_mode="blend",
    )
    assert (request.guidance_loss_scale, request.guidance_loss_mix_mode) == (5.0, "blend")
    assert request.qwen_guidance_loss_scale is None
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(training_method="lora", base_model_path="offline",
                                 guidance_loss_scale=4.0, qwen_guidance_loss_scale=5.0)


def test_qwen_config_uses_full_guidance_only_for_new_omitted_loss(monkeypatch):
    from core.model_loader import ModelLoader

    monkeypatch.setattr(ModelLoader, "detect_model_type", lambda path: "qwen_image_21")
    request = TrainingRunCreateRequest(
        training_method="lora", base_model_path=r"M:\model\qwen21\original",
        total_steps=1,
    )
    payload = request.model_dump()
    payload["_explicit_fields"] = sorted(request.model_fields_set)
    text = TrainingConfigGenerator.generate_lora_config(
        payload, run_name="qwen-guidance-default", base_model_path=request.base_model_path,
        output_dir="output", dataset_path="dataset",
    )
    train = yaml.safe_load(text)["config"]["process"][0]["train"]
    assert train["guidance_loss_weight"] == 1.0
    assert train["guidance_loss_mix_mode"] == "stochastic"

    payload["guidance_loss_weight"] = 0.0
    payload["_explicit_fields"].append("guidance_loss_weight")
    ordinary = TrainingConfigGenerator.generate_lora_config(
        payload, run_name="qwen-ordinary-explicit", base_model_path=request.base_model_path,
        output_dir="output", dataset_path="dataset",
    )
    assert yaml.safe_load(ordinary)["config"]["process"][0]["train"]["guidance_loss_weight"] == 0.0


def test_dispatch_and_sd_handlers_forward_sampler_and_schedule():
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.arch = SimpleNamespace(sample=Mock(return_value="sample"))
    assert trainer._dispatch_sample(
        "prompt",
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=4.0,
        seed=1,
        sampler="dpmpp_2m",
        schedule_type="karras",
    ) == "sample"
    context = trainer.arch.sample.call_args.args[1]
    assert context.sampler == "dpmpp_2m"
    assert context.schedule_type == "karras"

    context = SampleContext(
        prompt="prompt",
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=4.0,
        seed=1,
        sampler="dpmpp_2m",
        schedule_type="karras",
    )
    for handler_type in (SD15ArchHandler, SDXLArchHandler):
        target = SimpleNamespace(generate_sample=Mock(return_value="sample"))
        assert handler_type().sample(target, context) == "sample"
        assert target.generate_sample.call_args.kwargs["sampler"] == "dpmpp_2m"
        assert target.generate_sample.call_args.kwargs["schedule_type"] == "karras"


def test_sensenova_handler_forwards_preview_specific_controls():
    context = SampleContext(
        prompt="prompt",
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=4.0,
        seed=1,
        sensenova_timestep_shift=6.0,
        sensenova_img_cfg_scale=1.75,
        sensenova_cfg_norm="none",
    )
    trainer = SimpleNamespace()
    with pytest.MonkeyPatch.context() as monkeypatch:
        from core.training.ops import sensenova_ops

        generate = Mock(return_value="sample")
        monkeypatch.setattr(sensenova_ops, "generate_sample", generate)
        assert SenseNovaArchHandler().sample(trainer, context) == "sample"
    assert generate.call_args.kwargs["timestep_shift"] == 6.0
    assert generate.call_args.kwargs["img_cfg_scale"] == 1.75
    assert generate.call_args.kwargs["cfg_norm"] == "none"


def test_sd_and_controlnet_scheduler_creation_uses_selected_sampler():
    sd_source = (ROOT / "backend/core/training/ops/sd_sdxl_ops.py").read_text(
        encoding="utf-8"
    )
    controlnet_source = (
        ROOT / "backend/core/training/controlnet_trainer.py"
    ).read_text(encoding="utf-8")
    assert sd_source.count("sampler=sampler") == 2
    assert controlnet_source.count("sampler=sampler") >= 6
    assert 'sampler="euler"' not in sd_source
    assert 'sampler="euler"' not in controlnet_source


def test_frontend_sample_fallbacks_do_not_diverge_from_default_object():
    source = (
        ROOT / "frontend/src/components/training/TrainingConfig.tsx"
    ).read_text(encoding="utf-8")
    assert 'params.sample_schedule_type ?? "uniform"' not in source
    assert 'updateParam("sample_seed", 42)' not in source
    for key in ("sample_every", "sample_width", "sample_height", "sample_seed"):
        assert f'updateParam("{key}", DEFAULT_PARAMS.{key})' in source
    assert 'updateParam("sample_steps", sampleStepsDefault)' in source
    assert 'updateParam("sample_cfg_scale", sampleCfgScaleDefault)' in source


def test_sd_advanced_sample_controls_are_threaded_and_capability_gated():
    defaults_source = (ROOT / "backend/api/param_defaults.py").read_text(encoding="utf-8")
    config_source = (ROOT / "backend/core/training/training_config.py").read_text(encoding="utf-8")
    runner_source = (ROOT / "backend/core/training/train_runner.py").read_text(encoding="utf-8")
    sd_source = (ROOT / "backend/core/training/ops/sd_sdxl_ops.py").read_text(encoding="utf-8")
    controlnet_source = (ROOT / "backend/core/training/controlnet_trainer.py").read_text(encoding="utf-8")
    capabilities_source = (ROOT / "backend/api/arch_capabilities.py").read_text(encoding="utf-8")
    frontend_source = (ROOT / "frontend/src/components/training/TrainingConfig.tsx").read_text(encoding="utf-8")
    keys = (
        "cfg_schedule_type", "cfg_schedule_min", "cfg_schedule_max", "cfg_schedule_power",
        "cfg_rescale_snr_alpha", "dynamic_threshold_percentile", "dynamic_threshold_mimic_scale",
        "nag_enable", "nag_scale", "nag_tau", "nag_alpha", "nag_sigma_end", "nag_negative_prompt",
    )
    # The three generators reach the sample section through ONE arch-gated
    # builder (training_config._build_sample_section), so the key appears once
    # in the generator rather than three times -- see
    # training_sample_arch_gate_test for what the gate withholds and why.
    assert config_source.count('"sample": _build_sample_section(') == 3
    for key in keys:
        sample_key = f"sample_{key}"
        assert f'"{sample_key}": GENERATION_DEFAULTS["{key}"]' in defaults_source
        assert f'"{key}"' in config_source
        assert runner_source.count(f'sample_{key}=sample_config["{key}"]') == 4
        assert sample_key in capabilities_source
        assert sample_key in frontend_source
        if key != "nag_negative_prompt":
            assert f"{key}={key}" in sd_source
            assert controlnet_source.count(f"{key}={key}") >= 2
    assert "effective_nag_negative = nag_negative_prompt or negative_prompt" in sd_source
    assert "effective_nag_negative = nag_negative_prompt or negative_prompt" in controlnet_source


def test_controlnet_nag_empty_prompt_falls_back_and_aligns_chunks():
    trainer = ControlNetTrainer.__new__(ControlNetTrainer)
    trainer.is_sdxl = False
    trainer.encode_prompt = Mock(return_value=torch.ones(1, 3, 4))
    positive = torch.zeros(1, 5, 4)
    negative = torch.zeros(1, 2, 4)
    positive, negative, nag, pooled = trainer._prepare_sample_guidance_embeddings(
        positive, negative, "main negative", True, "",
    )
    trainer.encode_prompt.assert_called_once_with("main negative", requires_grad=False)
    assert positive.shape == negative.shape == nag.shape == (1, 5, 4)
    assert pooled is None


def test_random_sample_seed_is_concrete_and_matches_saved_metadata(tmp_path, monkeypatch):
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.output_dir = tmp_path
    trainer.run_id = 7
    trainer.log_prefix = "[test]"
    trainer._sample_prompts = [{"positive": "one", "negative": "none"}]
    trainer._dispatch_sample = Mock(return_value=Image.new("RGB", (8, 8)))
    trainer._mark_step0_sample_done = Mock()

    draw = Mock(return_value=123456789)
    monkeypatch.setattr("core.training.base_trainer.secrets.randbelow", draw)
    trainer._run_step0_sample_if_due(
        sample_every_n_steps=10,
        sample_width=64,
        sample_height=64,
        sample_guidance_scale=4.0,
        sample_steps=2,
        sample_seed=-1,
        sample_sampler="euler",
        sample_schedule_type="uniform",
        sample_cfg_schedule_type="cosine",
        sample_cfg_schedule_min=1.5,
        sample_cfg_schedule_max=6.0,
        sample_cfg_schedule_power=2.5,
        sample_cfg_rescale_snr_alpha=0.2,
        sample_dynamic_threshold_percentile=99.5,
        sample_dynamic_threshold_mimic_scale=6.5,
        sample_nag_enable=True,
        sample_nag_scale=4.5,
        sample_nag_tau=3.0,
        sample_nag_alpha=0.3,
        sample_nag_sigma_end=2.0,
        sample_nag_negative_prompt="bad anatomy",
        sensenova_sample_timestep_shift=3.0,
        sensenova_sample_img_cfg_scale=1.0,
        sensenova_sample_cfg_norm="global",
        global_step=0,
    )

    assert draw.call_args.args == (2**32,)
    assert trainer._dispatch_sample.call_args.kwargs["seed"] == 123456789
    assert trainer._dispatch_sample.call_args.kwargs["cfg_schedule_type"] == "cosine"
    assert trainer._dispatch_sample.call_args.kwargs["nag_negative_prompt"] == "bad anatomy"
    from api.training_media import cached_sample_params
    saved = cached_sample_params(tmp_path / "samples" / "step_000000_sample_0.webp")
    assert saved["seed"] == "123456789"
    assert saved["dynamic_threshold_percentile"] == "99.5"
    assert saved["nag_enable"] == "True"


def test_random_sample_seed_draws_separately_for_prompts(monkeypatch):
    draws = Mock(side_effect=[101, 202])
    monkeypatch.setattr("core.training.base_trainer.secrets.randbelow", draws)
    seeds = [_ConcreteTrainer._resolve_sample_seed(-1) for _prompt in ("one", "two")]
    assert seeds == [101, 202]
    assert draws.call_count == 2


def test_fixed_sample_seed_does_not_draw(monkeypatch):
    draw = Mock()
    monkeypatch.setattr("core.training.base_trainer.secrets.randbelow", draw)
    assert _ConcreteTrainer._resolve_sample_seed(42) == 42
    draw.assert_not_called()


def test_generate_sample_forwards_step_progress_callback_to_sd_sdxl_ops(monkeypatch):
    """base_trainer.generate_sample() must hand step_progress_callback through
    to ops.sd_sdxl_ops.generate_sample() unchanged -- the only place the real
    denoise loop's per-step callback is wired in."""
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.is_moss_image = False
    from core.training.ops import sd_sdxl_ops

    generate = Mock(return_value="sample")
    monkeypatch.setattr(sd_sdxl_ops, "generate_sample", generate)
    callback = Mock()
    result = trainer.generate_sample("prompt", step_progress_callback=callback)
    assert result == "sample"
    assert generate.call_args.kwargs["step_progress_callback"] is callback


def test_denoise_progress_adapter_maps_completed_and_skips_negative_index():
    """The shared adapter (used by plain SD/SDXL and both ControlNet sample
    paths) turns custom_sampling_loop's 0-based (i, total, ...) into the
    SampleContext contract step_progress_callback(completed_steps, total_steps),
    and drops the loop's pre-start i=-1 call."""
    from core.training.ops.sd_sdxl_ops import make_denoise_progress_callback

    assert make_denoise_progress_callback(None) is None

    calls = []
    adapter = make_denoise_progress_callback(lambda completed, total: calls.append((completed, total)))
    adapter(-1, 28, latents=None)
    adapter(0, 28, latents=None)
    adapter(27, 28, latents=None)
    assert calls == [(1, 28), (28, 28)]


def test_controlnet_sample_paths_wire_step_progress_callback():
    """F4: both real ControlNet sample helpers (standard + LLLite) must accept
    step_progress_callback, receive it from generate_sample()'s dispatch, and
    build their custom_sampling_loop progress_callback through the SAME shared
    adapter as plain SD/SDXL and the base fallback -- not a fourth copy."""
    source = (ROOT / "backend/core/training/controlnet_trainer.py").read_text(encoding="utf-8")
    method=next(node for node in ast.walk(ast.parse(source))
        if isinstance(node,ast.FunctionDef) and node.name=='generate_sample')
    labels={'SampleContext','_generate_sample_standard','_generate_sample_lllite','generate_sample'}
    targets=[]
    for node in ast.walk(method):
        if not isinstance(node,ast.Call):continue
        name=node.func.id if isinstance(node.func,ast.Name) else getattr(node.func,'attr','')
        if name not in labels:continue
        if name=='generate_sample' and not (isinstance(node.func.value,ast.Call)
                and isinstance(node.func.value.func,ast.Name) and node.func.value.func.id=='super'):continue
        targets.append((name,node))
    assert {name for name,_ in targets}==labels
    for _,node in targets:
        assert any(keyword.arg=='step_progress_callback' and isinstance(keyword.value,ast.Name)
            and keyword.value.id=='step_progress_callback' for keyword in node.keywords)
    assert source.count("def _generate_sample_standard(") == 1
    assert source.count("def _generate_sample_lllite(") == 1
    assert source.count("from core.training.ops.sd_sdxl_ops import make_denoise_progress_callback") == 2
    assert source.count("_denoise_progress_callback = make_denoise_progress_callback(step_progress_callback)") == 2
    assert source.count("progress_callback=_denoise_progress_callback,") == 2
    assert "progress_callback=None,\n                    step_callback=None," not in source


def _find_train_method(tree: ast.AST) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "train":
            return node
    raise AssertionError("BaseTrainer.train() not found")


def _stmt_lists_containing(target: ast.AST, tree: ast.AST):
    """Every (body_list, index) pair whose list directly contains `target`."""
    for candidate in ast.walk(tree):
        for attr in ("body", "orelse", "finalbody"):
            body = getattr(candidate, attr, None)
            if isinstance(body, list) and target in body:
                yield body, body.index(target)


def _find_if_by_test_src(tree: ast.AST, test_src: str) -> ast.If:
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) == test_src:
            return node
    raise AssertionError(f"no `if {test_src}:` found")


def _find_call_by_func_name(node: ast.AST, func_name: str) -> ast.Call:
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Name) and func.id == func_name:
            return child
        if isinstance(func, ast.Attribute) and func.attr == func_name:
            return child
    raise AssertionError(f"no call to {func_name}() found inside {ast.dump(node)[:80]}")


def _kwarg_src(call: ast.Call, name: str) -> str:
    for kw in call.keywords:
        if kw.arg == name:
            return ast.unparse(kw.value)
    raise AssertionError(f"call has no keyword {name!r}")


def _assert_precedes_in_same_block(tree: ast.AST, earlier: ast.AST, later: ast.AST) -> None:
    earlier_lists = {id(body): idx for body, idx in _stmt_lists_containing(earlier, tree)}
    for body, idx in _stmt_lists_containing(later, tree):
        if id(body) in earlier_lists:
            assert earlier_lists[id(body)] < idx
            return
    raise AssertionError("nodes do not share an enclosing statement list")


def test_step0_sample_restore_fires_with_bound_operands_after_dispatch():
    """F7: the step-0 phase="sampling" takeover is followed, in the same
    statement list and after the dispatch that produced it, by an explicit
    phase="training" restore carrying the trainer's own in-scope step/total
    -- not left for a callback that may never come."""
    tree = ast.parse((ROOT / "backend/core/training/base_trainer.py").read_text(encoding="utf-8"))
    train_method = _find_train_method(tree)

    dispatch_call = _find_call_by_func_name(train_method, "_run_step0_sample_if_due")
    dispatch_stmt = next(
        n for n in ast.walk(train_method)
        if isinstance(n, ast.Expr) and any(c is dispatch_call for c in ast.walk(n))
    )
    restore_if = _find_if_by_test_src(
        train_method,
        "sample_every_n_steps > 0 and global_step == 0 and progress_callback",
    )
    restore_call = _find_call_by_func_name(restore_if, "progress_callback")
    assert _kwarg_src(restore_call, "phase") == "'training'"
    assert _kwarg_src(restore_call, "step") == "global_step"
    assert _kwarg_src(restore_call, "total") == "actual_total_steps"

    _assert_precedes_in_same_block(train_method, dispatch_stmt, restore_if)


def test_sample_batch_restore_fires_with_bound_operands_before_step_exit():
    """F1: the post-sample-jobs phase="training" restore must carry the
    trainer's own in-scope step/total and must lexically precede the
    `global_step >= actual_total_steps` early exit within the same block --
    that exit returns before the epoch-level progress update below it, so a
    restore placed after it would never run on the run's final batch."""
    tree = ast.parse((ROOT / "backend/core/training/base_trainer.py").read_text(encoding="utf-8"))
    train_method = _find_train_method(tree)

    restore_if = _find_if_by_test_src(train_method, "sample_jobs and progress_callback")
    restore_call = _find_call_by_func_name(restore_if, "progress_callback")
    assert _kwarg_src(restore_call, "phase") == "'training'"
    assert _kwarg_src(restore_call, "step") == "global_step"
    assert _kwarg_src(restore_call, "total") == "actual_total_steps"

    early_exit_if = _find_if_by_test_src(train_method, "global_step >= actual_total_steps")
    _assert_precedes_in_same_block(train_method, restore_if, early_exit_if)


@pytest.mark.parametrize(
    "arch_name,wires_progress,expect_start",
    [
        ("sd15", True, True),
        ("sdxl", True, True),
        ("ideogram4", True, True),
        ("moss_image", True, True),
        ("moss_image", False, False),
        # Capability refusal suppresses progress even if the handler advertises it.
        ("minimax_h3", True, False),
        ("acestep", True, False),
        # Capability-supported but its handler never forwards
        # step_progress_callback into generate_sample (L1): must not start
        # the bar for it either.
        ("flux2", False, False),
    ],
)
def test_step0_sample_start_gated_on_capability_and_wiring(arch_name, wires_progress, expect_start):
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.output_dir = Path("unused")
    trainer.run_id = 1
    trainer.log_prefix = "[test]"
    trainer.arch = SimpleNamespace(name=arch_name, wires_sample_step_progress=wires_progress)
    trainer._sample_prompts = [{"positive": "one", "negative": "none"}]
    trainer._dispatch_sample = Mock(return_value=None)
    trainer._step0_sample_done_for_this_run = Mock(return_value=False)

    calls = []
    trainer._run_step0_sample_if_due(
        sample_every_n_steps=10,
        sample_width=64, sample_height=64,
        sample_guidance_scale=4.0, sample_steps=2, sample_seed=-1,
        sample_sampler="euler", sample_schedule_type="uniform",
        sample_cfg_schedule_type="cosine", sample_cfg_schedule_min=1.5,
        sample_cfg_schedule_max=6.0, sample_cfg_schedule_power=2.5,
        sample_cfg_rescale_snr_alpha=0.2, sample_dynamic_threshold_percentile=99.5,
        sample_dynamic_threshold_mimic_scale=6.5, sample_nag_enable=False,
        sample_nag_scale=4.5, sample_nag_tau=3.0, sample_nag_alpha=0.3,
        sample_nag_sigma_end=2.0, sample_nag_negative_prompt="",
        sensenova_sample_timestep_shift=3.0, sensenova_sample_img_cfg_scale=1.0,
        sensenova_sample_cfg_norm="global",
        global_step=0,
        progress_callback=lambda **kwargs: calls.append(kwargs),
    )
    started = any(c.get("phase") == "sampling" and c.get("step") == 0 for c in calls)
    assert started is expect_start


def test_sample_step_progress_scales_into_segment_when_scheduler_overruns():
    """F3: a scheduler that runs more timesteps than sample_steps (DPM2/DPM2a,
    ~2N-1) must not defeat the throttle or overrun the prompt's reserved
    segment once completed_steps clamps past sample_steps."""
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.log_prefix = "[test]"
    calls = []
    emit_start, step_cb = trainer._make_sample_progress_reporter(
        lambda **kwargs: calls.append(kwargs),
        base_offset=0,
        total_units=28,
        label="prompt",
        sample_steps=28,
    )
    total_steps = 55  # e.g. KDPM2 for a configured sample_steps=28
    for i in range(1, total_steps + 1):
        step_cb(i, total_steps)

    # Throttle keyed off the loop's own total_steps: far fewer than one
    # commit per iteration, even past the point sample_steps clamps.
    assert len(calls) < total_steps
    # Every reported step stays inside the segment reserved for this prompt.
    for call in calls:
        assert 0 <= call["step"] <= 28
    # Final iteration always reports exactly the segment's end.
    assert calls[-1]["step"] == 28
    assert calls[-1]["total"] == 28


def test_sample_step_progress_reaches_segment_end_when_scheduler_underruns():
    """F3 the other direction: a scheduler that runs FEWER timesteps than the
    configured sample_steps (e.g. a low sample_steps with a scheduler that
    floors below it) must still land exactly on the segment's reserved end,
    not undershoot it."""
    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.log_prefix = "[test]"
    calls = []
    emit_start, step_cb = trainer._make_sample_progress_reporter(
        lambda **kwargs: calls.append(kwargs),
        base_offset=0,
        total_units=28,
        label="prompt",
        sample_steps=28,
    )
    total_steps = 10  # fewer loop iterations than the configured sample_steps
    for i in range(1, total_steps + 1):
        step_cb(i, total_steps)

    assert calls[-1]["step"] == 28
    assert calls[-1]["total"] == 28


def _resolve_generate_sample_callee(func: ast.FunctionDef, call: ast.Call, namespace=None):
    """Resolve module-level, local-import and trainer sample callables."""
    if isinstance(call.func, ast.Name):
        for node in ast.walk(func):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("core.training.ops."):
                for alias in node.names:
                    if (alias.asname or alias.name) == call.func.id:
                        return getattr(importlib.import_module(node.module), alias.name, None)
        return None
    if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
        return None
    base_name = call.func.value.id
    attr = call.func.attr
    if base_name == "trainer" and attr == "generate_sample":
        return BaseTrainer.generate_sample
    import_map = {
        (alias.asname or alias.name): alias.name
        for node in ast.walk(func)
        if isinstance(node, ast.ImportFrom) and node.module == "core.training.ops"
        for alias in node.names
    }
    bound = (namespace or {}).get(base_name)
    if inspect.ismodule(bound):
        return getattr(bound, attr, None)
    if base_name in import_map:
        module = importlib.import_module(f"core.training.ops.{import_map[base_name]}")
        return getattr(module, attr, None)
    return None


def _sample_forwards_step_progress_callback(handler_cls) -> bool:
    """Verify every sample call forwards the callback or its consumed context."""
    source = textwrap.dedent(inspect.getsource(handler_cls.sample))
    func = ast.parse(source).body[0]
    assert isinstance(func, ast.FunctionDef), f"{handler_cls.__name__}.sample is not a plain def"
    positional = func.args.args
    assert len(positional) >= 3, (
        f"{handler_cls.__name__}.sample() must take (self, trainer, sample_ctx), got {[a.arg for a in positional]}"
    )
    ctx_param = positional[2].arg
    target = f"{ctx_param}.step_progress_callback"

    generate_sample_calls = [
        node for node in ast.walk(func)
        if isinstance(node, ast.Call)
        and ((isinstance(node.func, ast.Attribute) and node.func.attr == "generate_sample")
             or (isinstance(node.func, ast.Name) and node.func.id == "generate_sample"))
    ]
    if not generate_sample_calls:
        return False

    context_calls = []
    for call in generate_sample_calls:
        callee = _resolve_generate_sample_callee(func, call, handler_cls.sample.__globals__)
        if callee is None:
            continue
        signature = inspect.signature(callee)
        parameters = list(signature.parameters)
        for index, arg in enumerate(call.args):
            if index >= len(parameters) or ast.unparse(arg) != ctx_param:
                continue
            context_name = parameters[index]
            body = ast.parse(textwrap.dedent(inspect.getsource(callee)))
            if any(isinstance(node, ast.Attribute) and node.attr == "step_progress_callback"
                   and isinstance(node.value, ast.Name) and node.value.id == context_name
                   for node in ast.walk(body)):
                context_calls.append(call)
    forwarding_calls = [
        call for call in generate_sample_calls
        if any(
            isinstance(kw, ast.keyword) and kw.arg == "step_progress_callback"
            and ast.unparse(kw.value) == target
            for kw in call.keywords
        )
    ]
    if len(forwarding_calls) + len(context_calls) != len(generate_sample_calls):
        return False

    for call in forwarding_calls:
        callee = _resolve_generate_sample_callee(func, call, handler_cls.sample.__globals__)
        assert callee is not None, (
            f"{handler_cls.__name__}.sample(): could not resolve callee for "
            f"{ast.unparse(call.func)}() to verify step_progress_callback acceptance"
        )
        assert "step_progress_callback" in inspect.signature(callee).parameters, (
            f"{handler_cls.__name__}.sample() forwards step_progress_callback into "
            f"{ast.unparse(call.func)}(), but its signature has no such parameter"
        )
    return True


@pytest.mark.parametrize("arch_name,handler_cls", sorted(ARCH_REGISTRY.items()))
def test_wires_sample_step_progress_flag_matches_actual_forwarding(arch_name, handler_cls):
    """The ``wires_sample_step_progress`` claim (base_arch.py) must be exactly
    true for a handler whose ``sample()`` actually forwards
    ``SampleContext.step_progress_callback`` into its ops call, and exactly
    false otherwise -- enforced for every registered arch, including ones a
    parallel wiring pass adds later, so a stale/false claim (a bar frozen at
    0% for the whole sample) cannot land silently."""
    forwards = _sample_forwards_step_progress_callback(handler_cls)
    claims = handler_cls.wires_sample_step_progress
    assert claims is forwards, (
        f"{arch_name}: wires_sample_step_progress={claims!r} but sample() "
        f"{'forwards' if forwards else 'does NOT forward'} step_progress_callback"
    )


def test_sensenova_sample_forwards_step_progress_callback():
    callback = Mock()
    context = SampleContext(
        prompt="prompt", width=64, height=64, num_inference_steps=2,
        guidance_scale=4.0, seed=1, step_progress_callback=callback,
    )
    trainer = SimpleNamespace()
    with pytest.MonkeyPatch.context() as monkeypatch:
        from core.training.ops import sensenova_ops

        generate = Mock(return_value="sample")
        monkeypatch.setattr(sensenova_ops, "generate_sample", generate)
        assert SenseNovaArchHandler().sample(trainer, context) == "sample"
    assert generate.call_args.kwargs["step_progress_callback"] is callback


def test_krea2_sample_forwards_step_progress_callback():
    callback = Mock()
    context = SampleContext(
        prompt="prompt", width=64, height=64, num_inference_steps=2,
        guidance_scale=4.0, seed=1, step_progress_callback=callback,
    )
    trainer = SimpleNamespace()
    with pytest.MonkeyPatch.context() as monkeypatch:
        from core.training.ops import krea2_ops

        generate = Mock(return_value="sample")
        monkeypatch.setattr(krea2_ops, "generate_sample", generate)
        assert Krea2ArchHandler().sample(trainer, context) == "sample"
    assert generate.call_args.kwargs["step_progress_callback"] is callback


def test_lens_sample_forwards_step_progress_callback():
    callback = Mock()
    context = SampleContext(
        prompt="prompt", width=64, height=64, num_inference_steps=2,
        guidance_scale=4.0, seed=1, step_progress_callback=callback,
    )
    trainer = SimpleNamespace()
    with pytest.MonkeyPatch.context() as monkeypatch:
        from core.training.ops import lens_ops

        generate = Mock(return_value="sample")
        monkeypatch.setattr(lens_ops, "generate_sample", generate)
        assert LensArchHandler().sample(trainer, context) == "sample"
    assert generate.call_args.kwargs["step_progress_callback"] is callback


def test_minit2i_sample_forwards_step_progress_callback():
    callback = Mock()
    context = SampleContext(
        prompt="prompt", width=64, height=64, num_inference_steps=2,
        guidance_scale=4.0, seed=1, step_progress_callback=callback,
    )
    trainer = SimpleNamespace()
    with pytest.MonkeyPatch.context() as monkeypatch:
        from core.training.ops import minit2i_ops

        generate = Mock(return_value="sample")
        monkeypatch.setattr(minit2i_ops, "generate_sample", generate)
        assert MiniT2IArchHandler().sample(trainer, context) == "sample"
    assert generate.call_args.kwargs["step_progress_callback"] is callback


@pytest.mark.parametrize(
    "ops_module_name",
    ["krea2_ops", "lens_ops", "minit2i_ops"],
)
def test_reused_denoise_progress_adapter_maps_completed_steps(ops_module_name):
    """Krea2/Lens/MiniT2I route their pipeline's 0-based-i progress_callback
    through the SAME shared adapter SD/SDXL uses (sd_sdxl_ops), rather than a
    fourth bespoke one -- verified at the source level, since the adapter
    object itself is already covered by
    test_denoise_progress_adapter_maps_completed_and_skips_negative_index."""
    source = (ROOT / f"backend/core/training/ops/{ops_module_name}.py").read_text(encoding="utf-8")
    assert "from core.training.ops.sd_sdxl_ops import make_denoise_progress_callback" in source
    assert "make_denoise_progress_callback(step_progress_callback)" in source
