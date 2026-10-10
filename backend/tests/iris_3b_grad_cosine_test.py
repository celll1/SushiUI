"""Actual Iris MNT diagnostic oracles, no update perturbation and cleanup."""

import math
from pathlib import Path
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("gas", [1, 2])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("dimension", [4, 8])
def test_actual_ordinary_mnt_cosines_updates_and_resume(tmp_path, monkeypatch, method, gas, scaled, dimension):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    kind = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    snapshots, loss_runs = [], []
    def instrument(owner, enabled):
        probes, metrics, metric_rows = [], [], []
        build = owner._maybe_build_grad_t_cos_probe
        def setup_probe(*a, **kw):
            result = build(*a, **kw)
            probe = owner._grad_t_cos_probe
            if probe is None:
                return result
            probes.append(probe)
            expected = {0: {}, 1: {}}
            begin = probe.begin_window
            def window():
                expected[0].clear(); expected[1].clear()
                return begin()
            monkeypatch.setattr(probe, "begin_window", window)
            observe = probe.observe_gradient
            def observe_pass(parameter, gradient):
                raw = gradient.detach().clone()
                result = observe(parameter, gradient)
                left = probe._proj[("left", raw.shape[0], str(raw.device), raw.dtype)].double()
                right = probe._proj[("right", raw.shape[1], str(raw.device), raw.dtype)].double()
                value = left.T @ raw.double() @ right / probe._scale
                values = expected[probe._bucket]
                values[id(parameter)] = values.get(id(parameter), 0) + value
                return result
            monkeypatch.setattr(probe, "observe_gradient", observe_pass)
            finish = probe.finish_window
            def finish_window():
                out = finish()
                assert out["grad_cos_t_npass_low"] == out["grad_cos_t_npass_high"] == 1
                assert "grad_cos_t_unet" in out
                keys = set(expected[0]) & set(expected[1])
                a = torch.cat([expected[0][key].flatten() for key in sorted(keys)])
                b = torch.cat([expected[1][key].flatten() for key in sorted(keys)])
                cosine = float(torch.dot(a, b) / (a.norm() * b.norm()))
                assert out["grad_cos_t_all"] == pytest.approx(cosine, abs=1e-6, rel=1e-5)
                assert out["grad_cos_t_unet"] == pytest.approx(cosine, abs=1e-6, rel=1e-5)
                assert all(math.isfinite(value) for value in out.values())
                metrics.append(out)
                return out
            monkeypatch.setattr(probe, "finish_window", finish_window)
            return result
        monkeypatch.setattr(owner, "_maybe_build_grad_t_cos_probe", setup_probe)
        scalar = owner.writer.add_scalar
        def record_scalar(tag, value, step, *a, **kw):
            if enabled and tag == "train/loss" and step % 2 == 0:
                assert metrics and "grad_cos_t_all" in owner._extra_metrics
                metric_rows.append(step)
            return scalar(tag, value, step, *a, **kw)
        monkeypatch.setattr(owner.writer, "add_scalar", record_scalar)
        return probes, metrics, metric_rows
    for enabled in [False, True]:
        target = tmp_path / str(enabled); target.mkdir()
        initial, data, root = setup(target, monkeypatch, "pre_encoded_cache")
        initial.cleanup()
        args = dict(model_path=str(root), output_dir=str(target / "cos"), device="cpu",
            weight_dtype="fp32", training_dtype="fp32", mixed_precision=False, attention_backend="native",
            train_config=dict(seed=17, train_adapter=True, adapter_lr=.0002,
                text_encoding_mode="pre_encoded_cache", stratified_timesteps=True, grad_timestep_cosine_probe=enabled,
                grad_timestep_cosine_sketch_dim=dimension))
        if method == "lora":
            args.update(lora_rank=4, lora_alpha=4, lora_dtype="fp32")
        options = dict(num_epochs=2, total_steps=4, batch_size=1, multi_noise_timesteps=2,
            multi_noise_mode="shared", gradient_accumulation_steps=gas,
            optimizer_type="adamw", save_every_n_steps=2, max_optimizer_saves_to_keep=3,
            sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
        torch.manual_seed(17)
        owner = kind(**args)
        if scaled:
            owner.use_grad_scaler = True
            owner.grad_scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=8.)
        probes, metrics, metric_rows = instrument(owner, enabled)
        losses = []
        def progress(**event):
            if event.get("phase") == "training": losses.append(event["loss"])
        try:
            owner.train([data], **options, progress_callback=progress)
            snapshots.append({key: value.detach().clone() for key, value in owner.transformer.state_dict().items()})
            loss_runs.append(losses)
            assert len(metrics) == (2 if enabled else 0)
            assert metric_rows == ([2, 4] if enabled else [])
            checkpoint = owner.output_dir / "cos_step_000002.safetensors"
            assert checkpoint.is_file()
        finally:
            owner.cleanup()
        if enabled:
            assert len(probes) == 1 and not probes[0]._handles and not probes[0]._proj
            resumed = kind(**args, resume_from_checkpoint=str(checkpoint))
            if scaled:
                resumed.use_grad_scaler = True
                resumed.grad_scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=8.)
            resumed_probes, resumed_metrics, resumed_rows = instrument(resumed, True)
            try:
                resumed.train([data], **options)
                assert len(resumed_metrics) == 1 and resumed_rows == [4]
                assert resumed_metrics[0] == pytest.approx(metrics[-1], rel=1e-5, abs=1e-6)
                for key, value in resumed.transformer.state_dict().items():
                    torch.testing.assert_close(value, snapshots[-1][key], rtol=0, atol=3e-8 if method == "full_finetune" else 0)
            finally:
                resumed.cleanup()
            assert not resumed_probes[0]._handles
    assert loss_runs[0] == loss_runs[1]
    for key in snapshots[0]:
        torch.testing.assert_close(snapshots[0][key], snapshots[1][key], rtol=0, atol=0)


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("dimension", [1, 8, 64])
def test_public_config_roundtrip_defaults_and_bounds(tmp_path, method, dimension):
    import yaml
    from pydantic import ValidationError
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    model, cfg, _, _ = fixture_model()
    root = save_model(model, cfg, tmp_path / "iris.safetensors")
    values = dict(grad_timestep_cosine_probe=True, grad_timestep_cosine_sketch_dim=dimension)
    request = TrainingRunCreateRequest(base_model_path=str(root), training_method=method, total_steps=4, **values)
    generator = TrainingConfigGenerator()
    generate = generator.generate_lora_config if method == "lora" else generator.generate_full_finetune_config
    process = yaml.safe_load(generate(request.model_dump(), run_name="cos", base_model_path=str(root),
        output_dir=str(tmp_path / "out"), dataset_configs=[dict(dataset_id=1, path=str(tmp_path))]))["config"]["process"][0]
    restored = _extract_request_params_from_yaml(process, job=method)
    published = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))["components"]["schemas"]["TrainingRunCreateRequest"]["properties"]
    for key, value in values.items():
        assert restored[key] == process["train"][key] == value
        assert published[key]["default"] == TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]
    assert published["grad_timestep_cosine_sketch_dim"]["maximum"] == 64
    for invalid in [0, 65]:
        with pytest.raises(ValidationError):
            TrainingRunCreateRequest(grad_timestep_cosine_sketch_dim=invalid)


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("optimizer", ["adafactor", "adamw_groups"])
def test_actual_fused_mnt_probe_and_detachment(tmp_path, monkeypatch, method, optimizer):
    from iris_3b_memory_test import cpu_conductor
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.loader import save_model
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.base_trainer import all_optimizers
    from core.training.optimizers.fused_grad_norm import OBSERVER_ATTR
    initial, data, _ = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    model, cfg, _ = fixture()
    root = save_model(model, cfg, tmp_path / "fused.safetensors")
    kind = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    owner = kind(model_path=str(root), output_dir=str(tmp_path / "fused"), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", mixed_precision=False, attention_backend="native",
        train_config=dict(seed=17, gradient_checkpointing=True, stratified_timesteps=True,
            grad_timestep_cosine_probe=True, grad_timestep_cosine_sketch_dim=8))
    conductor = cpu_conductor(list(owner.transformer.blocks) + list(owner.transformer.pixel_blocks), 2)
    conductor.register_hooks()
    owner.layer_offload_conductor = conductor
    owner.transformer._layer_offload_conductor = conductor
    owner.blocks_to_swap = conductor.blocks_to_swap
    if optimizer == "adamw_groups": owner.num_optimizer_groups = len(conductor.layers)
    metrics = []
    original = owner.log_extra_metric
    def log(key, value):
        if key.startswith("grad_cos_t_"): metrics.append((key, value))
        return original(key, value)
    monkeypatch.setattr(owner, "log_extra_metric", log)
    probe, optimizers = None, []
    build = owner._maybe_build_grad_t_cos_probe
    def capture(*args, **kwargs):
        nonlocal probe, optimizers
        build(*args, **kwargs)
        probe = owner._grad_t_cos_probe
        optimizers = all_optimizers(owner)
        assert probe is not None and not probe._handles
        assert all(getattr(item, OBSERVER_ATTR) is probe for item in optimizers)
    monkeypatch.setattr(owner, "_maybe_build_grad_t_cos_probe", capture)
    try:
        owner.train([data], num_epochs=2, total_steps=4, batch_size=1, multi_noise_timesteps=2,
            multi_noise_mode="shared", optimizer_type="adamw" if optimizer == "adamw_groups" else "adafactor",
            max_grad_norm=0, save_every_n_steps=0, sample_every_n_steps=0, enable_bucketing=False,
            base_resolutions=[32], text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
        assert owner._grad_t_cos_probe is None
        assert sum(key == "grad_cos_t_all" for key, value in metrics) == 2
        assert all(math.isfinite(value) for key, value in metrics)
        assert conductor.engine.stats().d2h_bytes > 0
    finally:
        owner.cleanup()
    assert probe is not None and not probe._optimizers and not probe._proj
    assert all(getattr(item, OBSERVER_ATTR) is None for item in optimizers)
