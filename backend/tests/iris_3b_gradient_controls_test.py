"""Real Iris adaptive clipping/probes/logs and per-process restart semantics."""

import json
import math
from pathlib import Path
import pytest
import torch

from iris_3b_full_trainer_test import setup, cpu_threads


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("interval", [1, 2])
@pytest.mark.parametrize("factor", [0., .25])
@pytest.mark.parametrize("log_factor", [0., 8.])
def test_real_gradient_controls_and_resume(tmp_path, monkeypatch, method, interval, factor, log_factor):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    kind = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    args = dict(model_path=str(root), output_dir=str(tmp_path / "grad"), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", mixed_precision=False,
        attention_backend="native", learning_rate=.0001,
        train_config=dict(seed=17, text_encoding_mode="pre_encoded_cache", train_adapter=True,
            adapter_lr=.0002, fused_grad_clip_factor=factor, fused_grad_clip_warmup_steps=2,
            per_parameter_grad_probe=True, grad_spike_log_factor=log_factor))
    if method == "lora":
        args.update(lora_rank=4, lora_alpha=4, lora_dtype="fp32")
    expected_probes = {}
    expected_clipped_steps = 0
    def run(owner, total):
        nonlocal expected_clipped_steps
        history = {}
        local_clipped = 0
        latest = {}
        original_clip = owner._clip_nonfused_parameters
        original_observe = owner._observe_grad_spike
        def clip():
            nonlocal local_clipped
            parameters = [p for group in owner.optimizer.param_groups for p in group["params"] if p.grad is not None]
            names = owner._build_ema_param_name_map()
            before = [p.grad.detach().clone() for p in parameters]
            predictions = []
            rows = []
            clipped = False
            for parameter, gradient in zip(parameters, before):
                norm = float(gradient.double().square().sum().sqrt())
                old, seen = history.get(id(parameter), (norm, 0))
                seen += 1
                ratio = norm / max(old, 1e-12) if seen > 1 else 1.
                multiplier = min(1., factor * old / max(norm, 1e-12)) if factor > 0 and seen > 2 else 1.
                if multiplier < 1:
                    clipped = True
                    scale = old
                else:
                    scale = old * .99 + norm * .01 if seen > 1 else norm
                history[id(parameter)] = (scale, seen)
                predictions.append(gradient * multiplier)
                rows.append(dict(parameter=names[id(parameter)], norm=norm, ratio=ratio))
            original_clip()
            for parameter, expected in zip(parameters, predictions):
                torch.testing.assert_close(parameter.grad, expected, rtol=2e-5, atol=1e-9)
            if clipped:
                local_clipped += 1
            latest["rows"] = rows
        def observe(*a, **kw):
            if kw["step"] % 10 == 0:
                expected_probes[kw["step"]] = sorted(latest["rows"], key=lambda row: row["norm"], reverse=True)[:5]
            return original_observe(*a, **kw)
        monkeypatch.setattr(owner, "_clip_nonfused_parameters", clip)
        monkeypatch.setattr(owner, "_observe_grad_spike", observe)
        owner.train([data], num_epochs=total, total_steps=total, batch_size=1,
            gradient_accumulation_steps=interval, max_grad_norm=.01,
            optimizer_type="adamw", save_every_n_steps=0, sample_every_n_steps=0,
            enable_bucketing=False, base_resolutions=[32], text_encoding_mode="pre_encoded_cache",
            latent_encoding_mode="onthefly_gpu")
        assert getattr(owner, "_clipped_steps", 0) == local_clipped
        if factor > 0:
            assert local_clipped > 0
        assert all(seen == (total if not owner.resume_from_checkpoint else total - 12) // interval
                   for _, seen in history.values())
        expected_clipped_steps += local_clipped
    owner = kind(**args)
    try:
        run(owner, 12)
        checkpoint = owner.output_dir / "grad_step_000012.safetensors"
        assert checkpoint.is_file()
    finally:
        owner.cleanup()
    resumed = kind(**args, resume_from_checkpoint=str(checkpoint))
    try:
        run(resumed, 20)
    finally:
        resumed.cleanup()
    probes = [json.loads(line) for line in (Path(args["output_dir"]) / "per_parameter_grad_probe.jsonl").read_text().splitlines()]
    assert [row["step"] for row in probes] == [10, 20]
    for row in probes:
        assert row["timesteps"] and all(math.isfinite(value) for value in row["timesteps"])
        actual = row["pre_clip_top_parameters"]["by_norm"]
        expected = expected_probes[row["step"]]
        assert [value["norm"] for value in actual] == pytest.approx([value["norm"] for value in expected], rel=2e-5, abs=1e-8)
        assert all(value["parameter"] and math.isfinite(value["ratio"]) for value in actual)
    path = Path(args["output_dir"]) / "grad_spikes.jsonl"
    if factor > 0 and log_factor > 0:
        spikes = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(spikes) == expected_clipped_steps
        assert all(row["clip"]["clipped_parameters"] > 0 for row in spikes)
        assert all(row["batch"][0]["caption"] == "red fox" for row in spikes)
    else:
        assert not path.exists()


@pytest.mark.parametrize("method", ["lora", "full_finetune"])
def test_api_yaml_edit_and_central_schema_defaults(tmp_path, method):
    import yaml
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    model, cfg, _, _ = fixture_model()
    root = save_model(model, cfg, tmp_path / "iris.safetensors")
    values = dict(fused_grad_clip_factor=.25, fused_grad_clip_warmup_steps=2,
                  per_parameter_grad_probe=True, grad_spike_log_factor=0.)
    request = TrainingRunCreateRequest(base_model_path=str(root), training_method=method, total_steps=20, **values)
    generator = TrainingConfigGenerator()
    generate = generator.generate_lora_config if method == "lora" else generator.generate_full_finetune_config
    process = yaml.safe_load(generate(request.model_dump(), run_name="grad", base_model_path=str(root),
        output_dir=str(tmp_path / "out"), dataset_configs=[dict(dataset_id=1, path=str(tmp_path))]))["config"]["process"][0]
    restored = _extract_request_params_from_yaml(process, job=method)
    published = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))["components"]["schemas"]["TrainingRunCreateRequest"]["properties"]
    for key, value in values.items():
        assert restored[key] == process["train"][key] == value
        assert published[key]["default"] == TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]
    assert published["fused_grad_clip_warmup_steps"]["minimum"] == 0
