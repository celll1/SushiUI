"""Real Iris resumes preserve schedule position and rearm only fresh moments."""

import math
from pathlib import Path
import pytest
import torch

from iris_3b_full_trainer_test import setup, cpu_threads


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("interval", [1, 2])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("state_mode", ["restored", "missing", "bridge_added"])
def test_real_resume_two_group_lr_and_optimizer_moments(tmp_path, monkeypatch, method, interval, enabled, state_mode):
    missing = state_mode == "missing"
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    kind = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    args = dict(model_path=str(root), output_dir=str(tmp_path / "rewarm"), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", mixed_precision=False,
        attention_backend="native", learning_rate=.003, optimizer_warmup_steps=2,
        train_config=dict(seed=17, text_encoding_mode="pre_encoded_cache", train_adapter=state_mode != "bridge_added",
            adapter_lr=.006, lr_warmup_steps=2, lr_floor_ratio=0.,
            lr_group_schedules={"unet": "cosine", "adapter": "linear"},
            rewarmup_on_optimizer_reset=enabled))
    if method == "lora":
        args.update(lora_rank=4, lora_alpha=4, lora_dtype="fp32")
    options = dict(num_epochs=8, total_steps=8, batch_size=1, gradient_accumulation_steps=interval,
        optimizer_type="adamw", lr_scheduler_type="cosine", save_every_n_steps=4,
        max_optimizer_saves_to_keep=3, sample_every_n_steps=0, enable_bucketing=False,
        base_resolutions=[32], text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
    owner = kind(**args)
    try:
        owner.train([data], **options)
        checkpoint = owner.output_dir / "rewarm_step_000004.safetensors"
        optimizer_file = owner.output_dir / "rewarm_step_000004_optimizer.pt"
        assert checkpoint.is_file() and optimizer_file.is_file()
    finally:
        owner.cleanup()
    if missing:
        optimizer_file.unlink()
    resume_args = args | {"train_config": args["train_config"] | {"train_adapter": True}}
    if state_mode == "bridge_added" and method == "lora":
        before = checkpoint.read_bytes()
        with pytest.raises(ValueError, match="target scope does not match"):
            kind(**resume_args, resume_from_checkpoint=str(checkpoint))
        assert checkpoint.read_bytes() == before
        return
    resumed = kind(**resume_args, resume_from_checkpoint=str(checkpoint))
    records = []
    loads = []
    original_load = resumed.load_optimizer_state
    def load(*a, **kw):
        result = original_load(*a, **kw)
        loads.append(result)
        return result
    monkeypatch.setattr(resumed, "load_optimizer_state", load)
    original_setup = resumed.setup_optimizer
    def build(*a, **kw):
        result = original_setup(*a, **kw)
        original_step = resumed.optimizer.step
        def step(*a, **kw):
            assert [g["component"] for g in resumed.optimizer.param_groups] == ["unet", "adapter"]
            rates = [g["lr"] for g in resumed.optimizer.param_groups]
            counters = [{float(resumed.optimizer.state[p]["step"]) for p in g["params"] if p in resumed.optimizer.state}
                        for g in resumed.optimizer.param_groups]
            before = [[p.detach().clone() for p in g["params"]] for g in resumed.optimizer.param_groups]
            result = original_step(*a, **kw)
            for group, values in zip(resumed.optimizer.param_groups, before):
                if group["lr"] == 0:
                    for parameter, value in zip(group["params"], values):
                        assert torch.equal(parameter, value)
            records.append((resumed.lr_scheduler.last_epoch, rates, counters))
            return result
        step._wrapped_by_lr_sched = True
        monkeypatch.setattr(resumed.optimizer, "step", step)
        return result
    monkeypatch.setattr(resumed, "setup_optimizer", build)
    try:
        resumed.train([data], **options)
        assert loads == [not missing]
        anchor, warmup, total = 4 // interval, 2 // interval, 8 // interval
        assert [record[0] for record in records] == list(range(anchor, total))
        for position, rates, _ in records:
            q = (position - warmup) / (total - warmup)
            ramp = min(1., (position - anchor) / warmup)
            body = ramp if missing and enabled else 1.
            bridge = ramp if state_mode != "restored" and enabled else 1.
            expected = [.003 * (1 + math.cos(math.pi * q)) / 2 * body,
                        .006 * (1 - q) * bridge]
            assert rates == pytest.approx(expected, rel=1e-12, abs=1e-15)
        expected_initial = ([set(), set()] if missing else
                            [{float(anchor)}, set()] if state_mode == "bridge_added" else
                            [{float(anchor)}, {float(anchor)}])
        assert records[0][2] == expected_initial
        assert resumed._optimizer_state_partially_fresh == (state_mode == "bridge_added")
        expected_updates = [total - anchor if missing else total,
                            total - anchor if state_mode != "restored" else total]
        for group, expected in zip(resumed.optimizer.param_groups, expected_updates):
            assert {float(resumed.optimizer.state[p]["step"]) for p in group["params"] if p in resumed.optimizer.state} == {float(expected)}
        assert all(any(p in resumed.optimizer.state for p in group["params"]) for group in resumed.optimizer.param_groups)
    finally:
        resumed.cleanup()


@pytest.mark.parametrize("method", ["lora", "full_finetune"])
@pytest.mark.parametrize("enabled", [False, True])
def test_api_yaml_edit_preserves_rewarmup_and_defaults(tmp_path, method, enabled):
    import yaml
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    model, cfg, _, _ = fixture_model()
    root = save_model(model, cfg, tmp_path / "iris.safetensors")
    request = TrainingRunCreateRequest(base_model_path=str(root), training_method=method,
        rewarmup_on_optimizer_reset=enabled, lr_warmup_steps=2, total_steps=8)
    generator = TrainingConfigGenerator()
    generate = generator.generate_lora_config if method == "lora" else generator.generate_full_finetune_config
    process = yaml.safe_load(generate(request.model_dump(), run_name="rewarm", base_model_path=str(root),
        output_dir=str(tmp_path / "out"), dataset_configs=[dict(dataset_id=1, path=str(tmp_path))]))["config"]["process"][0]
    restored = _extract_request_params_from_yaml(process, job=method)
    assert process["train"]["rewarmup_on_optimizer_reset"] is enabled
    assert restored["rewarmup_on_optimizer_reset"] is enabled
    assert restored["lr_warmup_steps"] == 2
    assert TrainingRunCreateRequest.model_fields["rewarmup_on_optimizer_reset"].default == TRAINING_DEFAULTS["rewarmup_on_optimizer_reset"]
    schema = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    published = schema["components"]["schemas"]["TrainingRunCreateRequest"]["properties"]["rewarmup_on_optimizer_reset"]
    assert published["default"] == TRAINING_DEFAULTS["rewarmup_on_optimizer_reset"]
    assert "only those tensors" in published["description"] and "Iris LoRA" in published["description"]
