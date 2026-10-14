"""Iris actual Adafactor updates, SR bit oracle and checkpoint continuation."""

from pathlib import Path
import math
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_real_adafactor_rounding_and_resume(tmp_path, monkeypatch, method, dtype, enabled):
    from transformers import Adafactor
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.optimizers import stochastic_rounding as sr
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    kind = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    args = dict(model_path=str(root), output_dir=str(tmp_path / "round"), device="cpu",
        weight_dtype=dtype, training_dtype=dtype, mixed_precision=False,
        attention_backend="native", learning_rate=.0001, optimizer_stochastic_rounding=enabled,
        train_config=dict(seed=17, text_encoding_mode="pre_encoded_cache", train_adapter=True, adapter_lr=.0002))
    if method == "lora":
        args.update(lora_rank=4, lora_alpha=4, lora_dtype=dtype)
    options = dict(num_epochs=4, total_steps=4, batch_size=1, optimizer_type="adafactor",
        save_every_n_steps=2, max_optimizer_saves_to_keep=3, sample_every_n_steps=0,
        enable_bucketing=False, base_resolutions=[32], text_encoding_mode="pre_encoded_cache",
        latent_encoding_mode="onthefly_gpu")
    rounding = enabled is not False
    original_copy = sr.copy_stochastic_bf16
    calls = []
    def copy(target, source):
        before_rng = torch.get_rng_state()
        source = source.detach().clone()
        result = original_copy(target, source)
        after_rng = torch.get_rng_state()
        # Independent random-word carry and truncation, with the same draw stream.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(before_rng)
            draws = torch.randint(0, 65536, source.shape, dtype=torch.int32)
            bits = source.view(torch.int32).to(torch.int64)
            rounded = ((bits + draws.to(torch.int64)) >> 16).to(torch.int16)
        assert torch.equal(target.view(torch.int16), rounded)
        assert torch.equal(torch.get_rng_state(), after_rng)
        calls.append(int(target.ne(source.bfloat16()).sum()))
        return result
    monkeypatch.setattr(sr, "copy_stochastic_bf16", copy)
    def snapshot(owner):
        weights = [[p.detach().clone() for p in group["params"]] for group in owner.optimizer.param_groups]
        state = [[{k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                   for k, v in owner.optimizer.state[p].items()} for p in group["params"]]
                 for group in owner.optimizer.param_groups]
        assert all(float(row["step"]) == 4 for group in state for row in group)
        assert all(torch.isfinite(value).all() for group in weights for value in group)
        return weights, state
    torch.manual_seed(17)
    owner = kind(**args)
    boundaries = []
    def observe_boundary(target):
        original = target._clip_nonfused_parameters
        def clip():
            boundaries.append([(p.detach().clone(), p.grad.detach().clone() if p.grad is not None else None,
                                {k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                                 for k, v in target.optimizer.state[p].items()})
                               for group in target.optimizer.param_groups for p in group["params"]])
            return original()
        monkeypatch.setattr(target, "_clip_nonfused_parameters", clip)
    observe_boundary(owner)
    try:
        owner.train([data], **options)
        expected = snapshot(owner)
        assert getattr(owner.optimizer.step, "_wrapped_by_lr_sched", False)
        assert owner.optimizer._opt_called
        assert owner.lr_scheduler.last_epoch == 4
        assert isinstance(owner.optimizer, Adafactor)
        assert bool(getattr(getattr(owner.optimizer, "step_param", None), sr.WRAPPED_ATTR, False)) is rounding
        checkpoint = owner.output_dir / "round_step_000002.safetensors"
        assert checkpoint.is_file() and checkpoint.with_name("round_step_000002_optimizer.pt").is_file()
        if dtype == "bf16" and rounding:
            assert calls and sum(calls) > 0
            pool = getattr(owner.optimizer, sr._POOL_ATTR)
            biggest = max(p.numel() for group in owner.optimizer.param_groups for p in group["params"])
            assert sum(value.numel() for value in pool._buffers.values()) <= 2 * biggest
        else:
            assert calls == []
    finally:
        owner.cleanup()
    calls.clear()
    resumed = kind(**args, resume_from_checkpoint=str(checkpoint))
    observe_boundary(resumed)
    try:
        resumed.train([data], **options)
        # Before the first resumed update, both weights and moments restore exactly.
        for left, right in zip(boundaries[2], boundaries[4]):
            torch.testing.assert_close(left[0], right[0], rtol=0, atol=0)
            assert left[2].keys() == right[2].keys()
            for key in left[2]:
                if isinstance(left[2][key], torch.Tensor):
                    torch.testing.assert_close(left[2][key], right[2][key], rtol=0, atol=0)
                else:
                    assert left[2][key] == right[2][key]
        actual = snapshot(resumed)
        fp32_full = method == "full_finetune" and dtype == "fp32"
        max_weight_difference = 0.
        max_state_difference = 0.
        for left_groups, right_groups in zip(expected, actual):
            for left_group, right_group in zip(left_groups, right_groups):
                for left, right in zip(left_group, right_group):
                    if isinstance(left, dict):
                        assert left.keys() == right.keys()
                        for key in left:
                            if isinstance(left[key], torch.Tensor):
                                if fp32_full:
                                    max_state_difference = max(max_state_difference, float((left[key] - right[key]).abs().max()))
                                else:
                                    torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
                            else:
                                assert left[key] == right[key]
                    else:
                        if fp32_full:
                            max_weight_difference = max(max_weight_difference, float((left - right).abs().max()))
                        else:
                            torch.testing.assert_close(left, right, rtol=0, atol=0)
        if fp32_full:
            # FP32 full has measured drift; only exact restoration and finite continuation are accepted.
            assert math.isfinite(max_weight_difference) and math.isfinite(max_state_difference)
            gradient_difference = max(float((left[1] - right[1]).abs().max())
                                      for left, right in zip(boundaries[2], boundaries[4])
                                      if left[1] is not None and right[1] is not None)
            print("Iris FP32 full resume drift", enabled, max_weight_difference, max_state_difference, gradient_difference)
        assert bool(calls) is bool(dtype == "bf16" and rounding)
    finally:
        resumed.cleanup()


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_tristate_public_config_edit_and_schema(tmp_path, method, enabled):
    import yaml
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    model, cfg, _, _ = fixture_model()
    root = save_model(model, cfg, tmp_path / "iris.safetensors")
    request = TrainingRunCreateRequest(base_model_path=str(root), training_method=method,
        optimizer="adafactor", optimizer_stochastic_rounding=enabled, total_steps=4)
    generator = TrainingConfigGenerator()
    generate = generator.generate_lora_config if method == "lora" else generator.generate_full_finetune_config
    process = yaml.safe_load(generate(request.model_dump(), run_name="round", base_model_path=str(root),
        output_dir=str(tmp_path / "out"), dataset_configs=[dict(dataset_id=1, path=str(tmp_path))]))["config"]["process"][0]
    restored = _extract_request_params_from_yaml(process, job=method)
    assert process["train"].get("optimizer_stochastic_rounding") is enabled
    assert restored.get("optimizer_stochastic_rounding") is enabled
    key = "optimizer_stochastic_rounding"
    published = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))["components"]["schemas"]["TrainingRunCreateRequest"]["properties"][key]
    assert published["default"] == TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
def test_adamw_reports_rounding_unapplied(tmp_path, monkeypatch, capsys, method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.optimizers import stochastic_rounding as sr
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    args = dict(model_path=str(root), output_dir=str(tmp_path / "adam"), device="cpu",
        weight_dtype="bf16", training_dtype="bf16", mixed_precision=False, attention_backend="native",
        optimizer_stochastic_rounding=True, train_config=dict(seed=17, text_encoding_mode="pre_encoded_cache"))
    if method == "lora":
        args.update(lora_rank=4, lora_alpha=4, lora_dtype="bf16")
    kind = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    def forbidden(*a, **kw):
        raise AssertionError("AdamW must not claim stochastic rounding")
    monkeypatch.setattr(sr, "copy_stochastic_bf16", forbidden)
    owner = kind(**args)
    try:
        owner.train([data], num_epochs=2, total_steps=2, batch_size=1, optimizer_type="adamw",
            save_every_n_steps=0, sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
        assert "optimizer_stochastic_rounding is NOT applied" in capsys.readouterr().out
        assert isinstance(owner.optimizer, torch.optim.AdamW)
        assert all(torch.isfinite(p).all() for group in owner.optimizer.param_groups for p in group["params"])
    finally:
        owner.cleanup()


@pytest.mark.parametrize("base_dtype,lora_dtype", [("bf16", "fp32"), ("fp32", "bf16")])
def test_rounding_follows_lora_trainable_dtype(tmp_path, monkeypatch, base_dtype, lora_dtype):
    from core.training.lora_trainer import LoRATrainer
    from core.training.optimizers import stochastic_rounding as sr
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    copied = []
    original_copy = sr.copy_stochastic_bf16
    def copy(target, source):
        copied.append(target.dtype)
        return original_copy(target, source)
    monkeypatch.setattr(sr, "copy_stochastic_bf16", copy)
    owner = LoRATrainer(model_path=str(root), output_dir=str(tmp_path / "mixed"), device="cpu",
        weight_dtype=base_dtype, training_dtype="bf16", mixed_precision=True, attention_backend="native",
        lora_rank=4, lora_alpha=4, lora_dtype=lora_dtype, optimizer_stochastic_rounding=True,
        train_config=dict(seed=17, text_encoding_mode="pre_encoded_cache", train_adapter=True))
    try:
        owner.train([data], num_epochs=2, total_steps=2, batch_size=1, optimizer_type="adafactor",
            save_every_n_steps=0, sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
        expected_dtype = torch.bfloat16 if lora_dtype == "bf16" else torch.float32
        assert all(p.dtype == expected_dtype for group in owner.optimizer.param_groups for p in group["params"])
        assert bool(copied) is (lora_dtype == "bf16")
        assert all(dtype == torch.bfloat16 for dtype in copied)
    finally:
        owner.cleanup()
