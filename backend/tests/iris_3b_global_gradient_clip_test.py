"""Actual Iris body/bridge groups share clipping after accumulation and unscale."""

from types import MethodType
import pytest
import torch

from core.training.base_trainer import BaseTrainer
from iris_3b_full_trainer_test import setup, cpu_threads


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
def test_real_two_group_training_clips_globally_with_and_without_cpu_scaler(tmp_path, monkeypatch, method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    from core.models.iris_3b.loader import load_model, save_model
    from core.models.iris_3b.vendor.models import IrisDiT
    _, cfg = load_model(root, dtype=torch.float32)
    cfg.model.adaln_zero_init = False
    torch.manual_seed(23)
    model = IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=.03)
    root = save_model(model, cfg, tmp_path / "clipping-base.safetensors")
    cls = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    results = []
    for scaled in (False, True):
        args = dict(model_path=str(root), output_dir=str(tmp_path / ("scaled" if scaled else "plain")),
            device="cpu", weight_dtype="fp32", training_dtype="fp32", mixed_precision=False,
            attention_backend="native", learning_rate=.0001,
            train_config=dict(seed=17, text_encoding_mode="pre_encoded_cache", train_adapter=True, adapter_lr=.0002, cfg_dropout_prob=0.))
        if method == "lora":
            args.update(lora_rank=4, lora_alpha=4, lora_dtype="fp32")
        torch.manual_seed(37)
        owner = cls(**args)
        if scaled:
            owner.use_grad_scaler = True
            owner.grad_scaler = torch.amp.GradScaler("cpu", init_scale=8., growth_interval=100)
        records = []
        def observe(self, maximum):
            assert [group["component"] for group in self.optimizer.param_groups] == ["unet", "adapter"]
            parameters = [p for group in self.optimizer.param_groups for p in group["params"] if p.grad is not None]
            before = [p.grad.detach().clone() for p in parameters]
            group_norms = [sum(float(p.grad.double().square().sum()) for p in group["params"] if p.grad is not None) ** .5
                           for group in self.optimizer.param_groups]
            expected_norm = sum(float(value.double().square().sum()) for value in before) ** .5
            assert expected_norm > maximum and all(norm > 0 for norm in group_norms)
            expected_coefficient = maximum / (expected_norm + 1e-6)
            actual = BaseTrainer._clip_global_grad_norm(self, maximum)
            assert float(actual) == pytest.approx(expected_norm, rel=2e-6)
            for parameter, gradient in zip(parameters, before):
                torch.testing.assert_close(parameter.grad, gradient * expected_coefficient, rtol=2e-6, atol=1e-9)
            after_norm = sum(float(p.grad.double().square().sum()) for p in parameters) ** .5
            assert after_norm <= maximum * (1 + 2e-6)
            records.append((expected_norm, group_norms, before))
            return actual
        owner._clip_global_grad_norm = MethodType(observe, owner)
        try:
            owner.train([data], num_epochs=4, total_steps=4, batch_size=1,
                gradient_accumulation_steps=2, max_grad_norm=.001,
                save_every_n_steps=0, sample_every_n_steps=0, enable_bucketing=False,
                base_resolutions=[32], text_encoding_mode="pre_encoded_cache",
                latent_encoding_mode="onthefly_gpu", optimizer_type="adamw")
            assert len(records) == 2
            assert {float(state["step"]) for state in owner.optimizer.state.values()} == {2.}
            assert all(any(p in owner.optimizer.state and owner.optimizer.state[p]["exp_avg"].abs().sum() > 0
                           for p in group["params"]) for group in owner.optimizer.param_groups)
            if scaled:
                assert owner.grad_scaler.is_enabled() and owner.grad_scaler.get_scale() == 8.
            results.append((records, {key: value.detach().clone() for key, value in owner.transformer.state_dict().items()}))
        finally:
            owner.cleanup()
    for actual, expected in zip(results[1][0], results[0][0]):
        assert actual[0] == pytest.approx(expected[0], rel=2e-6)
        assert actual[1] == pytest.approx(expected[1], rel=2e-6)
        for left, right in zip(actual[2], expected[2]):
            torch.testing.assert_close(left, right, rtol=2e-6, atol=1e-8)
    for key, value in results[1][1].items():
        torch.testing.assert_close(value, results[0][1][key], rtol=2e-6, atol=1e-7)
