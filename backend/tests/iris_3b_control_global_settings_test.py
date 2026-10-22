"""Public Control construction preserves saved base summaries and owner settings."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads
from iris_3b_control_runner_test import prepare, runner_constructor


@pytest.mark.parametrize("control_type", ["lllite", "standard"])
@pytest.mark.parametrize("regions", [False, True])
def test_public_control_reuses_frozen_base_summary(tmp_path, monkeypatch, control_type, regions):
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.partition_global import install, declaration, NAME
    donor, data, root = setup(tmp_path, monkeypatch, "cpu_prefetch")
    install(donor.transformer, declaration(donor.transformer, rank=3, summary_tokens=2))
    root = save_model(donor.transformer, donor.iris_3b_config, tmp_path / "global.safetensors")
    donor.cleanup()
    output = tmp_path / "control" / "run"
    process, train, network = prepare(root, output, "preprocessor", "cpu_prefetch",
        control_type=control_type, train_unet=False,
        dit_partition_training_enabled=regions, dit_partition_global_adapter_enabled=True,
        dit_partition_global_rank=3, dit_partition_global_tokens=2)
    assert train["train_unet"] is False
    assert train["training_method"] == "controlnet"
    assert train["dit_partition_training_enabled"] is regions
    assert train["dit_partition_global_rank"] == 3
    assert train["dit_partition_global_tokens"] == 2
    owner, _ = runner_constructor(process, train, network, root, output)
    try:
        module = getattr(owner.transformer, NAME)
        before = deepcopy(module.state_dict())
        groups = owner.setup_trainable_parameters()
        assert all(not p.requires_grad for p in module.parameters())
        assert not {id(p) for p in module.parameters()} & {id(p) for g in groups for p in g["params"]}
        data.items[0]["reference_images"] = [data.items[0]["image_path"]]
        owner.train([data], num_epochs=1, total_steps=1, batch_size=1, multi_noise_timesteps=1,
            save_every_n_steps=0, sample_every_n_steps=0, enable_bucketing=False,
            base_resolutions=[32], latent_encoding_mode="onthefly_gpu", text_encoding_mode="cpu_prefetch")
        for key, value in before.items():
            assert torch.equal(value, module.state_dict()[key])
        assert all(p.grad is None for p in module.parameters())
    finally:
        owner.cleanup()


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
def test_public_trainable_summary_still_requires_dit_ownership(tmp_path, method):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.models.iris_3b.loader import save_model
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from iris_3b_native_test import fixture_model
    model, cfg, _, _ = fixture_model()
    root = save_model(model, cfg, tmp_path / "iris.safetensors")
    with pytest.raises(ValueError, match="train_unet"):
        TrainingRunCreateRequest(base_model_path=str(root), training_method=method,
            train_unet=False, train_text_encoder=True, dit_partition_training_enabled=True,
            dit_partition_global_adapter_enabled=True)
    request = TrainingRunCreateRequest(base_model_path=str(root), training_method=method,
        total_steps=1, train_unet=True, train_text_encoder=True, dit_partition_training_enabled=True,
        dit_partition_global_adapter_enabled=True)
    generator = TrainingConfigGenerator()
    generate = generator.generate_lora_config if method == "lora" else generator.generate_full_finetune_config
    document = yaml.safe_load(generate(request.model_dump(), run_name="summary",
        base_model_path=str(root), output_dir=str(tmp_path / "out"),
        dataset_configs=[dict(dataset_id=1, path=str(tmp_path))]))
    document["config"]["process"][0]["train"]["train_unet"] = False
    with pytest.raises(ValueError, match="train_unet"):
        _prepare_training_process_config(document, str(root))
