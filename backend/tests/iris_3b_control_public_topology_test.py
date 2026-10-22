"""Saved Control topology survives public edit, optimizer updates and latest resume."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads
from iris_3b_control_runner_test import prepare, runner_constructor


def saved_base(tmp_path, monkeypatch, profile):
    from iris_3b_control_network_test import models
    from core.models.iris_3b.loader import save_model
    donor, data, _ = setup(tmp_path, monkeypatch, "cpu_prefetch")
    cfg = deepcopy(donor.iris_3b_config)
    donor.cleanup()
    model = models(profile, True)
    cfg.model = model.cfg
    root = save_model(model, cfg, tmp_path / "base.safetensors")
    return root, data, deepcopy(model._residual_unet_spec)


@pytest.mark.parametrize("kind", ["standard", "lllite"])
@pytest.mark.parametrize("profile", ["residual", "hybrid"])
@pytest.mark.parametrize("explicit", [False, True])
def test_public_inherited_control_topology_update_edit_and_resume(tmp_path, monkeypatch, kind, profile, explicit):
    from api.routes import _extract_request_params_from_yaml
    root, data, spec = saved_base(tmp_path, monkeypatch, profile)
    settings = dict(train_unet=False, dit_rewiring_mode="inherit", dit_rewiring_spec=spec if explicit else None)
    output = tmp_path / "control" / "run"
    process, train, network = prepare(root, output, "preprocessor", "cpu_prefetch", control_type=kind, **settings)
    restored = _extract_request_params_from_yaml(process, job="controlnet")
    assert restored["dit_rewiring_mode"] == "inherit"
    assert restored["dit_rewiring_spec"] == settings["dit_rewiring_spec"]
    owner, _ = runner_constructor(process, train, network, root, output)
    options = dict(num_epochs=4, batch_size=1, multi_noise_timesteps=1,
        save_every_n_steps=1, sample_every_n_steps=0, enable_bucketing=False,
        base_resolutions=[32], latent_encoding_mode="onthefly_gpu", text_encoding_mode="cpu_prefetch")
    data.items[0]["reference_images"] = [data.items[0]["image_path"]]
    try:
        assert owner.controlnet.base_contract["topology"] == spec
        assert owner.transformer._residual_unet_spec == spec
        frozen = deepcopy(owner.transformer.state_dict())
        before = deepcopy(owner.controlnet.state_dict())
        owner.train([data], total_steps=1, **options)
        assert any(not torch.equal(value, owner.controlnet.state_dict()[key]) for key, value in before.items())
        assert all(torch.equal(value, owner.transformer.state_dict()[key]) for key, value in frozen.items())
        assert all(p.grad is None for p in owner.transformer.parameters())
        checkpoint = owner.output_dir / "public_step_000001.safetensors"
        assert owner._is_complete_controlnet_checkpoint(checkpoint)
        saved = deepcopy(owner.controlnet.state_dict())
        process2, train2, network2 = prepare(root, output, "preprocessor", "cpu_prefetch",
            resume="latest", control_type=kind, **restored_settings(restored))
        resumed, _ = runner_constructor(process2, train2, network2, root, output, resume="latest")
        try:
            assert resumed.controlnet.base_contract["topology"] == spec
            assert all(torch.equal(value, resumed.controlnet.state_dict()[key]) for key, value in saved.items())
            resumed.train([data], total_steps=2, **options)
            assert resumed._is_complete_controlnet_checkpoint(resumed.output_dir / "public_step_000002.safetensors")
        finally:
            resumed.cleanup()
    finally:
        owner.cleanup()


def restored_settings(restored):
    return {key: restored[key] for key in ("train_unet", "dit_rewiring_mode", "dit_rewiring_spec")}


@pytest.mark.parametrize("kind", ["standard", "lllite"])
@pytest.mark.parametrize("profile", ["residual", "hybrid"])
def test_public_inherited_control_refuses_different_topology(tmp_path, monkeypatch, kind, profile):
    from iris_3b_control_network_test import models
    root, _, _ = saved_base(tmp_path, monkeypatch, profile)
    different = models("hybrid" if profile == "residual" else "residual", True)._residual_unet_spec
    output = tmp_path / "control" / "run"
    process, train, network = prepare(root, output, "preprocessor", "cpu_prefetch",
        control_type=kind, dit_rewiring_mode="inherit", dit_rewiring_spec=different)
    with pytest.raises(ValueError, match="inherited topology"):
        runner_constructor(process, train, network, root, output)


@pytest.mark.parametrize("kind", ["standard", "lllite"])
def test_new_control_structure_requires_saved_full_base(tmp_path, monkeypatch, kind):
    from api.routes import TrainingRunCreateRequest
    from core.training.train_runner import _prepare_training_process_config
    from core.models.iris_3b import loader
    from iris_3b_control_trainer_test import make
    root, _, spec = saved_base(tmp_path, monkeypatch, "hybrid")
    with pytest.raises(ValueError, match="inherited topology"):
        TrainingRunCreateRequest(base_model_path=str(root), training_method="controlnet",
            controlnet_type=kind, dit_rewiring_mode="configure", dit_rewiring_spec=spec)
    process, _, _ = prepare(root, tmp_path / "out", "preprocessor", "cpu_prefetch", control_type=kind)
    process["train"]["dit_rewiring_mode"] = "configure"
    with pytest.raises(ValueError, match="inherited topology"):
        _prepare_training_process_config({"config": {"process": [process]}}, str(root))
    calls = []
    monkeypatch.setattr(loader, "load_components", lambda *a, **k: calls.append(True))
    with pytest.raises(ValueError, match="inherited topology"):
        make(root, tmp_path / "direct", controlnet_type=kind,
            train_config=dict(dit_rewiring_mode="configure", dit_rewiring_spec=spec))
    assert not calls
