"""Complete ReLoRA bundle publication and rewind failure injection."""
import json
from pathlib import Path

import pytest
import torch

from iris_3b_full_trainer_test import setup, cpu_threads
from core.training.relora_trainer import ReLoRATrainer
from core.models.iris_3b.relora_artifacts import file_digest
from core.models.iris_3b.relora_bundle import bundle_path, validate_bundle, read_manifest


@pytest.fixture
def owner(tmp_path, monkeypatch, request):
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    monkeypatch.setattr(ReLoRATrainer, "_refuse_unsupported_relora", staticmethod(lambda _:None))
    trainer = ReLoRATrainer(model_path=str(root), output_dir=str(tmp_path/"run"), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", vae_dtype="fp32", mixed_precision=False,
        attention_backend="native", lora_rank=4, lora_alpha=6, relora_merge_every=1,
        restart_warmup_steps=0, train_config={"seed":17, "use_ema":getattr(request, "param", False), "ema_device":"cpu"})
    try:
        trainer.train([data], num_epochs=2, total_steps=2, batch_size=1, save_every_n_steps=1,
            sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
        trainer._test_dataset = data
        yield trainer
    finally:
        trainer.cleanup()
    assert not torch.cuda.is_initialized()


def current(owner):
    adapter = owner.output_dir/"run_step_000002.safetensors"
    record = validate_bundle(adapter)
    names = list(record["files"]) + [bundle_path(adapter).name]
    return adapter, {name:file_digest(owner.output_dir/name) for name in names}


def save(owner):
    owner._save_checkpoint_bundle(2, 1, 1, 1)


@pytest.mark.parametrize("stage", ["save_checkpoint", "save_training_state", "save_optimizer_state", "save_ema_state"])
def test_stage_failure_keeps_existing_complete_bundle(owner, monkeypatch, stage):
    adapter, original = current(owner)
    directory = owner.output_dir
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(owner, stage, fail)
    with pytest.raises(OSError, match="disk full"):
        save(owner)
    owner._delete_partial_step_artifacts(2)
    assert owner.output_dir == directory
    assert not hasattr(owner, "_checkpoint_save_kind")
    validate_bundle(adapter)
    assert {name:file_digest(directory/name) for name in original} == original
    assert not list(directory.glob(".iris-relora-save-*"))


@pytest.mark.parametrize("member", ["run_step_000002.safetensors", "run_step_000002_relora_base.safetensors", "run_step_000002_relora_bundle.json"])
def test_publication_failure_restores_all_previous_members(owner, monkeypatch, member):
    import core.models.iris_3b.relora_bundle as module
    adapter, original = current(owner)
    directory = owner.output_dir
    real_replace = module.os.replace
    failed = []
    def replace(source, target):
        if Path(source).parent.name == "new" and Path(target).parent == directory and Path(target).name == member and not failed:
            failed.append(True)
            raise OSError("publication failed")
        return real_replace(source, target)
    monkeypatch.setattr(module.os, "replace", replace)
    with pytest.raises(OSError, match="publication failed"):
        save(owner)
    assert failed
    owner._delete_partial_step_artifacts(2)
    validate_bundle(adapter)
    assert {name:file_digest(directory/name) for name in original} == original
    assert not list(directory.glob(".iris-relora-save-*"))


def test_successful_overwrite_publishes_manifest_and_registers_final_paths(owner, monkeypatch):
    adapter, original = current(owner)
    callbacks = []
    def record(**kwargs):
        assert validate_bundle(adapter)
        assert owner.output_dir == adapter.parent
        assert adapter not in kwargs["before_entries"]
        callbacks.append(kwargs)
    monkeypatch.setattr(owner, "_record_checkpoint_db_row", record)
    with torch.no_grad():
        next(iter(owner.lora_layers.values())).lora_up.weight.add_(.01)
    save(owner)
    assert len(callbacks) == 1
    assert file_digest(adapter) != original[adapter.name]
    assert owner._completed_checkpoint_bundle_stages(2) == {"weights", "state", "optimizer", "ema"}
    assert not list(owner.output_dir.glob(".iris-relora-save-*"))


@pytest.mark.parametrize("kind", ["missing_manifest", "state_bytes", "optimizer_bytes", "base_bytes"])
def test_incomplete_or_changed_bundle_refuses_before_loading(owner, monkeypatch, kind):
    adapter, _ = current(owner)
    if kind == "missing_manifest":
        bundle_path(adapter).unlink()
    else:
        suffix = {"state_bytes":"_state.json", "optimizer_bytes":"_optimizer.pt", "base_bytes":"_relora_base.safetensors"}[kind]
        with adapter.with_name(adapter.stem+suffix).open("ab") as handle:
            handle.write(b"changed")
    def forbid(*args, **kwargs):
        pytest.fail("Invalid bundle reached model loading")
    monkeypatch.setattr("core.models.iris_3b.loader.load_model", forbid)
    with pytest.raises(ValueError, match="manifest|SHA-256"):
        ReLoRATrainer(model_path=owner.model_path, output_dir=str(owner.output_dir), device="cpu",
            weight_dtype="fp32", training_dtype="fp32", resume_from_checkpoint=str(adapter))


@pytest.mark.parametrize("fault", ["escape", "missing", "schema", "flag", "digest"])
def test_manifest_inventory_is_strict(owner, fault):
    adapter, _ = current(owner)
    manifest = bundle_path(adapter)
    record = read_manifest(adapter)
    if fault == "escape":
        record["files"]["../outside"] = "a"*64
    elif fault == "missing":
        del record["files"][adapter.name]
    elif fault == "schema":
        record["schema_version"] = True
    elif fault == "flag":
        record["ema"] = 1
    else:
        record["files"][adapter.name] = "bad"
    manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_bundle(adapter)


@pytest.mark.parametrize("owner", [True], indirect=True)
def test_ema_inventory_is_required_and_stale_members_are_removed(owner, monkeypatch):
    adapter, _ = current(owner)
    assert read_manifest(adapter)["ema"]
    ema = owner.output_dir/"run_ema_step_000002.safetensors"
    assert ema.is_file()
    def skip(*args, **kwargs):
        return None
    monkeypatch.setattr(owner, "_save_ema_checkpoint", skip)
    ema.unlink()
    with pytest.raises(ValueError, match="required members"):
        save(owner)
    owner.use_ema = False
    save(owner)
    assert not read_manifest(adapter)["ema"]
    assert not (owner.output_dir/"run_step_000002_ema_state.pt").exists()
    assert not (owner.output_dir/"run_ema_step_000002_relora_base.safetensors").exists()


def test_failed_rollback_preserves_recovery_files(owner, monkeypatch):
    import core.models.iris_3b.relora_bundle as module
    adapter, original = current(owner)
    directory = owner.output_dir
    real_replace = module.os.replace
    def replace(source, target):
        source, target = Path(source), Path(target)
        if target.parent == directory:
            if source.parent.name == "new" and target.name == adapter.name:
                raise OSError("publish failed")
            if source.parent.name == "old" and target.name.endswith("_relora_base.safetensors"):
                raise OSError("restore failed")
        return real_replace(source, target)
    monkeypatch.setattr(module.os, "replace", replace)
    with pytest.raises(RuntimeError, match="recovery files retained"):
        save(owner)
    owner._delete_partial_step_artifacts(2)
    transactions = list(directory.glob(".iris-relora-save-*"))
    assert len(transactions) == 1
    backup = transactions[0]/"old"
    for name, digest in original.items():
        target = backup/name if (backup/name).is_file() else directory/name
        assert file_digest(target) == digest
    with pytest.raises(ValueError, match="manifest"):
        validate_bundle(adapter)


def test_stop_at_completed_batch_publishes_resumable_bundle(owner):
    options = dict(model_path=owner.model_path, output_dir=str(owner.output_dir), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", vae_dtype="fp32", mixed_precision=False,
        attention_backend="native", lora_rank=4, lora_alpha=6, relora_merge_every=1,
        restart_warmup_steps=0, train_config={"seed":17})
    def train(trainer, **kwargs):
        return trainer.train([owner._test_dataset], num_epochs=4, total_steps=4, batch_size=1,
            resume_from_checkpoint=trainer.resume_from_checkpoint, save_every_n_steps=0,
            sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu", **kwargs)
    stopped = ReLoRATrainer(**options, resume_from_checkpoint=str(owner.output_dir/"run_step_000002.safetensors"))
    def progress(**values):
        if values.get("phase") == "training" and values.get("step") == 3:
            (stopped.output_dir/".stop_training").touch()
    try:
        with pytest.raises(KeyboardInterrupt):
            train(stopped, progress_callback=progress)
        path = owner.output_dir/"run_step_000003.safetensors"
        record = validate_bundle(path)
        assert record["epoch"] == 2
        state = json.loads(path.with_name(path.stem+"_state.json").read_text(encoding="utf-8"))
        assert state["batch_idx"] == 1
        resumed = ReLoRATrainer(**options, resume_from_checkpoint=str(path))
        try:
            train(resumed)
            assert resumed.merge_count == 4
            validate_bundle(owner.output_dir/"run_step_000004.safetensors")
        finally:
            resumed.cleanup()
    finally:
        stopped.cleanup()


@pytest.mark.parametrize("owner", [False, True], indirect=True)
def test_space_plan_counts_all_manifest_members(owner):
    adapter, _ = current(owner)
    record = read_manifest(adapter)
    expected = sum((adapter.parent/name).stat().st_size for name in record["files"]) + bundle_path(adapter).stat().st_size
    assert sum(owner._existing_checkpoint_set_parts()[0]) == expected
    assert owner._estimate_checkpoint_set_bytes([(100, 20)]) == 120
    initial = owner._estimate_checkpoint_set_bytes([])
    assert initial >= Path(owner.model_path).stat().st_size * (2 if owner.use_ema else 1)


def test_interrupted_save_failure_preserves_previous_bundle(owner, monkeypatch):
    adapter, original = current(owner)
    owner._iris_relora_completed_batch = (2, 1, 1)
    def fail(*args, **kwargs):
        raise OSError("state failed")
    monkeypatch.setattr(owner, "save_training_state", fail)
    assert owner._try_transactional_interrupted_save(2, 2, 1, 1) == (False, False, False)
    validate_bundle(adapter)
    assert {name:file_digest(adapter.parent/name) for name in original} == original
