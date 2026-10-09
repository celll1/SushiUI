"""ReLoRA recovery exports must not evict complete training generations."""
import pytest
import torch
from safetensors import safe_open

from iris_3b_full_trainer_test import setup, cpu_threads
from core.training.relora_trainer import ReLoRATrainer
from core.models.iris_3b.relora_artifacts import resolve_base
from core.training.base_trainer import _list_checkpoint_entries


@pytest.mark.parametrize("keep", [0, 1, 2])
def test_recovery_pairs_rotate_separately_from_main_bundle(tmp_path, monkeypatch, keep):
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    initial.cleanup()
    monkeypatch.setattr(ReLoRATrainer, "_refuse_unsupported_relora", staticmethod(lambda _: None))
    owner = ReLoRATrainer(model_path=str(root), output_dir=str(tmp_path/"run"), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", vae_dtype="fp32", mixed_precision=False,
        attention_backend="native", lora_rank=4, lora_alpha=6, relora_merge_every=1,
        restart_warmup_steps=0, train_config={"seed":17})
    deleted_rows = []
    monkeypatch.setattr(owner, "_delete_checkpoint_db_row", deleted_rows.append)
    try:
        owner.train([data], num_epochs=4, total_steps=4, batch_size=1, save_every_n_steps=1,
            max_step_saves_to_keep=keep, max_optimizer_saves_to_keep=keep,
            sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
        expected = keep or 4
        main = _list_checkpoint_entries(owner.output_dir)
        recovery = _list_checkpoint_entries(owner.output_dir/"relora_premerge")
        assert len(main) == len(recovery) == expected
        latest = owner.output_dir/"run_step_000004.safetensors"
        assert latest in main
        assert latest.with_name(latest.stem+"_state.json").is_file()
        assert latest.with_name(latest.stem+"_optimizer.pt").is_file()
        assert 4 not in deleted_rows
        for path in main + recovery:
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                assert resolve_base(path, handle.metadata()).is_file()
        assert not list(owner.output_dir.glob("*_premerge_*"))
        recovery_dir = owner.output_dir/"relora_premerge"
        orphan = recovery_dir/"run_step_000001_premerge_99_relora_base.safetensors"
        orphan.write_bytes(b"orphan")
        foreign = recovery_dir/"foreign_step_000001_premerge_notes.safetensors"
        foreign.write_bytes(b"unrecognized")
        if keep:
            progress = owner._checkpoint_bundle_progress
            owner._checkpoint_bundle_progress = (4, {"weights"})
            owner._cleanup_old_checkpoints(keep)
            assert orphan.exists()
            owner._checkpoint_bundle_progress = progress
        if keep:
            owner._cleanup_old_checkpoints(keep)
            assert not orphan.exists()
        else:
            owner._cleanup_old_checkpoints(0)
            assert orphan.exists()
        assert foreign.exists()
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()
