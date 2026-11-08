"""Keep the selected continuation head when older steps are replayed."""
from checkpoint_space_retention_test import FakeTrainer, GIB, bt, steps_on_disk, write_set


def test_replayed_save_retains_its_complete_bundle(tmp_path, monkeypatch):
    trainer = FakeTrainer(tmp_path)
    write_set(tmp_path, trainer.run_name, 2)
    write_set(tmp_path, trainer.run_name, 1327)
    trainer._loaded_checkpoint_path = str(tmp_path / f'{trainer.run_name}_step_000002.safetensors')
    monkeypatch.setattr(bt, '_volume_free_bytes', lambda path: 100 * GIB)

    trainer._periodic_save_with_space_guard(
        step=8, epoch=0, batch_idx=6, multi_noise_timesteps=1,
        max_step_saves_to_keep=1, max_optimizer_saves_to_keep=1,
        save_every_n_steps=8)

    for suffix in ('.safetensors', '_optimizer.pt', '_state.json'):
        assert steps_on_disk(tmp_path, suffix) == [8]


def test_prewrite_pruning_keeps_the_loaded_rewind_source(tmp_path):
    trainer = FakeTrainer(tmp_path)
    write_set(tmp_path, trainer.run_name, 2)
    write_set(tmp_path, trainer.run_name, 1327)
    trainer._loaded_checkpoint_path = str(tmp_path / f'{trainer.run_name}_step_000002.safetensors')

    trainer._run_checkpoint_cleanup(1, global_step=8)

    assert steps_on_disk(tmp_path) == [2]
    assert steps_on_disk(tmp_path, '_optimizer.pt') == [2]


def test_complete_interrupted_replay_becomes_retention_head(tmp_path):
    trainer = FakeTrainer(tmp_path)
    for step in (2, 8, 1327):
        write_set(tmp_path, trainer.run_name, step)

    assert bt.BaseTrainer._cleanup_complete_interrupted_save(
        trainer, True, True, True, 1, 1, 8)

    assert steps_on_disk(tmp_path) == [8]
    assert steps_on_disk(tmp_path, '_optimizer.pt') == [8]


def test_an_external_source_does_not_change_destination_retention(tmp_path):
    trainer = FakeTrainer(tmp_path)
    for step in (2, 8):
        write_set(tmp_path, trainer.run_name, step)
    trainer._loaded_checkpoint_path = str(tmp_path.parent / 'other' / 'external_step_000002.safetensors')

    trainer._run_checkpoint_cleanup(1)

    assert steps_on_disk(tmp_path) == [8]
