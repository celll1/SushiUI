"""Preparation-time interrupts retain the unprocessed epoch in real trainers."""
import json
import pytest
from iris_3b_full_trainer_test import setup, cpu_threads


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
def test_next_epoch_preparation_stop_does_not_skip_batch(tmp_path, monkeypatch, method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial, data, root = setup(tmp_path, monkeypatch, "cpu_prefetch")
    initial.cleanup()
    cls = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    def trainer(resume=None):
        return cls(model_path=str(root), output_dir=str(tmp_path / "run"), device="cpu",
            weight_dtype="fp32", training_dtype="fp32", mixed_precision=False,
            attention_backend="native", resume_from_checkpoint=resume,
            train_config={"seed": 17, "text_encoding_mode": "cpu_prefetch"})
    options = dict(num_epochs=3, total_steps=6, batch_size=1, multi_noise_timesteps=2,
        gradient_accumulation_steps=2, save_every_n_steps=1, sample_every_n_steps=0,
        enable_bucketing=False, base_resolutions=[32], text_encoding_mode="cpu_prefetch",
        latent_encoding_mode="onthefly_gpu")
    owner = trainer()
    prepare = owner._prepare_epoch_items
    def interrupt(datasets, epoch, *args, **kwargs):
        if epoch == 1:
            raise KeyboardInterrupt
        return prepare(datasets, epoch, *args, **kwargs)
    owner._prepare_epoch_items = interrupt
    try:
        with pytest.raises(KeyboardInterrupt):
            owner.train([data], **options)
        state = json.loads((owner.output_dir / "run_step_000002_state.json").read_text())
        assert state["global_step"] == 2
        assert state["epoch"] == 1
        assert state["batch_idx"] == 0
    finally:
        owner.cleanup()
    resumed = trainer("latest")
    seen = []
    def progress(**event):
        if event.get("phase") == "training":
            seen.append(event["step"])
    try:
        resumed.train([data], **options, progress_callback=progress)
        assert seen == [3, 4, 5, 6]
        assert (resumed.output_dir / "run_step_000006.safetensors").is_file()
    finally:
        resumed.cleanup()
