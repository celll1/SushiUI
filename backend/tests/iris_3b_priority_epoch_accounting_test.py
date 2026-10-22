"""Priority repetitions through real Iris RGB training and checkpoint continuation."""
import json
from PIL import Image
import pytest
import torch
from core.training.full_parameter_trainer import FullParameterTrainer
from iris_3b_full_trainer_test import setup, cpu_threads


@pytest.mark.parametrize('epoch_based', [True, False])
def test_no_bucket_priority_counts_and_continuation(tmp_path, monkeypatch, epoch_based):
    owner, data, root = setup(tmp_path, monkeypatch, 'cpu_prefetch')
    normal = tmp_path / 'normal.png'
    Image.new('RGB', (32, 32), (60, 40, 20)).save(normal)
    data.items.append(dict(image_path=str(normal), caption='blue dog', width=32, height=32))
    priority = dict(entries=[dict(caption_contains='red fox')], multiplier=2, timing='epoch_start')
    options = dict(num_epochs=2, batch_size=1, save_every_n_steps=1,
        sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
        text_encoding_mode='cpu_prefetch', latent_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2, gradient_accumulation_steps=2, priority_training=priority)
    pixels = []
    totals = []
    from core.training.ops import iris_3b_ops
    actual = iris_3b_ops.train_step
    def step(trainer, ctx):
        pixels.append(round(float((ctx.latents[0, 0, 0, 0] + 1) * 127.5)))
        return actual(trainer, ctx)
    monkeypatch.setattr(iris_3b_ops, 'train_step', step)
    try:
        owner.train([data], **options, total_steps=None if epoch_based else 4,
            update_total_steps_callback=totals.append)
        assert totals[0] == (12 if epoch_based else 4)
        if epoch_based:
            assert pixels == [100, 100, 100, 100, 60, 60] * 2
            assert (owner.output_dir / 'run_step_000012.safetensors').is_file()
        else:
            assert pixels == [100, 100, 100, 100]
        step = 12 if epoch_based else 4
        checkpoint = owner.output_dir / f'run_step_{step:06d}.safetensors'
        state = json.loads(checkpoint.with_name(checkpoint.stem + '_state.json').read_text(encoding='utf-8'))
        assert state['batches_per_epoch'] == 3
        if not epoch_based:
            resumed = FullParameterTrainer(model_path=str(root), output_dir=str(owner.output_dir),
                device='cpu', weight_dtype='fp32', training_dtype='fp32', vae_dtype='fp32',
                mixed_precision=False, attention_backend='native', resume_from_checkpoint=str(checkpoint),
                train_config={'seed':17, 'text_encoding_mode':'cpu_prefetch'})
            pixels.clear()
            try:
                resumed.train([data], **options, total_steps=6)
                assert pixels == [60, 60]
                assert not resumed._resume_structure_changed
                assert (resumed.output_dir / 'run_step_000006.safetensors').is_file()
            finally:
                resumed.cleanup()
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('bucketing', [False, True])
def test_missing_legacy_priority_config_keeps_normal_training(tmp_path, monkeypatch, bucketing):
    owner, data, _ = setup(tmp_path, monkeypatch, 'cpu_prefetch')
    try:
        owner.train([data], num_epochs=1, total_steps=2, batch_size=1,
            save_every_n_steps=1, sample_every_n_steps=0, enable_bucketing=bucketing,
            base_resolutions=[32], text_encoding_mode='cpu_prefetch',
            latent_encoding_mode='swap_onthefly', multi_noise_timesteps=2,
            priority_training={'_legacy_path': str(tmp_path / 'missing.yaml')})
        assert (owner.output_dir / 'run_step_000002.safetensors').is_file()
        assert owner._batches_per_epoch == 1
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()
