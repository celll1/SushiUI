"""Bucketed priority/crop windows through real Full/LoRA RGB training and resume."""
from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
from PIL import Image
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads
from iris_3b_crop_test import options
from core.models.iris_3b.loader import load_model, save_model
from core.models.iris_3b.vendor.models import IrisDiT
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.lora_trainer import LoRATrainer
from core.training.relora_trainer import ReLoRATrainer
from core.training.iris_3b_control_trainer import Iris3BControlTrainer


@pytest.mark.parametrize('method', ['full', 'lora', 'relora', 'standard', 'lllite'])
@pytest.mark.parametrize('crop', [False, True])
@pytest.mark.parametrize('step_based', [False, True])
def test_priority_bucket_crop_epoch_and_checkpoint_suffix(tmp_path, monkeypatch, method, crop, step_based):
    initial, data, root = setup(tmp_path, monkeypatch, 'cpu_prefetch')
    initial.cleanup()
    _, cfg = load_model(root, dtype=torch.float32)
    cfg.model = replace(cfg.model, patch_size=16)
    model = IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=.03)
    save_model(model, cfg, root)
    data.items = []
    for index, caption in enumerate(['red fox', 'blue dog']):
        y, x = np.mgrid[:96, :128]
        pixels = np.stack(((x*2+index*17)%256, (y*2)%256, (x+y)%256), axis=-1).astype(np.uint8)
        path = tmp_path / f'source_{index}.png'
        Image.fromarray(pixels).save(path)
        data.items.append(dict(image_path=str(path), caption=caption, width=128, height=96))
    original_items = deepcopy(data.items)
    config = options(0, 0) | dict(crop_augment_enable=crop, text_encoding_mode='cpu_prefetch')
    control = method in ('standard', 'lllite')
    cls = Iris3BControlTrainer if control else (FullParameterTrainer if method == 'full' else (ReLoRATrainer if method=='relora' else LoRATrainer))
    kwargs = dict(model_path=str(root), output_dir=str(tmp_path/'priority_run'), device='cpu',
        weight_dtype='fp32', training_dtype='fp32', vae_dtype='fp32', mixed_precision=False,
        attention_backend='native', train_config=config)
    if method in ('lora','relora'):
        kwargs.update(lora_rank=4, lora_alpha=6)
    if method=='relora':
        kwargs.update(relora_merge_every=4, relora_merge_unit='steps', restart_warmup_steps=2, optimizer_reset_strategy='full_reset')
    if control:
        kwargs.update(controlnet_type=method, init_from_unet=True,
            lllite_conditioning_channels=5, lllite_rank=3, conditioning_mode='outpaint')
    run = dict(num_epochs=2, total_steps=12 if step_based else None, batch_size=1, save_every_n_steps=2,
        max_step_saves_to_keep=0, max_optimizer_saves_to_keep=0,
        sample_every_n_steps=0, enable_bucketing=True, base_resolutions=[32, 64],
        bucket_strategy='resize', multi_resolution_mode='max', text_encoding_mode='cpu_prefetch',
        latent_encoding_mode='onthefly_gpu', multi_noise_timesteps=2, gradient_accumulation_steps=2,
        priority_training=dict(entries=[dict(caption_contains='red fox')], multiplier=2))
    from core.training.ops import iris_3b_ops
    actual = iris_3b_ops.train_step
    observed = {}
    def train_step(trainer, ctx):
        observed.setdefault(id(trainer), []).append(ctx.latents.detach().clone())
        if control:
            condition = ctx.condition_images
            assert ctx.use_condition_images and condition.shape == (ctx.latents.shape[0],4,*ctx.latents.shape[-2:])
            mask = condition[:,3:4]
            assert bool((mask>=0).all() and (mask<=1).all())
            expected = (ctx.latents+1)/2*mask + .5*(1-mask)
            torch.testing.assert_close(condition[:,:3], expected, rtol=0, atol=2e-7)
        return actual(trainer, ctx)
    monkeypatch.setattr(iris_3b_ops, 'train_step', train_step)
    windows = {}
    def instrument(trainer):
        encode = trainer.encode_image
        def wrapped(image, **params):
            result = encode(image, **params)
            if crop:
                cx, cy, cw, ch = params['crop_box']
                assert 0 <= cx <= image.width-cw and 0 <= cy <= image.height-ch
                expected = image.convert('RGB').crop((cx, cy, cx+cw, cy+ch)).resize(
                    (params['target_width'], params['target_height']), Image.Resampling.LANCZOS)
                tensor = torch.from_numpy(np.asarray(expected).copy().astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1
                torch.testing.assert_close(result, tensor, rtol=0, atol=2e-7)
                windows.setdefault(id(trainer), []).append((cx, cy, cw, ch))
            return result
        monkeypatch.setattr(trainer, 'encode_image', wrapped)
    trainer = cls(**kwargs)
    frozen = deepcopy(trainer.transformer.state_dict()) if control else None
    branch_before = deepcopy(trainer.controlnet.state_dict()) if control else None
    totals = []
    instrument(trainer)
    try:
        trainer.train([data], **run, update_total_steps_callback=totals.append)
        assert totals[0] == 12
        inputs = observed[id(trainer)]
        assert len(inputs) == 12
        for epoch in range(2):
            for offset in [1, 2, 3]:
                torch.testing.assert_close(inputs[epoch*6], inputs[epoch*6+offset], rtol=0, atol=0)
            assert not torch.equal(inputs[epoch*6], inputs[epoch*6+4])
        if crop:
            assert len(windows[id(trainer)]) == 6
            assert any(cw < 128 or ch < 96 for cx, cy, cw, ch in windows[id(trainer)])
            assert trainer._crop_step_offsets == ([0, 6, 12, 18] if step_based else [0, 6, 12])
        checkpoint = trainer.output_dir / 'priority_run_step_000004.safetensors'
        state = json.loads(checkpoint.with_name(checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
        assert state['batches_per_epoch'] == 3 and state['batch_idx'] == 2
        trained = trainer.controlnet if control else trainer.transformer
        final_weights = deepcopy(trained.state_dict()) if control or method in ('full','relora') else None
        if control:
            assert any(not torch.equal(v, trained.state_dict()[k]) for k,v in branch_before.items())
            for key,value in frozen.items():assert torch.equal(trainer.transformer.state_dict()[key], value)
        data.items = deepcopy(original_items)
        resumed = cls(**(kwargs | dict(resume_from_checkpoint=str(checkpoint))))
        instrument(resumed)
        try:
            resumed.train([data], **run)
            suffix = observed[id(resumed)]
            assert len(suffix) == 8 and not resumed._resume_structure_changed
            for value, expected in zip(suffix, inputs[4:]):
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
            if method=='relora':
                assert trainer.merge_count>0 and resumed.merge_count==trainer.merge_count
                for name,layer in trainer.lora_layers.items():
                    for key,value in layer.state_dict().items():
                        torch.testing.assert_close(resumed.lora_layers[name].state_dict()[key], value, rtol=0, atol=3e-8)
            if final_weights is not None:
                for key, value in final_weights.items():
                    torch.testing.assert_close((resumed.controlnet if control else resumed.transformer).state_dict()[key], value, rtol=0, atol=3e-8)
            assert (resumed.output_dir/'priority_run_step_000012.safetensors').is_file()
            if control:
                assert resumed._is_complete_controlnet_checkpoint(checkpoint)
                for key,value in frozen.items():assert torch.equal(resumed.transformer.state_dict()[key], value)
        finally:
            resumed.cleanup()
    finally:
        trainer.cleanup()
    assert not torch.cuda.is_initialized()


def test_batch_two_variable_crop_counts_and_second_epoch_resume(tmp_path, monkeypatch):
    from collections import Counter
    from core.training.crop_planner import CropPlanner
    owner, data, root = setup(tmp_path, monkeypatch, 'cpu_prefetch')
    owner.cleanup()
    _, cfg = load_model(root, dtype=torch.float32)
    cfg.model = replace(cfg.model, patch_size=16)
    model = IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=.03)
    save_model(model, cfg, root)
    data.items = []
    for index in range(4):
        y, x = np.mgrid[:96, :128]
        pixels = np.stack(((x*2+index*17)%256, (y*2)%256, (x+y)%256), axis=-1).astype(np.uint8)
        path = tmp_path / f'variable_{index}.png'
        Image.fromarray(pixels).save(path)
        data.items.append(dict(image_path=str(path), caption='red fox' if index<2 else 'blue dog', width=128, height=96))
    source = deepcopy(data.items)
    config = options(0, .5)
    # Choose a plan with different bucket-rounding costs across these three epochs.
    for seed in range(23, 87):
        config['crop_plan_seed'] = seed
        planner = CropPlanner(config, [32, 64], divisibility=16)
        counts = []
        for epoch in range(3):
            groups = Counter()
            for item in source:
                spec = planner.spec_for(epoch, item['image_path'], 128, 96)
                groups[(item['caption']=='red fox', spec.bucket_w, spec.bucket_h)] += 1
            counts.append(sum(((count+1)//2)*(2 if key[0] else 1) for key, count in groups.items()))
        if len(set(counts))>1:
            break
    else:
        pytest.fail('Could not select a variable bucket-rounding plan')
    kwargs = dict(model_path=str(root), output_dir=str(tmp_path/'variable_run'), device='cpu',
        weight_dtype='fp32', training_dtype='fp32', vae_dtype='fp32', mixed_precision=False,
        attention_backend='native', train_config=config)
    run = dict(num_epochs=3, total_steps=None, batch_size=2, save_every_n_steps=2,
        max_step_saves_to_keep=0, max_optimizer_saves_to_keep=0, sample_every_n_steps=0,
        enable_bucketing=True, base_resolutions=[32,64], bucket_strategy='resize',
        text_encoding_mode='cpu_prefetch', latent_encoding_mode='onthefly_gpu',
        multi_noise_timesteps=2, gradient_accumulation_steps=2,
        priority_training=dict(entries=['caption:red fox'], multiplier=2))
    from core.training.ops import iris_3b_ops
    actual = iris_3b_ops.train_step
    observed = {}
    def step(trainer, ctx):
        observed.setdefault(id(trainer), []).append(ctx.latents.detach().clone())
        return actual(trainer, ctx)
    monkeypatch.setattr(iris_3b_ops, 'train_step', step)
    trainer = FullParameterTrainer(**kwargs)
    totals = []
    try:
        trainer.train([data], **run, update_total_steps_callback=totals.append)
        assert totals[0] == sum(counts)*2
        assert trainer._crop_step_offsets == [0, counts[0]*2, sum(counts[:2])*2, sum(counts)*2]
        inputs = observed[id(trainer)]
        assert len(inputs) == sum(counts)*2
        cut = counts[0]*2 + 2
        checkpoint = trainer.output_dir / f'variable_run_step_{cut:06d}.safetensors'
        state = json.loads(checkpoint.with_name(checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
        assert state['epoch']==1 and state['batch_idx']==1 and state['batches_per_epoch']==counts[1]
        weights = deepcopy(trainer.transformer.state_dict())
        data.items = deepcopy(source)
        resumed = FullParameterTrainer(**(kwargs | dict(resume_from_checkpoint=str(checkpoint))))
        try:
            resumed.train([data], **run)
            suffix = observed[id(resumed)]
            assert len(suffix)==len(inputs)-cut and not resumed._resume_structure_changed
            for value, expected in zip(suffix, inputs[cut:]):
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
            for key, value in weights.items():
                torch.testing.assert_close(resumed.transformer.state_dict()[key], value, rtol=0, atol=3e-8)
        finally:
            resumed.cleanup()
    finally:
        trainer.cleanup()
    assert not torch.cuda.is_initialized()
