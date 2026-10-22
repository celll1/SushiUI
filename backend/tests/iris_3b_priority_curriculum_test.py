"""Repeated priority batches count in both resolution phases and restore exactly."""
from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
from PIL import Image
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads
from core.models.iris_3b.loader import load_model, save_model
from core.models.iris_3b.vendor.models import IrisDiT
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.lora_trainer import LoRATrainer
from core.training.relora_trainer import ReLoRATrainer
from core.training.iris_3b_control_trainer import Iris3BControlTrainer
from core.training.ops import iris_3b_ops


@pytest.mark.parametrize('method', ['full', 'lora', 'relora', 'standard', 'lllite'])
@pytest.mark.parametrize('step_based', [False, True])
@pytest.mark.parametrize('resolution_mode,cut', [('max',4),('max',6),('max',10),('random',10)])
def test_priority_curriculum_targets_phase_inputs_and_resume(tmp_path, monkeypatch, method, step_based, resolution_mode, cut):
    initial, data, root = setup(tmp_path, monkeypatch, 'cpu_prefetch')
    initial.cleanup()
    _, cfg = load_model(root, dtype=torch.float32)
    cfg.model = replace(cfg.model, patch_size=16)
    model = IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=.03)
    save_model(model, cfg, root)
    data.items = []
    oracles = {64: [], 128: [], 256: []}
    for index, size in enumerate([128, 256, 128, 256]):
        y, x = np.mgrid[:size, :size]
        pixels = np.stack(((x+index*17)%256, y%256, (x+y)%256), axis=-1).astype(np.uint8)
        image = Image.fromarray(pixels)
        path = tmp_path / f'source_{index}.png'
        image.save(path)
        data.items.append(dict(image_path=str(path), caption='red fox' if index<2 else 'blue dog', width=size, height=size))
        for target in oracles:
            array = np.asarray(image.resize((target,target), Image.Resampling.LANCZOS)).copy().astype(np.float32)/255
            oracles[target].append(torch.from_numpy(array).permute(2,0,1)*2-1)
    source = deepcopy(data.items)
    from collections import Counter
    import random
    import zlib
    from core.training.bucketing import BucketManager
    phase_counts = []
    for resolutions in [[64,128],[128,256]]:
        manager = BucketManager(resolutions, divisibility=16, strategy='resize', multi_resolution_mode=resolution_mode)
        groups = Counter()
        for item in source:
            bucket = manager.select_bucket(item['width'], item['height'], rng=random.Random(zlib.crc32(item['image_path'].encode())))
            groups[(item['caption']=='red fox', bucket.width, bucket.height)] += 1
        phase_counts.append(sum(((count+1)//2)*(2 if key[0] else 1) for key, count in groups.items()))
    warm_steps, normal_steps = [count*2 for count in phase_counts]
    total = warm_steps+normal_steps*2
    if resolution_mode=='max':assert phase_counts==[3,6] and total==30
    config = dict(seed=23, res_curriculum_enable=True, res_curriculum_warmup_steps=5,
                  res_curriculum_warmup_scale=.5, text_encoding_mode='cpu_prefetch')
    control = method in ('standard', 'lllite')
    cls = Iris3BControlTrainer if control else (FullParameterTrainer if method=='full' else (ReLoRATrainer if method=='relora' else LoRATrainer))
    kwargs = dict(model_path=str(root), output_dir=str(tmp_path/'priority_curriculum'), device='cpu',
        weight_dtype='fp32', training_dtype='fp32', vae_dtype='fp32', mixed_precision=False,
        attention_backend='native', train_config=config)
    if method in ('lora','relora'):kwargs.update(lora_rank=4, lora_alpha=6)
    if method=='relora':
        kwargs.update(relora_merge_every=4, relora_merge_unit='steps', restart_warmup_steps=2, optimizer_reset_strategy='full_reset')
    if control:
        kwargs.update(controlnet_type=method, init_from_unet=True,
            lllite_conditioning_channels=5, lllite_rank=3, conditioning_mode='outpaint')
    run = dict(num_epochs=3, total_steps=total if step_based else None, batch_size=2,
        max_step_saves_to_keep=0, max_optimizer_saves_to_keep=0, save_every_n_steps=2,
        sample_every_n_steps=0, enable_bucketing=True, base_resolutions=[128,256],
        multi_resolution_mode=resolution_mode, bucket_strategy='resize', text_encoding_mode='cpu_prefetch',
        latent_encoding_mode='onthefly_gpu', multi_noise_timesteps=2, gradient_accumulation_steps=2,
        priority_training=dict(entries=['caption:red fox'], multiplier=2))
    recorded = {}
    phases = {}
    actual = iris_3b_ops.train_step
    def step(trainer, ctx):
        value = ctx.latents.detach().clone()
        size = value.shape[-1]
        assert size in oracles and value.shape[-2]==size
        for sample in value:
            assert any(torch.allclose(sample, expected, rtol=0, atol=2e-7) for expected in oracles[size])
        recorded.setdefault(id(trainer), []).append(value)
        phases.setdefault(id(trainer), []).append(trainer._rc_current_phase)
        if control:
            condition = ctx.condition_images
            assert ctx.use_condition_images and condition.shape == (ctx.latents.shape[0],4,*ctx.latents.shape[-2:])
            mask = condition[:,3:4]
            assert bool((mask>=0).all() and (mask<=1).all())
            expected = (ctx.latents+1)/2*mask + .5*(1-mask)
            torch.testing.assert_close(condition[:,:3], expected, rtol=0, atol=2e-7)
        return actual(trainer, ctx)
    monkeypatch.setattr(iris_3b_ops, 'train_step', step)
    trainer = cls(**kwargs)
    frozen = deepcopy(trainer.transformer.state_dict()) if control else None
    branch_before = deepcopy(trainer.controlnet.state_dict()) if control else None
    totals = []
    try:
        trainer.train([data], **run, update_total_steps_callback=totals.append)
        assert totals[0]==total and trainer._rc_switch_epoch==1
        inputs = recorded[id(trainer)]
        assert len(inputs)==total
        assert phases[id(trainer)]==['warmup']*warm_steps+['normal']*(normal_steps*2)
        if resolution_mode=='max':
            assert all(value.shape==(2,3,128,128) for value in inputs[:warm_steps])
            assert all(value.shape[0]==1 for value in inputs[warm_steps:])
        checkpoint = trainer.output_dir / f'priority_curriculum_step_{cut:06d}.safetensors'
        state = json.loads(checkpoint.with_name(checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
        assert state['batches_per_epoch']==phase_counts[0 if state['epoch']==0 else 1]
        trained = trainer.controlnet if control else trainer.transformer
        weights = deepcopy(trained.state_dict()) if control or method in ('full','relora') else None
        if control:
            assert any(not torch.equal(v, trained.state_dict()[k]) for k,v in branch_before.items())
            for key,value in frozen.items():assert torch.equal(trainer.transformer.state_dict()[key], value)
        data.items = deepcopy(source)
        resumed = cls(**(kwargs | dict(resume_from_checkpoint=str(checkpoint))))
        try:
            resumed.train([data], **run)
            suffix = recorded[id(resumed)]
            assert len(suffix)==total-cut and not resumed._resume_structure_changed
            assert phases[id(resumed)]==phases[id(trainer)][cut:]
            for value, expected in zip(suffix, inputs[cut:]):
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
            if method=='relora':
                assert trainer.merge_count>0 and resumed.merge_count==trainer.merge_count
                for name,layer in trainer.lora_layers.items():
                    for key,value in layer.state_dict().items():
                        torch.testing.assert_close(resumed.lora_layers[name].state_dict()[key], value, rtol=0, atol=3e-8)
            if weights is not None:
                for key, value in weights.items():
                    torch.testing.assert_close((resumed.controlnet if control else resumed.transformer).state_dict()[key], value, rtol=0, atol=3e-8)
            assert (resumed.output_dir/f'priority_curriculum_step_{total:06d}.safetensors').is_file()
            if control:
                assert resumed._is_complete_controlnet_checkpoint(checkpoint)
                for key,value in frozen.items():assert torch.equal(resumed.transformer.state_dict()[key], value)
        finally:
            resumed.cleanup()
    finally:
        trainer.cleanup()
    assert not torch.cuda.is_initialized()
