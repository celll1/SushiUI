"""MOSS component-preserving grouped optimizers, real hooks and CPU transfer slots."""
import shutil
import pytest
import torch


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_groups_qwen_continuation(tmp_path,monkeypatch,method,*,profile='native',mnt=2,optimizer='adamw',count=3,packed=False,lr_options=None,corrupt=False,dtype='fp32'):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_frozen_caption_relora_test import source
    from moss_image_control_training_test import dataset,train
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from core.training.checkpoint_runtime import RUNTIME_KEY
    cpu_setup(monkeypatch);torch.manual_seed(91);source(tmp_path,profile,packed=packed);items=dataset(tmp_path)
    config=dict(seed=17,optimizer=optimizer,num_optimizer_groups=count,gradient_checkpointing=True,
        blocks_to_swap=3,gradient_accumulation_steps=1,use_ema=False,text_encoding_mode='onthefly_gpu',
        full_finetune_dequantize_int8_base=packed and method in ('full','relora'))
    config.update(lr_options or {})
    def owner(folder,resume=None):
        cls={'full':FullParameterTrainer,'lora':LoRATrainer,'relora':ReLoRATrainer,'controlnet':ControlNetTrainer}[method]
        return cls(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=3,num_optimizer_groups=count,
            weight_dtype=dtype,training_dtype=dtype,vae_dtype='fp32',mixed_precision=False,
            train_text_encoder=True,text_encoder_lr=.0003,resume_from_checkpoint=resume,train_config=dict(config,train_adapter=method!='controlnet',adapter_lr=None if method=='controlnet' else .0002,
                bucket_strategy='resize',controlnet_type='lllite'),
            **({} if method=='full' else dict(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4) if method=='controlnet'
                else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32',**(dict(relora_merge_every=2,restart_warmup_steps=1) if method=='relora' else {}))))
    baseline=owner(tmp_path/'baseline'/'run');initial={name:p.clone() for name,p in baseline.transformer.named_parameters()}
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=mnt,gradient_accumulation_steps=1,
        text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],sample_seed=17,
        sample_steps=1,sample_width=32,sample_height=32,sample_guidance_scale=1.,sample_image_format='png')
    train(baseline,items,**args)
    manager=baseline.fused_optimizer_groups
    assert manager is not None and 1<=len(manager.optimizers)<=count and not manager.hook_handles
    assert all(p.grad is None for opt in manager.optimizers for group in opt.param_groups for p in group['params'])
    assert list(baseline.output_dir.glob('samples/*.png'))
    if method!='relora':
        clocks=[state['step'] for opt in manager.optimizers for state in opt.state.values() if 'step' in state]
        assert clocks and all(int(step)==4 for step in clocks)
    rates={group['initial_lr'] for opt in manager.optimizers for group in opt.param_groups}
    assert .0003 in rates and (.0002 in rates if method!='controlnet' else .0001 in rates)
    if method!='controlnet':assert any(not torch.equal(p,initial[name]) for name,p in baseline.transformer.named_parameters())
    state=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    assert state[RUNTIME_KEY]['recipe']['optimizer_groups']['requested']==count
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    if corrupt:
        path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        state[RUNTIME_KEY]['recipe']['optimizer_groups']['requested']+=1;torch.save(state,path)
        invalid=owner(folder,'latest')
        with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,items,'latest',**args)
        assert not invalid.fused_optimizer_groups.hook_handles
        return
    resumed=owner(folder,'latest');assert resumed._loaded_checkpoint_path
    train(resumed,items,'latest',**args)
    for component in ('transformer','text_encoder'):
        for name,value in getattr(baseline,component).state_dict().items():torch.testing.assert_close(value,getattr(resumed,component).state_dict()[name],atol=1e-6,rtol=1e-6,msg=name)
    for left,right in zip(manager.optimizers,resumed.fused_optimizer_groups.optimizers):
        a=left.state_dict();b=right.state_dict();assert a['param_groups']==b['param_groups']
        assert a['state'].keys()==b['state'].keys()
        for slot,values in a['state'].items():
            for name,value in values.items():
                if torch.is_tensor(value):torch.testing.assert_close(value,b['state'][slot][name],atol=1e-6,rtol=1e-6)
                else:assert value==b['state'][slot][name]
    assert not torch.cuda.is_initialized()
