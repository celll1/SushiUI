"""Real LoRA/Control optimizers and pending continuation with frozen CPU slots."""
import shutil
from copy import deepcopy
import pytest
import torch
from moss_image_frozen_caption_relora_test import source
from moss_image_unet_partition_test import data
from moss_image_control_training_test import train


def cpu_setup(monkeypatch):
    from ming_image_01_block_offload_test import cpu_transfers
    import core.models.moss_image.block_offload as offload
    cpu_transfers(monkeypatch);original=offload.setup_training_block_swap
    def setup(trainer):
        device=trainer.device;trainer.device=torch.device('cuda')
        try:original(trainer)
        finally:trainer.device=device
    monkeypatch.setattr(offload,'setup_training_block_swap',setup)


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('profile',['native','gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,method,profile,packed,partitioned,*,preview=False,corrupt_recipe=False,depth_kind=None,global_summary=None,fp8_kind=None,algorithm="lora",decompose=False):
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    from core.training.checkpoint_runtime import RUNTIME_KEY
    cpu_setup(monkeypatch);torch.manual_seed(73);source(tmp_path,profile,packed=packed)
    common=dict(GLOBAL,training_method=method,seed=17,gradient_checkpointing=True,block_swap_h2d_only=True,
        block_swap_ring_size=1,optimizer='adamw',gradient_accumulation_steps=3,use_ema=True,ema_decay=.7,ema_update_every=2,
        dit_partition_training_enabled=partitioned,dit_partition_global_adapter_enabled=partitioned,
        bucket_strategy='resize',latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu',lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    if fp8_kind:common.update(fp8_base_dtype=fp8_kind,adapter_algorithm=algorithm,weight_decompose=decompose)
    if global_summary is not None:common['dit_partition_global_adapter_enabled']=global_summary
    if depth_kind:
        from moss_image_partition_depth_test import options
        common.update(options(depth_kind),repa_enable=False)
    def owner(folder,resume=None):
        cls=LoRATrainer if method=='lora' else ControlNetTrainer
        extra=dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32') if method=='lora' else dict(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
        return cls(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=3,
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=True,
            resume_from_checkpoint=resume,train_config=common,**extra)
    baseline=owner(tmp_path/'baseline'/'run');items=data(tmp_path)
    frozen={name:value.clone() for name,value in baseline.transformer.state_dict().items()
        if name.endswith(('original_module.weight','original_module.weight_scale'))}
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[128 if profile=='parent' else 64],text_encoding_mode='onthefly_gpu')
    if preview:
        args.update(sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],sample_width=128,sample_height=128,
            sample_steps=1,sample_guidance_scale=1.,sample_image_format='png')
    baseline_conductor=baseline.layer_offload_conductor
    masters={i:{key:value.clone() for key,value in planes.items()} for i,planes in baseline_conductor._masters.items()}
    train(baseline,items,**args)
    for i,planes in masters.items():
        for key,value in planes.items():assert torch.equal(value,baseline_conductor._masters[i][key])
    assert not baseline.use_fused_backward and baseline.fused_optimizer_groups is None
    for name,value in frozen.items():assert torch.equal(value,baseline.transformer.state_dict()[name]),name
    runtime=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',weights_only=True,map_location='cpu')[RUNTIME_KEY]
    assert runtime['gradients'] and runtime['recipe']['frozen_block_swap']['format']=='moss-frozen-training-swap-v1'
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    if corrupt_recipe:
        path=folder/'run_step_000002_optimizer.pt';saved=torch.load(path,map_location='cpu',weights_only=True)
        saved[RUNTIME_KEY]['recipe']['frozen_block_swap']['ownership']='mutable-base'
        torch.save(saved,path)
    resumed=owner(folder,'latest');resumed_conductor=resumed.layer_offload_conductor
    if method=='controlnet':assert 'lllite_step_000002' in resumed._loaded_checkpoint_path
    if corrupt_recipe:
        before=deepcopy(resumed.transformer.state_dict())
        with pytest.raises(ValueError):train(resumed,items,'latest',**args)
        for key,value in before.items():assert torch.equal(value,resumed.transformer.state_dict()[key]),key
        baseline_conductor.cleanup();resumed_conductor.cleanup()
        assert not torch.cuda.is_initialized()
        return
    train(resumed,items,'latest',**args)
    if preview:
        assert list(baseline.output_dir.glob('samples/*.png')) and list(resumed.output_dir.glob('samples/*.png'))
    for name in ('transformer','text_encoder','controlnet'):
        left=getattr(baseline,name,None);right=getattr(resumed,name,None)
        if left is not None:
            for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    assert baseline.optimizer.state_dict()['state'].keys()==resumed.optimizer.state_dict()['state'].keys()
    for key,state in baseline.optimizer.state_dict()['state'].items():
        for name,value in state.items():
            other=resumed.optimizer.state_dict()['state'][key][name]
            if torch.is_tensor(value):torch.testing.assert_close(value,other,atol=1e-6,rtol=1e-6)
            else:assert value==other
    assert baseline._ema_step_counter==resumed._ema_step_counter
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    for trainer,conductor in ((baseline,baseline_conductor),(resumed,resumed_conductor)):
        assert not conductor.engine.active and conductor.engine.stats().d2h_bytes==0
        assert not conductor.managed_tensor_ids().intersection(id(p) for p in trainer.transformer.parameters() if p.requires_grad)
        conductor.cleanup()
    assert not torch.cuda.is_initialized()
