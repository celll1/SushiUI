"""Full host gradients and ReLoRA merge-refresh through actual trainers."""
import shutil,hashlib
from copy import deepcopy
import pytest
import torch
from moss_image_frozen_caption_relora_test import source
from moss_image_unet_partition_test import data
from moss_image_control_training_test import train
from moss_image_frozen_swap_integration_test import cpu_setup


@pytest.mark.parametrize('method',['full','relora'])
@pytest.mark.parametrize('profile',['native','gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('packed',[False,True])
def test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,profile,packed,*,preview=False,corrupt=False,optimizer='adamw',depth_kind=None,partitioned=True,global_summary=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    cpu_setup(monkeypatch);torch.manual_seed(79);source(tmp_path,profile,packed=packed);items=data(tmp_path)
    source_file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    source_digest=hashlib.sha256(source_file.read_bytes()).hexdigest()
    config=dict(GLOBAL,seed=17,blocks_to_swap=3,block_swap_h2d_only=False,block_swap_ring_size=1,
        gradient_checkpointing=True,optimizer=optimizer,gradient_accumulation_steps=3,
        full_finetune_dequantize_int8_base=packed,use_ema=method=='full',ema_decay=.7,ema_update_every=2,
        bundle_vae=True,text_encoding_mode='onthefly_gpu',lora_dtype='fp32')
    config.update(dit_partition_training_enabled=partitioned,dit_partition_global_adapter_enabled=partitioned if global_summary is None else global_summary)
    recipe_key='partition_block_swap' if partitioned else 'full_frame_block_swap'
    if depth_kind:
        from moss_image_partition_depth_test import options
        config.update(options(depth_kind),repa_enable=False)
    def owner(folder,resume=None):
        cls=FullParameterTrainer if method=='full' else ReLoRATrainer
        extra={} if method=='full' else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32',relora_merge_every=2,restart_warmup_steps=0)
        return cls(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=3,
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=True,
            resume_from_checkpoint=resume,train_config=config,**extra)
    baseline=owner(tmp_path/'baseline'/'run');conductor=baseline.layer_offload_conductor
    assert conductor.conventional_backward and bool(getattr(conductor,'cpu_gradient_masters',False))==(method=='full')
    initial=deepcopy(baseline.transformer.state_dict())
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[128 if profile=='parent' else 64],text_encoding_mode='onthefly_gpu')
    if preview:args.update(sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],sample_steps=1,sample_width=128,sample_height=128,sample_guidance_scale=1.,sample_image_format='png')
    train(baseline,items,**args)
    assert not baseline.use_fused_backward and any(not torch.equal(v,baseline.transformer.state_dict()[k]) for k,v in initial.items())
    runtime=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert runtime['gradients'] and runtime['recipe'][recipe_key]['mode']==('host-gradients' if method=='full' else 'merge-refresh')
    if method=='relora':assert baseline.merge_count and baseline._moss_relora_history
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    if corrupt:
        path=folder/'run_step_000002_optimizer.pt';saved=torch.load(path,map_location='cpu',weights_only=True)
        saved[RUNTIME_KEY]['recipe'][recipe_key]['mode']='early-update'
        torch.save(saved,path)
    resumed=owner(folder,'latest');other_conductor=resumed.layer_offload_conductor
    if corrupt:
        before=deepcopy(resumed.transformer.state_dict())
        with pytest.raises(ValueError):train(resumed,items,'latest',**args)
        for key,value in before.items():assert torch.equal(value,resumed.transformer.state_dict()[key]),key
        conductor.cleanup();other_conductor.cleanup();assert not torch.cuda.is_initialized()
        return
    train(resumed,items,'latest',**args)
    if preview:assert list(baseline.output_dir.glob('samples/*.png')) and list(resumed.output_dir.glob('samples/*.png'))
    for component in ('transformer','text_encoder'):
        for key,value in getattr(baseline,component).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,component).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    left=baseline.optimizer.state_dict()['state'];right=resumed.optimizer.state_dict()['state'];assert left.keys()==right.keys()
    for slot,state in left.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,right[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==right[slot][key]
    if method=='full':
        assert baseline._ema_step_counter==resumed._ema_step_counter
        for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    path=baseline.output_dir/'run_step_000006.safetensors'
    parts=load_components(path if method=='full' else tmp_path/'base',torch_dtype=torch.float32)
    session=None
    if method=='relora':
        session=make_session(lambda p:p,lambda *a:None)
        load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    try:
        for key in ('transformer','text_encoder'):getattr(baseline,key).eval();parts[key].eval()
        text,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat',''],device='cpu',max_sequence_length=32)
        torch.testing.assert_close(actual,text,atol=1e-5,rtol=1e-5);assert torch.equal(actual_mask,mask)
        states=torch.randn(2,8,8,8);times=torch.tensor([200.,600.])
        with torch.no_grad():
            prediction=parts['transformer'](states,times,actual,actual_mask).sample
            target=baseline.transformer(states,times,text,mask).sample
        torch.testing.assert_close(prediction,target,atol=2e-5,rtol=2e-5)
    finally:
        if session is not None:session.unload([component(parts['transformer']),text_component(parts['text_encoder'])])
    assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_digest
    for current in (conductor,other_conductor):assert not current.engine.active and current.engine.stats().d2h_bytes==0
    assert not torch.cuda.is_initialized()
