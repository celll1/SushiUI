"""Actual LoRA jobs, pending gradients and generated-base parity through CPU kernels."""
import shutil,hashlib,json
from copy import deepcopy
import pytest
import torch


@pytest.mark.parametrize('mode',['dequant','transient_bf16','cached_bf16','prefetch_bf16'])
@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_actual_qwen_pending_optimizer_preview_and_generation(tmp_path,monkeypatch,mode,profile,partitioned,*,scope='joint',corrupt=False,resume_mode=None,depth_kind=None,blocks=0):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import data
    from moss_image_control_training_test import train
    from core.training.lora_trainer import LoRATrainer
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.models.moss_image import convrot_training as policy
    from safetensors import safe_open
    caches=cpu_backend(monkeypatch);torch.manual_seed(103);source(tmp_path,profile,packed=True);items=data(tmp_path)
    source_file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors';digest=hashlib.sha256(source_file.read_bytes()).hexdigest()
    config=dict(seed=17,optimizer='adamw',gradient_checkpointing=True,gradient_accumulation_steps=3,use_ema=True,ema_decay=.7,ema_update_every=2,
        qwen_convrot_training_forward=mode,train_adapter=scope in ('joint','caption'),
        dit_partition_training_enabled=partitioned,dit_partition_fixed_count=2,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly')
    config.update(blocks_to_swap=blocks,block_swap_h2d_only=bool(blocks))
    if blocks:
        from moss_image_frozen_swap_integration_test import cpu_setup
        cpu_setup(monkeypatch)
    if depth_kind:
        from moss_image_partition_depth_test import options as depth_options
        config.update(depth_options(depth_kind),repa_enable=False)
    def owner(folder,resume=None):
        options=dict(config)
        if resume and resume_mode:options['qwen_convrot_training_forward']=resume_mode
        return LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=blocks,weight_dtype='bf16',training_dtype='bf16',
            vae_dtype='fp32',mixed_precision=False,lora_rank=2,lora_alpha=2,lora_dtype='fp32',output_dtype='fp32',
            train_unet=scope in ('joint','body'),train_text_encoder=scope in ('joint','text'),
            resume_from_checkpoint=resume,train_config=options)
    baseline=owner(tmp_path/'baseline'/'run');initial=deepcopy(baseline.transformer.state_dict())
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[64],text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,
        sample_prompts=[dict(positive='a cat')],sample_steps=1,sample_width=64,sample_height=64,sample_guidance_scale=1.,sample_image_format='png')
    train(baseline,items,**options)
    assert list(baseline.output_dir.glob('samples/*.png'))
    state=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert state['gradients'] and policy.KEY in state['recipe']['convrot_base_forward']
    artifact=baseline.output_dir/'run_step_000006.safetensors'
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();assert policy.read_record(metadata)==baseline.moss_convrot_report['record']
        assert not any('_frozen_training' in key for key in handle.keys())
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    if corrupt:
        from safetensors.torch import load_file,save_file
        file=folder/'run_step_000002.safetensors'
        with safe_open(str(file),framework='pt',device='cpu') as handle:meta=handle.metadata()
        record=json.loads(meta[policy.KEY]);record['base_function']='dequantized' if mode!='dequant' else 'convrot_bf16';meta[policy.KEY]=json.dumps(record)
        save_file(load_file(str(file)),str(file),metadata=meta)
        with pytest.raises(ValueError,match='base-forward'):owner(folder,'latest')
        return
    resumed=owner(folder,'latest');train(resumed,items,'latest',**options)
    for component in ('transformer','text_encoder'):
        left=getattr(baseline,component).state_dict();right=getattr(resumed,component).state_dict()
        assert left.keys()==right.keys()
        for name,value in left.items():torch.testing.assert_close(value,right[name],atol=1e-6,rtol=1e-6,msg=name)
    a=baseline.optimizer.state_dict()['state'];b=resumed.optimizer.state_dict()['state'];assert a.keys()==b.keys()
    for slot,values in a.items():
        for name,value in values.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,b[slot][name],atol=1e-6,rtol=1e-6)
            else:assert value==b[slot][name]
    for name,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[name],atol=1e-6,rtol=1e-6)
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import component,make_session
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16)
    session=make_session(str,lambda *a:None);components=[component(parts['transformer']),text_component(parts['text_encoder'])]
    load_session(session,[dict(path=str(artifact))],parts['transformer'],components[0],components[1:])
    try:
        for key in ('transformer','text_encoder'):getattr(baseline,key).eval();parts[key].eval()
        text,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat',''],device='cpu',max_sequence_length=32)
        torch.testing.assert_close(actual,text,atol=.002,rtol=.002);assert torch.equal(mask,actual_mask)
        states=torch.randn(2,8,8,8);time=torch.tensor([200.,600.])
        with torch.no_grad():
            expected=baseline.transformer(states,time,text,mask).sample
            prediction=parts['transformer'](states,time,actual,actual_mask).sample
        torch.testing.assert_close(prediction,expected,atol=.003,rtol=.003)
        assert policy.describe(parts['transformer'])['declared_adapters'][0]['base_function']==policy.read_record(metadata)['base_function']
    finally:session.unload(components)
    assert hashlib.sha256(source_file.read_bytes()).hexdigest()==digest
    if mode=='prefetch_bf16':assert len(caches)>2 and all(cache.peak<=cache.limit for cache in caches)
    assert not torch.cuda.is_initialized()
