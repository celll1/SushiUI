"""Full refiner-only ConvRot math, source format, continuation and generation on CPU."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image import execution,convrot_training as policy
from core.models.moss_image.model import load_transformer
from moss_image_native_io_training_test import compare_state

MODES=('transient_bf16','cached_bf16','prefetch_bf16')


def owner(root,folder,mode,*,profile='native',qwen=False,partitioned=False,blocks=0,resume=None,model_path=None,inherit=False):
    from core.training.full_parameter_trainer import FullParameterTrainer
    config=dict(training_method='full_finetune',seed=431,gradient_checkpointing=True,optimizer='adamw',
        qwen_convrot_training_forward=mode,latent_refiner='inherit' if inherit else 'attach',latent_refiner_width=0 if inherit else 6,
        latent_refiner_training_mode='refiner_only',bundle_vae=True,full_finetune_dequantize_int8_base=qwen,
        train_text_encoder=qwen,blocks_to_swap=blocks,block_swap_h2d_only=bool(blocks),block_swap_ring_size=1,
        gradient_accumulation_steps=3,use_ema=True,ema_decay=.7,ema_update_every=1,
        dit_partition_training_enabled=partitioned,dit_partition_fixed_count=2,dit_rewiring_mode='inherit',
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly')
    return FullParameterTrainer(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',
        blocks_to_swap=blocks,train_text_encoder=qwen,weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',output_dtype='fp32',
        mixed_precision=False,resume_from_checkpoint=resume,train_config=config)


def source(root,profile):
    from moss_image_frozen_caption_relora_test import source as bare
    bare(root,profile,packed=True)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_full_refiner_independent_dense_gradient_oracle(tmp_path,monkeypatch,mode,profile):
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    cpu_backend(monkeypatch);source(tmp_path,profile);trainer=owner(tmp_path,tmp_path/'run',mode,profile=profile)
    actual=trainer.transformer
    with torch.no_grad():actual.latent_detail_refiner.out.weight.normal_(std=.03)
    reference=owner(tmp_path,tmp_path/'oracle',mode,profile=profile).transformer
    reference.load_state_dict(actual.state_dict(),strict=True)
    paths=list(policy.packed(actual));before={p:deepcopy(m.state_dict()) for p,m in policy.packed(actual).items()}
    assert materialize_convrot_linears(reference,torch.bfloat16)>0
    execution.configure_training(SimpleNamespace(transformer=reference))
    reference.__dict__.pop('_moss_convrot_report',None)
    hooks=[reference.get_submodule(p).register_forward_hook(lambda _m,_a,out:out+.03125) for p in paths]
    args=(torch.randn(2,8,4,6,dtype=torch.bfloat16,requires_grad=True),torch.tensor([320.,760.],requires_grad=True),torch.randn(2,5,256,dtype=torch.bfloat16,requires_grad=True))
    other=tuple(v.detach().clone().requires_grad_() for v in args)
    try:
        result=actual(*args).sample;expected=reference(*other).sample
        torch.testing.assert_close(result,expected,atol=.012,rtol=.012)
        result.float().square().mean().backward();expected.float().square().mean().backward()
        for a,b in zip(args,other):
            assert a.grad is not None and a.grad.abs().sum()>0
            torch.testing.assert_close(a.grad,b.grad,atol=.012,rtol=.012)
        for a,b in zip(actual.latent_detail_refiner.parameters(),reference.latent_detail_refiner.parameters()):
            if a.grad is None:assert b.grad is None
            else:torch.testing.assert_close(a.grad,b.grad,atol=.012,rtol=.012)
        for name,m in policy.packed(actual).items():compare_state(before[name],m.state_dict())
        assert all(not p.requires_grad for name,p in actual.named_parameters() if not name.startswith('latent_detail_refiner.'))
        assert all(p.dtype==torch.float32 for p in actual.latent_detail_refiner.parameters())
    finally:
        for hook in hooks:hook.remove()
        policy.release_cache(actual,'cpu');policy.release_cache(reference,'cpu')


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('qwen',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_actual_full_save_pending_auto_resume_and_generation(tmp_path,monkeypatch,mode,profile,qwen,partitioned,*,blocks=0):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_control_training_test import train
    from moss_image_unet_partition_test import data
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    caches=cpu_backend(monkeypatch)
    if blocks:
        from moss_image_frozen_swap_integration_test import cpu_setup
        cpu_setup(monkeypatch)
    source(tmp_path,profile);items=data(tmp_path)
    opts=dict(profile=profile,qwen=qwen,partitioned=partitioned,blocks=blocks)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',mode,**opts)
    before={p:deepcopy(m.state_dict()) for p,m in policy.packed(baseline.transformer).items()}
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64],
        text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],sample_steps=1,
        sample_width=64,sample_height=64,sample_guidance_scale=1.,sample_image_format='png')
    train(baseline,items,**args);assert list(baseline.output_dir.glob('samples/*.png'))
    expected_policy='decoded_weight' if mode=='dequant' else 'convrot_bf16'
    expected_format=execution.FORMAT if mode=='dequant' else execution.OPTIMIZED_FORMAT
    expected_function='dequantized' if mode=='dequant' else 'convrot_bf16'
    assert execution.receipt(baseline.transformer)['policy']==expected_policy
    for name,m in policy.packed(baseline.transformer).items():compare_state(before[name],m.state_dict())
    checkpoint=baseline.output_dir/'run_step_000006.safetensors'
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();assert execution.read(metadata)['format']==expected_format
        assert policy.read_record(metadata)['base_function']==expected_function
        assert not any('_frozen_training' in key for key in handle.keys())
    state=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert state['gradients'] and state['recipe']['dit_execution']['format']==expected_format
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*000002*'):shutil.copy2(file,folder/file.name)
    resumed=owner(tmp_path,folder,'auto',resume='latest',**opts)
    assert resumed.moss_convrot_report['record']==baseline.moss_convrot_report['record']
    train(resumed,items,'latest',**args)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(baseline,key).state_dict(),getattr(resumed,key).state_dict())
    compare_state(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    compare_state(baseline.ema_shadow,resumed.ema_shadow)
    compare_state(baseline.lr_scheduler.state_dict(),resumed.lr_scheduler.state_dict())
    parts=load_components(checkpoint,torch_dtype=torch.bfloat16);model=parts['transformer'].eval()
    baseline.transformer.eval();baseline.text_encoder.eval();parts['text_encoder'].eval()
    with torch.no_grad():
        text,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        actual,amask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        x=torch.randn(1,8,4,4);time=torch.tensor([400.])
        expected=baseline.transformer(x,time,text,mask).sample;result=model(x,time,actual,amask).sample
    torch.testing.assert_close(result,expected,atol=.003,rtol=.003)
    assert execution.receipt(model)==execution.receipt(baseline.transformer)
    assert all(p.dtype==torch.float32 for p in model.latent_detail_refiner.parameters())
    if mode=='prefetch_bf16':assert caches and all(cache.peak<=cache.limit for cache in caches)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_full_transient_h2d_streaming(tmp_path,monkeypatch,profile):
    test_actual_full_save_pending_auto_resume_and_generation(tmp_path,monkeypatch,'transient_bf16',profile,True,True,blocks=3)


@pytest.mark.parametrize('damage',['dtype','format','missing_base','function','targets'])
def test_full_optimized_header_refuses_before_weight_load(tmp_path,monkeypatch,damage):
    from moss_image_convrot_cpu_backend import cpu_backend
    import core.models.moss_image.model as module
    cpu_backend(monkeypatch);source(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run','transient_bf16')
    original=Path(trainer.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors'))
    with safe_open(str(original),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(original));dtype=torch.bfloat16
    if damage=='dtype':dtype=torch.float32
    elif damage=='format':metadata[execution.KEY]=json.dumps(dict(execution.read(metadata),format='other'))
    elif damage=='missing_base':del metadata[policy.KEY]
    elif damage=='function':metadata[policy.KEY]=json.dumps(dict(policy.read_record(metadata),base_function='dequantized'))
    else:metadata[policy.KEY]=json.dumps(dict(policy.read_record(metadata),targets=policy.read_record(metadata)['targets'][:-1]))
    path=tmp_path/'broken.safetensors';save_file(values,str(path),metadata=metadata)
    def forbidden(*a,**k):raise AssertionError('Invalid execution loaded tensor payloads')
    monkeypatch.setattr(module,'read_weight_state',forbidden)
    with pytest.raises(ValueError,match='MOSS'):load_transformer(path,dtype=dtype)


@pytest.mark.parametrize('method',['full_finetune','relora'])
@pytest.mark.parametrize('mode',MODES)
def test_optimized_mutable_full_and_relora_remain_refused(method,mode):
    with pytest.raises(ValueError,match='LoRA'):policy.settings(dict(qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16'),method)


def test_explicit_dequant_full_source_auto_continuation(tmp_path,monkeypatch):
    test_actual_full_save_pending_auto_resume_and_generation(tmp_path,monkeypatch,'dequant','native',False,True)


def test_explicit_dequant_floating_full_has_no_empty_packed_declaration(tmp_path,monkeypatch):
    from moss_image_loader_test import saved_components
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run','dequant')
    assert trainer.moss_convrot_report['record'] is None and execution.metadata_for(trainer.transformer)=={}
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'floating.safetensors')
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        assert execution.KEY not in handle.metadata() and policy.KEY not in handle.metadata()
    assert not policy.packed(load_transformer(path,dtype=torch.bfloat16))
