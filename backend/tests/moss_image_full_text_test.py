"""Full Qwen language ownership, embedded generation and exact continuation."""
from copy import deepcopy
import shutil
import pytest
import torch
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train


def owner(tmp_path,folder,*,joint=False,resume=None,checkpointing=False,output_dtype='fp32',model_path=None,**options):
    from core.training.full_parameter_trainer import FullParameterTrainer
    return FullParameterTrainer(model_path=str(model_path or tmp_path/'base'),output_dir=str(folder),device='cpu',
        train_unet=joint,train_text_encoder=True,text_encoder_lr=.0003,weight_dtype='fp32',training_dtype='fp32',
        output_dtype=output_dtype,vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,
        train_config=dict(seed=17,train_adapter=joint,gradient_checkpointing=checkpointing,
            cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=False,guidance_loss_weight=.5,guidance_loss_mix_mode='blend',**options))


@pytest.mark.parametrize('joint',[False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_full_text_updates_language_and_embeds_restorable_encoder(tmp_path,joint,checkpointing):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=joint,checkpointing=checkpointing)
    te=deepcopy(trainer.text_encoder.state_dict());body=deepcopy(trainer.transformer.state_dict())
    assert trainer.arch.training_runtime_recipe(trainer)['qwen_text_training']['format']=='language-full-v1'
    groups=trainer.adapter.arch_param_groups()
    assert next(group for group in groups if group['component']=='text_encoder')['lr']==.0003
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    changed=[key for key,value in trainer.text_encoder.state_dict().items() if not torch.equal(value,te[key])]
    assert changed and all(key.startswith('language_model.') for key in changed)
    assert any('embed_tokens' in key for key in changed) and any('norm' in key for key in changed)
    assert any(not torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in body.items())==joint
    expected,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    for file in (tmp_path/'shared'/'text_encoder').glob('*.safetensors'):file.unlink()
    loaded=load_components(path,torch_dtype=torch.float32)
    for key,value in trainer.text_encoder.state_dict().items():assert torch.equal(value,loaded['text_encoder'].state_dict()[key])
    actual,actual_mask=encode_prompts(loaded['text_encoder'],loaded['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    assert torch.equal(mask,actual_mask)


@pytest.mark.parametrize('joint',[False,True])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,2),(2,4,8,4)])
def test_full_text_optimizer_and_weights_continue(tmp_path,joint,mnt,gas,total,step):
    saved_components(tmp_path);baseline=owner(tmp_path,tmp_path/'baseline'/'run',joint=joint,checkpointing=True)
    data=dataset(tmp_path);options=dict(total_steps=total,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,save_every_n_steps=step)
    train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,joint=joint,resume='latest',checkpointing=True)
    train(resumed,data,'latest',**options)
    for module in ('transformer','text_encoder'):
        for key,value in getattr(baseline,module).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,module).state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]


@pytest.mark.parametrize('joint',[False,True])
def test_public_full_text_create_edit_yaml_and_cpu_update(tmp_path,monkeypatch,joint):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from core.training.full_parameter_trainer import FullParameterTrainer
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',return_config=True,
        extra_training_options=dict(train_unet=joint,train_adapter=joint,train_text_encoder=True,text_encoder_lr=.0003))
    trainer=FullParameterTrainer(model_path=process['model']['name_or_path'],output_dir=str(tmp_path/'api_cpu'),device='cpu',
        train_unet=joint,train_text_encoder=True,text_encoder_lr=config['text_encoder_lr'],weight_dtype='fp32',
        training_dtype='fp32',output_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=config)
    before=deepcopy(trainer.text_encoder.state_dict());train(trainer,dataset(tmp_path),total_steps=1)
    assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('materialize',[False,True])
def test_packed_full_text_requires_explicit_materialization(tmp_path,materialize):
    from moss_image_text_training_test import pack_text
    from core.models.moss_image.training_options import preflight_training
    saved_components(tmp_path);pack_text(tmp_path)
    config=dict(base_model_path=str(tmp_path/'base'),train_text_encoder=True,train_unet=False,train_adapter=False,
        full_finetune_dequantize_int8_base=materialize)
    if not materialize:
        with pytest.raises(ValueError,match='floating text weights'):preflight_training(config,method='full_finetune')
        return
    preflight_training(config,method='full_finetune')
    trainer=owner(tmp_path,tmp_path/'run',full_finetune_dequantize_int8_base=True)
    from core.adapters import count_quantized_linears
    assert count_quantized_linears(trainer.text_encoder)==0
    train(trainer,dataset(tmp_path),total_steps=2)


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid','parent_hybrid'])
def test_full_text_keeps_equipped_body_frozen_and_resumes(tmp_path,profile):
    import json
    from safetensors.torch import save_file
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    model=package(tmp_path);restore_topology(model,topology(model,profile))
    save_file({key:value.cpu().contiguous() for key,value in model.state_dict().items()},str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    baseline=owner(tmp_path,tmp_path/'baseline'/'run');before=deepcopy(baseline.transformer.state_dict())
    data=dataset(tmp_path);train(baseline,data,total_steps=4,save_every_n_steps=2)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,resume='latest');train(resumed,data,'latest',total_steps=4,save_every_n_steps=2)
    for trainer in (baseline,resumed):assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
    for key,value in baseline.text_encoder.state_dict().items():torch.testing.assert_close(value,resumed.text_encoder.state_dict()[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_full_text_checkpoint_generates_through_production_backend(tmp_path,operation):
    from PIL import Image
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from api.param_defaults import IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run');train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    parts=load_components(path,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='full-text',source_type='safetensors',source=str(path))
    values=params(steps=2,cfg_scale=1.);seen=[]
    hook=parts['transformer'].register_forward_pre_hook(lambda _,args:seen.append(args[2].detach().clone()))
    image=Image.new('RGB',(32,32),(80,100,120))
    try:
        if operation=='txt2img':result=manager.generate_txt2img(values)
        elif operation=='img2img':result=manager.generate_img2img({**deepcopy(IMG2IMG_DEFAULTS),**values,'denoising_strength':.6},image)
        elif operation=='inpaint':result=manager.generate_inpaint({**deepcopy(INPAINT_DEFAULTS),**values,'denoising_strength':.6},image,Image.new('L',image.size,255))
        else:result=manager.generate_outpaint({**deepcopy(OUTPAINT_DEFAULTS),**values,'expand_left':16},image)
    finally:hook.remove()
    assert result[0] and seen
    expected,_=encode_prompts(trainer.text_encoder,trainer.tokenizer,[values['prompt']],device='cpu',max_sequence_length=values['moss_image_options']['max_sequence_length'])
    for actual in seen:torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('failure',['ownership','tokenizer','missing_tensor','missing_marker','missing_config','override'])
def test_full_text_rejects_changed_ownership_and_malformed_artifact(tmp_path,failure):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from core.models.moss_image.loader import load_components
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run');train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('*step_000001.safetensors'))
    if failure=='ownership':
        with pytest.raises(ValueError,match='ownership'):owner(tmp_path,tmp_path/'run',resume='latest',joint=True)
        return
    if failure=='tokenizer':
        file=tmp_path/'shared'/'tokenizer'/'tokenizer_config.json';data=json.loads(file.read_text());data['chat_template']='changed';file.write_text(json.dumps(data))
    elif failure=='override':
        with pytest.raises(ValueError,match='cannot be overridden'):load_components(path,text_encoder_path=tmp_path/'shared'/'text_encoder')
        return
    else:
        values=load_file(str(path))
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        if failure=='missing_tensor':del values[next(key for key in values if key.startswith('text_encoder.'))]
        else:del metadata['moss_full_text' if failure=='missing_marker' else 'moss_full_text_config']
        save_file(values,str(path),metadata=metadata)
    with pytest.raises((ValueError,RuntimeError)):load_components(path,torch_dtype=torch.float32)


def test_sharded_full_text_reads_dit_without_materializing_text(tmp_path,monkeypatch):
    import core.models.common.quantized_export as export
    import core.models.moss_image.model as module
    from core.models.moss_image.loader import load_components
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    path=trainer.adapter.write_checkpoint(0,0,trainer.output_dir/'sharded')
    assert path.name.endswith('.index.json')
    real=module.safe_open;seen=[]
    class Guard:
        def __init__(self,*args,**kwargs):self.context=real(*args,**kwargs)
        def __enter__(self):self.handle=self.context.__enter__();return self
        def __exit__(self,*args):return self.context.__exit__(*args)
        def __getattr__(self,name):return getattr(self.handle,name)
        def get_tensor(self,key):
            assert not key.startswith('text_encoder.')
            seen.append(key);return self.handle.get_tensor(key)
    with monkeypatch.context() as patch:
        patch.setattr(module,'safe_open',Guard)
        loaded=module.load_transformer(path,dtype=torch.float32)
    assert seen and loaded.config.text_dim==256
    loaded=load_components(path,torch_dtype=torch.float32)
    for key,value in trainer.text_encoder.state_dict().items():assert torch.equal(value,loaded['text_encoder'].state_dict()[key])


@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_frozen_full_text_warmstart_reexports_and_resumes_without_initializer(tmp_path,mode):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    saved_components(tmp_path);initial=owner(tmp_path,tmp_path/'initial'/'run');train(initial,dataset(tmp_path),total_steps=1)
    source=next(initial.output_dir.glob('*step_000001.safetensors'))
    for file in (tmp_path/'shared'/'text_encoder').iterdir():file.unlink()
    (tmp_path/'shared'/'text_encoder').rmdir()
    def build(folder,resume=None):
        return FullParameterTrainer(model_path=str(source),output_dir=str(folder),device='cpu',train_unet=True,train_text_encoder=False,
            weight_dtype='fp32',training_dtype='fp32',output_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            resume_from_checkpoint=resume,train_config=dict(seed=17,train_adapter=True,text_encoding_mode=mode))
    frozen=build(tmp_path/'frozen'/'run');before=deepcopy(frozen.text_encoder.state_dict())
    assert frozen._text_conditioner_cache_signature.startswith('moss-full-text:')
    assert not any(p.requires_grad for p in frozen.text_encoder.parameters())
    train(frozen,dataset(tmp_path),total_steps=2,text_encoding_mode=mode)
    saved=next(frozen.output_dir.glob('*step_000002.safetensors'))
    loaded=load_components(saved,torch_dtype=torch.float32)
    assert all(torch.equal(value,loaded['text_encoder'].state_dict()[key]) for key,value in before.items())
    source.unlink()
    resumed=build(frozen.output_dir,resume='latest');train(resumed,dataset(tmp_path),'latest',total_steps=3,text_encoding_mode=mode)
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('output_dtype',['fp32','bf16'])
def test_te_only_full_retains_unowned_packed_dit(tmp_path,output_dtype):
    import json
    from safetensors.torch import save_file,load_file
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.conversion import convert_shard
    from core.models.moss_image.loader import load_components
    saved_components(tmp_path)
    folder=tmp_path/'base'/'transformer';config=json.loads((folder/'config.json').read_text())
    config.update(dim=256,ffn_dim=256,num_heads=4)
    model=MOSSImageTransformer(**{key:value for key,value in config.items() if not key.startswith('_')})
    source=folder/'diffusion_pytorch_model.safetensors';save_file(model.state_dict(),str(source))
    (folder/'config.json').write_text(json.dumps(config));packed=folder/'packed.safetensors'
    assert convert_shard(source,packed,config,expected_keys=load_file(str(source)),provenance={'test':True})['layers']
    packed.replace(source)
    trainer=owner(tmp_path,tmp_path/'run',output_dtype=output_dtype);before=deepcopy(trainer.transformer.state_dict())
    train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));loaded=load_components(path,torch_dtype=torch.float32)
    for key,value in before.items():
        expected=value.bfloat16().float() if output_dtype=='bf16' and value.is_floating_point() and key!='rope.bands' and not key.endswith('.weight_scale') else value
        assert torch.equal(expected,loaded['transformer'].state_dict()[key]),key


@pytest.mark.parametrize('mixed',[False,True])
def test_bf16_full_text_updates_and_restores(tmp_path,mixed):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    saved_components(tmp_path)
    trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        train_unet=False,train_text_encoder=True,text_encoder_lr=.0003,weight_dtype='bf16',training_dtype='bf16',
        output_dtype='bf16',vae_dtype='fp32',mixed_precision=mixed,
        train_config=dict(seed=17,train_adapter=False,gradient_checkpointing=True))
    before=deepcopy(trainer.text_encoder.state_dict());train(trainer,dataset(tmp_path),total_steps=2)
    assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));loaded=load_components(path,torch_dtype=torch.bfloat16)
    assert all(torch.equal(value,loaded['text_encoder'].state_dict()[key]) for key,value in trainer.text_encoder.state_dict().items())


@pytest.mark.parametrize('train_text',[False,True])
@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_embedded_full_qwen_can_seed_other_training_methods(tmp_path,method,train_text):
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    saved_components(tmp_path);initial=owner(tmp_path,tmp_path/'initial'/'run');train(initial,dataset(tmp_path),total_steps=1)
    source=next(initial.output_dir.glob('*step_000001.safetensors'))
    for file in (tmp_path/'shared'/'text_encoder').iterdir():file.unlink()
    (tmp_path/'shared'/'text_encoder').rmdir()
    common=dict(model_path=str(source),output_dir=str(tmp_path/method/'run'),device='cpu',train_text_encoder=train_text,
        train_unet=not train_text,text_encoder_lr=.0003,weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
        lora_dtype='fp32',mixed_precision=False,train_config=dict(seed=17,train_adapter=not train_text,bucket_strategy='resize'))
    if method=='lora':trainer=LoRATrainer(**common,lora_rank=2,lora_alpha=3)
    elif method=='relora':trainer=ReLoRATrainer(**common,lora_rank=2,lora_alpha=3,relora_merge_every=2,restart_warmup_steps=1)
    else:
        common.pop('train_unet');common.pop('lora_dtype')
        common['train_config'].update(lora_rank=2,lora_alpha=3,lora_dtype='fp32',train_adapter=False)
        trainer=ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    if not train_text:
        assert trainer._text_conditioner_cache_signature.startswith('moss-full-text:')
        assert trainer._moss_frozen_text_recipe['format']=='language-full-v1'
    before=deepcopy(trainer.text_encoder.state_dict());train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='pre_encoded_cache')
    assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())==train_text
    if method=='relora':assert trainer.merge_count==1
