"""Plain codec adapter ownership, pending continuation and Full refiner contracts."""
from copy import deepcopy
import json
import shutil
import pytest
import torch
from safetensors import safe_open
from core.models.components.native_codec_io import declaration
from core.models.moss_image.loader import load_components
from core.models.moss_image.vae_alignment import codec_contract,latent_geometry


def source(root,scale=16,channels=3,layout='flat',packed=False):
    from moss_image_training_public_test import package,topology
    from moss_image_vae_swap_test import target_codec,dataset
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.native_io_conversion import export_checkpoint
    root.mkdir(parents=True,exist_ok=True);model=package(root)
    if packed:
        from core.models.moss_image.model import MOSSImageTransformer
        from core.models.moss_image.residual_unet import native_config
        from safetensors.torch import save_file
        config=dict(native_config(model),dim=256,ffn_dim=256,num_heads=4)
        model=MOSSImageTransformer(**config);folder=root/'base'/'transformer'
        (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
    target=target_codec(root,scale,channels)
    owner=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'legacy'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,bundle_vae=True,vae_swap_channel_policy='legacy',vae_swap_token_policy='target_native',
            vae_swap_source='file:'+str(target),vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    owner.train([dataset(root)],num_epochs=2,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    artifact,_=export_checkpoint(root/'legacy'/'legacy_step_000001.safetensors',root/'plain')
    if layout!='flat':
        from core.models.moss_image.residual_unet import restore_topology
        parts=load_components(artifact,torch_dtype=torch.float32);model=parts['transformer']
        spec=topology(model,preserve=False)
        if layout=='hybrid':
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':model.config.dim})
        restore_topology(model,spec)
        owner.transformer=model
        artifact=owner.adapter.write_checkpoint(0,0,root/'equipped.safetensors')
    if packed:
        from core.training.moss_full_export import export_moss_full_checkpoint
        artifact=export_moss_full_checkpoint(artifact,artifact.parent)
    return artifact


def train(owner,data,*,total=8,resume=None,mnt=2,gas=4,**extra):
    from moss_image_control_training_test import train as shared
    size=128 if declaration(owner.transformer)['scale']>=16 and getattr(owner.transformer,'_residual_unet_spec',None) else 64
    shared(owner,data,resume,num_epochs=12,total_steps=total,save_every_n_steps=2,base_resolutions=[size],
        multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,**extra)


def compare_state(first,second):
    assert first.keys()==second.keys()
    for key,value in first.items():
        if isinstance(value,dict):compare_state(value,second[key])
        elif torch.is_tensor(value):torch.testing.assert_close(value,second[key],atol=1e-6,rtol=1e-6,msg=str(key))
        else:assert value==second[key],key


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
@pytest.mark.parametrize('layout',['flat','hybrid'])
def test_actual_adapter_pending_continuation_and_generation(tmp_path,method,scale,channels,layout,packed=False,algorithm='lora',dora=False,summary=False):
    from moss_image_codec_partition_test import training_owner,dataset
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.native_io_adapters import KEY
    path=source(tmp_path/'source',scale,channels,layout,packed);data=dataset(tmp_path/'data')
    config=dict(max_sequence_length=32,dit_partition_training_enabled=True,
        dit_partition_global_adapter_enabled=summary,multi_noise_timesteps=2,gradient_accumulation_steps=4,
        adapter_algorithm=algorithm,weight_decompose=dora)
    total,checkpoint=(12,10) if method=='relora' else (8,2)
    baseline=training_owner(path,tmp_path/'baseline'/'run',method,packed=packed,extra=config)
    before={key:value.clone() for key,value in baseline.transformer.state_dict().items()}
    train(baseline,data,total=total)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{checkpoint:06d}*'):shutil.copy2(file,folder/file.name)
    if method=='relora':
        with safe_open(str(folder/f'run_step_{checkpoint:06d}.safetensors'),framework='pt',device='cpu') as handle:
            assert int(handle.metadata()['moss_relora_merges'])>=1
    restored=training_owner(path,folder,method,packed=packed,resume='latest',extra=config)
    train(restored,data,total=total,resume='latest')
    assert restored._optimizer_update_step==baseline._optimizer_update_step==total//4
    for name in ['transformer','text_encoder','vae']+(['controlnet'] if method=='controlnet' else []):
        compare_state(getattr(baseline,name).state_dict(),getattr(restored,name).state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    assert declaration(baseline.transformer)==declaration(restored.transformer)
    from core.models.moss_image.partition import recipe
    assert recipe(restored.config,restored.transformer)['native_io']==declaration(restored.transformer)
    assert not hasattr(restored.transformer,'vae_latent_bridge')
    if method=='controlnet':assert all(torch.equal(value,baseline.transformer.state_dict()[key]) for key,value in before.items() if not key.startswith('moss_partition_global_adapter.'))
    if method=='relora':assert len(baseline._moss_relora_history)>=1
    pattern=f'*lllite_step_{total:06d}.safetensors' if method=='controlnet' else f'*step_{total:06d}.safetensors'
    artifact=next(baseline.output_dir.glob(pattern));parts=load_components(path,torch_dtype=torch.float32)
    model=parts['transformer'].eval();original=deepcopy(model.state_dict())
    session=make_session(lambda value:value,lambda *args:None);port=component(model);control=None
    if method!='controlnet':
        with safe_open(str(artifact),framework='pt',device='cpu') as handle:
            assert json.loads(handle.metadata()[KEY])==declaration(model)
        load_session(session,[dict(path=str(artifact),strength=1.)],model,port)
    else:control=MossImageControl.load(artifact,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).eval()
    packed_channels,stride=latent_geometry(model)
    generator=torch.Generator().manual_seed(73)
    states=torch.randn(1,packed_channels,64//stride,64//stride,generator=generator)
    times=torch.tensor([400.]);pixels=torch.rand(1,3,64,64,generator=generator)
    with torch.no_grad():
        text,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        expected=baseline.transformer.eval()(states,times,text,mask,**(dict(control=baseline.controlnet,control_images=pixels) if method=='controlnet' else {})).sample
        actual=model(states,times,text,mask,**(dict(control=control,control_images=pixels) if method=='controlnet' else {})).sample
        torch.testing.assert_close(actual,expected,atol=4e-4,rtol=1e-3)
    session.unload([port]);compare_state(original,model.state_dict())
    if summary:assert any(not torch.equal(value,before[key]) for key,value in baseline.transformer.state_dict().items() if key.startswith('moss_partition_global_adapter.'))
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from PIL import Image
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(load_components(path,torch_dtype=torch.float32),model_id='plain',source_type='checkpoint',source=str(path))
    request=params(width=64,height=64,cfg_scale=1.)
    if method=='controlnet':
        selection=dict(model_path=str(artifact),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        request.update(controlnets=[selection],controlnet_images=[dict(selection,image=Image.new('RGB',(64,64)))])
    else:request['loras']=[dict(path=str(artifact),strength=1.)]
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,64) and request['moss_image_actual']['codec_layout']['format']=='plain_native_v1'
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_actual_packed_adapter_continuation(tmp_path,method):
    test_actual_adapter_pending_continuation_and_generation(tmp_path,method,16,3,'flat',packed=True)


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('scale,channels,layout',[(2,1,'flat'),(16,3,'hybrid')])
def test_actual_native_refiner_modes_continuation_and_generation(tmp_path,mode,scale,channels,layout,partition=False,packed=False):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_codec_partition_test import dataset
    from core.models.moss_image.local_refiner import make_spec
    path=source(tmp_path/'source',scale,channels,layout,packed);data=dataset(tmp_path/'data')
    config=dict(seed=19,bundle_vae=True,latent_refiner='attach',latent_refiner_width=6,
        latent_refiner_training_mode='joint' if mode=='base_only' else mode,latent_refiner_lr_factor=.3,
        gradient_checkpointing=True,max_sequence_length=32,full_finetune_dequantize_int8_base=packed,
        dit_partition_training_enabled=partition,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        dit_partition_global_adapter_enabled=partition,dit_partition_global_rank=4,dit_partition_global_tokens=3,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    args=dict(device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False)
    if mode=='base_only':
        attached=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'attached'),train_config=config,**args)
        train(attached,data,total=2,mnt=1,gas=1)
        path=tmp_path/'attached'/'attached_step_000002.safetensors'
        config=dict(config,latent_refiner='inherit',latent_refiner_training_mode='base_only')
    baseline=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'baseline'/'run'),train_config=config,**args)
    if packed:assert baseline.moss_full_dequantized_from_int8
    spec=baseline.transformer.latent_detail_refiner.spec
    assert spec.grid.channels==channels and spec.grid.grid_policy==f'target_native_image_scale_{scale}'
    assert spec.grid.source_identity==spec.grid.target_identity==declaration(baseline.transformer)['target_identity']
    before=deepcopy(baseline.transformer.state_dict());vae=deepcopy(baseline.vae.state_dict());text=deepcopy(baseline.text_encoder.state_dict())
    train(baseline,data,sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],sample_width=64,sample_height=64,sample_steps=2,sample_guidance_scale=1.,sample_image_format='png')
    changed={key for key,value in before.items() if not torch.equal(value,baseline.transformer.state_dict()[key])}
    assert any(key.startswith('latent_detail_refiner.') for key in changed)==(mode!='base_only')
    assert any(not key.startswith('latent_detail_refiner.') for key in changed)==(mode!='refiner_only')
    compare_state(vae,baseline.vae.state_dict());compare_state(text,baseline.text_encoder.state_dict())
    assert list((baseline.output_dir/'samples').glob('*.png'))
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=FullParameterTrainer(model_path=str(path),output_dir=str(folder),train_config=config,resume_from_checkpoint='latest',**args)
    train(restored,data,resume='latest')
    compare_state(baseline.transformer.state_dict(),restored.transformer.state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    artifact=baseline.output_dir/'run_step_000008.safetensors';parts=load_components(artifact,torch_dtype=torch.float32)
    assert parts['transformer'].latent_detail_refiner.spec==spec
    compare_state(baseline.transformer.state_dict(),parts['transformer'].state_dict())
    from core.training.local_refiner import preflight_config
    preflight_config(dict(config,latent_refiner='inherit'),str(artifact),method='full_finetune')
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='plain-refiner',source_type='checkpoint',source=str(artifact))
    images,_,_=manager.generate_txt2img(params(width=64,height=64,cfg_scale=1.))
    assert images[0].size==(64,64)
    for key,value in [('hash','b'*64),('norm_pack',2),('scale_factor',scale*2),('embedded',False)]:
        invalid=deepcopy(baseline.transformer._moss_refiner_codec);invalid[key]=value
        with pytest.raises(ValueError,match='target codec'):
            make_spec(baseline.transformer.config,invalid,spec.profile,width=spec.width,native_io=declaration(baseline.transformer),topology=getattr(baseline.transformer,'_residual_unet_spec',None))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('algorithm,dora,packed',[('loha',False,False),('lokr',False,False),('lora',True,False),('loha',False,True),('lokr',False,True)])
def test_actual_native_extended_adapters(tmp_path,algorithm,dora,packed):
    test_actual_adapter_pending_continuation_and_generation(tmp_path,'lora',16,3,'flat',packed,algorithm,dora)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_actual_native_global_summary_adapters(tmp_path,method):
    test_actual_adapter_pending_continuation_and_generation(tmp_path,method,16,3,'hybrid',summary=True)


@pytest.mark.parametrize('mutation',['missing','malformed','identity','legacy'])
def test_codec_mismatch_refused_before_adapter_install_and_resume(tmp_path,mutation):
    from types import SimpleNamespace
    from safetensors.torch import save_file
    from moss_image_codec_partition_test import training_owner,dataset
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session,prepare_resume
    from core.models.moss_image.native_io_adapters import KEY
    path=source(tmp_path/'source');data=dataset(tmp_path/'data')
    owner=training_owner(path,tmp_path/'run','lora',extra=dict(dit_partition_training_enabled=False,dit_partition_global_adapter_enabled=False))
    train(owner,data,total=2,mnt=1,gas=1)
    artifact=tmp_path/'run'/'run_step_000002.safetensors'
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();weights={key:handle.get_tensor(key) for key in handle.keys()}
    if mutation=='missing':metadata.pop(KEY)
    elif mutation=='malformed':metadata[KEY]='{'
    elif mutation=='identity':metadata[KEY]=json.dumps(dict(json.loads(metadata[KEY]),target_identity='b'*64))
    broken=tmp_path/'broken.safetensors';save_file(weights,str(broken),metadata=metadata)
    model=load_components(path,torch_dtype=torch.float32)['transformer']
    if mutation=='legacy':model.__dict__.pop('_native_codec_io')
    before=deepcopy(model.state_dict());parameters=dict(model.named_parameters())
    session=make_session(lambda value:value,lambda *args:None)
    with pytest.raises(ValueError):load_session(session,[dict(path=str(broken),strength=1.)],model,component(model))
    with pytest.raises(ValueError):prepare_resume(SimpleNamespace(transformer=model),broken)
    assert all(dict(model.named_parameters())[key] is value for key,value in parameters.items())
    compare_state(before,model.state_dict())


def test_native_refiner_rejects_saved_codec_or_native_identity_drift(tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_codec_partition_test import dataset
    from core.training.local_refiner import preflight_config
    from safetensors.torch import save_file
    path=source(tmp_path/'source')
    config=dict(seed=19,bundle_vae=True,latent_refiner='attach',latent_refiner_width=6,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=config)
    train(owner,dataset(tmp_path/'data'),total=2,mnt=1,gas=1)
    artifact=tmp_path/'run'/'run_step_000002.safetensors'
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();weights={key:handle.get_tensor(key) for key in handle.keys()}
    for key,value in [('component.vae.hash','b'*64),('component.vae.native_io',None),
            ('component.vae.native_io',json.dumps(dict(declaration(owner.transformer),target_identity='b'*64)))]:
        changed=dict(metadata)
        if value is None:changed.pop(key)
        else:changed[key]=value
        broken=tmp_path/'broken.safetensors';save_file(weights,str(broken),metadata=changed)
        with pytest.raises(ValueError):load_components(broken,torch_dtype=torch.float32)
        with pytest.raises(ValueError):preflight_config(dict(config,latent_refiner='inherit'),str(broken),method='full_finetune')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_actual_native_partition_refiner_and_global_summaries(tmp_path,mode):
    test_actual_native_refiner_modes_continuation_and_generation(tmp_path,mode,16,3,'hybrid',partition=True)


def test_actual_packed_native_refiner_materialization(tmp_path):
    test_actual_native_refiner_modes_continuation_and_generation(tmp_path,'joint',16,3,'flat',partition=True,packed=True)



def test_saved_header_layout_preserves_native_forward_and_all_gradients(tmp_path):
    from safetensors.torch import save_file
    from core.models.moss_image.model import load_transformer
    path=source(tmp_path/'source',16,3,'hybrid')
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();weights={key:handle.get_tensor(key) for key in handle.keys()}
    changed=tmp_path/'changed_header.safetensors'
    save_file(weights,str(changed),metadata=dict(metadata,storage_alignment_probe='different header size'))
    left=load_transformer(path,dtype=torch.float32).train();right=load_transformer(changed,dtype=torch.float32).train()
    assert all(torch.equal(value,right.state_dict()[key]) for key,value in left.state_dict().items())
    assert all(p.data_ptr()%64==0 for model in (left,right) for p in model.parameters())
    generator=torch.Generator().manual_seed(43)
    states=torch.randn(1,12,4,4,generator=generator);text=torch.randn(1,5,256,generator=generator);time=torch.tensor([400.])
    first=left(states,time,text).sample;second=right(states,time,text).sample
    assert torch.equal(first,second)
    first.square().mean().backward();second.square().mean().backward()
    for (name,p),(other,q) in zip(left.named_parameters(),right.named_parameters()):
        assert name==other and (p.grad is None)==(q.grad is None)
        if p.grad is not None:assert torch.equal(p.grad,q.grad),name
    assert not torch.cuda.is_initialized()
