"""External vision ownership composes with checkpoint-owned U-Net structure."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata
from core.models.moss_image.external_vision import artifact_payload,KEY
from core.models.moss_image.external_artifact import current
from core.models.moss_image.loader import load_components
from moss_image_external_asset_test import owned_base,reference_params
from moss_image_external_mutable_training_test import fit
from moss_image_control_training_test import dataset
from moss_image_reference_generation_test import manager_for
from moss_image_local_refiner_grid_test import topology


def structural_base(root,monkeypatch,profile,*,equipped=False,packed=False):
    if packed:
        from moss_image_native_structural_adapter_test import native_source
        from vision_encoder_portable_processor_test import fixture
        from core.models.moss_image.external_generation import load_source
        from safetensors.torch import load_file
        spec=native_source(root,profile,True)
        seed,_=fixture(root,monkeypatch);vision=load_source(seed,target_dim=256)
        state,external=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
        file=root/'base/transformer/diffusion_pytorch_model.safetensors'
        with safe_open(str(file),framework='pt') as handle:metadata=handle.metadata() or {}
        save_file({**load_file(str(file)),**state},str(file),metadata={**metadata,**external})
        seed.unlink()
        return spec,file
    parts,vision,file=owned_base(root,monkeypatch)
    config=dict(parts['transformer'].config);config['num_layers']=4
    model=MOSSImageTransformer(**config)
    spec=topology(model,profile)
    if equipped:restore_topology(model,spec)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
    save_file({**model.state_dict(),**state},str(file),metadata={**metadata,**model_topology_metadata(model)})
    (file.parent/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
    return spec,file


def vision_owner(root,folder,method,options,*,resume=None,source=None):
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    cls={'lora':LoRATrainer,'relora':ReLoRATrainer,'full_finetune':FullParameterTrainer}[method]
    extra={} if method=='full_finetune' else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    if method=='relora':extra.update(relora_merge_every=2,restart_warmup_steps=0)
    config=dict(seed=17,optimizer='adamw',train_unet=False,train_adapter=False,
        train_text_encoder=False,train_vision_encoder=True,use_reference_images=True,
        text_encoding_mode='onthefly_gpu',moss_image_max_sequence_length=128,
        cfg_uncond_drop_rate=.4,gradient_checkpointing=True)
    config.update(options)
    return cls(model_path=str(source or root/'base'),output_dir=str(folder),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_unet=False,train_text_encoder=False,resume_from_checkpoint=resume,train_config=config,**extra)


@pytest.mark.parametrize('method',['lora','relora','full_finetune'])
@pytest.mark.parametrize('profile',['gated','hybrid'])
def test_vision_only_configured_structure_roundtrips_through_generation(tmp_path,monkeypatch,method,profile,*,packed=False):
    spec,_=structural_base(tmp_path,monkeypatch,profile,packed=packed)
    owner=vision_owner(tmp_path,tmp_path/'run',method,dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec))
    frozen=deepcopy(owner.transformer.state_dict());vision=deepcopy(current(owner).state_dict_for_save())
    fit(owner,dataset(tmp_path),total_steps=4)
    assert all(torch.equal(value,owner.transformer.state_dict()[key]) for key,value in frozen.items())
    assert any(not torch.equal(value,current(owner).state_dict_for_save()[key]) for key,value in vision.items())
    assert [group['name'] for group in owner.optimizer.param_groups]==['vision_encoder']
    checkpoint=next(path for path in owner.output_dir.glob('*step_000004.safetensors') if '_ema_' not in path.name)
    parts=load_components(checkpoint if method=='full_finetune' else tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path)
    values=reference_params(height=64,width=64,**({} if method=='full_finetune' else dict(loras=[dict(path=str(checkpoint))])))
    assert manager.generate_txt2img(values)[0]
    with safe_open(str(checkpoint),framework='pt') as handle:record=json.loads(handle.metadata()[KEY])
    assert values['moss_image_actual']['external_references']['processor']['state_sha256']==record['state_sha256']
    assert not torch.cuda.is_initialized()

def assert_same_training(left,right):
    for name in ('transformer','moss_external_parameters'):
        expected=getattr(left,name).state_dict();actual=getattr(right,name).state_dict()
        assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6,msg=f'{name}.{key}')
    expected=left.optimizer.state_dict()['state'];actual=right.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    assert left.ema_shadow.keys()==right.ema_shadow.keys()
    for key,value in left.ema_shadow.items():torch.testing.assert_close(value,right.ema_shadow[key],atol=1e-6,rtol=1e-6)
    assert left._optimizer_update_step==right._optimizer_update_step==2


def pending_roundtrip(tmp_path,monkeypatch,method,profile,equipped):
    from safetensors.torch import load_file
    from core.models.moss_image.external_vision import PREFIX
    from core.models.common.vision_processor_artifact import KEY as PROCESSOR_KEY
    spec,file=structural_base(tmp_path,monkeypatch,profile,equipped=equipped)
    config=dict(dit_rewiring_mode='inherit' if equipped else 'configure',
        dit_rewiring_spec=None if equipped else spec,use_ema=True,ema_decay=.8,
        multi_noise_timesteps=2,gradient_accumulation_steps=3)
    original=vision_owner(tmp_path,tmp_path/'original'/'run',method,config)
    data=dataset(tmp_path);options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    frozen=deepcopy(original.transformer.state_dict())
    fit(original,data,**options)
    assert all(torch.equal(value,original.transformer.state_dict()[key]) for key,value in frozen.items())
    source=next(path for path in original.output_dir.glob('*step_000004.safetensors') if '_ema_' not in path.name)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in original.output_dir.glob('*step_000004*'):shutil.copy2(item,destination/item.name)
    checkpoint=destination/source.name
    with safe_open(str(file),framework='pt') as handle:metadata=handle.metadata() or {}
    metadata={key:value for key,value in metadata.items() if key not in (KEY,PROCESSOR_KEY)}
    save_file({key:value for key,value in load_file(str(file)).items() if not key.startswith(PREFIX)},str(file),metadata=metadata)
    torch.manual_seed(397)
    resumed=vision_owner(tmp_path,destination,method,config,resume='latest',source=checkpoint if method=='full_finetune' else None)
    fit(resumed,data,'latest',**options)
    assert_same_training(original,resumed)
    final=next(path for path in resumed.output_dir.glob('*step_000006.safetensors') if '_ema_' not in path.name)
    parts=load_components(final if method=='full_finetune' else tmp_path/'base',torch_dtype=torch.float32)
    values=reference_params(height=64,width=64,**({} if method=='full_finetune' else dict(loras=[dict(path=str(final))])))
    assert manager_for(parts,tmp_path).generate_txt2img(values)[0]
    with safe_open(str(final),framework='pt') as handle:record=json.loads(handle.metadata()[KEY])
    assert values['moss_image_actual']['external_references']['processor']['state_sha256']==record['state_sha256']
    assert not torch.cuda.is_initialized()
    return original,resumed,file,config,checkpoint


@pytest.mark.parametrize('method',['lora','relora','full_finetune'])
@pytest.mark.parametrize('profile,equipped',[('gated',False),('hybrid',False),('parent_hybrid',True)])
def test_vision_only_structure_pending_ema_continuation(tmp_path,monkeypatch,method,profile,equipped):
    pending_roundtrip(tmp_path,monkeypatch,method,profile,equipped)


def test_changed_frozen_topology_refuses_and_disguised_dit_payload_is_transactional(tmp_path,monkeypatch):
    from safetensors.torch import load_file
    from core.rewiring.spec import validate_spec,checkpoint_metadata
    original,resumed,file,config,checkpoint=pending_roundtrip(tmp_path,monkeypatch,'lora','parent_hybrid',True)
    spec=deepcopy(original.transformer._residual_unet_spec)
    spec['skips']=[dict(skip,storage='cpu') for skip in spec['skips']]
    spec=validate_spec(spec)
    with safe_open(str(file),framework='pt') as handle:metadata=handle.metadata() or {}
    state=load_file(str(file));metadata.update(checkpoint_metadata(spec));save_file(state,str(file),metadata=metadata)
    candidate=vision_owner(tmp_path,resumed.output_dir,'lora',config,resume=checkpoint.name)
    before=deepcopy(current(candidate).state_dict_for_save())
    with pytest.raises(ValueError,match='runtime recipe'):
        fit(candidate,dataset(tmp_path),checkpoint.name,total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    for key,value in before.items():assert torch.equal(value,current(candidate).state_dict_for_save()[key])
    with safe_open(str(checkpoint),framework='pt') as handle:metadata=handle.metadata() or {}
    state=load_file(str(checkpoint));state['lora_unet_layers__0__proj__attn_qkv.lora_down.weight']=torch.ones(2,32)
    bad=tmp_path/'disguised.safetensors';save_file(state,str(bad),metadata=metadata)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32);frozen=deepcopy(parts['transformer'].state_dict())
    values=reference_params(height=64,width=64,loras=[dict(path=str(bad))])
    with pytest.raises(ValueError,match='TE-only'):
        manager_for(parts,tmp_path).generate_txt2img(values)
    assert parts['transformer']._residual_unet_spec==spec
    assert all(torch.equal(value,parts['transformer'].state_dict()[key]) for key,value in frozen.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','relora','full_finetune'])
@pytest.mark.parametrize('profile',['gated','hybrid'])
def test_public_configured_vision_only_structure(tmp_path,monkeypatch,method,profile):
    import moss_image_training_public_test as public
    options=dict(train_unet=False,train_adapter=False,train_text_encoder=False,train_vision_encoder=True,
        use_reference_images=True,text_encoding_mode='onthefly_gpu',dit_rewiring_mode='configure')
    def package(root):
        spec,_=structural_base(root,monkeypatch,profile)
        options['dit_rewiring_spec']=spec
        return load_components(root/'base',torch_dtype=torch.float32)
    monkeypatch.setattr(public,'saved_components',package)
    public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=options)


@pytest.mark.parametrize('method',['lora','relora','full_finetune'])
@pytest.mark.parametrize('profile',['gated','hybrid'])
def test_convrot_vision_only_configured_structure(tmp_path,monkeypatch,method,profile):
    test_vision_only_configured_structure_roundtrips_through_generation(tmp_path,monkeypatch,method,profile,packed=True)


@pytest.mark.parametrize('method',['lora','relora','full_finetune','controlnet'])
@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
def test_joint_vision_partition_pending_resume(tmp_path,monkeypatch,method,profile):
    from moss_image_reference_training_test import owner as shared_owner
    from PIL import Image
    structural_base(tmp_path,monkeypatch,profile,equipped=True)
    config=dict(train_vision_encoder=True,use_reference_images=True,use_ema=True,ema_decay=.8,
        multi_noise_timesteps=2,gradient_accumulation_steps=3,dit_partition_training_enabled=True,
        dit_partition_mode='fixed',dit_partition_fixed_count=2,dit_partition_halo_tokens=1,
        dit_gradient_checkpointing_policy='token_grid',dit_gradient_checkpointing_blocks=2,
        dit_partition_gradient_checkpointing_blocks=1)
    original=shared_owner(tmp_path,tmp_path/'original'/'run',method,**config)
    from moss_image_unet_partition_test import data as partition_data
    vision=deepcopy(current(original).state_dict_for_save());data=partition_data(tmp_path)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64])
    fit(original,data,**options)
    assert any(not torch.equal(value,current(original).state_dict_for_save()[key]) for key,value in vision.items())
    source=next(path for path in original.output_dir.glob('*step_000004.safetensors') if '_ema_' not in path.name)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in original.output_dir.glob('*step_000004*'):shutil.copy2(item,destination/item.name)
    checkpoint=destination/source.name
    resumed=shared_owner(tmp_path,destination,method,resume='latest',model_path=checkpoint if method=='full_finetune' else None,**config)
    fit(resumed,data,'latest',**options);assert_same_training(original,resumed)
    if method=='controlnet':
        for key,value in original.controlnet.state_dict().items():
            torch.testing.assert_close(value,resumed.controlnet.state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    final=next(path for path in resumed.output_dir.glob('*step_000006.safetensors') if '_ema_' not in path.name)
    parts=load_components(final if method=='full_finetune' else tmp_path/'base',torch_dtype=torch.float32)
    extra={}
    if method=='controlnet':
        control=dict(model_path=str(final),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        extra=dict(controlnets=[control],controlnet_images=[dict(control,image=Image.new('RGB',(64,64),'gray'))])
    elif method!='full_finetune':extra=dict(loras=[dict(path=str(final))])
    values=reference_params(height=64,width=64,**extra)
    assert manager_for(parts,tmp_path).generate_txt2img(values)[0]
    assert len(resumed._moss_partition_last_receipt['regions'])==2
    assert not torch.cuda.is_initialized()
