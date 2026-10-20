"""MOSS weights-only initializers keep source weights and reset run ownership."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.training.lora_trainer import LoRATrainer
from core.training.relora_trainer import ReLoRATrainer
from core.models.moss_image.adapter_initialization import KEY,ATTR,read
from core.models.moss_image.decoder_rebind import export_checkpoint
from core.models.moss_image.decoder_adapter_rebind import export_adapter
from core.models.moss_image.relora import file_digest
from moss_image_decoder_rebind_test import source,trained
from moss_image_decoder_adapter_rebind_test import lora
from moss_image_control_training_test import dataset,train


def owner(model,folder,*,path=None,resume='latest',algorithm='lora',decompose=False,method='lora',rank=2,options=None,text=False,dit=True,dtype='fp32'):
    config=dict(seed=99,gradient_checkpointing=True,moss_image_max_sequence_length=12,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    config.update(options or {})
    if path is not None:config['moss_adapter_initialization_path']=str(path)
    if text:config['text_encoding_mode']='onthefly_gpu'
    cls=LoRATrainer if method=='lora' else ReLoRATrainer
    extra={} if method=='lora' else dict(relora_merge_every=2,restart_warmup_steps=0)
    return cls(model_path=str(model),output_dir=str(folder),device='cpu',lora_rank=rank,lora_alpha=rank,
        lora_dtype='fp32',weight_dtype=dtype,training_dtype=dtype,vae_dtype='fp32',mixed_precision=False,
        adapter_algorithm=algorithm,weight_decompose=decompose,resume_from_checkpoint=resume,train_config=config,
        train_text_encoder=text,train_unet=dit,**extra)


def seed(root,algorithm='lora',decompose=False):
    checkpoint,_=source(root)
    adapter=lora(root,checkpoint,algorithm,decompose)
    vae,_=trained(root/'decoder',checkpoint)
    target,_=export_checkpoint(checkpoint,vae,root/'target')
    initializer,report=export_adapter(checkpoint,target,adapter,root/'converted')
    return checkpoint,target,initializer,report


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
def test_new_weights_learn_and_resume_without_seed(tmp_path,algorithm,decompose,optimizer):
    _,target,path,report=seed(tmp_path,algorithm,decompose)
    digest=file_digest(path)
    fresh=owner(target,tmp_path/'new',path=path,algorithm=algorithm,decompose=decompose,options=dict(optimizer=optimizer,use_ema=True))
    assert fresh._loaded_checkpoint_path is None
    expected=load_file(str(path))
    for name,layer in fresh.lora_layers.items():
        for key,value in layer.branch_tensors().items():assert torch.equal(value,expected[f'{name}.{key}'])
    receipt=getattr(fresh.adapter,ATTR)
    assert receipt['source_step']==1 and receipt['source_sha256']==digest
    assert receipt['decoder_rebind']['target_latent_hash']==report['pair_proof']['target_latent_hash']
    initial={key:value.clone() for key,value in fresh.adapter.export_state_dict(fresh.lora_layers).items()}
    data=dataset(tmp_path)
    train(fresh,data,total_steps=2,optimizer_type=optimizer)
    assert fresh._optimizer_update_step==2 and fresh.optimizer.state
    assert type(fresh.optimizer).__name__==('AdamW' if optimizer=='adamw' else 'Adafactor')
    assert all(int(value['step'])==2 for value in fresh.optimizer.state_dict()['state'].values() if 'step' in value)
    assert any(not torch.equal(value,fresh.adapter.export_state_dict(fresh.lora_layers)[key]) for key,value in initial.items())
    saved=next(fresh.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:
        metadata=handle.metadata()
    assert read(metadata)==receipt and 'moss_decoder_adapter_rebind' not in metadata
    assert file_digest(path)==digest
    path.unlink()
    resumed=owner(target,fresh.output_dir,path=path,algorithm=algorithm,decompose=decompose,options=dict(optimizer=optimizer,use_ema=True))
    assert getattr(resumed.adapter,ATTR)==receipt
    train(resumed,data,resume='latest',total_steps=3,optimizer_type=optimizer)
    assert resumed._optimizer_update_step==3


@pytest.mark.parametrize('method',['lora','relora'])
def test_cumulative_export_seeds_new_factors_without_old_companion(tmp_path,method):
    checkpoint,_=source(tmp_path)
    old=owner(checkpoint,tmp_path/'old',method='relora')
    train(old,dataset(tmp_path),total_steps=3)
    path=next(old.output_dir.glob('*step_000003.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:meta=handle.metadata()
    rank=int(meta['lora_rank'])
    assert rank>2
    from core.models.moss_image.relora import resume_path
    resume_path(path).unlink()
    fresh=owner(checkpoint,tmp_path/'new',path=path,method=method,rank=rank)
    assert fresh._loaded_checkpoint_path is None
    assert not getattr(fresh,'_moss_relora_history',[])
    expected=load_file(str(path))
    for name,layer in fresh.lora_layers.items():
        for key,value in layer.branch_tensors().items():assert torch.equal(value,expected[f'{name}.{key}'])
    train(fresh,dataset(tmp_path),total_steps=3)
    assert fresh._optimizer_update_step==3
    if method=='relora':assert len(fresh._moss_relora_history)==1


@pytest.mark.parametrize('mutation',['rank','algebra','latent','nan','receipt','kind'])
def test_incompatible_initializers_refused(tmp_path,mutation):
    _,target,path,_=seed(tmp_path)
    values=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:meta=handle.metadata()
    if mutation=='rank':meta['lora_rank']='9'
    elif mutation=='algebra':meta['sushi.adapter.algorithm']='loha'
    elif mutation=='latent':meta['sushi.base.vae_hash']='0'*16
    elif mutation=='nan':next(value for value in values.values() if value.is_floating_point()).fill_(float('nan'))
    elif mutation=='receipt':meta['moss_decoder_adapter_rebind']='{}'
    else:meta['model_type']='sdxl'
    save_file(values,str(path),metadata=meta)
    with pytest.raises((ValueError,RuntimeError)):
        owner(target,tmp_path/'new',path=path)


def test_raw_converted_seed_cannot_resume_even_with_step_name(tmp_path):
    _,target,path,_=seed(tmp_path)
    renamed=tmp_path/'run_step_000001.safetensors'
    renamed.write_bytes(path.read_bytes())
    with pytest.raises(ValueError,match='weights-only'):
        owner(target,tmp_path/'new',resume=str(renamed))


def test_public_defaults_method_and_yaml_contract(tmp_path):
    from api.routes import TrainingRunCreateRequest
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import _build_train_section
    assert TRAINING_DEFAULTS['moss_adapter_initialization_path']==''
    from moss_image_loader_test import saved_components
    saved_components(tmp_path)
    base=str(tmp_path/'base')
    request=TrainingRunCreateRequest(training_method='lora',base_model_path=base,moss_adapter_initialization_path='seed')
    assert request.moss_adapter_initialization_path=='seed'
    with pytest.raises(ValueError):TrainingRunCreateRequest(training_method='full_finetune',base_model_path=base,moss_adapter_initialization_path='seed')
    with pytest.raises(ValueError,match='MOSS'):
        _build_train_section(dict(training_method='lora',moss_adapter_initialization_path='seed'),arch='sdxl',epochs=1,total_steps=1,train_unet=True,train_text_encoder=False)


@pytest.mark.parametrize('layout',['legacy','target','plain','clean'])
def test_equipped_parent_initialization_keeps_structural_weights(tmp_path,layout):
    if layout=='legacy':
        from moss_image_native_io_api_test import legacy
        checkpoint=legacy(tmp_path)
    elif layout in ('target','plain'):
        from moss_image_native_io_target_checkpoint_test import target_checkpoint
        checkpoint,_=target_checkpoint(tmp_path,2,'preserve_nd','hybrid',False,True,updates=1)
        if layout=='plain':
            from core.models.moss_image.native_io_conversion import export_checkpoint as convert
            checkpoint,_=convert(checkpoint,tmp_path/'plain')
    else:
        from moss_image_clean_io_parent_spatial_checkpoint_test import converted
        _,checkpoint,_=converted(tmp_path,2,'hybrid')
    path=lora(tmp_path,checkpoint)
    fresh=owner(checkpoint,tmp_path/'new',path=path)
    expected=load_file(str(path))
    for name,layer in fresh.lora_layers.items():
        for key,value in layer.branch_tensors().items():assert torch.equal(value,expected[f'{name}.{key}'])
    train(fresh,dataset(tmp_path),total_steps=1,base_resolutions=[128])
    assert fresh._optimizer_update_step==1


@pytest.mark.parametrize('dit',[False,True])
def test_decoder_rebound_qwen_initialization(tmp_path,dit):
    checkpoint,_=source(tmp_path)
    old=owner(checkpoint,tmp_path/'old',text=True,dit=dit)
    data=dataset(tmp_path)
    train(old,data,total_steps=1,text_encoding_mode='onthefly_gpu')
    artifact=next(old.output_dir.glob('*step_000001.safetensors'))
    vae,_=trained(tmp_path/'decoder',checkpoint)
    target,_=export_checkpoint(checkpoint,vae,tmp_path/'target')
    path,_=export_adapter(checkpoint,target,artifact,tmp_path/'converted')
    fresh=owner(target,tmp_path/'new',path=path,text=True,dit=dit)
    expected=load_file(str(path))
    for name,layer in fresh.lora_layers.items():
        for key,value in layer.branch_tensors().items():assert torch.equal(value,expected[f'{name}.{key}'])
    assert fresh._loaded_checkpoint_path is None
    train(fresh,data,total_steps=2,text_encoding_mode='onthefly_gpu')
    assert fresh._optimizer_update_step==2


@pytest.mark.parametrize('method',['lora','relora'])
def test_public_create_edit_yaml_enters_fresh_learning(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    _,target,path,_=seed(tmp_path)
    process,options=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,method,
        model_path_override=str(target),return_config=True,
        extra_training_options=dict(moss_adapter_initialization_path=str(path),lora_rank=2,lora_alpha=2,lora_dtype='fp32'))
    assert process['train']['moss_adapter_initialization_path']==str(path)
    fresh=owner(target,tmp_path/'public',path=path,method=method,options=options)
    assert fresh._loaded_checkpoint_path is None
    train(fresh,dataset(tmp_path),total_steps=1)
    assert fresh._optimizer_update_step==1


def test_initializer_mutation_is_refused_before_weight_commit(tmp_path,monkeypatch):
    _,target,path,_=seed(tmp_path)
    from safetensors import torch as serialization
    original=serialization.load_file
    def changed(name,*args,**kwargs):
        result=original(name,*args,**kwargs)
        if Path(name)==path:
            with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
            metadata['changed']='yes'
            save_file(result,str(path),metadata=metadata)
        return result
    monkeypatch.setattr(serialization,'load_file',changed)
    with pytest.raises(ValueError,match='changed while reading'):
        owner(target,tmp_path/'new',path=path)


def test_fresh_repa_does_not_require_source_projector(tmp_path,monkeypatch):
    from moss_image_repa_test import OPTIONS,stub_teacher
    from core.training.repa import repa_sidecar_path
    stub_teacher(monkeypatch)
    checkpoint,_=source(tmp_path)
    path=lora(tmp_path,checkpoint)
    assert not Path(repa_sidecar_path(str(path))).exists()
    fresh=owner(checkpoint,tmp_path/'new',path=path,options=OPTIONS)
    assert fresh._loaded_checkpoint_path is None
    train(fresh,dataset(tmp_path),total_steps=1)
    assert fresh._optimizer_update_step==1 and fresh.repa_projector is not None
    saved=next(fresh.output_dir.glob('*step_000001.safetensors'))
    assert Path(repa_sidecar_path(str(saved))).is_file()


def test_schedule_free_evaluation_weights_can_initialize_but_not_resume(tmp_path):
    from core.models.moss_image.schedule_free_export import KEY as SF,FORMAT,refuse_resume
    checkpoint,_=source(tmp_path)
    path=lora(tmp_path,checkpoint)
    values=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    metadata[SF]=json.dumps(dict(format=FORMAT,weight_mode='evaluation_x',policy={}))
    save_file(values,str(path),metadata=metadata)
    with pytest.raises(ValueError,match='evaluation-x'):refuse_resume(metadata)
    fresh=owner(checkpoint,tmp_path/'new',path=path)
    assert fresh._loaded_checkpoint_path is None
    train(fresh,dataset(tmp_path),total_steps=1)
    saved=next(fresh.output_dir.glob('*step_000001.safetensors'))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:assert SF not in handle.metadata()


@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_packed_base_initializer_preserves_frozen_codes(tmp_path,dtype):
    checkpoint,_=source(tmp_path,packed=True)
    path=lora(tmp_path,checkpoint)
    fresh=owner(checkpoint,tmp_path/'new',path=path,dtype=dtype)
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    layers=[m for m in fresh.transformer.modules() if isinstance(m,ConvRotInt8Linear)]
    assert layers
    codes=[{k:v.clone() for k,v in module.state_dict().items()} for module in layers]
    train(fresh,dataset(tmp_path),total_steps=1)
    assert fresh._optimizer_update_step==1
    for expected,module in zip(codes,layers):
        for key,value in expected.items():assert torch.equal(value,module.state_dict()[key]),key


def test_materialized_cumulative_relora_starts_new_merge_history(tmp_path):
    from moss_image_relora_materialization_test import source as packed_source,owner as packed_owner
    packed_source(tmp_path,text_packed=False)
    old=packed_owner(tmp_path,tmp_path/'old','dit_bridge')
    train(old,dataset(tmp_path),total_steps=3)
    path=next(old.output_dir.glob('*step_000003.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert 'moss_relora_materialization' in metadata
    from core.models.moss_image.relora import resume_path
    resume_path(path).unlink()
    fresh=owner(tmp_path/'base',tmp_path/'new',path=path,method='relora',rank=int(metadata['lora_rank']),
        options=dict(full_finetune_dequantize_int8_base=True))
    assert not fresh._moss_relora_history and fresh.merge_count==0
    assert fresh._moss_relora_materialization==json.loads(metadata['moss_relora_materialization'])
    train(fresh,dataset(tmp_path),total_steps=3)
    assert len(fresh._moss_relora_history)==1 and fresh._optimizer_update_step==3


@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
def test_pending_mnt_gas_ema_resume_matches_uninterrupted_new_run(tmp_path,optimizer):
    _,target,path,_=seed(tmp_path)
    options=dict(optimizer=optimizer,use_ema=True,ema_decay=.9,ema_update_every=1)
    baseline=owner(target,tmp_path/'baseline'/'run',path=path,options=options)
    data=dataset(tmp_path)
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,optimizer_type=optimizer)
    train(baseline,data,**recipe)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,destination/file.name)
    receipt=getattr(baseline.adapter,ATTR);path.unlink()
    resumed=owner(target,destination,path=path,options=options)
    assert getattr(resumed.adapter,ATTR)==receipt
    train(resumed,data,'latest',**recipe)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==2
    for key,value in baseline.adapter.export_state_dict(baseline.lora_layers).items():
        torch.testing.assert_close(value,resumed.adapter.export_state_dict(resumed.lora_layers)[key],rtol=1e-6,atol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for key,values in expected.items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[key][name],rtol=1e-6,atol=1e-6)
            else:assert value==actual[key][name]
    assert resumed._ema_step_counter==baseline._ema_step_counter==2
    assert resumed.ema_shadow.keys()==baseline.ema_shadow.keys() and resumed.ema_shadow
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],rtol=1e-6,atol=1e-6)


def test_partition_global_initializer_retains_payload_and_learns(tmp_path):
    from moss_image_partition_global_test import OPTIONS,NAME
    checkpoint,_=source(tmp_path)
    old=owner(checkpoint,tmp_path/'old',options=OPTIONS)
    train(old,dataset(tmp_path),total_steps=1)
    path=next(old.output_dir.glob('*step_000001.safetensors'))
    fresh=owner(checkpoint,tmp_path/'new',path=path,options=OPTIONS)
    initial=deepcopy(getattr(fresh.transformer,NAME).state_dict())
    train(fresh,dataset(tmp_path),total_steps=2)
    assert fresh._optimizer_update_step==2
    assert any(not torch.equal(value,getattr(fresh.transformer,NAME).state_dict()[key]) for key,value in initial.items())
