"""Ordinary LoRA preserves declared FP32 ConvRot bases across save and resume."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image.loader import load_components
from core.models.moss_image.lora import component,make_session
from core.models.moss_image.text_adapters import component as text_component
from core.models.moss_image.topology_adapter import load_session
from core.models.moss_image.conditioning import encode_prompts
from core.models.moss_image.relora_materialization import read_record
from core.models.moss_image.relora import file_digest
from moss_image_relora_materialization_test import source,owner as relora_owner,ROLES
from moss_image_adapter_initialization_test import owner as lora_owner
from moss_image_control_training_test import dataset,train


def seed(root,role,parent=False):
    source(root,parent=parent)
    old=relora_owner(root,root/'old',role)
    train(old,dataset(root),total_steps=3)
    path=next(old.output_dir.glob('*step_000003.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    return old,path,metadata


def owner(root,folder,role,*,path=None,resume='latest',rank=4,optin=True,extra=None,dtype='fp32'):
    dit,bridge,text=ROLES[role]
    options=dict(train_adapter=bridge,full_finetune_dequantize_int8_base=optin)
    options.update(extra or {})
    return lora_owner(root/'base',folder,path=path,resume=resume,rank=rank,options=options,text=text,dit=dit,dtype=dtype)


def predict(model,text_model,tokenizer):
    with torch.no_grad():
        text,mask=encode_prompts(text_model,tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        result=model(torch.linspace(-1,1,48).reshape(1,8,2,3),torch.tensor([400.]),text,mask).sample
    return text,result


@pytest.mark.parametrize('role',list(ROLES))
def test_materialized_relora_initializes_ordinary_lora_and_generates_after_new_updates(tmp_path,role):
    old,path,metadata=seed(tmp_path,role)
    digest=file_digest(path)
    fresh=owner(tmp_path,tmp_path/'new',role,path=path,rank=int(metadata['lora_rank']))
    assert fresh._loaded_checkpoint_path is None and not hasattr(fresh,'_moss_relora_history')
    assert fresh._moss_relora_materialization==read_record(metadata)
    for expected,actual in zip(predict(old.transformer,old.text_encoder,old.tokenizer),predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer)):
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    values=load_file(str(path))
    for name,layer in fresh.lora_layers.items():
        for key,value in layer.branch_tensors().items():assert torch.equal(value,values[f'{name}.{key}'])
    frozen={name:{key:value.clone() for key,value in getattr(fresh,name).state_dict().items() if 'original_module' in key}
        for name in ('transformer','text_encoder')}
    preview={} if role!='joint' else dict(sample_every_n_steps=1,sample_prompts=[dict(positive='a cat')],
        sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=1.)
    train(fresh,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu' if ROLES[role][2] else 'swap_onthefly',**preview)
    if preview:
        assert {p.name for p in (fresh.output_dir/'samples').glob('*.webp')}=={f'step_{step:06d}_sample_0.webp' for step in (0,1,2)}
    assert fresh._optimizer_update_step==2 and file_digest(path)==digest
    for name,state in frozen.items():
        for key,value in state.items():assert torch.equal(value,getattr(fresh,name).state_dict()[key]),key
    saved=next(fresh.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:saved_metadata=handle.metadata()
    assert saved_metadata['moss_relora_merges']=='0' and read_record(saved_metadata)==read_record(metadata)
    from core.models.moss_image.relora import resume_path
    assert not resume_path(saved).exists()
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    original={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(saved))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    for expected,actual in zip(predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer),predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])):
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    session.release()
    for name,state in original.items():
        for key,value in state.items():assert torch.equal(value,parts[name].state_dict()[key]),key


@pytest.mark.parametrize('role',['dit_bridge','text','joint'])
@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_new_run_pending_ema_resume_uses_own_declaration_without_seed(tmp_path,role,algorithm):
    _,path,metadata=seed(tmp_path,role)
    options=dict(optimizer=algorithm,use_ema=True,ema_decay=.9,ema_update_every=1)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',role,path=path,rank=int(metadata['lora_rank']),extra=options)
    data=dataset(tmp_path)
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        optimizer_type=algorithm,text_encoding_mode='onthefly_gpu' if ROLES[role][2] else 'swap_onthefly')
    train(baseline,data,**recipe)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,destination/file.name)
    path.unlink()
    resumed=owner(tmp_path,destination,role,path=path,rank=int(metadata['lora_rank']),extra=options)
    train(resumed,data,'latest',**recipe)
    assert resumed._moss_relora_materialization==baseline._moss_relora_materialization
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==2
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],rtol=1e-6,atol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for key,values in expected.items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[key][name],rtol=1e-6,atol=1e-6)
            else:assert value==actual[key][name]
    assert resumed.ema_shadow and resumed._ema_step_counter==baseline._ema_step_counter==2
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],rtol=1e-6,atol=1e-6)


@pytest.mark.parametrize('mutation',['optin','source','targets','execution','format','precision'])
def test_materialization_contract_mismatch_refused(tmp_path,mutation):
    _,path,metadata=seed(tmp_path,'dit_bridge')
    if mutation=='optin':
        with pytest.raises(ValueError,match='explicit floating'):owner(tmp_path,tmp_path/'new','dit_bridge',path=path,optin=False)
        return
    if mutation=='precision':
        with pytest.raises(ValueError,match='FP32'):owner(tmp_path,tmp_path/'new','dit_bridge',path=path,dtype='bf16')
        return
    record=read_record(metadata)
    if mutation=='source':record['source_sha256']='0'*64
    elif mutation=='targets':record['targets']=record['targets'][1:]
    elif mutation=='execution':record['execution_targets'].append('layers.999.proj.q')
    else:record['format']='unknown'
    metadata['moss_relora_materialization']=json.dumps(record)
    values=load_file(str(path));save_file(values,str(path),metadata=metadata)
    with pytest.raises(ValueError,match='materialization'):
        owner(tmp_path,tmp_path/'new','dit_bridge',path=path)


@pytest.mark.parametrize('role',['dit_bridge','joint'])
def test_parent_scope_inherits_materialization_before_lora_installation(tmp_path,role):
    old,path,metadata=seed(tmp_path,role,parent=True)
    fresh=owner(tmp_path,tmp_path/'new',role,path=path,rank=int(metadata['lora_rank']))
    assert fresh._moss_parent_lora_base_digest==old._moss_parent_lora_base_digest
    for expected,actual in zip(predict(old.transformer,old.text_encoder,old.tokenizer),predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer)):
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    train(fresh,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu' if ROLES[role][2] else 'swap_onthefly')
    assert fresh._optimizer_update_step==1


def test_fresh_optin_creates_saved_materialization_without_initializer(tmp_path):
    source(tmp_path)
    trainer=owner(tmp_path,tmp_path/'new','dit_bridge')
    assert trainer._moss_relora_materialization['targets']
    assert not hasattr(trainer,'_moss_relora_history')
    assert trainer._loaded_checkpoint_path is None


def test_public_create_edit_yaml_reaches_inherited_materialized_learning(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    _,path,metadata=seed(tmp_path,'joint')
    _,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'lora',model_path_override=str(tmp_path/'base'),return_config=True,
        extra_training_options=dict(moss_adapter_initialization_path=str(path),full_finetune_dequantize_int8_base=True,
            lora_rank=int(metadata['lora_rank']),lora_alpha=int(metadata['lora_alpha']),lora_dtype='fp32',training_dtype='fp32',
            train_text_encoder=True,train_unet=True,train_adapter=True))
    fresh=owner(tmp_path,tmp_path/'public','joint',path=path,rank=int(metadata['lora_rank']),extra=config)
    assert fresh._moss_relora_materialization==read_record(metadata)
    train(fresh,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    assert fresh._optimizer_update_step==1


@pytest.mark.parametrize('arch,method,allowed',[
    ('moss_image','lora',True),('moss_image','relora',True),('moss_image','full_finetune',True),
    ('moss_image','controlnet',False),('qwen_image_21','lora',False),('ming_image_01','lora',False),
    ('anima','full_finetune',False),('qwen_image_21','full_finetune',True),('ming_image_01','full_finetune',True)])
def test_public_materialization_guard_keeps_architecture_and_method_boundaries(monkeypatch,arch,method,allowed):
    from api.routes import TrainingRunCreateRequest,_check_qwen_full_finetune_params
    from core.training import training_config
    from fastapi import HTTPException
    monkeypatch.setattr(training_config,'_detect_arch',lambda path:arch)
    request=TrainingRunCreateRequest(training_method=method,base_model_path='fixture',full_finetune_dequantize_int8_base=True)
    if allowed:_check_qwen_full_finetune_params(request)
    else:
        with pytest.raises(HTTPException) as error:_check_qwen_full_finetune_params(request)
        assert error.value.status_code==400


def test_ordinary_materialized_payload_survives_decoder_rebind_and_new_initialization(tmp_path):
    from moss_image_decoder_rebind_test import source as full_source,trained
    from core.models.moss_image.decoder_rebind import export_checkpoint
    from core.models.moss_image.decoder_adapter_rebind import export_adapter
    from core.models.moss_image.adapter_initialization import ATTR
    checkpoint,_=full_source(tmp_path,packed=True)
    options=dict(full_finetune_dequantize_int8_base=True)
    old=lora_owner(checkpoint,tmp_path/'old',method='relora',options=options)
    data=dataset(tmp_path);train(old,data,total_steps=3)
    path=next(old.output_dir.glob('*step_000003.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:rank=int(handle.metadata()['lora_rank'])
    ordinary=lora_owner(checkpoint,tmp_path/'ordinary',path=path,rank=rank,options=options)
    train(ordinary,data,total_steps=1)
    saved=next(ordinary.output_dir.glob('*step_000001.safetensors'))
    vae,_=trained(tmp_path/'decoder',checkpoint)
    target,_=export_checkpoint(checkpoint,vae,tmp_path/'target')
    converted,report=export_adapter(checkpoint,target,saved,tmp_path/'converted')
    fresh=lora_owner(target,tmp_path/'fresh',path=converted,rank=rank,options=options)
    assert not hasattr(fresh,'_moss_relora_history') and fresh._loaded_checkpoint_path is None
    assert getattr(fresh.adapter,ATTR)['decoder_rebind']['target_latent_hash']==report['pair_proof']['target_latent_hash']
    values=load_file(str(converted))
    for name,layer in fresh.lora_layers.items():
        for key,value in layer.branch_tensors().items():assert torch.equal(value,values[f'{name}.{key}'])
    train(fresh,data,total_steps=1)
    assert fresh._optimizer_update_step==1
