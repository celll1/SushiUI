"""Frozen inherited Qwen stays in exports but outside new-run optimizer groups."""
from copy import deepcopy
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image.lora_frozen_text import UPDATE,PAYLOAD,validate
from core.models.moss_image.control_text import PREFIX
from core.models.moss_image.conditioning import encode_prompts
from moss_image_adapter_initialization_test import owner
from moss_image_decoder_rebind_test import source
from moss_image_control_training_test import dataset,train


def seed(root,algorithm='lora',decompose=False):
    model,_=source(root)
    old=owner(model,root/'old',text=True,algorithm=algorithm,decompose=decompose)
    train(old,dataset(root),total_steps=1,text_encoding_mode='onthefly_gpu')
    return model,next(old.output_dir.glob('*step_000001.safetensors'))


def encoded(trainer):
    with torch.no_grad():
        return encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=12)[0]


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_frozen_inheritance_updates_body_preserves_text_and_generates(tmp_path,monkeypatch,algorithm,decompose,mode):
    from core.training import latent_cache
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    model,path=seed(tmp_path,algorithm,decompose)
    plain=owner(model,tmp_path/'plain',algorithm=algorithm,decompose=decompose)
    fresh=owner(model,tmp_path/'new',path=path,algorithm=algorithm,decompose=decompose)
    expected=encoded(fresh)
    assert not torch.equal(expected,encoded(plain))
    assert fresh._text_cache_key('a cat')!=plain._text_cache_key('a cat')
    assert fresh.train_text_encoder is False and not any(p.requires_grad for p in fresh.text_encoder.parameters())
    groups=fresh.setup_trainable_parameters()
    assert groups and all(group['component']!='text_encoder' for group in groups)
    frozen=deepcopy(fresh.text_encoder.state_dict());body=deepcopy(fresh.transformer.state_dict())
    train(fresh,dataset(tmp_path),total_steps=2,text_encoding_mode=mode)
    assert fresh._text_encoding_mode==mode
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in frozen.items())
    assert any(not torch.equal(value,fresh.transformer.state_dict()[key]) for key,value in body.items())
    saved=next(fresh.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(saved));validate(values,metadata)
    assert metadata[UPDATE]=='frozen' and metadata[PAYLOAD]
    original=load_file(str(path))
    assert all(torch.equal(value,original[key]) for key,value in values.items() if key.startswith(PREFIX))
    parts=load_components(model,torch_dtype=torch.float32)
    encoder=parts['text_encoder'];dit=parts['transformer'];before=deepcopy(encoder.state_dict())
    session=make_session(lambda value:value,lambda *args:None)
    load_session(session,[dict(path=str(saved),strength=1.)],dit,component(dit),[text_component(encoder)])
    actual=encode_prompts(encoder,parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=12)[0]
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    session.release()
    assert all(torch.equal(value,encoder.state_dict()[key]) for key,value in before.items())
    if mode=='pre_encoded_cache':assert any((tmp_path/'cache').rglob(fresh._text_cache_key('a cat')+'*.pt'))


@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,1),(2,3,6,2)])
def test_frozen_resume_keeps_optimizer_ema_and_conditioner_without_seed(tmp_path,optimizer,mnt,gas,total,step):
    model,path=seed(tmp_path)
    config=dict(optimizer=optimizer,use_ema=True,ema_decay=.9,ema_update_every=1)
    baseline=owner(model,tmp_path/'baseline'/'run',path=path,options=config)
    frozen=deepcopy(baseline.text_encoder.state_dict());signature=baseline._text_conditioner_cache_signature
    data=dataset(tmp_path);options=dict(total_steps=total,save_every_n_steps=step,
        optimizer_type=optimizer,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'run_step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    path.unlink()
    resumed=owner(model,destination,path=path,options=config)
    assert resumed._text_conditioner_cache_signature==signature
    train(resumed,data,resume='latest',**options)
    assert baseline._optimizer_update_step==resumed._optimizer_update_step
    for key,value in baseline.adapter.export_state_dict(baseline.lora_layers).items():
        torch.testing.assert_close(value,resumed.adapter.export_state_dict(resumed.lora_layers)[key],atol=1e-6,rtol=1e-6)
    for key,value in frozen.items():assert torch.equal(value,resumed.text_encoder.state_dict()[key])
    assert baseline.ema_shadow and baseline._ema_step_counter==resumed._ema_step_counter
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys() and expected
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]


@pytest.mark.parametrize('mutation',['payload','mode','layout','digest','missing'])
def test_corrupted_frozen_artifact_refused(tmp_path,mutation):
    model,path=seed(tmp_path)
    fresh=owner(model,tmp_path/'new',path=path)
    saved=tmp_path/'frozen.safetensors';fresh.adapter.save_checkpoint(fresh.lora_layers,0,0,saved)
    with safe_open(str(saved),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(saved))
    if mutation=='payload':next(value for key,value in values.items() if key.startswith(PREFIX)).add_(.1)
    elif mutation=='mode':metadata[UPDATE]='other'
    elif mutation=='layout':metadata['moss_lora_layout']='paths-v1'
    elif mutation=='digest':metadata[PAYLOAD]='0'*64
    else:metadata.pop(PAYLOAD)
    save_file(values,str(saved),metadata=metadata)
    with pytest.raises(ValueError):owner(model,tmp_path/'bad',path=saved)
    with pytest.raises(ValueError):validate(values,metadata)


def test_text_ownership_changes_only_in_new_run(tmp_path):
    model,path=seed(tmp_path)
    with pytest.raises(ValueError,match='ownership'):owner(model,tmp_path/'bad_resume',resume=str(path))
    frozen=owner(model,tmp_path/'frozen',path=path)
    saved=tmp_path/'frozen.safetensors';frozen.adapter.save_checkpoint(frozen.lora_layers,0,0,saved)
    with pytest.raises(ValueError,match='ownership'):owner(model,tmp_path/'bad_active',resume=str(saved),text=True)
    relora=owner(model,tmp_path/'relora',path=path,method='relora')
    relora_text=deepcopy(relora.text_encoder.state_dict())
    train(relora,dataset(tmp_path),total_steps=3)
    assert len(relora._moss_relora_history)==1
    assert all(torch.equal(value,relora.text_encoder.state_dict()[key]) for key,value in relora_text.items())
    active=owner(model,tmp_path/'active',path=saved,text=True)
    before=deepcopy(active.text_encoder.state_dict())
    train(active,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    assert any(not torch.equal(value,active.text_encoder.state_dict()[key]) for key,value in before.items())
    new=next(active.output_dir.glob('*step_000001.safetensors'))
    with safe_open(str(new),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert PAYLOAD not in metadata and metadata.get(UPDATE,'trainable')=='trainable'


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_packed_qwen_stays_frozen(tmp_path,algorithm):
    from moss_image_text_training_test import pack_text
    model,_=source(tmp_path);pack_text(tmp_path)
    old=owner(model,tmp_path/'old',text=True,algorithm=algorithm)
    train(old,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(old.output_dir.glob('*step_000001.safetensors'))
    fresh=owner(model,tmp_path/'new',path=path,algorithm=algorithm)
    initial=deepcopy(fresh.text_encoder.state_dict())
    assert any(value.dtype==torch.int8 for value in initial.values())
    train(fresh,dataset(tmp_path),total_steps=1,text_encoding_mode='cpu_prefetch')
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in initial.items())


@pytest.mark.parametrize('parent',[False,True])
def test_materialized_joint_relora_export_freezes_qwen_and_preserves_execution(tmp_path,parent):
    from moss_image_materialized_lora_test import seed as materialized_seed,predict
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    _,path,metadata=materialized_seed(tmp_path,'joint',parent)
    model=tmp_path/'base';rank=int(metadata['lora_rank'])
    config=dict(full_finetune_dequantize_int8_base=True)
    fresh=owner(model,tmp_path/'new',path=path,rank=rank,options=config)
    before=deepcopy(fresh.text_encoder.state_dict())
    assert fresh._moss_relora_materialization
    saved=tmp_path/'frozen.safetensors';fresh.adapter.save_checkpoint(fresh.lora_layers,0,0,saved)
    parts=load_components(model,torch_dtype=torch.float32)
    session=make_session(lambda value:value,lambda *args:None)
    load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    expected=predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer)
    actual=predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])
    for a,b in zip(expected,actual):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    session.release()
    train(fresh,dataset(tmp_path),total_steps=1)
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
    path.unlink()
    resumed=owner(model,fresh.output_dir,path=path,rank=rank,options=config)
    assert resumed._moss_relora_materialization==fresh._moss_relora_materialization
    assert resumed._text_conditioner_cache_signature==fresh._text_conditioner_cache_signature
    train(resumed,dataset(tmp_path),resume='latest',total_steps=2)
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[key]) for key,value in before.items())


def test_cache_reuses_identical_text_payload_and_invalidates_changed_payload(tmp_path,monkeypatch):
    from core.training import latent_cache
    from core.training.arch.moss_image import MossImageArchHandler
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    model,path=seed(tmp_path);calls=[];original=MossImageArchHandler.encode_prompt
    def record(handler,trainer,prompt,**kwargs):
        if prompt=='a cat':calls.append(trainer.run_name)
        return original(handler,trainer,prompt,**kwargs)
    monkeypatch.setattr(MossImageArchHandler,'encode_prompt',record)
    data=dataset(tmp_path);first=owner(model,tmp_path/'first',path=path)
    train(first,data,total_steps=1,text_encoding_mode='pre_encoded_cache')
    assert 'first' in calls
    saved=next(first.output_dir.glob('*step_000001.safetensors'))
    second=owner(model,tmp_path/'second',path=saved)
    train(second,data,total_steps=1,text_encoding_mode='pre_encoded_cache')
    assert 'second' not in calls
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(path));key=next(key for key in values if key.startswith(PREFIX) and key.endswith('lora_up.weight'))
    values[key].add_(.01);changed=tmp_path/'changed.safetensors';save_file(values,str(changed),metadata=metadata)
    third=owner(model,tmp_path/'third',path=changed)
    train(third,data,total_steps=1,text_encoding_mode='pre_encoded_cache')
    assert 'third' in calls and third._text_cache_key('a cat')!=first._text_cache_key('a cat')


@pytest.mark.parametrize('change',['ownership','length','payload','live_load'])
def test_frozen_continuation_refuses_changed_contract(tmp_path,change):
    model,path=seed(tmp_path);fresh=owner(model,tmp_path/'run',path=path)
    data=dataset(tmp_path);train(fresh,data,total_steps=1)
    saved=next(fresh.output_dir.glob('*step_000001.safetensors'))
    if change=='ownership':
        with pytest.raises(ValueError,match='ownership'):owner(model,tmp_path/'bad',resume=str(saved),text=True)
    elif change=='live_load':
        original=deepcopy(fresh.text_encoder.state_dict())
        with pytest.raises(ValueError,match='ownership'):fresh.load_checkpoint(path)
        assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in original.items())
    else:
        options=dict(moss_image_max_sequence_length=13) if change=='length' else {}
        if change=='payload':
            with safe_open(str(saved),framework='pt',device='cpu') as handle:metadata=handle.metadata()
            values=load_file(str(saved));next(value for key,value in values.items() if key.startswith(PREFIX)).add_(.01)
            save_file(values,str(saved),metadata=metadata)
        with pytest.raises(ValueError):
            resumed=owner(model,fresh.output_dir,options=options)
            train(resumed,data,resume='latest',total_steps=2)


def test_public_create_edit_yaml_freezes_inherited_qwen(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    model,path=seed(tmp_path)
    process,options=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'lora',
        model_path_override=str(model),return_config=True,extra_training_options=dict(
            moss_adapter_initialization_path=str(path),lora_rank=2,lora_alpha=2,lora_dtype='fp32',train_text_encoder=False))
    assert process['train']['moss_adapter_initialization_path']==str(path)
    fresh=owner(model,tmp_path/'public',path=path,options=options)
    assert fresh._moss_lora_frozen_text
    before=deepcopy(fresh.text_encoder.state_dict())
    train(fresh,dataset(tmp_path),total_steps=1)
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_decoder_rebound_frozen_payload_initializes_and_uses_new_conditioner_identity(tmp_path,algorithm,decompose):
    from moss_image_decoder_rebind_test import trained
    from core.models.moss_image.decoder_rebind import export_checkpoint
    from core.models.moss_image.decoder_adapter_rebind import export_adapter
    model,path=seed(tmp_path,algorithm,decompose)
    old=owner(model,tmp_path/'old_frozen',path=path,algorithm=algorithm,decompose=decompose)
    saved=tmp_path/'frozen.safetensors';old.adapter.save_checkpoint(old.lora_layers,0,0,saved)
    vae,_=trained(tmp_path/'decoder',model)
    target,_=export_checkpoint(model,vae,tmp_path/'target')
    converted,_=export_adapter(model,target,saved,tmp_path/'converted')
    with safe_open(str(converted),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(converted));validate(values,metadata)
    assert metadata[UPDATE]=='frozen'
    fresh=owner(target,tmp_path/'new_frozen',path=converted,algorithm=algorithm,decompose=decompose)
    assert old._text_conditioner_cache_signature!=fresh._text_conditioner_cache_signature
    torch.testing.assert_close(encoded(old),encoded(fresh),atol=0,rtol=0)
    before=deepcopy(fresh.text_encoder.state_dict())
    train(fresh,dataset(tmp_path),total_steps=1,text_encoding_mode='pre_encoded_cache')
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
