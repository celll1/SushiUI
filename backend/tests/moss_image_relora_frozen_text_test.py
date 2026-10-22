"""Frozen Qwen factors stay outside ReLoRA merge cycles and cumulative body ranks."""
from copy import deepcopy
import json
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image.lora_frozen_text import PREFIX,UPDATE,PAYLOAD,RANK,ALPHA,validate
from core.models.moss_image.relora import resume_path
from moss_image_lora_frozen_text_test import seed,encoded
from moss_image_adapter_initialization_test import owner
from moss_image_control_training_test import dataset,train


def metadata(path):
    with safe_open(str(path),framework='pt',device='cpu') as handle:return handle.metadata()


@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_frozen_qwen_preserves_factors_base_cache_and_generation_across_merges(tmp_path,mode):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_materialized_lora_test import predict
    model,path=seed(tmp_path)
    fresh=owner(model,tmp_path/'new',path=path,method='relora')
    expected=encoded(fresh);before=deepcopy(fresh.text_encoder.state_dict())
    signature=fresh._text_conditioner_cache_signature
    train(fresh,dataset(tmp_path),total_steps=5,num_epochs=5,text_encoding_mode=mode)
    assert len(fresh._moss_relora_history)==2 and fresh.merge_count==2
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
    assert fresh._text_conditioner_cache_signature==signature
    original=load_file(str(path));saved=next(fresh.output_dir.glob('*step_000005.safetensors'))
    meta=metadata(saved);values=load_file(str(saved));validate(values,meta)
    assert int(meta['lora_rank'])==6 and int(meta[RANK])==2 and float(meta[ALPHA])==2
    assert all(torch.equal(value,original[key]) for key,value in values.items() if key.startswith(PREFIX))
    assert all(not name.startswith(PREFIX) for cycle in fresh._moss_relora_history for name in cycle)
    with safe_open(str(resume_path(saved)),framework='pt',device='cpu') as handle:
        record=handle.metadata();keys=list(handle.keys())
    assert all(not key.startswith(PREFIX) for key in keys)
    assert json.loads(record['recipe'])['frozen_qwen']==fresh._moss_frozen_text_recipe
    parts=load_components(model,torch_dtype=torch.float32)
    model_before=deepcopy(parts['transformer'].state_dict());text_before=deepcopy(parts['text_encoder'].state_dict())
    session=make_session(lambda value:value,lambda *args:None)
    load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    for wanted,actual in zip(predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer),predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])):
        torch.testing.assert_close(actual,wanted,atol=2e-5,rtol=2e-5)
    session.release()
    assert all(torch.equal(value,parts['text_encoder'].state_dict()[key]) for key,value in text_before.items())
    assert all(torch.equal(value,parts['transformer'].state_dict()[key]) for key,value in model_before.items())
    torch.testing.assert_close(encoded(fresh),expected,atol=0,rtol=0)


@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,5,3),(2,3,9,4)])
def test_frozen_relora_resume_restores_cycles_moments_ema_and_pending_accumulation_without_seed(tmp_path,optimizer,mnt,gas,total,step):
    model,path=seed(tmp_path)
    config=dict(optimizer=optimizer,use_ema=True,ema_decay=.9,ema_update_every=1,gradient_accumulation_steps=gas,multi_noise_timesteps=mnt)
    baseline=owner(model,tmp_path/'baseline'/'run',path=path,method='relora',options=config)
    before=deepcopy(baseline.text_encoder.state_dict());signature=baseline._text_conditioner_cache_signature
    data=dataset(tmp_path);options=dict(total_steps=total,num_epochs=9,save_every_n_steps=1,
        optimizer_type=optimizer,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20)
    train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'run_step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    path.unlink()
    resumed=owner(model,destination,path=path,method='relora',options=config)
    train(resumed,data,resume='latest',**options)
    assert baseline.merge_count==resumed.merge_count and baseline.merge_count>0
    assert resumed._text_conditioner_cache_signature==signature
    assert baseline._optimizer_update_step==resumed._optimizer_update_step
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6)
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[key]) for key,value in before.items())
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    assert baseline.ema_shadow and baseline._ema_step_counter==resumed._ema_step_counter
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('method',['lora','relora'])
def test_cumulative_initializer_keeps_original_qwen_rank_for_new_body_run(tmp_path,method):
    model,path=seed(tmp_path);old=owner(model,tmp_path/'old_relora',path=path,method='relora')
    train(old,dataset(tmp_path),total_steps=3)
    saved=next(old.output_dir.glob('*step_000003.safetensors'));meta=metadata(saved)
    fresh=owner(model,tmp_path/'new',path=saved,rank=int(meta['lora_rank']),method=method)
    assert fresh._moss_frozen_text_rank==2 and fresh.lora_rank==4
    before=deepcopy(fresh.text_encoder.state_dict());text=encoded(fresh)
    torch.testing.assert_close(text,encoded(old),atol=0,rtol=0)
    train(fresh,dataset(tmp_path),total_steps=3)
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
    final=next(fresh.output_dir.glob('*step_000003.safetensors'))
    validate(load_file(str(final)),metadata(final))


@pytest.mark.parametrize('mutation',['payload','rank','alpha','companion','missing','ownership','length','live_load'])
def test_merged_frozen_resume_refuses_inconsistent_contract_without_mutating_live_text(tmp_path,mutation):
    model,path=seed(tmp_path);fresh=owner(model,tmp_path/'run',path=path,method='relora')
    data=dataset(tmp_path);train(fresh,data,total_steps=3)
    saved=next(fresh.output_dir.glob('*step_000003.safetensors'))
    before=deepcopy(fresh.text_encoder.state_dict())
    if mutation=='live_load':
        with pytest.raises(ValueError):fresh.load_checkpoint(path)
        assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
        return
    options={};text=False
    if mutation=='companion':
        record=metadata(resume_path(saved));record['recipe']='{}'
        save_file(load_file(str(resume_path(saved))),str(resume_path(saved)),metadata=record)
    elif mutation=='missing':resume_path(saved).unlink()
    elif mutation=='ownership':text=True
    elif mutation=='length':options['moss_image_max_sequence_length']=13
    else:
        values=load_file(str(saved));meta=metadata(saved)
        if mutation=='payload':next(value for key,value in values.items() if key.startswith(PREFIX)).add_(.1)
        elif mutation=='rank':meta[RANK]='3'
        else:meta[ALPHA]='7'
        save_file(values,str(saved),metadata=meta)
        from core.models.moss_image.relora import file_digest
        companion=resume_path(saved);record=metadata(companion);record['artifact_sha256']=file_digest(saved)
        save_file(load_file(str(companion)),str(companion),metadata=record)
    with pytest.raises((ValueError,RuntimeError)):
        resumed=owner(model,fresh.output_dir,method='relora',text=text,options=options)
        train(resumed,data,resume='latest',total_steps=4)


@pytest.mark.parametrize('packed',[False,True])
def test_frozen_qwen_accepts_packed_encoder_without_dense_merge_ownership(tmp_path,packed):
    from moss_image_decoder_rebind_test import source
    from moss_image_text_training_test import pack_text
    model,_=source(tmp_path)
    if packed:pack_text(tmp_path)
    old=owner(model,tmp_path/'source_text',text=True)
    train(old,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(old.output_dir.glob('*step_000001.safetensors'))
    fresh=owner(model,tmp_path/'frozen',path=path,method='relora')
    before=deepcopy(fresh.text_encoder.state_dict())
    assert any(value.dtype==torch.int8 for value in before.values())==packed
    train(fresh,dataset(tmp_path),total_steps=3)
    assert len(fresh._moss_relora_history)==1
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
    saved=next(fresh.output_dir.glob('*step_000003.safetensors'))
    validate(load_file(str(saved)),metadata(saved))
    resumed=owner(model,fresh.output_dir,method='relora')
    train(resumed,dataset(tmp_path),resume='latest',total_steps=4)
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('parent',[False,True])
def test_materialized_joint_export_inherits_frozen_qwen_into_new_relora(tmp_path,parent):
    from moss_image_materialized_lora_test import seed as materialized_seed,predict
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    old,path,meta=materialized_seed(tmp_path,'joint',parent)
    model=tmp_path/'base';rank=int(meta['lora_rank']);config=dict(full_finetune_dequantize_int8_base=True)
    fresh=owner(model,tmp_path/'new',path=path,rank=rank,method='relora',options=config)
    before=deepcopy(fresh.text_encoder.state_dict())
    train(fresh,dataset(tmp_path),total_steps=3)
    saved=next(fresh.output_dir.glob('*step_000003.safetensors'))
    parts=load_components(model,torch_dtype=torch.float32);session=make_session(lambda value:value,lambda *args:None)
    load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    for wanted,actual in zip(predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer),predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])):
        torch.testing.assert_close(actual,wanted,atol=2e-5,rtol=2e-5)
    session.release();path.unlink()
    resumed=owner(model,fresh.output_dir,rank=rank,method='relora',options=config)
    assert resumed._moss_relora_materialization==fresh._moss_relora_materialization
    train(resumed,dataset(tmp_path),resume='latest',total_steps=4)
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('method',['lora','relora'])
def test_new_run_can_reenable_qwen_at_cumulative_body_rank(tmp_path,method):
    model,path=seed(tmp_path);old=owner(model,tmp_path/'old_relora',path=path,method='relora')
    train(old,dataset(tmp_path),total_steps=3)
    saved=next(old.output_dir.glob('*step_000003.safetensors'));meta=metadata(saved)
    active=owner(model,tmp_path/'active',path=saved,rank=int(meta['lora_rank']),method=method,text=True)
    torch.testing.assert_close(encoded(active),encoded(old),atol=2e-5,rtol=2e-5)
    before=deepcopy(active.text_encoder.state_dict())
    assert active.lora_rank==4 and not active._moss_lora_frozen_text
    branches=[layer for name,layer in active.lora_layers.items() if name.startswith(PREFIX)]
    assert branches and all(torch.count_nonzero(layer.lora_down.weight[2:]) for layer in branches)
    assert all(not torch.count_nonzero(layer.lora_up.weight[:,2:]) for layer in branches)
    train(active,dataset(tmp_path),total_steps=3,text_encoding_mode='onthefly_gpu')
    assert any(torch.count_nonzero(layer.lora_up.weight[:,2:]) for layer in branches)
    assert any(not torch.equal(value,active.text_encoder.state_dict()[key]) for key,value in before.items())
    final=next(active.output_dir.glob('*step_000003.safetensors'))
    assert metadata(final).get(UPDATE,'trainable')=='trainable' and RANK not in metadata(final)


def test_public_relora_initializer_enters_frozen_qwen_learning(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    model,path=seed(tmp_path)
    process,options=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'relora',
        model_path_override=str(model),return_config=True,extra_training_options=dict(
            moss_adapter_initialization_path=str(path),lora_rank=2,lora_alpha=2,lora_dtype='fp32',train_text_encoder=False))
    assert process['train']['moss_adapter_initialization_path']==str(path)
    fresh=owner(model,tmp_path/'public',path=path,options=options,method='relora')
    before=deepcopy(fresh.text_encoder.state_dict())
    train(fresh,dataset(tmp_path),total_steps=3)
    assert fresh._moss_relora_history and all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('method',['lora','relora'])
def test_old_frozen_files_without_independent_rank_fields_remain_compatible(tmp_path,method):
    model,path=seed(tmp_path);old=owner(model,tmp_path/'old_frozen',path=path)
    saved=tmp_path/'legacy.safetensors';old.adapter.save_checkpoint(old.lora_layers,0,0,saved)
    meta=metadata(saved);meta.pop(RANK);meta.pop(ALPHA)
    save_file(load_file(str(saved)),str(saved),metadata=meta)
    validate(load_file(str(saved)),meta)
    fresh=owner(model,tmp_path/'fresh',path=saved,method=method)
    torch.testing.assert_close(encoded(fresh),encoded(old),atol=0,rtol=0)
    train(fresh,dataset(tmp_path),total_steps=3)


def test_nonunit_text_alpha_survives_body_rank_growth_and_normal_resume(tmp_path):
    from core.training.relora_trainer import ReLoRATrainer
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_materialized_lora_test import predict
    model,path=seed(tmp_path);meta=metadata(path);values=load_file(str(path))
    meta['lora_alpha']='3'
    for key in values:
        if key.endswith('.alpha'):values[key].fill_(3.)
    save_file(values,str(path),metadata=meta)
    def create(folder):
        return ReLoRATrainer(model_path=str(model),output_dir=str(folder),device='cpu',
            lora_rank=2,lora_alpha=3,lora_dtype='fp32',weight_dtype='fp32',training_dtype='fp32',
            vae_dtype='fp32',mixed_precision=False,train_text_encoder=False,train_unet=True,
            relora_merge_every=2,restart_warmup_steps=0,resume_from_checkpoint='latest',
            train_config=dict(seed=99,gradient_checkpointing=True,moss_image_max_sequence_length=12,
                moss_adapter_initialization_path=str(path),latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    fresh=create(tmp_path/'run');before=deepcopy(fresh.text_encoder.state_dict())
    train(fresh,dataset(tmp_path),total_steps=5,num_epochs=5)
    saved=next(fresh.output_dir.glob('*step_000005.safetensors'));meta=metadata(saved)
    assert int(meta['lora_rank'])==6 and float(meta['lora_alpha'])==6
    assert int(meta[RANK])==2 and float(meta[ALPHA])==3
    parts=load_components(model,torch_dtype=torch.float32);session=make_session(lambda value:value,lambda *args:None)
    load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    for wanted,actual in zip(predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer),predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])):
        torch.testing.assert_close(actual,wanted,atol=2e-5,rtol=2e-5)
    session.release();path.unlink()
    resumed=create(fresh.output_dir)
    train(resumed,dataset(tmp_path),resume='latest',total_steps=6,num_epochs=5)
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[key]) for key,value in before.items())


def test_reenabled_qwen_preserves_nonunit_alpha_and_trains_expanded_capacity(tmp_path):
    from core.models.moss_image.lora_frozen_text import digest
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    model,path=seed(tmp_path);old=owner(model,tmp_path/'old_relora',path=path,method='relora')
    train(old,dataset(tmp_path),total_steps=3)
    saved=next(old.output_dir.glob('*step_000003.safetensors'));meta=metadata(saved);values=load_file(str(saved))
    meta[ALPHA]='3'
    for key in values:
        if key.startswith(PREFIX) and key.endswith('.alpha'):values[key].fill_(3.)
    text={key:value for key,value in values.items() if key.startswith(PREFIX)}
    meta[PAYLOAD]=digest(text,meta)
    source=tmp_path/'nonunit_frozen.safetensors';save_file(values,str(source),metadata=meta)
    parts=load_components(model,torch_dtype=torch.float32);session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(source),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        expected=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=12)[0]
    finally:session.release()
    active=owner(model,tmp_path/'active',path=source,rank=4,text=True)
    torch.testing.assert_close(encoded(active),expected,atol=2e-5,rtol=2e-5)
    for name,layer in active.lora_layers.items():
        if not name.startswith(PREFIX):continue
        torch.testing.assert_close(layer.lora_up.weight[:,:2],values[name+'.lora_up.weight']*1.5,atol=0,rtol=0)
        assert torch.count_nonzero(layer.lora_down.weight[2:]) and not torch.count_nonzero(layer.lora_up.weight[:,2:])
    train(active,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    assert any(torch.count_nonzero(layer.lora_up.weight[:,2:]) for name,layer in active.lora_layers.items() if name.startswith(PREFIX))
