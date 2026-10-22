"""MOSS summary payload ownership, source-bound generation and LoRA continuation."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from safetensors.torch import load_file,save_file
from safetensors import safe_open
from core.models.moss_image.partition_global import NAME,KEY,PAYLOAD_KEY,identity,residual,GenerationTransaction
from core.models.moss_image.model import load_transformer
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train
from moss_image_partition_global_test import OPTIONS,adapter


def owner(root,folder,*,resume=None,algorithm='lora',decompose=False,text=False,**changes):
    from core.training.lora_trainer import LoRATrainer
    options=dict(OPTIONS,seed=17,train_adapter=True,gradient_checkpointing=True,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    options.update(changes)
    return LoRATrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',lora_rank=2,lora_alpha=2,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        adapter_algorithm=algorithm,weight_decompose=decompose,train_text_encoder=text,resume_from_checkpoint=resume,train_config=options)


def saved_payload(tmp_path,*,existing=False,algorithm='lora',decompose=False):
    from core.models.moss_image.partition_global import metadata_for
    from core.models.moss_image.residual_unet import native_config
    parts=saved_components(tmp_path)
    if existing:
        from core.models.moss_image.partition_global import configure_training
        model=parts['transformer'];configure_training(SimpleNamespace(transformer=model,config=OPTIONS))
        with torch.no_grad():getattr(model,NAME).out.weight.normal_(std=.1)
        path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**metadata_for(model)))
    trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,decompose=decompose)
    assert NAME in trainer.lora_layers
    train(trainer,dataset(tmp_path),total_steps=3)
    path=next(trainer.output_dir.glob('*step_000003.safetensors'))
    return trainer,path


def load_session(model,path,**options):
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session as install
    session=make_session(lambda path:path,lambda *args:None)
    install(session,[dict(path=str(path),strength=1.,**options)],model,component(model))
    return session,component(model)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('existing',[False,True])
def test_trained_global_payload_restores_whole_generation_and_unloads(tmp_path,existing,algorithm,decompose):
    trainer,path=saved_payload(tmp_path,existing=existing,algorithm=algorithm,decompose=decompose)
    module=getattr(trainer.transformer,NAME)
    assert module.out.weight.count_nonzero()>0 and all(p.dtype==torch.float32 for p in module.parameters())
    raw=load_file(str(path));assert {key for key in raw if key.startswith(NAME+'.')}=={NAME+'.'+key for key in module.state_dict()}
    model=load_transformer(tmp_path/'base',dtype=torch.float32).eval()
    before=deepcopy(model.state_dict())
    image=torch.randn(1,8,2,3);time=torch.tensor([400.]);text=torch.randn(1,5,256);mask=torch.ones(1,5,dtype=torch.bool)
    with torch.no_grad():
        baseline=model(image,time,text,mask).sample
        trainer.transformer.eval();expected=trainer.transformer(image,time,text,mask).sample
        session,component=load_session(model,path)
        actual=model(image,time,text,mask).sample
        torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
        session.unload([component]);restored=model(image,time,text,mask).sample
    assert torch.equal(restored,baseline) and not hasattr(model,'_moss_global_generation')
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_actual_lora_summary_weights_and_optimizer_continue(tmp_path,monkeypatch,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',mnt,gas,total,checkpoint,regularization_options=OPTIONS)


@pytest.mark.parametrize('existing',[False,True])
def test_global_only_strength_windows_and_cache_signature(tmp_path,existing):
    trainer,path=saved_payload(tmp_path,existing=existing)
    model=load_transformer(tmp_path/'base',dtype=torch.float32).eval()
    from core.models.moss_image.lora import declared_paths,make_session,component
    from core.models.moss_image.topology_adapter import load_session as install
    factors=load_file(str(path));weights={name:0. for name in declared_paths(factors)}
    weights[NAME]=.5
    session=make_session(lambda path:path,lambda *args:None)
    install(session,[dict(path=str(path),strength=.4,step_range=[300,600],unet_layer_weights=weights)],model,component(model))
    x=torch.randn(1,8,3,5);base=getattr(model,NAME,None)
    with torch.no_grad():
        baseline=None if base is None else base(x)
        trained=getattr(trainer.transformer,NAME)(x)
        session.set_step(0,10);inactive=session.execution_signature();actual=residual(model,x)
        assert actual is None if baseline is None else torch.equal(actual,baseline)
        session.set_step(3,10);active=session.execution_signature();actual=residual(model,x)
        expected=trained*.2 if baseline is None else baseline+(trained-baseline)*.2
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        assert inactive!=active
        session.set_step(7,10);assert session.execution_signature()==inactive
    session.unload([component(model)])


@pytest.mark.parametrize('existing',[False,True])
def test_source_summary_mismatch_refuses_before_install(tmp_path,existing):
    trainer,path=saved_payload(tmp_path,existing=existing)
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    if existing:
        with torch.no_grad():getattr(model,NAME).out.weight.add_(.01)
    else:model.add_module(NAME,adapter())
    before=deepcopy(model.state_dict())
    with pytest.raises(ValueError,match='source summary'):load_session(model,path)
    assert not hasattr(model,'_moss_global_generation')
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])


def test_public_lora_summary_create_edit_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',extra_training_options=OPTIONS)


@pytest.mark.parametrize('existing',[False,True])
def test_two_global_payloads_accumulate_against_original_summary(tmp_path,existing):
    trainer,path=saved_payload(tmp_path,existing=existing)
    second=path.with_name('second.safetensors')
    weights=load_file(str(path));weights[NAME+'.out.weight']=weights[NAME+'.out.weight']*.7
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    save_file(weights,str(second),metadata=metadata)
    from core.models.moss_image.lora import make_session,component,declared_paths
    from core.models.moss_image.topology_adapter import load_session as install
    model=load_transformer(tmp_path/'base',dtype=torch.float32);base=getattr(model,NAME,None)
    native_weights={name:0. for name in declared_paths(weights)}
    session=make_session(lambda path:path,lambda *args:None)
    install(session,[dict(path=str(path),strength=.3,unet_layer_weights=native_weights),
        dict(path=str(second),strength=-.2,unet_layer_weights=native_weights)],model,component(model))
    x=torch.randn(1,8,3,5)
    from core.models.moss_image.partition_global import read_payload
    a,_=read_payload(metadata,load_file(str(path)),model.config);b,_=read_payload(metadata,weights,model.config)
    with torch.no_grad():
        original=0 if base is None else base(x)
        expected=original+(a(x)-original)*.3+(b(x)-original)*-.2
        torch.testing.assert_close(residual(model,x),expected,atol=1e-6,rtol=1e-6)
    session.unload([component(model)]);assert not hasattr(model,'_moss_global_generation')


@pytest.mark.parametrize('damage',['metadata','source','missing','extra','dtype','nonfinite'])
def test_bad_payload_keeps_installed_state_and_window(tmp_path,damage):
    trainer,path=saved_payload(tmp_path)
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    session,component=load_session(model,path,step_range=[300,600]);session.set_step(0,10)
    before=deepcopy(model.state_dict());signature=session.execution_signature();owned=list(model._moss_global_generation)
    weights=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=dict(handle.metadata())
    if damage=='metadata':metadata.pop(KEY)
    elif damage=='source':metadata[PAYLOAD_KEY]=json.dumps(dict(format='moss-global-payload-v1',source='0'*64))
    elif damage=='missing':weights.pop(NAME+'.out.weight')
    elif damage=='extra':weights[NAME+'.junk']=torch.ones(1)
    elif damage=='dtype':weights[NAME+'.out.weight']=weights[NAME+'.out.weight'].bfloat16()
    else:weights[NAME+'.out.weight']=torch.full_like(weights[NAME+'.out.weight'],float('nan'))
    bad=path.with_name('bad.safetensors');save_file(weights,str(bad),metadata=metadata)
    from core.models.moss_image.topology_adapter import load_session as install
    with pytest.raises(ValueError):install(session,[dict(path=str(bad),strength=1.)],model,component)
    assert session.execution_signature()==signature and all(a is b for a,b in zip(owned,model._moss_global_generation))
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    session.unload([component])


def test_postinstall_failure_removes_only_new_owned_payload(tmp_path,monkeypatch):
    trainer,path=saved_payload(tmp_path)
    model=load_transformer(tmp_path/'base',dtype=torch.float32);before=deepcopy(model.state_dict())
    original=GenerationTransaction.install
    def fail(self):original(self);raise RuntimeError('after global install')
    monkeypatch.setattr(GenerationTransaction,'install',fail)
    with pytest.raises(RuntimeError,match='after global install'):load_session(model,path)
    assert not hasattr(model,'_moss_global_generation')
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])


@pytest.mark.parametrize('text',[False,True])
def test_live_text_and_summary_continue_exactly(tmp_path,monkeypatch,text):
    from moss_image_control_training_test import train
    import shutil
    saved_components(tmp_path);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',text=text)
    options=dict(total_steps=8,num_epochs=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        save_every_n_steps=2,text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=owner(tmp_path,folder,resume='latest',text=text);train(restored,data,'latest',**options)
    for name,layer in baseline.lora_layers.items():
        for key,value in layer.export_tensors().items():torch.testing.assert_close(value,restored.lora_layers[name].export_tensors()[key],atol=1e-6,rtol=1e-6)
    wanted=baseline.optimizer.state_dict()['state'];actual=restored.optimizer.state_dict()['state']
    assert wanted.keys()==actual.keys()
    for slot,items in wanted.items():
        for key,value in items.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[slot][key]


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('mixed',[False,True])
def test_bf16_packed_training_preserves_summary_masters(tmp_path,packed,mixed):
    from moss_image_frozen_caption_relora_test import source
    from core.training.lora_trainer import LoRATrainer
    source(tmp_path,'native',packed=packed)
    trainer=LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',lora_rank=2,lora_alpha=2,
        weight_dtype='bf16',training_dtype='bf16',lora_dtype='fp32',vae_dtype='fp32',mixed_precision=mixed,
        train_config=dict(OPTIONS,seed=17,qwen_full_kv_query_chunk_tokens=3))
    train(trainer,dataset(tmp_path),total_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2)
    module=getattr(trainer.transformer,NAME)
    assert all(p.dtype==torch.float32 for p in module.parameters()) and module.out.weight.count_nonzero()>0
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));saved=load_file(str(path))
    for key,value in module.state_dict().items():assert torch.equal(saved[NAME+'.'+key],value.cpu())


@pytest.mark.parametrize('damage',['source','missing','dtype'])
def test_resume_refuses_global_payload_changes_before_parameter_updates(tmp_path,damage):
    trainer,path=saved_payload(tmp_path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=dict(handle.metadata())
    weights=load_file(str(path))
    if damage=='source':metadata[PAYLOAD_KEY]=json.dumps(dict(format='moss-global-payload-v1',source='0'*64))
    elif damage=='missing':weights.pop(NAME+'.out.weight')
    else:weights[NAME+'.out.weight']=weights[NAME+'.out.weight'].bfloat16()
    bad=path.with_name('changed.safetensors');save_file(weights,str(bad),metadata=metadata)
    before=deepcopy(trainer.transformer.state_dict())
    with pytest.raises(ValueError):trainer.load_checkpoint(str(bad))
    for key,value in before.items():assert torch.equal(value,trainer.transformer.state_dict()[key])


@pytest.mark.parametrize('existing',[False,True])
def test_manager_generation_receipts_restore_after_success_and_cancel(tmp_path,existing):
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.loader import load_components
    from moss_image_generation_backend_test import params
    trainer,path=saved_payload(tmp_path,existing=existing)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    before=deepcopy(parts['transformer'].state_dict());values=params(loras=[dict(path=str(path),strength=1.)])
    generated,_,_=manager.generate_txt2img(values)
    assert generated[0].size==(48,32)
    receipts=values['moss_image_actual']['sampling']
    record=receipts[0]['global_summary'] if isinstance(receipts,list) else receipts['global_summary']
    assert record['adapters'][0]['applied'] and record['adapters'][0]['source']==('none' if not existing else identity(getattr(parts['transformer'],NAME)))
    assert not hasattr(parts['transformer'],'_moss_global_generation')
    def cancel(*args):raise RuntimeError('global cancel')
    with pytest.raises(RuntimeError,match='global cancel'):
        manager.generate_txt2img(params(loras=[dict(path=str(path),strength=1.)]),progress_callback=cancel)
    assert not hasattr(parts['transformer'],'_moss_global_generation')
    for key,value in before.items():assert torch.equal(value,parts['transformer'].state_dict()[key])


def test_model_replacement_removes_old_summary_entries(tmp_path):
    trainer,path=saved_payload(tmp_path)
    from core.models.moss_image.lora import component
    model=load_transformer(tmp_path/'base',dtype=torch.float32);session,owned=load_session(model,path)
    second=load_transformer(tmp_path/'base',dtype=torch.float32)
    session.bind(component(second))
    assert not hasattr(model,'_moss_global_generation') and not session._moss_global_owned
    session.unload([component(second)])



def test_existing_summary_source_restores_lora_payload_on_constructor_resume(tmp_path):
    trainer,path=saved_payload(tmp_path,existing=True)
    restored=owner(tmp_path,tmp_path/'resume',resume=str(path))
    assert restored.transformer._moss_global_source_identity==trainer.transformer._moss_global_source_identity
    for key,value in getattr(trainer.transformer,NAME).state_dict().items():
        assert torch.equal(value,getattr(restored.transformer,NAME).state_dict()[key])


@pytest.mark.parametrize('unet_enabled',[False,True])
def test_manager_component_selection_and_nag_receipt(tmp_path,unet_enabled):
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.loader import load_components
    from moss_image_generation_backend_test import params
    trainer,path=saved_payload(tmp_path)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    values=params(loras=[dict(path=str(path),strength=1.,apply_to_unet=unet_enabled)],
        nag_enable=True,nag_scale=5.,nag_tau=3.5,nag_alpha=.25)
    manager.generate_txt2img(values)
    actual=values['moss_image_actual']['sampling']
    if unet_enabled:assert actual['global_summary']['adapters'][0]['applied'] and actual['nag']['paired_evaluations']>0
    else:assert 'global_summary' not in actual
    assert not hasattr(parts['transformer'],'_moss_global_generation')


def test_failed_new_session_does_not_remove_other_summary_owner(tmp_path,monkeypatch):
    trainer,path=saved_payload(tmp_path)
    model=load_transformer(tmp_path/'base',dtype=torch.float32);session,component=load_session(model,path)
    before=deepcopy(model.state_dict());entries=list(model._moss_global_generation)
    original=GenerationTransaction.install
    def fail(self):original(self);raise RuntimeError('second owner failed')
    monkeypatch.setattr(GenerationTransaction,'install',fail)
    import shutil
    second=path.with_name('second-owner.safetensors');shutil.copy2(path,second)
    with pytest.raises(RuntimeError,match='second owner failed'):load_session(model,second)
    assert len(entries)==len(model._moss_global_generation) and all(a is b for a,b in zip(entries,model._moss_global_generation))
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    session.unload([component])


def test_failed_global_install_restores_prior_execution_override(tmp_path,monkeypatch):
    trainer,path=saved_payload(tmp_path)
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    from core.models.moss_image import relora_materialization
    restored=[]
    monkeypatch.setattr(relora_materialization,'install_execution',lambda *args:lambda:restored.append(True))
    original=GenerationTransaction.install
    def fail(self):original(self);raise RuntimeError('global install failed')
    monkeypatch.setattr(GenerationTransaction,'install',fail)
    with pytest.raises(RuntimeError,match='global install failed'):load_session(model,path)
    assert restored==[True] and not hasattr(model,'_moss_global_generation')
