"""Packed-source ReLoRA decodes only owned targets and preserves inference lineage."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors.torch import save_file,load_file
from core.training.relora_trainer import ReLoRATrainer
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train

ROLES={'dit':(True,False,False),'bridge':(False,True,False),'text':(False,False,True),'joint':(True,True,True),'dit_bridge':(True,True,False)}


def source(tmp_path,parent=False,text_packed=True):
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.conversion import convert_shard
    from moss_image_text_training_test import pack_text
    saved_components(tmp_path)
    folder=tmp_path/'base'/'transformer';config=json.loads((folder/'config.json').read_text())
    config.update(dim=256,ffn_dim=256,num_heads=4,num_layers=4)
    model=MOSSImageTransformer(**{key:value for key,value in config.items() if not key.startswith('_')})
    metadata=None
    if parent:
        from moss_image_local_refiner_grid_test import topology
        from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
        restore_topology(model,topology(model,'parent'));config=native_config(model)
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(config),**model_topology_metadata(model))
    original=folder/'diffusion_pytorch_model.safetensors';save_file(model.state_dict(),str(original),metadata=metadata)
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')));target=folder/'packed.safetensors'
    assert convert_shard(original,target,config,expected_keys=load_file(str(original)),provenance={'test':True})['layers']
    if metadata:
        from safetensors import safe_open
        values=load_file(str(target))
        with safe_open(str(target),framework='pt',device='cpu') as handle:converted=handle.metadata()
        save_file(values,str(target),metadata=dict(converted,**metadata))
    target.replace(original)
    if text_packed:pack_text(tmp_path)


def owner(tmp_path,folder,role,*,resume=None,optin=True,checkpointing=True):
    dit,bridge,text=ROLES[role]
    return ReLoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
        train_unet=dit,train_text_encoder=text,text_encoder_lr=.0003,weight_dtype='fp32',training_dtype='fp32',
        output_dtype='fp32',lora_dtype='fp32',vae_dtype='fp32',mixed_precision=False,lora_rank=2,lora_alpha=3,
        relora_merge_every=2,restart_warmup_steps=1,resume_from_checkpoint=resume,
        train_config=dict(seed=17,train_adapter=bridge,gradient_checkpointing=checkpointing,
            full_finetune_dequantize_int8_base=optin,cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=False,
            guidance_loss_weight=.5,guidance_loss_mix_mode='blend'))


@pytest.mark.parametrize('role',list(ROLES))
@pytest.mark.parametrize('checkpointing',[False,True])
def test_owned_packed_targets_merge_export_and_reload_on_original_source(tmp_path,role,checkpointing):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import iter_targets,make_session,component
    from core.models.moss_image.text_adapters import targets,component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    source(tmp_path);parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    dit,bridge,text=ROLES[role]
    expected={path for path,_,_,layer in iter_targets(parts['transformer']) if isinstance(layer,ConvRotInt8Linear) and (bridge if path.startswith('text_embedder.') else dit)}
    if text:expected.update(path for path,_,_,layer in targets(parts['text_encoder']) if isinstance(layer,ConvRotInt8Linear))
    trainer=owner(tmp_path,tmp_path/'run',role,checkpointing=checkpointing)
    assert set(trainer._moss_relora_materialization['targets'])==expected
    assert expected and all(layer.original_module.weight.dtype==torch.float32 and not layer.original_module.weight.requires_grad for layer in trainer.lora_layers.values())
    before={name:layer.original_module.weight.clone() for name,layer in trainer.lora_layers.items()}
    frozen={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    train(trainer,dataset(tmp_path),total_steps=5)
    assert trainer.merge_count==2
    path=next(trainer.output_dir.glob('*step_000005.safetensors'));values=load_file(str(path))
    for name,layer in trainer.lora_layers.items():
        expected_weight=before[name]+values[name+'.lora_up.weight']@values[name+'.lora_down.weight']
        torch.testing.assert_close(expected_weight,layer.original_module.weight+layer.lora_up.weight@layer.lora_down.weight*layer.scale,atol=3e-6,rtol=3e-6)
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    actual,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
    expected_text,_=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
    torch.testing.assert_close(actual,expected_text,atol=1e-5,rtol=1e-5)
    x=torch.randn(1,8,2,3);time=torch.tensor([400.])
    with torch.no_grad():
        torch.testing.assert_close(parts['transformer'](x,time,actual,mask).sample,trainer.transformer(x,time,expected_text,mask).sample,atol=1e-5,rtol=1e-5)
    session.release()
    for name,state in frozen.items():assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('role',list(ROLES))
def test_packed_source_requires_explicit_optin(tmp_path,role):
    source(tmp_path)
    with pytest.raises(ValueError,match='floating'):owner(tmp_path,tmp_path/'run',role,optin=False)


@pytest.mark.parametrize('role',['dit_bridge','text','joint'])
@pytest.mark.parametrize('mnt,total,step',[(1,5,3),(2,6,2)])
def test_packed_relora_postmerge_exact_continuation(tmp_path,role,mnt,total,step):
    source(tmp_path);baseline=owner(tmp_path,tmp_path/'baseline'/'run',role)
    data=dataset(tmp_path);opts=dict(total_steps=total,multi_noise_timesteps=mnt,save_every_n_steps=step)
    train(baseline,data,**opts)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,role,resume='latest');train(resumed,data,'latest',**opts)
    assert baseline._moss_relora_materialization==resumed._moss_relora_materialization
    for module in ('transformer','text_encoder'):
        for key,value in getattr(baseline,module).state_dict().items():torch.testing.assert_close(value,getattr(resumed,module).state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]


@pytest.mark.parametrize('role',['dit_bridge','text','joint'])
def test_public_packed_relora_optin_create_edit_yaml(tmp_path,monkeypatch,role):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    source(tmp_path);dit,bridge,text=ROLES[role]
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'relora',
        model_path_override=str(tmp_path/'base'),return_config=True,extra_training_options=dict(
            train_unet=dit,train_adapter=bridge,train_text_encoder=text,training_dtype='fp32',
            full_finetune_dequantize_int8_base=True,lora_rank=2,lora_alpha=3,lora_dtype='fp32'))
    assert config['full_finetune_dequantize_int8_base'] is True
    assert process['dtype']['training']=='fp32'


@pytest.mark.parametrize('role',['dit_bridge','text','joint'])
def test_execution_windows_zero_strength_and_cleanup(tmp_path,role):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    from core.adapters.composite import count_adapter_wrapper_roots
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run',role);train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    def run():
        with torch.no_grad():
            text,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
            return parts['transformer'](torch.ones(1,8,2,3),torch.tensor([400.]),text,mask).sample
    original=run();session=make_session(lambda value:value,lambda *a:None)
    components=[component(parts['transformer']),text_component(parts['text_encoder'])]
    for strength in (0.,1.,-.5):
        load_session(session,[dict(path=str(path),strength=strength,step_range=[500,1000])],parts['transformer'],components[0],[components[1]])
        session.set_step(0,4);torch.testing.assert_close(run(),original,atol=0,rtol=0)
        session.set_step(3,4);result=run()
        if not strength:torch.testing.assert_close(result,original,atol=0,rtol=0)
        else:assert not torch.equal(result,original)
        session.unload(components);torch.testing.assert_close(run(),original,atol=0,rtol=0)
        assert all(count_adapter_wrapper_roots(parts[name])==0 for name in ('transformer','text_encoder'))
    session.release()


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_production_packed_relora_windows(tmp_path,monkeypatch,operation):
    import moss_image_text_timeline_test as timeline
    from core.models.moss_image.loader import load_components
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run','joint');train(trainer,dataset(tmp_path),total_steps=4)
    path=next(trainer.output_dir.glob('*step_000004.safetensors'));parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    monkeypatch.setattr(timeline,'trained',lambda *_:(parts,path))
    timeline.test_production_switches_actual_context_and_keeps_phase_residency(tmp_path,operation,'heun','karras')


def test_parent_packed_relora_exports_on_original_parent_io(tmp_path):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    source(tmp_path,parent=True);trainer=owner(tmp_path,tmp_path/'run','joint');train(trainer,dataset(tmp_path),total_steps=4)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    path=next(trainer.output_dir.glob('*step_000004.safetensors'));session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    assert session._moss_materialization_receipts
    from core.models.moss_image.conditioning import encode_prompts
    with torch.no_grad():
        actual,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        expected,_=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        x=torch.ones(1,8,2,2);time=torch.tensor([400.])
        torch.testing.assert_close(parts['transformer'](x,time,actual,mask).sample,trainer.transformer(x,time,expected,mask).sample,atol=1e-5,rtol=1e-5)
    session.release()


@pytest.mark.parametrize('dtype',['bf16','fp16'])
def test_relora_rejects_non_fp32_compute_before_loading(tmp_path,monkeypatch,dtype):
    source(tmp_path)
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='training_dtype=fp32'):
        preflight_training(dict(base_model_path=str(tmp_path/'base'),train_unet=True,training_dtype=dtype,
            full_finetune_dequantize_int8_base=True,weight_dtype='fp32',lora_dtype='fp32',mixed_precision=False),method='relora')


@pytest.mark.parametrize('failure',['cancel','encode'])
def test_packed_te_only_failure_restores_execution_only_wrappers(tmp_path,monkeypatch,failure):
    import moss_image_text_timeline_test as timeline
    from core.models.moss_image.loader import load_components
    from core.adapters.composite import count_adapter_wrapper_roots
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run','text');train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    monkeypatch.setattr(timeline,'trained',lambda *_:(parts,path))
    timeline.test_timeline_failure_restores_encoder_and_all_branches(tmp_path,monkeypatch,failure)
    assert all(count_adapter_wrapper_roots(parts[name])==0 for name in ('transformer','text_encoder'))


@pytest.mark.parametrize('failure',['source','missing_companion','invalid_execution','invalid_export'])
def test_materialized_resume_and_generation_refuse_malformed_contract(tmp_path,failure):
    from safetensors import safe_open
    from core.models.moss_image.relora import resume_path
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.adapters.composite import count_adapter_wrapper_roots
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run','joint');train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    if failure=='source':
        file=tmp_path/'shared'/'text_encoder'/'model.safetensors';values=load_file(str(file))
        with safe_open(str(file),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        key=next(key for key,value in values.items() if value.is_floating_point());values[key].add_(.01)
        save_file(values,str(file),metadata=metadata)
    elif failure=='missing_companion':resume_path(path).unlink()
    else:
        values=load_file(str(path))
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        if failure=='invalid_execution':
            record=json.loads(metadata['moss_relora_materialization']);record['execution_targets']=['foreign.target']
            metadata['moss_relora_materialization']=json.dumps(record)
        else:metadata['moss_relora_export']='foreign'
        save_file(values,str(path),metadata=metadata)
        parts=load_components(tmp_path/'base',torch_dtype=torch.float32);session=make_session(lambda value:value,lambda *a:None)
        with pytest.raises((ValueError,RuntimeError)):
            load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        assert all(count_adapter_wrapper_roots(parts[name])==0 for name in ('transformer','text_encoder'))
        return
    with pytest.raises(ValueError):owner(tmp_path,tmp_path/'run','joint',resume='latest')


def test_generation_reports_execution_scope_and_clears_stale_receipt(tmp_path):
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run','text');train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='packed',source_type='diffusers',source=str(tmp_path/'base'))
    request=params(cfg_scale=1.,loras=[dict(path=str(path))]);assert manager.generate_txt2img(request)[0]
    receipt=request['moss_image_actual']['adapter_materialization']
    assert len(receipt)==1 and receipt[0]['source_sha256']==trainer._moss_relora_materialization['source_sha256']
    assert set(receipt[0]['targets']) < set(receipt[0]['execution_targets'])
    request=params(cfg_scale=1.);assert manager.generate_txt2img(request)[0]
    assert request['moss_image_actual']['adapter_materialization']==[]


@pytest.mark.parametrize('optin',[False,True])
def test_floating_te_and_frozen_packed_body_keep_decoded_execution(tmp_path,optin):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run','text',optin=optin)
    assert trainer._moss_relora_materialization['targets']==[]
    assert trainer._moss_relora_materialization['execution_targets']
    train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    x=torch.ones(1,8,2,3);time=torch.tensor([400.])
    with torch.no_grad():
        actual,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        expected,_=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        torch.testing.assert_close(parts['transformer'](x,time,actual,mask).sample,trainer.transformer(x,time,expected,mask).sample,atol=1e-5,rtol=1e-5)
    session.release()
