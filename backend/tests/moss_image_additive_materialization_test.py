"""Versioned additive FP32 bases for materialized MOSS LoHa/LoKr."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image import relora_materialization as material
from moss_image_relora_materialization_test import source,ROLES
from moss_image_control_training_test import dataset,train


def owner(root,folder,role,algorithm,*,resume=None,initial=None,optimizer='adamw',options=None,decompose=False):
    from core.training.lora_trainer import LoRATrainer
    dit,bridge,text=ROLES[role]
    config=dict(seed=17,train_adapter=bridge,full_finetune_dequantize_int8_base=True,use_ema=True,
        ema_decay=.9,ema_update_every=1,gradient_checkpointing=True,cfg_uncond_drop_rate=0.,optimizer=optimizer,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    if initial:config['moss_adapter_initialization_path']=str(initial)
    return LoRATrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',train_unet=dit,train_text_encoder=text,
        lora_rank=2,lora_alpha=3,lora_dtype='fp32',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        adapter_algorithm=algorithm,weight_decompose=decompose,adapter_config=options or {},resume_from_checkpoint=resume,train_config=config)


def cold(root,trainer,path,*,dtype=torch.float32):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import component,make_session
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_materialized_lora_test import predict
    parts=load_components(root/'base',torch_dtype=dtype)
    initial={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *a:None)
    try:
        load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for left,right in zip(predict(trainer.transformer,trainer.text_encoder,trainer.tokenizer),predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])):
            torch.testing.assert_close(left,right,atol=1e-5,rtol=1e-5)
    finally:session.release()
    for name,state in initial.items():
        for key,value in state.items():assert value.dtype==parts[name].state_dict()[key].dtype and torch.equal(value,parts[name].state_dict()[key]),key


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('role',list(ROLES))
@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
def test_additive_materialized_owned_update_exact_pending_resume_and_original_generation(tmp_path,algorithm,role,parent,optimizer):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.moss_image.lora import iter_targets
    from core.models.moss_image.text_adapters import targets
    from core.models.moss_image.loader import load_components
    from moss_image_schedule_free_test import same
    from core.models.moss_image.relora import file_digest
    source(tmp_path,parent=parent)
    paths=[p for area in ('base','shared') for p in (tmp_path/area).rglob('*') if p.is_file()]
    hashes={str(p):file_digest(p) for p in paths}
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32);dit,bridge,text=ROLES[role]
    wanted={path for path,_,_,layer in iter_targets(parts['transformer']) if isinstance(layer,ConvRotInt8Linear) and (bridge if path.startswith('text_embedder.') else dit)}
    if text:wanted.update(path for path,_,_,layer in targets(parts['text_encoder']) if isinstance(layer,ConvRotInt8Linear))
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',role,algorithm,optimizer=optimizer)
    record=baseline._moss_relora_materialization
    assert record['format']==material.ADDITIVE_FORMAT and set(record['targets'])==wanted and wanted
    trainable={name:{key for key,p in getattr(baseline,name).named_parameters() if p.requires_grad} for name in ('transformer','text_encoder')}
    frozen={name:{key:value.clone() for key,value in getattr(baseline,name).state_dict().items() if key not in trainable[name]} for name in trainable}
    before=deepcopy(baseline.adapter.export_state_dict(baseline.lora_layers));data=dataset(tmp_path)
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        optimizer_type=optimizer,text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    train(baseline,data,**recipe)
    after=baseline.adapter.export_state_dict(baseline.lora_layers)
    assert any(not torch.equal(value,after[key]) for key,value in before.items())
    for name,state in frozen.items():
        for key,value in state.items():assert torch.equal(value,getattr(baseline,name).state_dict()[key]),key
    path=next(baseline.output_dir.glob('run_step_000006.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert material.read_record(metadata)==record and metadata['moss_relora_export']=='additive_fp32_v2' and metadata['moss_relora_merges']=='0'
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for p in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(p,folder/p.name)
    resumed=owner(tmp_path,folder,role,algorithm,resume='latest',optimizer=optimizer);train(resumed,data,'latest',**recipe)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():assert torch.equal(value,getattr(resumed,name).state_dict()[key]),key
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict());same(baseline.ema_shadow,resumed.ema_shadow)
    cold(tmp_path,baseline,path)
    assert hashes=={str(p):file_digest(p) for p in paths}


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('role',['bridge','text','joint'])
def test_additive_materialized_public_create_edit_params_yaml(tmp_path,monkeypatch,algorithm,role):
    import moss_image_training_public_test as public
    source(tmp_path);monkeypatch.setattr(public,'saved_components',lambda root:None)
    dit,bridge,text=ROLES[role]
    public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',algorithm=algorithm,
        extra_training_options=dict(train_unet=dit,train_adapter=bridge,train_text_encoder=text,
            full_finetune_dequantize_int8_base=True,weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False))


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('parent',[False,True])
def test_additive_materialized_initializer_and_seed_free_resume(tmp_path,algorithm,parent):
    from moss_image_schedule_free_test import same
    source(tmp_path,parent=parent);data=dataset(tmp_path)
    seed=owner(tmp_path,tmp_path/'seed','joint',algorithm);train(seed,data,total_steps=2,text_encoding_mode='onthefly_gpu')
    initial=next(seed.output_dir.glob('*step_000002.safetensors'))
    baseline=owner(tmp_path,tmp_path/'baseline'/'run','joint',algorithm,initial=initial)
    assert baseline._loaded_checkpoint_path is None and not hasattr(baseline,'_moss_relora_history')
    same(load_file(str(initial)),baseline.adapter.export_state_dict(baseline.lora_layers))
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,text_encoding_mode='onthefly_gpu')
    train(baseline,data,**recipe);folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for p in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(p,folder/p.name)
    initial.unlink();resumed=owner(tmp_path,folder,'joint',algorithm,resume='latest',initial=initial);train(resumed,data,'latest',**recipe)
    same(baseline.adapter.export_state_dict(baseline.lora_layers),resumed.adapter.export_state_dict(resumed.lora_layers))
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict());same(baseline.ema_shadow,resumed.ema_shadow)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('failure',['legacy','tag','merges','format','decomposed','missing_target'])
def test_additive_version_and_payload_refusals_are_atomic(tmp_path,algorithm,failure):
    from core.adapters import AdapterIncompatible
    from core.adapters.composite import count_adapter_wrapper_roots
    from core.adapters.spec import METADATA_WEIGHT_DECOMPOSE
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component,declared_paths,flatten_to_key
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run','joint',algorithm)
    path=tmp_path/'artifact.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,0,0,path)
    tensors=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    record=material.read_record(metadata)
    if failure=='legacy':record['format']=material.FORMAT;metadata['moss_relora_export']='cumulative_fp32_v1'
    elif failure=='tag':metadata['moss_relora_export']='cumulative_fp32_v1'
    elif failure=='merges':metadata['moss_relora_merges']='2'
    elif failure=='format':record['format']='unknown'
    elif failure=='missing_target':
        stem=flatten_to_key(record['targets'][0]);tensors={key:value for key,value in tensors.items() if not key.startswith(stem+'.')}
    else:
        name=next(iter(declared_paths(tensors)));stem=flatten_to_key(name)
        target=trainer.text_encoder.get_submodule(name.removeprefix('text_encoder.')) if name.startswith('text_encoder.') else trainer.transformer.get_submodule(name)
        tensors[stem+'.dora_scale']=torch.ones(target.original_module.out_features)
        metadata[METADATA_WEIGHT_DECOMPOSE]='true'
    metadata['moss_relora_materialization']=json.dumps(record);save_file(tensors,str(path),metadata=metadata)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *a:None)
    with pytest.raises(AdapterIncompatible):
        load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    session.release()
    for name,state in before.items():
        assert count_adapter_wrapper_roots(parts[name])==0
        for key,value in state.items():assert torch.equal(value,parts[name].state_dict()[key]),key


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('parent',[False,True])
def test_additive_v2_low_dtype_factors_catalog_and_windows(tmp_path,algorithm,dtype,parent):
    from core.adapters.composite import CompositeAdapterLayer,count_adapter_wrapper_roots
    from core.adapters.spec import FAMILY_NAMES
    from core.extensions.lora_manager import LoRAManager
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component,flatten_to_key
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_materialized_generation_precision_test import run
    source(tmp_path,parent=parent);trainer=owner(tmp_path,tmp_path/'run','joint',algorithm)
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    path=tmp_path/'catalog.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,2,0,path)
    saved=load_file(str(path));manager=LoRAManager(lora_dir=str(tmp_path));manager.seeded_dirs=[]
    entry=next(item for item in manager.get_available_loras(force_rescan=True) if item['name']==path.name)
    assert entry['arch']=='moss_image' and entry['adapter_type']==FAMILY_NAMES[(algorithm,False)] and entry['adapter_state']=='ok'
    parts=load_components(tmp_path/'base',torch_dtype=dtype);before=run(parts)
    state={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *a:None)
    for strength in (1.,-.5,0.):
        try:
            load_session(session,[dict(path=str(path),strength=strength,step_range=[500,1000])],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
            for label in ('transformer','text_encoder'):
                for name,layer in getattr(parts[label],'named_modules')():
                    if isinstance(layer,CompositeAdapterLayer):
                        stem=flatten_to_key(('text_encoder.' if label=='text_encoder' else '')+name)
                        for branch in layer.branches:
                            for key,value in branch.branch_tensors().items():assert value.dtype==saved[stem+'.'+key].dtype and torch.equal(value,saved[stem+'.'+key])
            session.set_step(0,4)
            for left,right in zip(before,run(parts)):assert torch.equal(left,right)
            session.set_step(3,4)
            assert all(torch.isfinite(value).all() for value in run(parts))
        finally:session.release()
        for label,values in state.items():
            assert count_adapter_wrapper_roots(parts[label])==0
            for key,value in values.items():assert torch.equal(value,parts[label].state_dict()[key]),key
        for left,right in zip(before,run(parts)):assert torch.equal(left,right)


@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('decompose',[False,True])
def test_materialized_lokr_explicit_factor_options(tmp_path,parent,decompose):
    source(tmp_path,parent=parent)
    trainer=owner(tmp_path,tmp_path/'run','joint','lokr',options=dict(factor=4,decompose_both=decompose))
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    path=tmp_path/'options.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,2,0,path)
    cold(tmp_path,trainer,path)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_additive_v2_production_operations_and_metadata(tmp_path,monkeypatch,algorithm,operation):
    import moss_image_materialized_generation_precision_test as shared
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run','joint',algorithm)
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    path=tmp_path/'production.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,2,0,path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    monkeypatch.setattr(shared,'trained',lambda *a:(path,metadata))
    shared.test_low_dtype_production_operations_and_context_windows(tmp_path,monkeypatch,'lora',torch.bfloat16,operation)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('failure',['cancel','encode'])
def test_additive_v2_production_failure_restores_frozen_execution(tmp_path,monkeypatch,algorithm,failure):
    import moss_image_materialized_generation_precision_test as shared
    source(tmp_path);trainer=owner(tmp_path,tmp_path/'run','text',algorithm)
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    path=tmp_path/'failure.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,2,0,path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    monkeypatch.setattr(shared,'trained',lambda *a:(path,metadata))
    shared.test_low_dtype_failure_restores_execution_only_targets(tmp_path,monkeypatch,'lora',torch.bfloat16,failure)
