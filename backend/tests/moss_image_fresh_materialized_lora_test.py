"""Fresh ordinary LoRA explicitly decodes owned ConvRot targets on CPU."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from core.models.common.convrot_int8_linear import ConvRotInt8Linear
from core.models.moss_image.relora_materialization import read_record
from core.models.moss_image.relora import file_digest
from moss_image_relora_materialization_test import source,ROLES
from moss_image_materialized_lora_test import owner,predict
from moss_image_control_training_test import dataset,train


@pytest.mark.parametrize('sharded',[False,True])
@pytest.mark.parametrize('role',list(ROLES))
@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_fresh_owned_materialization_update_exact_pending_resume_and_original_generation(tmp_path,role,parent,algorithm,sharded):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import component,make_session,iter_targets
    from core.models.moss_image.text_adapters import component as text_component,targets
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_schedule_free_test import same
    source(tmp_path,parent=parent)
    if sharded:
        from safetensors.torch import load_file,save_file
        path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        state=load_file(str(path));keys=sorted(state);middle=len(keys)//2;mapping={}
        for index,subset in enumerate((keys[:middle],keys[middle:])):
            name=f'part-{index}.safetensors';save_file({key:state[key] for key in subset},str(path.parent/name),metadata=metadata)
            mapping.update({key:name for key in subset})
        path.with_name(path.name+'.index.json').write_text(json.dumps(dict(weight_map=mapping,metadata=metadata)),encoding='utf-8')
        path.unlink()
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    source_paths=[path for path in (tmp_path/'base').rglob('*') if path.is_file()]+[path for path in (tmp_path/'shared').rglob('*') if path.is_file()]
    hashes={str(path):file_digest(path) for path in source_paths}
    dit,bridge,text=ROLES[role]
    wanted={path for path,_,_,module in iter_targets(parts['transformer']) if isinstance(module,ConvRotInt8Linear) and (bridge if path.startswith('text_embedder.') else dit)}
    if text:wanted.update(path for path,_,_,module in targets(parts['text_encoder']) if isinstance(module,ConvRotInt8Linear))
    options=dict(optimizer=algorithm,use_ema=True,ema_decay=.9,ema_update_every=1)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',role,resume=None,rank=2,extra=options)
    assert not hasattr(baseline,'_moss_relora_history') and baseline._loaded_checkpoint_path is None
    record=baseline._moss_relora_materialization;assert set(record['targets'])==wanted and wanted
    for prefix,name in [('', 'transformer'),('text_encoder.','text_encoder')]:
        actual=getattr(baseline,name)
        for path,module in parts[name].named_modules():
            if not isinstance(module,ConvRotInt8Linear):continue
            target=actual.get_submodule(path);target=getattr(target,'original_module',target)
            if prefix+path in wanted:
                assert isinstance(target,torch.nn.Linear) and target.weight.dtype==torch.float32 and not target.weight.requires_grad
            else:
                assert isinstance(target,ConvRotInt8Linear)
                for key,value in module.state_dict().items():assert value.dtype==target.state_dict()[key].dtype and torch.equal(value,target.state_dict()[key]),path+'.'+key
    trainable={name:{key for key,p in getattr(baseline,name).named_parameters() if p.requires_grad} for name in ('transformer','text_encoder')}
    frozen={name:{key:value.clone() for key,value in getattr(baseline,name).state_dict().items() if key not in trainable[name]} for name in trainable}
    factors=deepcopy(baseline.adapter.export_state_dict(baseline.lora_layers))
    data=dataset(tmp_path);recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        optimizer_type=algorithm,text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    train(baseline,data,**recipe)
    changed=baseline.adapter.export_state_dict(baseline.lora_layers)
    assert any(not torch.equal(value,changed[key]) for key,value in factors.items())
    for name,state in frozen.items():
        for key,value in state.items():assert torch.equal(value,getattr(baseline,name).state_dict()[key]),key
    checkpoint=next(baseline.output_dir.glob('run_step_000006.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert read_record(metadata)==record and metadata['moss_relora_merges']=='0'
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(path,folder/path.name)
    resumed=owner(tmp_path,folder,role,rank=2,extra=options);train(resumed,data,'latest',**recipe)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():assert torch.equal(value,getattr(resumed,name).state_dict()[key]),key
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict());same(baseline.ema_shadow,resumed.ema_shadow)
    initial={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    native=predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])
    session=make_session(lambda value:value,lambda *a:None)
    try:
        load_session(session,[dict(path=str(checkpoint))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        expected=predict(baseline.transformer,baseline.text_encoder,baseline.tokenizer)
        actual=predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])
        for left,right in zip(expected,actual):torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-5)
        assert not torch.equal(actual[1],native[1])
    finally:session.release()
    for name,state in initial.items():
        for key,value in state.items():assert torch.equal(value,parts[name].state_dict()[key]),key
    for left,right in zip(native,predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'])):assert torch.equal(left,right)
    assert hashes=={str(path):file_digest(path) for path in source_paths}


@pytest.mark.parametrize('role',list(ROLES))
def test_fresh_materialized_public_create_edit_params_yaml(tmp_path,monkeypatch,role):
    import moss_image_training_public_test as public
    source(tmp_path);monkeypatch.setattr(public,'saved_components',lambda root:None)
    dit,bridge,text=ROLES[role]
    public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',extra_training_options=dict(
        train_unet=dit,train_adapter=bridge,train_text_encoder=text,full_finetune_dequantize_int8_base=True,
        weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False))


@pytest.mark.parametrize('changes',[
    dict(weight_dtype='bf16'),dict(training_dtype='bf16'),dict(lora_dtype='bf16'),dict(mixed_precision=True),
    dict(adapter_algorithm='loha'),dict(adapter_algorithm='lokr'),dict(weight_decompose=True)])
def test_fresh_materialized_invalid_public_precision_and_direct_family_refuse_before_load(tmp_path,monkeypatch,changes):
    from core.models.moss_image import loader
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    source(tmp_path)
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:pytest.fail('loaded before materialization refusal'))
    config=dict(base_model_path=str(tmp_path/'base'),training_method='lora',full_finetune_dequantize_int8_base=True,
        weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False)
    config.update(changes)
    with pytest.raises(ValidationError,match='FP32|ordinary LoRA|floating base'):TrainingRunCreateRequest(**config)
    if changes.get('mixed_precision'):return
    from core.training.lora_trainer import LoRATrainer
    options=dict(weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False)
    options.update(changes)
    with pytest.raises(ValueError,match='FP32|ordinary LoRA|floating base'):
        LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'refused'),device='cpu',
            train_config=dict(full_finetune_dequantize_int8_base=True),**options)


def test_plain_initializer_cannot_silently_change_base_execution(tmp_path,monkeypatch):
    from core.models.moss_image import relora_materialization
    source(tmp_path);plain=owner(tmp_path,tmp_path/'plain'/'run','dit_bridge',optin=False,resume=None,rank=2)
    train(plain,dataset(tmp_path),total_steps=1)
    path=next(plain.output_dir.glob('run_step_000001.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:assert read_record(handle.metadata()) is None
    monkeypatch.setattr(relora_materialization,'materialize_owned',lambda *a,**k:pytest.fail('materialized a plain initializer'))
    with pytest.raises(ValueError,match='saved declaration'):
        owner(tmp_path,tmp_path/'refused','dit_bridge',path=path,resume=None,rank=2)


def test_direct_fp32_mixed_flag_uses_shared_normalization(tmp_path):
    from core.training.lora_trainer import LoRATrainer
    source(tmp_path)
    trainer=LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=True,
        train_config=dict(full_finetune_dequantize_int8_base=True,seed=17),lora_rank=2,lora_alpha=2)
    assert trainer.mixed_precision is False and trainer._moss_relora_materialization['targets']
    train(trainer,dataset(tmp_path),total_steps=1)
    with safe_open(str(next(trainer.output_dir.glob('run_step_000001.safetensors'))),framework='pt',device='cpu') as handle:
        assert read_record(handle.metadata())==trainer._moss_relora_materialization


def test_fresh_optin_without_quantized_execution_refuses_before_training(tmp_path):
    from moss_image_loader_test import saved_components
    saved_components(tmp_path)
    paths=list((tmp_path/'base').rglob('*.safetensors'))+list((tmp_path/'shared').rglob('*.safetensors'))
    before={str(path):file_digest(path) for path in paths}
    with pytest.raises(ValueError,match='requires packed targets or a decoded execution scope'):
        owner(tmp_path,tmp_path/'refused','dit_bridge',resume=None,rank=2)
    assert before=={str(path):file_digest(path) for path in paths}
