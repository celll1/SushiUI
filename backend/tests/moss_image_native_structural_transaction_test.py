"""Native structural adapter failures restore DiT/Qwen and permit a later load."""
from copy import deepcopy
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image.loader import load_components
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.text_adapters import component as text_component
from core.models.moss_image.topology_adapter import load_session
from moss_image_native_structural_adapter_test import native_source,owner,predict
from moss_image_control_training_test import train
from moss_image_unet_partition_test import data


@pytest.mark.parametrize('profile',['gated','hybrid'])
@pytest.mark.parametrize('failure',['missing','shape','strength','duplicate','install','cancel','missing_text'])
def test_native_structure_refusal_and_late_failure_leave_originals(tmp_path,monkeypatch,profile,failure):
    spec=native_source(tmp_path,profile)
    old=owner(tmp_path,tmp_path/'old',spec,text=True)
    items=data(tmp_path);train(old,items,total_steps=1,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    seed=old.output_dir/'old_step_000001.safetensors'
    fresh=owner(tmp_path,tmp_path/'run',spec,path=seed)
    train(fresh,items,total_steps=1,base_resolutions=[64],text_encoding_mode='pre_encoded_cache')
    valid=fresh.output_dir/'run_step_000001.safetensors';path=valid
    if failure in ('missing','shape'):
        with safe_open(str(valid),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        tensors=load_file(str(valid));prefix='moss_unet_gates.' if profile=='gated' else 'rewiring_modules.'
        keys=[key for key in tensors if key.startswith(prefix)];assert keys
        if failure=='missing':tensors={key:value for key,value in tensors.items() if key not in keys}
        else:tensors[keys[0]]=torch.zeros(tensors[keys[0]].numel()+1)
        path=tmp_path/'invalid.safetensors';save_file(tensors,str(path),metadata=metadata)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    pointers={name:{key:value.data_ptr() for key,value in parts[name].state_dict().items()} for name in before}
    bare=predict(parts);session=make_session(lambda value:value,lambda *args:None)
    configs=[dict(path=str(path),strength=.5 if failure=='strength' else 1.)]
    if failure=='duplicate':configs*=2
    extras=[] if failure=='missing_text' else [text_component(parts['text_encoder'])]
    with monkeypatch.context() as context:
        if failure in ('install','cancel'):
            from core.models.moss_image.partition_global import GenerationTransaction
            def fail(*args):
                assert getattr(parts['transformer'],'_residual_unet_spec',None)==spec
                if failure=='cancel':raise InterruptedError('cancelled after topology installation')
                raise RuntimeError('failed after topology installation')
            context.setattr(GenerationTransaction,'install',fail)
        expected=InterruptedError if failure=='cancel' else RuntimeError if failure=='install' else ValueError
        with pytest.raises(expected):
            load_session(session,configs,parts['transformer'],component(parts['transformer']),extras)
    for name,values in before.items():
        assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in values.items())
        assert set(parts[name].state_dict())==set(values)
        assert all(parts[name].state_dict()[key].data_ptr()==value for key,value in pointers[name].items())
    assert getattr(parts['transformer'],'_residual_unet_spec',None) is None
    for value,wanted in zip(predict(parts),bare):torch.testing.assert_close(value,wanted,atol=0,rtol=0)
    load_session(session,[dict(path=str(valid),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    assert getattr(parts['transformer'],'_residual_unet_spec',None)==spec
    session.release()
    for value,wanted in zip(predict(parts),bare):torch.testing.assert_close(value,wanted,atol=0,rtol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile,packed,algorithm,decompose,dtype,factor_dtype',[
    ('gated',False,'lora',True,'fp32','fp32'),('hybrid',True,'lokr',False,'bf16','bf16')])
def test_public_native_structure_initializer_enters_learning(tmp_path,monkeypatch,profile,packed,algorithm,decompose,dtype,factor_dtype):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_native_structural_adapter_test import assert_generation
    spec=native_source(tmp_path,profile,packed)
    old=owner(tmp_path,tmp_path/'old',spec,text=True,algorithm=algorithm,decompose=decompose)
    items=data(tmp_path);train(old,items,total_steps=1,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    path=old.output_dir/'old_step_000001.safetensors'
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'lora',
        model_path_override=str(tmp_path/'base'),return_config=True,algorithm=algorithm,decompose=decompose,
        extra_training_options=dict(moss_adapter_initialization_path=str(path),dit_rewiring_mode='configure',
            dit_rewiring_spec=spec,weight_dtype=dtype,training_dtype=dtype,lora_dtype=factor_dtype,
            lora_rank=2,lora_alpha=2,mixed_precision=False,train_text_encoder=False,
            text_encoding_mode='pre_encoded_cache'))
    assert config['dit_rewiring_mode']=='configure' and config['dit_rewiring_spec']==spec
    assert process['dtype']['weight']==process['dtype']['training']==dtype
    assert process['network']['lora_dtype']==factor_dtype
    fresh=owner(tmp_path,tmp_path/'public',spec,path=path,algorithm=algorithm,decompose=decompose,
        dtype=dtype,factor_dtype=factor_dtype,options=config)
    frozen=deepcopy(fresh.text_encoder.state_dict())
    train(fresh,items,total_steps=1,base_resolutions=[64],text_encoding_mode='pre_encoded_cache')
    assert fresh._optimizer_update_step==1
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in frozen.items())
    assert_generation(tmp_path,fresh,fresh.output_dir/'public_step_000001.safetensors')
