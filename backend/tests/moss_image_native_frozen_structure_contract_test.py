"""Public transport and generation boundaries for frozen native MOSS structures."""
from copy import deepcopy
import pytest
import torch
from moss_image_native_relora_test import native
from moss_image_relora_accumulation_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_native_structural_adapter_test import assert_generation,predict


@pytest.mark.parametrize('profile,role',[
    ('residual','text'),('gated','bridge'),('hybrid','text'),('gated_hybrid','caption_text')])
def test_public_frozen_structure_transport_learning_and_generation(tmp_path,monkeypatch,profile,role):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    spec=native(tmp_path,profile)
    text=role in ('text','caption_text');bridge=role in ('bridge','caption_text')
    mode='onthefly_gpu' if text else 'swap_onthefly'
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'relora',
        model_path_override=str(tmp_path/'base'),return_config=True,extra_training_options=dict(
            dit_rewiring_mode='configure',dit_rewiring_spec=spec,train_unet=False,train_adapter=bridge,
            train_text_encoder=text,seed=17,weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',
            mixed_precision=False,lora_rank=2,lora_alpha=3,gradient_checkpointing=True,
            gradient_accumulation_steps=3,multi_noise_timesteps=2,relora_merge_every=2,restart_warmup_steps=1,
            text_encoding_mode=mode,latent_encoding_mode='swap_onthefly'))
    actual=owner(tmp_path,tmp_path/'public',role,gas=3,extra=config)
    assert not actual.train_unet and actual.train_text_encoder==text
    assert actual.config['train_adapter']==bridge
    assert actual.relora_merge_every==process['network']['relora']['merge_every']==2
    assert actual.restart_warmup_steps==process['network']['relora']['restart_warmup_steps']==1
    train(actual,dataset(tmp_path),total_steps=6,num_epochs=6,save_every_n_steps=6,
        gradient_accumulation_steps=3,multi_noise_timesteps=2,base_resolutions=[64],text_encoding_mode=mode)
    assert actual._optimizer_update_step==2 and actual._moss_relora_history
    assert_generation(tmp_path,actual,actual.output_dir/'public_step_000006.safetensors')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['residual','gated','hybrid','gated_hybrid'])
def test_native_structure_requires_unet_application_and_failure_is_reversible(tmp_path,profile):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    spec=native(tmp_path,profile)
    actual=owner(tmp_path,tmp_path/'run','text',gas=1,
        extra=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec))
    train(actual,dataset(tmp_path),total_steps=1,save_every_n_steps=1,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    path=actual.output_dir/'run_step_000001.safetensors'
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    pointers={name:{key:value.data_ptr() for key,value in parts[name].state_dict().items()} for name in before}
    bare=predict(parts)
    session=make_session(lambda value:value,lambda *args:None)
    try:
        with pytest.raises(ValueError,match='require U-Net application'):
            load_session(session,[dict(path=str(path),strength=1.,apply_to_unet=False)],
                parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    finally:session.release()
    assert getattr(parts['transformer'],'_residual_unet_spec',None) is None
    for name,values in before.items():
        assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in values.items())
        assert all(parts[name].state_dict()[key].data_ptr()==value for key,value in pointers[name].items())
    for value,wanted in zip(predict(parts),bare):torch.testing.assert_close(value,wanted,atol=0,rtol=0)
    assert_generation(tmp_path,actual,path)
    assert not torch.cuda.is_initialized()
