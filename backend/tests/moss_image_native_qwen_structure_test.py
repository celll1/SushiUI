"""Qwen-only ordinary adapters retain fixed native MOSS structures."""
from copy import deepcopy
import shutil
import pytest
import torch
from core.adapters.full_module import FullModulePayload
from moss_image_native_relora_test import native
from moss_image_adapter_initialization_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_native_structural_adapter_test import assert_generation


def probe(root,profile,algorithm,decompose,*,packed=False,dtype='fp32'):
    spec=native(root,profile,packed)
    config=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,train_adapter=False,
        use_ema=True,ema_decay=.9,ema_update_every=1)
    kwargs=dict(algorithm=algorithm,decompose=decompose,text=True,dit=False,dtype=dtype,options=config)
    actual=owner(root/'base',root/'actual'/'run',**kwargs)
    payloads={name:layer for name,layer in actual.lora_layers.items() if isinstance(layer,FullModulePayload)}
    assert bool(payloads)==(profile!='residual')
    frozen=deepcopy(actual.transformer.state_dict())
    assert all(not p.requires_grad for p in actual.transformer.parameters())
    groups=actual.setup_trainable_parameters()
    assert groups and all(group['component']=='text_encoder' for group in groups)
    options=dict(total_steps=4,num_epochs=4,save_every_n_steps=2,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    items=dataset(root);train(actual,items,**options)
    assert actual._optimizer_update_step==1
    assert all(torch.equal(value,actual.transformer.state_dict()[key]) for key,value in frozen.items())
    assert all(p.grad is None and p not in actual.optimizer.state for layer in payloads.values() for p in layer.parameters())
    destination=root/'resumed'/'run';destination.mkdir(parents=True)
    for file in actual.output_dir.glob('run_step_000002*'):shutil.copy2(file,destination/file.name)
    resumed=owner(root/'base',destination,**kwargs)
    train(resumed,items,resume='latest',**options)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(actual,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=0,rtol=0)
    for key,value in actual.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=0,rtol=0)
    assert actual._ema_step_counter==resumed._ema_step_counter
    expected=actual.optimizer.state_dict()['state'];restored=resumed.optimizer.state_dict()['state']
    assert expected.keys()==restored.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,restored[index][key],atol=0,rtol=0)
            else:assert value==restored[index][key]
    assert_generation(root,actual,actual.output_dir/'run_step_000004.safetensors')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['residual','gated','hybrid','gated_hybrid'])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_qwen_only_native_structure_algebras(tmp_path,profile,algorithm,decompose):
    probe(tmp_path,profile,algorithm,decompose)


@pytest.mark.parametrize('profile,algorithm,dtype,packed',[
    ('gated','lora','fp32',True),('hybrid','loha','fp32',True),('gated_hybrid','lokr','fp32',True),
    ('residual','lora','fp32',True),('gated','lora','bf16',False),('hybrid','loha','bf16',False),
    ('gated_hybrid','lokr','bf16',False),('hybrid','lora','bf16',False)])
def test_qwen_only_native_structure_precision_and_packed(tmp_path,profile,algorithm,dtype,packed):
    probe(tmp_path,profile,algorithm,False,packed=packed,dtype=dtype)
