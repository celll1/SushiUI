"""Frozen native structural payloads survive caption/Qwen-only ReLoRA."""
from copy import deepcopy
import shutil
import pytest
import torch
from core.adapters.full_module import FullModulePayload
from moss_image_native_relora_test import native
from moss_image_relora_accumulation_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_native_structural_adapter_test import assert_generation


@pytest.mark.parametrize('profile',['residual','gated','hybrid','gated_hybrid'])
@pytest.mark.parametrize('role',['bridge','caption_text','text'])
def test_frozen_native_structure_updates_only_caption_or_qwen_and_resumes(tmp_path,profile,role,*,packed=False,automatic_seed=False):
    spec=native(tmp_path,profile,packed)
    config=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,full_finetune_dequantize_int8_base=packed,use_ema=True,ema_decay=.9,ema_update_every=1)
    if automatic_seed:
        from api.param_defaults import TRAINING_DEFAULTS
        config['seed']=TRAINING_DEFAULTS['seed']
    actual=owner(tmp_path,tmp_path/'actual'/'run',role,gas=3,extra=config)
    payloads={key:value for key,value in actual.lora_layers.items() if isinstance(value,FullModulePayload)}
    assert bool(payloads)==(profile!='residual') and actual.adapter.carries_native_structure
    fixed={key:deepcopy(value.branch_tensors()) for key,value in payloads.items()}
    frozen={key:value.detach().clone() for key,value in actual.transformer.state_dict().items() if not key.startswith('text_embedder.')}
    assert all(not p.requires_grad for value in payloads.values() for p in value.parameters())
    groups=actual.setup_trainable_parameters()
    assert groups and all(group['component']!='unet' for group in groups)
    mode='onthefly_gpu' if actual.train_text_encoder else 'swap_onthefly'
    items=dataset(tmp_path);options=dict(total_steps=10,num_epochs=9,save_every_n_steps=4,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode=mode)
    train(actual,items,**options)
    assert actual._moss_relora_history
    for name,value in payloads.items():
        assert all(torch.equal(tensor,value.branch_tensors()[key]) for key,tensor in fixed[name].items())
        assert all(p.grad is None and p not in actual.optimizer.state for p in value.parameters())
        assert all(not any(p is owned for group in actual.optimizer.param_groups for owned in group['params']) for p in value.parameters())
    assert all(torch.equal(value,actual.transformer.state_dict()[key]) for key,value in frozen.items())
    assert all(not set(payloads).intersection(cycle) for cycle in actual._moss_relora_history)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in actual.output_dir.glob('run_step_000004*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,role,gas=3,resume='latest',extra=config)
    train(resumed,items,resume='latest',**options)
    assert resumed._optimizer_update_step==actual._optimizer_update_step and resumed.merge_count==actual.merge_count
    for name in ('transformer','text_encoder'):
        for key,value in getattr(actual,name).state_dict().items():torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=0,rtol=0)
    expected=actual.optimizer.state_dict()['state'];restored=resumed.optimizer.state_dict()['state']
    assert expected.keys()==restored.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,restored[index][key],atol=0,rtol=0)
            else:assert value==restored[index][key]
    assert actual._ema_step_counter==resumed._ema_step_counter
    for key,value in actual.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=0,rtol=0)
    assert_generation(tmp_path,actual,actual.output_dir/'run_step_000010.safetensors')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile,role',[
    ('residual','text'),('gated','bridge'),('hybrid','text'),
    ('hybrid','caption_text'),('gated_hybrid','bridge'),('gated_hybrid','caption_text')])
def test_packed_source_frozen_structure_continues_and_generates(tmp_path,profile,role):
    test_frozen_native_structure_updates_only_caption_or_qwen_and_resumes(tmp_path,profile,role,packed=True)


@pytest.mark.parametrize('profile,role',[('hybrid','text'),('gated_hybrid','caption_text')])
def test_automatic_seed_frozen_structure_continuation(tmp_path,profile,role):
    test_frozen_native_structure_updates_only_caption_or_qwen_and_resumes(tmp_path,profile,role,automatic_seed=True)
