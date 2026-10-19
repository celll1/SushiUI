"""Native frozen structures survive fresh LoRA/ReLoRA initialization and resume."""
from copy import deepcopy
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from moss_image_native_relora_test import native
from moss_image_adapter_initialization_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_native_structural_adapter_test import assert_generation


@pytest.mark.parametrize('profile',['residual','gated','hybrid','gated_hybrid'])
@pytest.mark.parametrize('source_method,target_method',[('relora','lora'),('relora','relora'),('lora','relora')])
def test_frozen_native_weights_initialize_fresh_learning_and_resume(tmp_path,profile,source_method,target_method,*,packed=False):
    spec=native(tmp_path,profile,packed)
    config=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,train_adapter=False,full_finetune_dequantize_int8_base=packed,
        use_ema=True,ema_decay=.9,ema_update_every=1)
    common=dict(text=True,dit=False,options=config)
    old=owner(tmp_path/'base',tmp_path/'old',method=source_method,**common)
    items=dataset(tmp_path)
    train(old,items,total_steps=3,save_every_n_steps=3,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    path=old.output_dir/'old_step_000003.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    if source_method=='relora':
        from core.models.moss_image.relora import resume_path
        assert int(metadata['moss_relora_merges'])>0
        resume_path(path).unlink()
    rank=int(metadata['lora_rank']);expected=load_file(str(path))
    fresh=owner(tmp_path/'base',tmp_path/'fresh'/'run',path=path,method=target_method,rank=rank,**common)
    assert fresh._loaded_checkpoint_path is None and not getattr(fresh,'_moss_relora_history',[])
    for name,layer in fresh.lora_layers.items():
        for key,value in layer.branch_tensors().items():torch.testing.assert_close(value,expected[f'{name}.{key}'],atol=0,rtol=0)
    frozen=deepcopy(fresh.transformer.state_dict())
    recipe=dict(total_steps=4,num_epochs=4,save_every_n_steps=2,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    train(fresh,items,**recipe)
    assert fresh._optimizer_update_step==1
    assert all(torch.equal(value,fresh.transformer.state_dict()[key]) for key,value in frozen.items())
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in fresh.output_dir.glob('run_step_000002*'):shutil.copy2(file,destination/file.name)
    path.unlink()
    resumed=owner(tmp_path/'base',destination,path=path,method=target_method,rank=rank,**common)
    train(resumed,items,resume='latest',**recipe)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(fresh,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=0,rtol=0)
    assert fresh._ema_step_counter==resumed._ema_step_counter
    for key,value in fresh.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=0,rtol=0)
    assert_generation(tmp_path,fresh,fresh.output_dir/'run_step_000004.safetensors')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['residual','gated','hybrid','gated_hybrid'])
@pytest.mark.parametrize('target_method',['lora','relora'])
def test_packed_frozen_native_cumulative_initializer(tmp_path,profile,target_method):
    test_frozen_native_weights_initialize_fresh_learning_and_resume(tmp_path,profile,'relora',target_method,packed=True)