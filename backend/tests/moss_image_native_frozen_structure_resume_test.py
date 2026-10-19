"""Frozen native ReLoRA continuation refuses changed ownership and missing state."""
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from moss_image_native_relora_test import native
from moss_image_relora_accumulation_test import owner
from moss_image_control_training_test import dataset,train


@pytest.mark.parametrize('damage',['ownership','gates','hybrid','frozen_base','residual_base'])
def test_frozen_native_resume_refuses_incompatible_state(tmp_path,damage):
    profile='residual' if damage=='residual_base' else 'hybrid' if damage=='hybrid' else 'gated'
    role='text' if damage=='residual_base' else 'bridge'
    spec=native(tmp_path,profile)
    config=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    actual=owner(tmp_path,tmp_path/'actual'/'run',role,gas=3,extra=config)
    train(actual,dataset(tmp_path),total_steps=4,num_epochs=4,save_every_n_steps=4,
        gradient_accumulation_steps=3,multi_noise_timesteps=2,base_resolutions=[64],
        text_encoding_mode='onthefly_gpu' if role=='text' else 'swap_onthefly')
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in actual.output_dir.glob('run_step_000004*'):shutil.copy2(file,destination/file.name)
    if damage in ('gates','hybrid'):
        file=destination/'run_step_000004.safetensors'
        with safe_open(str(file),framework='pt',device='cpu') as handle:
            metadata=handle.metadata();tensors={key:handle.get_tensor(key) for key in handle.keys()}
        prefix='moss_unet_gates.' if damage=='gates' else 'rewiring_modules.'
        assert any(key.startswith(prefix) for key in tensors)
        save_file({key:value for key,value in tensors.items() if not key.startswith(prefix)},str(file),metadata=metadata)
    elif damage in ('frozen_base','residual_base'):
        file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(file),framework='pt',device='cpu') as handle:
            metadata=handle.metadata();tensors={key:handle.get_tensor(key) for key in handle.keys()}
        key=next(key for key in tensors if key.startswith('layers.') and key.endswith('.weight'))
        tensors[key]=tensors[key]+.01
        save_file(tensors,str(file),metadata=metadata)
    elif damage=='ownership':role='caption_text'
    with pytest.raises(ValueError):owner(tmp_path,destination,role,gas=3,resume='latest',extra=config)
    assert not torch.cuda.is_initialized()
