"""Actual REPA sidecar and pending continuation with native U-Net stochastic depth."""
from copy import deepcopy
import shutil
import pytest
import torch
from moss_image_unet_stochastic_test import OPTIONS


@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
@pytest.mark.parametrize('method',['full','lora','relora'])
def test_stochastic_unet_repa_projector_and_optimizer_continue(tmp_path,monkeypatch,profile,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from safetensors.torch import load_file
    stub_teacher(monkeypatch);source(tmp_path,profile);items=data(tmp_path)
    config={**OPTIONS,**REPA,'repa_align_depth':2,'gradient_accumulation_steps':3}
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[128] if profile.startswith('parent') else [64])
    train(baseline,items,**args)
    assert baseline._moss_partition_last_receipt['repa_grid'] and len(baseline._moss_partition_last_receipt['depth_regions'])==2
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,method,extra=config,resume='latest');train(resumed,items,'latest',**args)
    for key,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    left=baseline.optimizer.state_dict()['state'];right=resumed.optimizer.state_dict()['state'];assert left.keys()==right.keys()
    for slot,entry in left.items():
        for key,value in entry.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,right[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==right[slot][key]
    left=load_file(str(baseline.output_dir/'run_step_000004.repa.safetensors'))
    right=load_file(str(folder/'run_step_000004.repa.safetensors'))
    for key,value in left.items():torch.testing.assert_close(value,right[key],atol=1e-6,rtol=1e-6,msg=key)
