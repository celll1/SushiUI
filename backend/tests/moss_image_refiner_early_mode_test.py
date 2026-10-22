"""Early H2D/depth admission must see omitted source refiner modes."""
from types import SimpleNamespace
from copy import deepcopy
import pytest
import torch
from moss_image_packed_refiner_test import owner,packed
from moss_image_frozen_caption_relora_test import source
from moss_image_frozen_swap_integration_test import cpu_setup
from moss_image_control_training_test import train
from moss_image_unet_partition_test import data
from moss_image_native_io_training_test import compare_state


def asset(tmp_path):
    source(tmp_path,'native',packed=True);initial=owner(tmp_path,tmp_path/'initial'/'run',qwen=False)
    return initial.adapter.write_checkpoint(0,0,tmp_path/'equipped.safetensors')


def options(path):
    return dict(model_path=str(path),training_method='full_finetune',train_unet=True,latent_refiner='inherit',bundle_vae=True,
        latent_refiner_training_mode='joint',_local_refiner_mode_explicit=False,blocks_to_swap=3,block_swap_h2d_only=True)


def test_early_scope_preload_and_explicit_override(tmp_path):
    from core.models.moss_image.partition_offload import frozen_refiner_scope,depth_streaming,preload_conventional_swap
    from core.training.full_parameter_trainer import FullParameterTrainer
    path=asset(tmp_path);config=options(path);before=deepcopy(config)
    assert frozen_refiner_scope(config,'full_finetune') and depth_streaming(config,'full_finetune')
    assert config==before
    shell=object.__new__(FullParameterTrainer);shell.model_path=str(path);shell.config=config;shell.blocks_to_swap=3;shell.num_optimizer_groups=0
    assert preload_conventional_swap(shell)
    assert not frozen_refiner_scope(dict(config,_local_refiner_mode_explicit=True),'full_finetune')


@pytest.mark.parametrize('qwen',[False,True])
def test_folded_depth_constructor_and_training_inherit_the_same_mode(tmp_path,monkeypatch,qwen):
    cpu_setup(monkeypatch);path=asset(tmp_path)
    common=dict(latent_refiner='inherit',latent_refiner_width=0,blockskip_enable=True,blockskip_front=1,blockskip_back=1)
    args=dict(total_steps=4,save_every_n_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[64],optimizer_type='adamw',text_encoding_mode='onthefly_gpu' if qwen else 'swap_onthefly')
    items=data(tmp_path)
    explicit=owner(tmp_path,tmp_path/'explicit'/'run',qwen=qwen,blocks=3,model_path=path,extra=common);train(explicit,items,**args)
    target=owner(tmp_path,tmp_path/'implicit'/'run',qwen=qwen,blocks=3,model_path=path,
        extra=dict(common,latent_refiner_training_mode='joint',_local_refiner_mode_explicit=False))
    conductor=target.layer_offload_conductor;initial=packed(target.transformer);assert initial
    train(target,items,**args)
    compare_state(initial,packed(target.transformer))
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(explicit,key).state_dict(),getattr(target,key).state_dict())
    compare_state(explicit.optimizer.state_dict()['state'],target.optimizer.state_dict()['state'])
    compare_state(explicit.ema_shadow,target.ema_shadow)
    assert not conductor.engine.active and not torch.cuda.is_initialized()
