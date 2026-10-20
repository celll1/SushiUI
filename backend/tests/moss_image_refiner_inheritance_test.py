"""Saved refiner mode and unchanged explicit Parent declarations resolve before ownership."""
from copy import deepcopy
import hashlib
import pytest
import torch
from moss_image_packed_refiner_test import owner,packed
from moss_image_frozen_caption_relora_test import source
from moss_image_frozen_swap_integration_test import cpu_setup
from moss_image_native_io_training_test import compare_state


@pytest.mark.parametrize('profile',['parent','parent_hybrid'])
@pytest.mark.parametrize('blocks',[0,3])
def test_explicit_unchanged_parent_keeps_packed_dit_when_qwen_materializes(tmp_path,monkeypatch,profile,blocks):
    from core.models.moss_image.training_options import artifact_topology
    cpu_setup(monkeypatch);source(tmp_path,profile,packed=True)
    spec=artifact_topology(tmp_path/'base')
    target=owner(tmp_path,tmp_path/'run',qwen=True,blocks=blocks,extra=dict(dit_rewiring_mode='inherit',dit_rewiring_spec=spec))
    assert packed(target.transformer)
    assert target.transformer._residual_unet_spec==spec
    assert all(not p.requires_grad for n,p in target.transformer.named_parameters() if not n.startswith('latent_detail_refiner.'))
    if blocks:target.layer_offload_conductor.cleanup()
    assert not torch.cuda.is_initialized()


def equipped(tmp_path):
    source(tmp_path,'parent',packed=True)
    initial=owner(tmp_path,tmp_path/'initial'/'run',qwen=False)
    return initial.adapter.write_checkpoint(0,0,tmp_path/'equipped.safetensors')


@pytest.mark.parametrize('blocks',[0,3])
def test_saved_refiner_only_mode_resolves_before_materialization_and_swap(tmp_path,monkeypatch,blocks):
    cpu_setup(monkeypatch);artifact=equipped(tmp_path)
    target=owner(tmp_path,tmp_path/'inherited'/'run',qwen=False,blocks=blocks,model_path=artifact,
        extra=dict(latent_refiner='inherit',latent_refiner_width=0,latent_refiner_training_mode='joint',_local_refiner_mode_explicit=False))
    assert target.config['latent_refiner_training_mode']=='refiner_only'
    assert target.config['_local_refiner_mode_explicit'] is False
    assert target.transformer.local_refiner_training_mode=='refiner_only' and packed(target.transformer)
    if blocks:target.layer_offload_conductor.cleanup()
    assert not torch.cuda.is_initialized()


def test_header_only_inheritance_and_explicit_override(tmp_path,monkeypatch):
    from core.models.moss_image.training_options import preflight_training
    import core.models.moss_image.loader as loader
    artifact=equipped(tmp_path);digest=hashlib.sha256(artifact.read_bytes()).hexdigest()
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:pytest.fail('Preflight loaded tensor components'))
    config=dict(model_path=str(artifact),latent_refiner='inherit',bundle_vae=True,train_unet=True,train_text_encoder=False,
        blocks_to_swap=1,block_swap_h2d_only=True,gradient_checkpointing=True,latent_refiner_training_mode='joint',_local_refiner_mode_explicit=False)
    preflight_training(config,method='full_finetune')
    assert config['latent_refiner_training_mode']=='refiner_only'
    for mode in ('joint','base_only'):
        explicit=dict(config,latent_refiner_training_mode=mode,_local_refiner_mode_explicit=True)
        with pytest.raises(ValueError):preflight_training(explicit,method='full_finetune')
        assert explicit['latent_refiner_training_mode']==mode
    assert digest==hashlib.sha256(artifact.read_bytes()).hexdigest()
