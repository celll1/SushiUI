"""Inherited packed refiner mode survives public preflight and real continuation."""
from copy import deepcopy
import hashlib,shutil
import pytest
import torch
from moss_image_packed_refiner_test import owner,packed
from moss_image_frozen_caption_relora_test import source
from moss_image_frozen_swap_integration_test import cpu_setup
from moss_image_native_io_training_test import compare_state
from moss_image_control_training_test import train
from moss_image_unet_partition_test import data


@pytest.mark.parametrize('profile',['parent','parent_hybrid'])
@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
@pytest.mark.parametrize('qwen',[False,True])
@pytest.mark.parametrize('blocks',[0,3])
def test_inherited_parent_modes_train_and_resume_without_expanding_frozen_dit(tmp_path,monkeypatch,profile,algorithm,qwen,blocks):
    from core.models.moss_image.training_options import artifact_topology
    from core.training.checkpoint_runtime import RUNTIME_KEY
    cpu_setup(monkeypatch);torch.manual_seed(177);source(tmp_path,profile,packed=True)
    initial=owner(tmp_path,tmp_path/'initial'/'run',qwen=False)
    artifact=initial.adapter.write_checkpoint(0,0,tmp_path/'equipped.safetensors')
    digest=hashlib.sha256(artifact.read_bytes()).hexdigest()
    extra=dict(latent_refiner='inherit',latent_refiner_width=0,latent_refiner_training_mode='joint',
        _local_refiner_mode_explicit=False,dit_rewiring_mode='inherit',dit_rewiring_spec=artifact_topology(artifact))
    options=dict(algorithm=algorithm,qwen=qwen,partitioned=True,extra=extra,model_path=artifact)
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[128],optimizer_type=algorithm,text_encoding_mode='onthefly_gpu' if qwen else 'swap_onthefly')
    items=data(tmp_path);resident=owner(tmp_path,tmp_path/'resident'/'run',**options);train(resident,items,**args)
    target=owner(tmp_path,tmp_path/'target'/'run',blocks=blocks,**options)
    assert target.config['latent_refiner_training_mode']=='refiner_only' and target.config['_local_refiner_mode_explicit'] is False
    frozen=deepcopy(target.transformer.state_dict());codes=packed(target.transformer);assert codes
    conductor=getattr(target,'layer_offload_conductor',None);train(target,items,**args)
    compare_state(codes,packed(target.transformer))
    assert all(torch.equal(v,target.transformer.state_dict()[k]) for k,v in frozen.items() if not k.startswith('latent_detail_refiner.'))
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(resident,key).state_dict(),getattr(target,key).state_dict())
    compare_state(resident.optimizer.state_dict()['state'],target.optimizer.state_dict()['state']);compare_state(resident.ema_shadow,target.ema_shadow)
    payload=torch.load(target.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    assert payload[RUNTIME_KEY]['gradients']
    folder=tmp_path/'resume'/'run';folder.mkdir(parents=True)
    for file in target.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=owner(tmp_path,folder,blocks=blocks,resume='latest',**options);restored_conductor=getattr(restored,'layer_offload_conductor',None)
    train(restored,items,'latest',**args)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(target,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(target.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state']);compare_state(target.ema_shadow,restored.ema_shadow)
    compare_state(target._local_refiner_parked,restored._local_refiner_parked);compare_state(target.lr_scheduler.state_dict(),restored.lr_scheduler.state_dict())
    assert digest==hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert all(not c.engine.active for c in (conductor,restored_conductor) if c is not None) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('h2d',[False,True])
def test_public_create_edit_yaml_omission_inherits_saved_mode(tmp_path,monkeypatch,h2d):
    from moss_image_refiner_inheritance_test import equipped
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from core.models.moss_image.training_options import artifact_topology
    root=tmp_path/'source';root.mkdir();artifact=equipped(root)
    seen=[]
    _,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',model_path_override=str(artifact),return_config=True,
        params_check=lambda values:seen.append(values['latent_refiner_training_mode']),
        extra_training_options=dict(latent_refiner='inherit',bundle_vae=True,train_text_encoder=False,blocks_to_swap=1 if h2d else 0,
            block_swap_h2d_only=h2d,gradient_checkpointing=True,dit_rewiring_mode='inherit',dit_rewiring_spec=artifact_topology(artifact)))
    assert config['latent_refiner_training_mode']=='refiner_only' and config['_local_refiner_mode_explicit'] is False
    assert seen==['refiner_only','refiner_only']


@pytest.mark.parametrize('saved_mode',[None,'invalid'])
def test_header_mode_fallback_or_refusal_before_tensor_load(tmp_path,monkeypatch,saved_mode):
    from moss_image_refiner_inheritance_test import equipped
    from core.models.moss_image.training_options import preflight_training
    from api.param_defaults import TRAINING_DEFAULTS as D
    from safetensors import safe_open
    from safetensors.torch import save_file,load_file
    import core.models.moss_image.loader as loader
    artifact=equipped(tmp_path)
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    if saved_mode is None:metadata.pop('sushi.latent_refiner.training_mode')
    else:metadata['sushi.latent_refiner.training_mode']=saved_mode
    altered=tmp_path/'altered.safetensors';save_file(load_file(str(artifact)),str(altered),metadata=metadata)
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:pytest.fail('Header preflight loaded weights'))
    config=dict(model_path=str(altered),latent_refiner='inherit',bundle_vae=True,train_unet=True,train_text_encoder=False,
        full_finetune_dequantize_int8_base=True,_local_refiner_mode_explicit=False)
    if saved_mode is None:
        preflight_training(config,method='full_finetune');assert config['latent_refiner_training_mode']==D['latent_refiner_training_mode']
    else:
        with pytest.raises(ValueError,match='saved MOSS'):preflight_training(config,method='full_finetune')


def test_new_parent_conversion_keeps_explicit_materialization_path(tmp_path):
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.model import load_transformer
    source(tmp_path,'native',packed=True);base=load_transformer(tmp_path/'base',dtype=torch.float32)
    spec=topology(base,'parent')
    target=owner(tmp_path,tmp_path/'run',qwen=True,extra=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec))
    assert not packed(target.transformer) and target.transformer._residual_unet_spec==spec
    assert target.moss_full_dequantized_from_int8 and not torch.cuda.is_initialized()
