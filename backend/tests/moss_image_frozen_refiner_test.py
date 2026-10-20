"""Full refiner-only frozen streaming executes real CPU training and continuation."""
from copy import deepcopy
import shutil
import pytest
import torch
from moss_image_frozen_swap_integration_test import cpu_setup
from moss_image_frozen_caption_relora_test import source
from moss_image_control_training_test import train
from moss_image_unet_partition_test import data
from moss_image_native_io_training_test import compare_state


def owner(root,folder,*,blocks,algorithm='adamw',qwen=True,partitioned=False,resume=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    config=dict(training_method='full_finetune',seed=319,gradient_checkpointing=True,block_swap_h2d_only=True,
        block_swap_ring_size=1,optimizer=algorithm,gradient_accumulation_steps=3,use_ema=True,ema_decay=.7,ema_update_every=1,
        latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,
        train_text_encoder=qwen,dit_partition_training_enabled=partitioned,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        text_encoding_mode='onthefly_gpu' if qwen else 'swap_onthefly',latent_encoding_mode='swap_onthefly')
    return FullParameterTrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=blocks,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=qwen,
        train_config=config,resume_from_checkpoint=resume)


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
@pytest.mark.parametrize('profile',['native','parent','hybrid_recompute'])
@pytest.mark.parametrize('qwen',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_actual_frozen_refiner_training_resident_parity_and_pending_resume(tmp_path,monkeypatch,algorithm,profile,qwen,partitioned,*,corrupt_recipe=False):
    from core.models.moss_image.block_offload import RefinerFrozenConductor,check_refiner_ownership
    from core.training.checkpoint_runtime import RUNTIME_KEY
    cpu_setup(monkeypatch);torch.manual_seed(231);source(tmp_path,profile)
    options=dict(algorithm=algorithm,qwen=qwen,partitioned=partitioned)
    resident=owner(tmp_path,tmp_path/'resident'/'run',blocks=0,**options)
    initial_resident=deepcopy(resident.transformer.state_dict())
    items=data(tmp_path);args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[128 if profile=='parent' else 64],text_encoding_mode=resident.config['text_encoding_mode'],optimizer_type=algorithm)
    train(resident,items,**args)
    actual=owner(tmp_path,tmp_path/'streamed'/'run',blocks=3,**options)
    conductor=actual.layer_offload_conductor;assert type(conductor) is RefinerFrozenConductor
    assert conductor.frozen_base_only and not getattr(conductor,'cpu_gradient_masters',False)
    check_refiner_ownership(actual.transformer)
    before=deepcopy(actual.transformer.state_dict());text=deepcopy(actual.text_encoder.state_dict());vae=deepcopy(actual.vae.state_dict())
    masters={i:{k:v.clone() for k,v in planes.items()} for i,planes in conductor._masters.items()}
    compare_state(initial_resident,before)
    train(actual,items,**args)
    changed={k for k,v in before.items() if not torch.equal(v,actual.transformer.state_dict()[k])}
    assert changed and all(k.startswith('latent_detail_refiner.') for k in changed)
    assert any(not torch.equal(v,actual.text_encoder.state_dict()[k]) for k,v in text.items())==qwen
    compare_state(vae,actual.vae.state_dict())
    for i,planes in masters.items():compare_state(planes,conductor._masters[i])
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(resident,key).state_dict(),getattr(actual,key).state_dict())
    compare_state(resident.optimizer.state_dict()['state'],actual.optimizer.state_dict()['state'])
    compare_state(resident.ema_shadow,actual.ema_shadow);compare_state(resident._local_refiner_parked,actual._local_refiner_parked)
    saved=torch.load(actual.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    runtime=saved[RUNTIME_KEY];assert runtime['gradients']
    assert runtime['recipe']['frozen_block_swap']['ownership']=='resident-refiner-and-conditioners'
    assert runtime['recipe']['frozen_block_swap']['refiner_mode']=='refiner_only'
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in actual.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    if corrupt_recipe:
        path=folder/'run_step_000002_optimizer.pt';payload=torch.load(path,map_location='cpu',weights_only=True)
        payload[RUNTIME_KEY]['recipe']['frozen_block_swap']['refiner_mode']='joint';torch.save(payload,path)
    restored=owner(tmp_path,folder,blocks=3,resume='latest',**options);restored_conductor=restored.layer_offload_conductor
    if corrupt_recipe:
        untouched=deepcopy(restored.transformer.state_dict())
        with pytest.raises(ValueError):train(restored,items,'latest',**args)
        compare_state(untouched,restored.transformer.state_dict());restored_conductor.cleanup()
        assert not torch.cuda.is_initialized();return
    train(restored,items,'latest',**args)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(actual,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(actual.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(actual.ema_shadow,restored.ema_shadow);compare_state(actual._local_refiner_parked,restored._local_refiner_parked)
    compare_state(actual.lr_scheduler.state_dict(),restored.lr_scheduler.state_dict())
    assert not conductor.engine.active and not restored_conductor.engine.active and not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['joint','base_only'])
def test_full_mutable_modes_still_refuse_frozen_streaming(mode):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='frozen block swap'):
        preflight_training(dict(training_method='full_finetune',latent_refiner='attach',bundle_vae=True,
            latent_refiner_training_mode=mode,blocks_to_swap=1,block_swap_h2d_only=True),method='full_finetune')


@pytest.mark.parametrize('mutation',['mode','streamed_weight','resident_weight','missing_refiner'])
def test_runtime_ownership_drift_is_refused_before_forward(tmp_path,monkeypatch,mutation):
    cpu_setup(monkeypatch);source(tmp_path,'native');target=owner(tmp_path,tmp_path/'run',blocks=3,qwen=False)
    model=target.transformer;conductor=target.layer_offload_conductor
    if mutation=='mode':model.local_refiner_training_mode='joint'
    elif mutation=='missing_refiner':del model.latent_detail_refiner
    else:
        index=next(iter(conductor.swappable)) if mutation=='streamed_weight' else next(i for i in range(len(model.layers)) if i not in conductor.swappable)
        next(model.layers[index].parameters()).requires_grad_(True)
    with pytest.raises(ValueError,match='frozen DiT'):model(torch.zeros(1))
    conductor.cleanup();assert not torch.cuda.is_initialized()


def test_public_create_edit_and_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',extra_training_options=dict(
        latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,
        blocks_to_swap=1,block_swap_h2d_only=True,gradient_checkpointing=True))


def test_changed_runtime_ownership_refuses_resume(tmp_path,monkeypatch):
    test_actual_frozen_refiner_training_resident_parity_and_pending_resume(
        tmp_path,monkeypatch,'adamw','native',True,True,corrupt_recipe=True)
