"""Native MOSS Control paired-data trainer, previews and checkpoint continuation."""
import shutil
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
from core.training.controlnet_trainer import ControlNetTrainer
from moss_image_loader_test import saved_components


def owner(tmp_path,folder,resume=None,**changes):
    config=dict(seed=17,controlnet_type='lllite',bucket_strategy='resize',
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',
        guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    config.update(changes.pop('train_config',{}))
    return ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        resume_from_checkpoint=resume,train_config=config,**changes)


def dataset(tmp_path):
    items=[]
    for index in range(2):
        target=tmp_path/f'target{index}.png';condition=tmp_path/f'condition{index}.png'
        Image.new('RGB',(48,32),(100+index*40,60,40)).save(target)
        Image.new('RGB',(48,32),(40+index*60,100,40)).save(condition)
        items.append(dict(image_path=str(target),caption='a cat',width=48,height=32,reference_images=[str(condition)]))
    return SimpleNamespace(unique_id='moss-control',dataset_root=tmp_path,items=items,reload_for_epoch=lambda **kwargs:None)


def train(trainer,data,resume=None,**changes):
    values=dict(num_epochs=3,total_steps=4,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=0,sample_prompts=[],enable_bucketing=False,base_resolutions=[32],
        max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,
        text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly',resume_from_checkpoint=resume)
    values.update(changes)
    trainer.train([data],**values)


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,1),(2,4,8,2)])
def test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,mnt,gas,total,checkpoint,unet=False,parent=False,crop_options=None,regularization_options=None):
    if unet:equip_unet(tmp_path,parent=parent)
    else:saved_components(tmp_path)
    data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',train_config={**(crop_options or {}),**(regularization_options or {})})
    initial={key:value.clone() for key,value in baseline.transformer.state_dict().items()}
    control={key:value.clone() for key,value in baseline.controlnet.state_dict().items()}
    options=dict(multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,total_steps=total,save_every_n_steps=checkpoint,**(crop_options or {}))
    if mnt==1:
        options.update(sample_every_n_steps=1,sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=1.,
            sample_prompts=[dict(positive='a cat',condition_image_path=data.items[0]['reference_images'][0])])
    train(baseline,data,**options)
    if mnt==1:assert len(list((baseline.output_dir/'samples').glob('*.webp')))>=2
    assert all(torch.equal(value.cpu(),baseline.transformer.state_dict()[key].cpu()) for key,value in initial.items())
    assert any(not torch.equal(value.cpu(),baseline.controlnet.state_dict()[key].cpu()) for key,value in control.items())
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for pattern in (f'run_step_{checkpoint:06d}*',f'run_lllite_step_{checkpoint:06d}*'):
        for file in baseline.output_dir.glob(pattern):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,'latest',train_config={**(crop_options or {}),**(regularization_options or {})})
    train(resumed,data,'latest',**options)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==total//gas
    assert resumed.lr_scheduler.last_epoch==baseline.lr_scheduler.last_epoch
    for key,value in baseline.controlnet.state_dict().items():
        torch.testing.assert_close(value.cpu(),resumed.controlnet.state_dict()[key].cpu(),atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value.cpu(),actual[index][key].cpu(),atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    modules=(resumed.transformer,resumed.text_encoder,resumed.vae,resumed.controlnet)
    modes=[(module,module.training) for root in modules for module in root.modules()]
    cpu_rng=torch.get_rng_state().clone()
    device=torch.device(resumed.device)
    cuda_rng=torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None
    image=resumed.generate_sample(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=1,seed=17,
        condition_image_path=data.items[0]['reference_images'][0])
    assert image.size==(32,32) and torch.equal(cpu_rng,torch.get_rng_state())
    if cuda_rng is not None:assert torch.equal(cuda_rng,torch.cuda.get_rng_state(device))
    assert all(module.training==mode for module,mode in modes)
    def cancel(*args):raise RuntimeError('cancel preview')
    with pytest.raises(RuntimeError,match='cancel preview'):
        resumed.generate_sample(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=1,seed=17,
            condition_image_path=data.items[0]['reference_images'][0],step_progress_callback=cancel)
    assert torch.equal(cpu_rng,torch.get_rng_state()) and all(module.training==mode for module,mode in modes)
    if cuda_rng is not None:assert torch.equal(cuda_rng,torch.cuda.get_rng_state(device))


@pytest.mark.parametrize('change',[dict(controlnet_type='standard'),dict(bucket_strategy='invalid'),
    dict(crop_augment_enable=True,enable_bucketing=False),dict(latent_encoding_mode='pre_encoded_cache',bucket_strategy='random_crop'),dict(conditioning_mode='invalid'),
    dict(dit_rewiring_mode='unet'),dict(condition_preprocessors=['missing'])])
def test_control_preload_geometry_contract(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training({'controlnet_type':'lllite',**change},method='controlnet')


def test_control_preload_accepts_caption_bridge_training():
    from core.models.moss_image.training_options import preflight_training
    preflight_training({'controlnet_type':'lllite','train_adapter':True},method='controlnet')

def test_control_resume_refuses_changed_frozen_base(tmp_path):
    from safetensors.torch import load_file,save_file
    saved_components(tmp_path);data=dataset(tmp_path)
    trained=owner(tmp_path,tmp_path/'run');train(trained,data,total_steps=1)
    target=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    values=load_file(str(target));values[next(key for key,value in values.items() if value.is_floating_point())].add_(.01)
    save_file(values,str(target))
    with pytest.raises(ValueError,match='same frozen native base'):owner(tmp_path,tmp_path/'run','latest')


def equip_unet(tmp_path,*,parent=False):
    import json
    from moss_image_training_public_test import package,topology
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from safetensors.torch import save_file
    from moss_image_parent_grid_test import parent_spec
    model=package(tmp_path);restore_topology(model,parent_spec(model) if parent else topology(model))
    with torch.no_grad():
        if parent:model.parent_token_io.features.fine_input.weight.normal_(std=.01)
        else:model.rewiring_preservation.regions['middle'].gate.fill_(.6)
    save_file({key:value.cpu().contiguous() for key,value in model.state_dict().items()},
        str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    return model._residual_unet_spec


def test_control_inherited_topology_preflight(tmp_path):
    from core.models.moss_image.training_options import preflight_training
    equip_unet(tmp_path)
    preflight_training(dict(base_model_path=str(tmp_path/'base'),controlnet_type='lllite'),method='controlnet')


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,1),(2,4,8,2)])
def test_control_unet_shared_continuation(tmp_path,monkeypatch,mnt,gas,total,checkpoint):
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,mnt,gas,total,checkpoint,unet=True)


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,1),(2,4,8,2)])
def test_control_parent_shared_continuation(tmp_path,monkeypatch,mnt,gas,total,checkpoint):
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,mnt,gas,total,checkpoint,unet=True,parent=True)
