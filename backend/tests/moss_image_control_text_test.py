"""Joint Control and Qwen branch ownership, persistence and production use."""
from copy import deepcopy
import pytest
import torch
from moss_image_loader_test import saved_components
from moss_image_control_training_test import owner as control_owner,dataset,train


def owner(tmp_path,folder,resume=None,algorithm='lora',decompose=False,**changes):
    config=dict(train_text_encoder=True,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
        adapter_algorithm=algorithm,weight_decompose=decompose,text_encoder_lr=.0003)
    config.update(changes)
    return control_owner(tmp_path,folder,resume,train_config=config,text_encoder_lr=.0003)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_actual_control_and_text_update_and_single_artifact_reload(tmp_path,algorithm,decompose):
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,decompose=decompose)
    frozen=deepcopy(trainer.transformer.state_dict());te=deepcopy(trainer.text_encoder.state_dict())
    control=deepcopy(trainer.controlnet.state_dict())
    groups=trainer.setup_trainable_parameters()
    assert {group['component'] for group in groups}=={'controlnet','text_encoder'}
    assert next(group for group in groups if group['component']=='text_encoder')['lr']==.0003
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in frozen.items())
    assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in te.items())
    assert any(not torch.equal(value,trainer.controlnet.state_dict()[key]) for key,value in control.items())
    path=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    from core.models.moss_image.control import MossImageControl
    restored=MossImageControl.load(path,trainer.transformer.config)
    assert all(torch.equal(value,restored.state_dict()[key]) for key,value in trainer.controlnet.state_dict().items())
    resumed=owner(tmp_path,tmp_path/'run','latest',algorithm=algorithm,decompose=decompose)
    for key,value in trainer.text_encoder.state_dict().items():torch.testing.assert_close(value,resumed.text_encoder.state_dict()[key],atol=0,rtol=0)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,1),(2,4,8,2)])
def test_control_and_text_weights_optimizer_and_partial_accumulation_continue(tmp_path,algorithm,decompose,mnt,gas,total,step):
    import shutil
    saved_components(tmp_path)
    config=dict(cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=False,gradient_checkpointing=True)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',algorithm=algorithm,decompose=decompose,**config)
    options=dict(total_steps=total,save_every_n_steps=step,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    data=dataset(tmp_path);train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,'latest',algorithm=algorithm,decompose=decompose,**config)
    train(resumed,data,'latest',**options)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==total//gas
    for left,right in [(baseline.controlnet,resumed.controlnet),(baseline.text_encoder,resumed.text_encoder)]:
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_public_control_text_options_create_edit_and_yaml(tmp_path,monkeypatch,algorithm,decompose):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',algorithm=algorithm,decompose=decompose,
        extra_training_options=dict(train_text_encoder=True,text_encoder_lr=.0003,lora_rank=2,lora_alpha=2,lora_dtype='fp32'),return_config=True)
    from core.models.moss_image.control_text import from_network
    from core.training.controlnet_trainer import ControlNetTrainer
    options=from_network(process['network'],config);control=process['network']['controlnet']
    trainer=ControlNetTrainer(model_path=process['model']['name_or_path'],output_dir=str(tmp_path/'api_cpu'),device='cpu',
        controlnet_type=control['type'],lllite_rank=control['lllite_rank'],lllite_conditioning_channels=control['lllite_conditioning_channels'],
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,text_encoder_lr=options['text_encoder_lr'],
        train_config=options)
    assert trainer.adapter.text_adapter.adapter_spec.algorithm==algorithm
    assert trainer.adapter.text_adapter.adapter_spec.weight_decompose==decompose
    assert trainer.adapter.text_adapter.lora_rank==trainer.adapter.text_adapter.lora_alpha==2
    train(trainer,dataset(tmp_path),total_steps=1)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_production_control_uses_embedded_text_once_and_explicit_override(tmp_path,algorithm,decompose):
    from PIL import Image
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from core.models.moss_image.control import MossImageControl
    parts=saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,decompose=decompose,lora_rank=3,lora_alpha=5)
    train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    from safetensors import safe_open
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();assert metadata['rank']=='2' and metadata['lora_rank']=='3' and metadata['lora_alpha']=='5'
    clean_path=tmp_path/'control_only.safetensors';trainer.controlnet.save(clean_path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    frozen=deepcopy(parts['text_encoder'].state_dict())
    def generate(control_path,loras=None):
        values=params(steps=4,cfg_scale=1.,controlnet_images=[dict(model_path=str(control_path),image=Image.new('RGB',(48,32),(80,100,120)))],controlnets=[{}],loras=loras or [])
        trace=[];manager.generate_txt2img(values,step_callback=lambda i,t,value:trace.append(value.clone()))
        return trace,values['moss_image_actual']
    auto,metadata=generate(path)
    manual,manual_metadata=generate(path,[dict(path=str(path),apply_to_unet=False)])
    assert metadata['control_text_adapters']==[dict(file=path.name,scope='global',strength=1.)]
    assert manual_metadata['control_text_adapters']==[]
    assert all(torch.equal(a,b) for a,b in zip(auto,manual))
    disabled,_=generate(path,[dict(path=str(path),apply_to_unet=False,apply_to_text_encoder=False)])
    plain,_=generate(clean_path)
    assert all(torch.equal(a,b) for a,b in zip(disabled,plain))
    assert any(not torch.equal(a,b) for a,b in zip(auto,plain))
    _,window=generate(path,[dict(path=str(path),apply_to_unet=False,step_range=[500,1000])])
    assert window['text_conditioning']['step_profiles']==[0,0,1,1]
    assert all(torch.equal(value,parts['text_encoder'].state_dict()[key]) for key,value in frozen.items())


@pytest.mark.parametrize('change',['ownership','algorithm','tokenizer','missing','nan'])
def test_joint_control_resume_refuses_incompatible_text_before_mutation(tmp_path,change):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('*lllite_step_000001.safetensors'))
    if change=='ownership':
        with pytest.raises(ValueError,match='ownership'):control_owner(tmp_path,tmp_path/'run','latest')
    elif change=='algorithm':
        with pytest.raises(ValueError,match='specification'):owner(tmp_path,tmp_path/'run','latest',algorithm='loha')
    elif change=='tokenizer':
        file=tmp_path/'shared'/'tokenizer'/'tokenizer_config.json';value=json.loads(file.read_text());value['chat_template']='changed'
        file.write_text(json.dumps(value))
        with pytest.raises(ValueError,match='frozen base and tokenizer'):owner(tmp_path,tmp_path/'run','latest')
    else:
        tensors=load_file(str(path))
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        key=next(key for key in tensors if key.startswith('lora_unet_text_encoder__') and not key.endswith('.alpha'))
        if change=='missing':tensors.pop(key)
        else:tensors[key].fill_(float('nan'))
        save_file(tensors,str(path),metadata=metadata)
        with pytest.raises(ValueError,match='scope|finite'):owner(tmp_path,tmp_path/'run','latest')


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_bf16_packed_qwen_control_updates_fp32_masters(tmp_path,algorithm):
    from moss_image_text_training_test import pack_text
    from core.training.controlnet_trainer import ControlNetTrainer
    saved_components(tmp_path);pack_text(tmp_path)
    trainer=ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,text_encoder_lr=.0003,
        weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=True,
        train_config=dict(seed=17,train_text_encoder=True,lora_rank=2,lora_alpha=2,lora_dtype='fp32',adapter_algorithm=algorithm,
            gradient_checkpointing=True,bucket_strategy='resize',guidance_loss_weight=.5,guidance_loss_mix_mode='blend'))
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers))
    train(trainer,dataset(tmp_path),total_steps=2)
    after=trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers)
    assert any(not torch.equal(before[key],value) for key,value in after.items())
    assert all(value.dtype==torch.float32 and torch.isfinite(value).all() for value in after.values())


@pytest.mark.parametrize('profile',['residual','parent','hybrid','outpaint'])
def test_equipped_control_text_previews_preserve_frozen_body(tmp_path,profile):
    from moss_image_control_training_test import equip_unet
    from core.training.controlnet_trainer import ControlNetTrainer
    if profile in ('residual','parent'):equip_unet(tmp_path,parent=profile=='parent')
    elif profile=='hybrid':
        import json
        from safetensors.torch import save_file
        from moss_image_training_public_test import package
        from moss_image_local_refiner_grid_test import topology
        from core.models.moss_image.residual_unet import restore_topology,native_config,model_topology_metadata
        model=package(tmp_path);restore_topology(model,topology(model,'hybrid'))
        save_file({key:value.cpu().contiguous() for key,value in model.state_dict().items()},str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
            metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    else:saved_components(tmp_path)
    trainer=ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,text_encoder_lr=.0003,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        conditioning_mode='outpaint' if profile=='outpaint' else 'preprocessor',
        train_config=dict(seed=17,train_text_encoder=True,lora_rank=2,lora_alpha=2,lora_dtype='fp32',bucket_strategy='resize'))
    before=deepcopy(trainer.transformer.state_dict())
    options=dict(total_steps=2,sample_every_n_steps=1,sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=1.,
        sample_image_format='png',sample_prompts=[dict(positive='a cat')])
    train(trainer,dataset(tmp_path),**options)
    assert len(list((trainer.output_dir/'samples').glob('*.png')))>=2
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('failure',['missing','nan'])
def test_invalid_text_payload_does_not_partially_restore_control_or_text(tmp_path,failure):
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1)
    before=deepcopy(trainer.controlnet.state_dict());text_before=deepcopy(trainer.text_encoder.state_dict())
    path=next(trainer.output_dir.glob('*lllite_step_000001.safetensors'));values=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values['encoder.layers.0.weight'].add_(10)
    key=next(key for key in values if key.startswith('lora_unet_text_encoder__') and not key.endswith('.alpha'))
    if failure=='missing':values.pop(key)
    else:values[key].fill_(float('nan'))
    save_file(values,str(path),metadata=metadata)
    with pytest.raises(ValueError,match='scope|finite'):trainer.load_checkpoint(str(path))
    assert all(torch.equal(value,trainer.controlnet.state_dict()[key]) for key,value in before.items())
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in text_before.items())


def test_pretrained_joint_control_can_transfer_to_compatible_frozen_base(tmp_path):
    from safetensors.torch import load_file,save_file
    saved_components(tmp_path);trained=owner(tmp_path,tmp_path/'run')
    train(trained,dataset(tmp_path),total_steps=1)
    path=next(trained.output_dir.glob('*lllite_step_000001.safetensors'))
    file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors';values=load_file(str(file))
    values[next(key for key,value in values.items() if value.is_floating_point())].add_(.001);save_file(values,str(file))
    initialized=control_owner(tmp_path,tmp_path/'fresh',controlnet_pretrained_path=str(path),
        train_config=dict(train_text_encoder=True,lora_rank=2,lora_alpha=2,text_encoder_lr=.0003))
    for key,value in trained.controlnet.state_dict().items():torch.testing.assert_close(value,initialized.controlnet.state_dict()[key],atol=0,rtol=0)
    for name,layer in trained.adapter.text_layers.items():
        for key,value in layer.export_tensors().items():torch.testing.assert_close(value,initialized.adapter.text_layers[name].export_tensors()[key],atol=0,rtol=0)
    assert initialized._loaded_checkpoint_path is None


def test_repa_control_text_projector_and_optimizer_continue(tmp_path,monkeypatch):
    import shutil
    from moss_image_repa_test import stub_teacher,OPTIONS
    stub_teacher(monkeypatch);saved_components(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',**OPTIONS)
    initial=deepcopy(baseline.repa_projector.state_dict())
    options=dict(total_steps=8,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=4)
    data=dataset(tmp_path);train(baseline,data,**options)
    assert any(not torch.equal(value,baseline.repa_projector.state_dict()[key]) for key,value in initial.items())
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,'latest',**OPTIONS);train(resumed,data,'latest',**options)
    for left,right in [(baseline.repa_projector,resumed.repa_projector),(baseline.controlnet,resumed.controlnet),(baseline.text_encoder,resumed.text_encoder)]:
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('field',['lora_rank','lora_alpha'])
@pytest.mark.parametrize('value',[0,-1,True])
def test_invalid_control_text_rank_and_alpha_refused_preload(field,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='positive integer'):
        preflight_training(dict(controlnet_type='lllite',train_text_encoder=True,**{field:value}),method='controlnet')



def test_control_text_resume_binds_shared_base_latent_identity(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('*lllite_step_000001.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(path));metadata['sushi.base.latent_channels']='999'
    save_file(values,str(path),metadata=metadata)
    with pytest.raises(ValueError,match='base latent identity'):owner(tmp_path,tmp_path/'run','latest')
