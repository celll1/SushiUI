"""Frozen Qwen inheritance, cache isolation and self-contained Control resumes."""
from copy import deepcopy
import pytest
import torch
from moss_image_loader_test import saved_components
from moss_image_control_training_test import owner as control_owner,dataset,train
from moss_image_control_text_test import owner as joint_owner


def source(tmp_path,algorithm='lora',decompose=False,packed=False):
    saved_components(tmp_path)
    if packed:
        from moss_image_text_training_test import pack_text
        pack_text(tmp_path)
    trainer=joint_owner(tmp_path,tmp_path/'source',algorithm=algorithm,decompose=decompose)
    train(trainer,dataset(tmp_path),total_steps=2)
    return next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))


def owner(tmp_path,folder,path,resume=None,**options):
    return control_owner(tmp_path,folder,resume,controlnet_pretrained_path=str(path),train_config=dict(train_text_encoder=False,**options))


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_inherited_frozen_encoder_cache_modes_and_export(tmp_path,monkeypatch,algorithm,decompose,mode):
    from core.training import latent_cache
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.control_text import split,KEY,UPDATE,PAYLOAD
    from core.models.moss_image.loader import load_components
    from safetensors import safe_open
    from safetensors.torch import load_file
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    path=source(tmp_path,algorithm,decompose)
    baseline=control_owner(tmp_path,tmp_path/'plain')
    plain_key=baseline._text_cache_key('a cat')
    plain=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    trainer=owner(tmp_path,tmp_path/'frozen',path)
    current=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    assert not torch.equal(current,plain)
    assert trainer.train_text_encoder is False and not any(p.requires_grad for p in trainer.text_encoder.parameters())
    assert trainer._text_cache_key('a cat')!=plain_key
    assert {group['component'] for group in trainer.setup_trainable_parameters()}=={'controlnet'}
    before=deepcopy(trainer.text_encoder.state_dict());control=deepcopy(trainer.controlnet.state_dict())
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode=mode)
    assert trainer._text_encoding_mode==mode
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())
    assert any(not torch.equal(value,trainer.controlnet.state_dict()[key]) for key,value in control.items())
    saved=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert metadata[KEY] and metadata[UPDATE]=='frozen' and metadata[PAYLOAD]
    with safe_open(str(path),framework='pt',device='cpu') as handle:original_metadata=handle.metadata()
    _,original=split(load_file(str(path)),original_metadata);_,copied=split(load_file(str(saved)),metadata)
    assert original.keys()==copied.keys() and all(torch.equal(value,copied[key]) for key,value in original.items())
    if mode=='pre_encoded_cache':
        assert any((tmp_path/'cache').rglob(trainer._text_cache_key('a cat')+'*.pt'))


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,1),(2,4,8,2)])
def test_frozen_text_weights_and_control_optimizer_continue_without_original_source(tmp_path,algorithm,decompose,mnt,gas,total,step):
    import shutil
    path=source(tmp_path,algorithm,decompose)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',path,gradient_checkpointing=True)
    frozen=deepcopy(baseline.text_encoder.state_dict())
    options=dict(total_steps=total,save_every_n_steps=step,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    data=dataset(tmp_path);train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_'+f'{step:06d}'+'*'):shutil.copy2(file,destination/file.name)
    key=baseline._text_cache_key('a cat');path.unlink()
    resumed=owner(tmp_path,destination,path,'latest',gradient_checkpointing=True)
    assert resumed._text_cache_key('a cat')==key
    train(resumed,data,'latest',**options)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==total//gas
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[name]) for name,value in frozen.items())
    for key,value in baseline.controlnet.state_dict().items():torch.testing.assert_close(value,resumed.controlnet.state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]


def test_cache_identity_depends_on_frozen_text_and_settings_not_control_weights(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    path=source(tmp_path)
    first=owner(tmp_path,tmp_path/'first',path)
    copy=tmp_path/'same_text_new_control.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(path));values['encoder.layers.0.weight'].add_(.01);save_file(values,str(copy),metadata=metadata)
    second=owner(tmp_path,tmp_path/'second',copy)
    assert second._text_cache_key('a cat')==first._text_cache_key('a cat')
    changed=owner(tmp_path,tmp_path/'length',copy,moss_image_max_sequence_length=32)
    assert changed._text_cache_key('a cat')!=first._text_cache_key('a cat')
    key=next(key for key in values if key.startswith('lora_unet_text_encoder__') and key.endswith('lora_up.weight'))
    values[key].add_(.01);save_file(values,str(copy),metadata=metadata)
    third=owner(tmp_path,tmp_path/'third',copy)
    assert third._text_cache_key('a cat')!=first._text_cache_key('a cat')


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_frozen_export_generation_and_fresh_reenable_text_updates(tmp_path,algorithm,decompose):
    from PIL import Image
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    path=source(tmp_path,algorithm,decompose)
    frozen=owner(tmp_path,tmp_path/'frozen',path)
    train(frozen,dataset(tmp_path),total_steps=1,sample_every_n_steps=1,sample_width=32,sample_height=32,sample_steps=2,
        sample_guidance_scale=1.,sample_image_format='png',sample_prompts=[dict(positive='a cat')])
    saved=next(frozen.output_dir.glob('*lllite_step_000001.safetensors'))
    assert list((frozen.output_dir/'samples').glob('*.png'))
    expected,_=encode_prompts(frozen.text_encoder,frozen.tokenizer,['a cat'],device='cpu',max_sequence_length=4096)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    seen=[];hook=parts['transformer'].register_forward_pre_hook(lambda _m,args:seen.append(args[2].clone()))
    frozen_state=deepcopy(frozen.text_encoder.state_dict())
    def verify_text_state(module,args):
        actual=module.state_dict()
        assert actual.keys()==frozen_state.keys()
        assert all(torch.equal(value,actual[key]) for key,value in frozen_state.items())
    text_hook=parts['text_encoder'].register_forward_pre_hook(verify_text_state)
    try:
        values=params(cfg_scale=1.,controlnet_images=[dict(model_path=str(saved),image=Image.new('RGB',(48,32),(80,100,120)))],controlnets=[{}])
        assert manager.generate_txt2img(values)[0]
    finally:hook.remove();text_hook.remove()
    assert seen
    for value in seen:torch.testing.assert_close(value,expected,atol=1e-6,rtol=1e-6)
    active=joint_owner(tmp_path,tmp_path/'reenabled',algorithm=algorithm,decompose=decompose)
    active.adapter._load(active.controlnet,saved,resuming=False)
    initial=deepcopy(active.text_encoder.state_dict());train(active,dataset(tmp_path),total_steps=1)
    assert any(not torch.equal(value,active.text_encoder.state_dict()[key]) for key,value in initial.items())


def test_preencoded_cache_reused_after_control_updates_but_not_after_text_changes(tmp_path,monkeypatch):
    from core.training import latent_cache
    from core.training.arch.moss_image import MossImageArchHandler
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    path=source(tmp_path);calls=[];original=MossImageArchHandler.encode_prompt
    def record(handler,trainer,prompt,**kwargs):
        if prompt=='a cat':calls.append(trainer.run_name)
        return original(handler,trainer,prompt,**kwargs)
    monkeypatch.setattr(MossImageArchHandler,'encode_prompt',record)
    first=owner(tmp_path,tmp_path/'first',path);data=dataset(tmp_path)
    train(first,data,total_steps=1,text_encoding_mode='pre_encoded_cache')
    assert 'first' in calls
    saved=next(first.output_dir.glob('*lllite_step_000001.safetensors'))
    second=owner(tmp_path,tmp_path/'second',saved)
    train(second,data,total_steps=1,text_encoding_mode='pre_encoded_cache')
    assert 'second' not in calls
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(path));key=next(key for key in values if key.startswith('lora_unet_text_encoder__') and key.endswith('lora_up.weight'))
    values[key].add_(.01);changed=tmp_path/'changed.safetensors';save_file(values,str(changed),metadata=metadata)
    third=owner(tmp_path,tmp_path/'third',changed);train(third,data,total_steps=1,text_encoding_mode='pre_encoded_cache')
    assert 'third' in calls


@pytest.mark.parametrize('failure',['ownership','length','payload','absent','native_live_load'])
def test_frozen_continuation_refuses_changed_contract(tmp_path,failure):
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    path=source(tmp_path);trained=owner(tmp_path,tmp_path/'frozen',path)
    train(trained,dataset(tmp_path),total_steps=1)
    saved=next(trained.output_dir.glob('*lllite_step_000001.safetensors'))
    if failure=='ownership':
        with pytest.raises(ValueError,match='ownership'):joint_owner(tmp_path,tmp_path/'frozen','latest')
    elif failure=='length':
        with pytest.raises(ValueError,match='settings changed'):owner(tmp_path,tmp_path/'frozen',path,'latest',moss_image_max_sequence_length=32)
    elif failure=='native_live_load':
        from core.models.moss_image.control_conditions import checkpoint_recipe
        renamed=tmp_path/'native_step_000001.safetensors'
        trained.controlnet.save(renamed,step=1,extra_metadata=dict(moss_training_base_sha256=trained.adapter.base_digest,
            moss_condition_recipe=checkpoint_recipe(trained)))
        with pytest.raises(ValueError,match='ownership'):trained.load_checkpoint(str(renamed))
        assert not any(p.requires_grad for p in trained.text_encoder.parameters())
    else:
        with safe_open(str(saved),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        values=load_file(str(saved))
        if failure=='absent':metadata.pop('moss_control_text_payload_sha256')
        else:
            key=next(key for key in values if key.startswith('lora_unet_text_encoder__') and key.endswith('lora_up.weight'))
            values[key].add_(.01)
        save_file(values,str(saved),metadata=metadata)
        with pytest.raises(ValueError,match='digest'):owner(tmp_path,tmp_path/'frozen',path,'latest')


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_resume_selection_skips_incomplete_and_projector_entries(tmp_path,kind):
    from core.training.controlnet_trainer import ControlNetTrainer
    trainer=ControlNetTrainer.__new__(ControlNetTrainer)
    trainer.output_dir=tmp_path;trainer.run_name='job';trainer.log_prefix='[ControlNet]';trainer.controlnet_type=kind;trainer.resume_from_checkpoint='latest'
    if kind=='standard':
        good=tmp_path/'job_controlnet_step_000002';good.mkdir()
        (good/'diffusion_pytorch_model.safetensors').write_bytes(b'checkpoint')
        bad=tmp_path/'job_controlnet_step_000003';bad.mkdir()
    else:
        good=tmp_path/'job_lllite_step_000002.safetensors';good.write_bytes(b'checkpoint')
        (tmp_path/'job_lllite_step_000003.safetensors').write_bytes(b'')
        (tmp_path/'job_lllite_step_000004.repa.safetensors').write_bytes(b'projector')
    assert trainer._resolve_controlnet_resume_request()==good
    trainer.resume_from_checkpoint=good.name
    assert trainer._resolve_controlnet_resume_request()==good
    trainer.resume_from_checkpoint='missing'
    with pytest.raises(RuntimeError,match='not found'):trainer._resolve_controlnet_resume_request()


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_packed_text_inheritance_and_preencoded_cache(tmp_path,monkeypatch,algorithm):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    path=source(tmp_path,algorithm,packed=True)
    trained=owner(tmp_path,tmp_path/'frozen',path)
    before=deepcopy(trained.text_encoder.state_dict())
    train(trained,dataset(tmp_path),total_steps=2,text_encoding_mode='pre_encoded_cache')
    assert trained._text_encoding_mode=='pre_encoded_cache'
    assert all(torch.equal(value,trained.text_encoder.state_dict()[key]) for key,value in before.items())
    saved=next(trained.output_dir.glob('*lllite_step_000002.safetensors'))
    next_owner=owner(tmp_path,tmp_path/'next',saved)
    assert next_owner._text_cache_key('a cat')==trained._text_cache_key('a cat')


def test_frozen_text_repa_and_partial_accumulation_continue(tmp_path,monkeypatch):
    import shutil
    from moss_image_repa_test import stub_teacher,OPTIONS
    stub_teacher(monkeypatch);path=source(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',path,**OPTIONS)
    initial=deepcopy(baseline.repa_projector.state_dict())
    options=dict(total_steps=8,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=4)
    data=dataset(tmp_path);train(baseline,data,**options)
    assert any(not torch.equal(value,baseline.repa_projector.state_dict()[key]) for key,value in initial.items())
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,destination/file.name)
    path.unlink();resumed=owner(tmp_path,destination,path,'latest',**OPTIONS)
    train(resumed,data,'latest',**options)
    for left,right in [(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet),(baseline.repa_projector,resumed.repa_projector)]:
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_public_frozen_inheritance_yaml_enters_actual_cpu_training(tmp_path,monkeypatch,algorithm,decompose):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from core.training import latent_cache
    from core.training.controlnet_trainer import ControlNetTrainer
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    path=source(tmp_path,algorithm,decompose)
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'controlnet',
        model_path_override=str(tmp_path/'base'),return_config=True,extra_training_options=dict(
            train_text_encoder=False,controlnet_pretrained_path=str(path),lllite_rank=2,lllite_conditioning_channels=4,
            text_encoding_mode='pre_encoded_cache'))
    assert 'linear' not in process['network'] and config['train_text_encoder'] is False
    control=process['network']['controlnet']
    trainer=ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'api_cpu'),device='cpu',
        controlnet_type=control['type'],controlnet_pretrained_path=control['pretrained_path'],lllite_rank=control['lllite_rank'],
        lllite_conditioning_channels=control['lllite_conditioning_channels'],weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,train_config=config)
    before=deepcopy(trainer.text_encoder.state_dict())
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode=config['text_encoding_mode'])
    assert trainer._text_encoding_mode=='pre_encoded_cache'
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_bf16_packed_frozen_text_keeps_payload_and_cpu_cache(tmp_path,monkeypatch,algorithm):
    from core.training import latent_cache
    from core.training.controlnet_trainer import ControlNetTrainer
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    path=source(tmp_path,algorithm,packed=True)
    trainer=ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'bf16'),device='cpu',
        controlnet_type='lllite',controlnet_pretrained_path=str(path),lllite_rank=2,lllite_conditioning_channels=4,
        weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=True,
        train_config=dict(seed=17,bucket_strategy='resize',train_text_encoder=False,gradient_checkpointing=True))
    frozen=deepcopy(trainer.text_encoder.state_dict());control=deepcopy(trainer.controlnet.state_dict())
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='pre_encoded_cache')
    assert trainer._text_encoding_mode=='pre_encoded_cache'
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in frozen.items())
    assert any(not torch.equal(value,trainer.controlnet.state_dict()[key]) for key,value in control.items())
    assert all(not parameter.requires_grad for parameter in trainer.text_encoder.parameters())
