"""MOSS cumulative Qwen ReLoRA, merged-state identity and exact continuation."""
from copy import deepcopy
import pytest
import torch
from core.training.relora_trainer import ReLoRATrainer
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train


def owner(tmp_path,folder,*,joint=False,resume=None,checkpointing=True,**options):
    return ReLoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
        relora_merge_every=2,restart_warmup_steps=1,lora_rank=2,lora_alpha=3,
        train_unet=joint,train_text_encoder=True,text_encoder_lr=.0003,weight_dtype='fp32',training_dtype='fp32',
        lora_dtype='fp32',vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,
        train_config=dict(seed=17,train_adapter=joint,gradient_checkpointing=checkpointing,
            cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=False,guidance_loss_weight=.5,guidance_loss_mix_mode='blend',**options))


@pytest.mark.parametrize('joint',[False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_cumulative_text_and_body_match_dense_merge_oracle_and_generation(tmp_path,joint,checkpointing):
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from safetensors.torch import load_file
    parts=saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=joint,checkpointing=checkpointing)
    original={name:layer.original_module.weight.clone() for name,layer in trainer.lora_layers.items()}
    original_body=deepcopy(trainer.transformer.state_dict())
    train(trainer,dataset(tmp_path),total_steps=5)
    assert trainer.merge_count==len(trainer._moss_relora_history)==2
    path=next(trainer.output_dir.glob('*step_000005.safetensors'));values=load_file(str(path))
    for name,layer in trainer.lora_layers.items():
        dense=layer.original_module.weight+layer.lora_up.weight@layer.lora_down.weight*layer.scale
        loaded=original[name]+values[name+'.lora_up.weight']@values[name+'.lora_down.weight']
        torch.testing.assert_close(loaded,dense,atol=3e-6,rtol=3e-6)
    if not joint:assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in original_body.items())
    expected,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    actual,_=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    x=torch.randn(1,8,2,3);time=torch.tensor([400.])
    torch.testing.assert_close(parts['transformer'](x,time,actual,mask).sample,trainer.transformer(x,time,expected,mask).sample,atol=1e-5,rtol=1e-5)
    session.release()


@pytest.mark.parametrize('joint',[False,True])
@pytest.mark.parametrize('mnt,total,step',[(1,5,3),(2,6,2)])
def test_postmerge_text_and_optimizer_continue_with_live_null_teacher(tmp_path,joint,mnt,total,step):
    import shutil
    saved_components(tmp_path);baseline=owner(tmp_path,tmp_path/'baseline'/'run',joint=joint)
    options=dict(total_steps=total,save_every_n_steps=step,multi_noise_timesteps=mnt)
    data=dataset(tmp_path);train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_'+f'{step:06d}'+'*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,joint=joint,resume='latest');train(resumed,data,'latest',**options)
    assert resumed.merge_count==baseline.merge_count
    for left,right in [(baseline.text_encoder,resumed.text_encoder),(baseline.transformer,resumed.transformer)]:
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]


@pytest.mark.parametrize('joint',[False,True])
def test_public_relora_text_create_edit_yaml_and_cpu_merge(tmp_path,monkeypatch,joint):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',return_config=True,
        extra_training_options=dict(train_unet=joint,train_adapter=joint,train_text_encoder=True,text_encoder_lr=.0003,
            lora_rank=2,lora_alpha=3,lora_dtype='fp32',relora_merge_every=2,relora_merge_unit='steps',restart_warmup_steps=1,
            optimizer_reset_strategy='random_pruning',optimizer_pruning_ratio=.6))
    setting=process['network']['relora']
    trainer=ReLoRATrainer(model_path=process['model']['name_or_path'],output_dir=str(tmp_path/'api_cpu'),device='cpu',
        relora_merge_every=setting['merge_every'],relora_merge_unit=setting['merge_unit'],restart_warmup_steps=setting['restart_warmup_steps'],
        optimizer_reset_strategy=setting['optimizer_reset_strategy'],optimizer_pruning_ratio=setting['optimizer_pruning_ratio'],
        lora_rank=process['network']['linear'],lora_alpha=process['network']['linear_alpha'],train_text_encoder=True,
        train_unet=config['train_unet'],text_encoder_lr=config['text_encoder_lr'],lora_dtype=process['network']['lora_dtype'],
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=config)
    train(trainer,dataset(tmp_path),total_steps=2)
    assert trainer.merge_count==1
    assert {group['component'] for group in trainer.adapter.arch_param_groups(trainer.lora_layers)}==(
        {'unet','adapter','text_encoder'} if joint else {'text_encoder'})


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid','parent_hybrid'])
def test_te_only_relora_preserves_equipped_body_and_resume(tmp_path,profile):
    import json,shutil
    from safetensors.torch import save_file
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    model=package(tmp_path);restore_topology(model,topology(model,profile))
    save_file({key:value.cpu().contiguous() for key,value in model.state_dict().items()},str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'baseline'/'run');before=deepcopy(trainer.transformer.state_dict())
    train(trainer,dataset(tmp_path),total_steps=4)
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in trainer.output_dir.glob('*step_000002*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,resume='latest');train(resumed,dataset(tmp_path),'latest',total_steps=4)
    for key,value in trainer.text_encoder.state_dict().items():torch.testing.assert_close(value,resumed.text_encoder.state_dict()[key],atol=1e-6,rtol=1e-6)
    assert all(torch.equal(value,resumed.transformer.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('joint',[False,True])
def test_packed_text_targets_rejected_by_preflight(tmp_path,joint):
    from moss_image_text_training_test import pack_text
    from core.models.moss_image.training_options import preflight_training
    saved_components(tmp_path);pack_text(tmp_path)
    with pytest.raises(ValueError,match='floating text weights'):
        preflight_training(dict(base_model_path=str(tmp_path/'base'),train_text_encoder=True,train_unet=joint,
            train_adapter=joint,weight_dtype='fp32',lora_dtype='fp32',mixed_precision=False),method='relora')


def test_te_only_relora_can_keep_an_unowned_packed_body(tmp_path):
    import json
    from safetensors.torch import save_file,load_file
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.conversion import convert_shard
    saved_components(tmp_path)
    folder=tmp_path/'base'/'transformer';config=json.loads((folder/'config.json').read_text())
    config.update(dim=256,ffn_dim=256,num_heads=4)
    model=MOSSImageTransformer(**{key:value for key,value in config.items() if not key.startswith('_')})
    source=folder/'diffusion_pytorch_model.safetensors';save_file(model.state_dict(),str(source))
    (folder/'config.json').write_text(json.dumps(config));packed=folder/'packed.safetensors'
    result=convert_shard(source,packed,config,expected_keys=load_file(str(source)),provenance={'test':True})
    assert result['layers'];packed.replace(source)
    trainer=owner(tmp_path,tmp_path/'run');before=deepcopy(trainer.transformer.state_dict())
    train(trainer,dataset(tmp_path),total_steps=2)
    assert trainer.merge_count==1
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('failure',['missing','text_base','extra','alpha','nan','scope','ordinary_resume'])
def test_postmerge_text_contract_refuses_corruption_and_scope_changes(tmp_path,failure):
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from core.models.moss_image.relora import resume_path,file_digest
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run');train(trainer,dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));sidecar=resume_path(path)
    if failure=='missing':sidecar.unlink()
    elif failure=='text_base':
        file=tmp_path/'shared'/'text_encoder'/'model.safetensors';values=load_file(str(file))
        values[next(key for key,value in values.items() if value.is_floating_point())].add_(.01);save_file(values,str(file))
    elif failure in ('extra','alpha','nan'):
        values=load_file(str(path))
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        if failure=='extra':values['foreign.alpha']=torch.tensor(1.)
        elif failure=='alpha':values[next(key for key in values if key.endswith('.alpha'))].add_(1)
        else:values[next(key for key in values if key.endswith('lora_up.weight'))].fill_(float('nan'))
        save_file(values,str(path),metadata=metadata)
        values=load_file(str(sidecar))
        with safe_open(str(sidecar),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        metadata['artifact_sha256']=file_digest(path);save_file(values,str(sidecar),metadata=metadata)
    if failure=='ordinary_resume':
        from core.training.lora_trainer import LoRATrainer
        with pytest.raises(ValueError,match='ReLoRA'):
            LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',train_unet=False,
                train_text_encoder=True,lora_rank=2,lora_alpha=3,weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
                resume_from_checkpoint='latest',train_config=dict(train_adapter=False))
    else:
        with pytest.raises(ValueError):owner(tmp_path,tmp_path/'run',resume='latest',joint=failure=='scope')


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_cumulative_text_windows_use_production_generation(tmp_path,monkeypatch,operation):
    import moss_image_text_timeline_test as timeline
    parts=saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=True)
    train(trainer,dataset(tmp_path),total_steps=4)
    assert trainer.merge_count==2
    path=next(trainer.output_dir.glob('*step_000004.safetensors'))
    monkeypatch.setattr(timeline,'trained',lambda *_:(parts,path))
    timeline.test_production_switches_actual_context_and_keeps_phase_residency(tmp_path,operation,'heun','karras')


@pytest.mark.parametrize('change,accepted',[(dict(train_text_encoder=False),False),
    (dict(dit_rewiring_mode='configure'),True),(dict(architecture='anima'),False)])
def test_frozen_hybrid_relora_gate_matches_supported_ownership(tmp_path,change,accepted):
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from core.rewiring.training import validate_training_features
    values=dict(training_method='relora',dit_rewiring_mode='inherit',train_text_encoder=True,train_unet=False,
        train_adapter=False,dit_rewiring_spec=topology(package(tmp_path),'hybrid'))
    architecture=change.get('architecture','moss_image');values.update({key:value for key,value in change.items() if key!='architecture'})
    if accepted:
        assert validate_training_features(values,architecture) is None
    else:
        with pytest.raises(ValueError):validate_training_features(values,architecture)
