"""Actual Qwen language-adapter training and reversible inference ownership."""
from copy import deepcopy
import pytest
import torch
from core.training.lora_trainer import LoRATrainer
from core.models.moss_image.text_adapters import targets
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train


def owner(tmp_path,folder,*,joint=False,resume=None,algorithm='lora',decompose=False,checkpointing=False,dtype='fp32',mixed=False,**changes):
    return LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',lora_rank=2,lora_alpha=2,
        train_unet=joint,train_text_encoder=True,weight_dtype=dtype,training_dtype=dtype,vae_dtype='fp32',
        lora_dtype='fp32',mixed_precision=mixed,text_encoder_lr=.0003,adapter_algorithm=algorithm,
        weight_decompose=decompose,resume_from_checkpoint=resume,
        train_config=dict(seed=17,train_adapter=joint,gradient_checkpointing=checkpointing,text_encoder_lr=.0003,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu',**changes))


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('joint',[False,True])
def test_real_qwen_adapters_update_and_preserve_frozen_components(tmp_path,algorithm,decompose,joint):
    saved_components(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',joint=joint,algorithm=algorithm,decompose=decompose,
        guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    assert list(targets(trainer.text_encoder))
    before=deepcopy(trainer.text_encoder.state_dict());dit=deepcopy(trainer.transformer.state_dict());vae=deepcopy(trainer.vae.state_dict())
    branches={name:layer for name,layer in trainer.lora_layers.items() if name.startswith('lora_unet_text_encoder__')}
    assert branches and len(branches)==len(list(targets(trainer.text_encoder)))
    assert all(trainer.adapter.lora_components[name]=='text_encoder' for name in branches)
    groups=trainer.adapter.arch_param_groups(trainer.lora_layers)
    assert next(group for group in groups if group['component']=='text_encoder')['lr']==.0003
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    changed={key for key,value in trainer.text_encoder.state_dict().items() if not torch.equal(value,before[key])}
    assert changed and all('lora_' in key or 'hada_' in key or 'lokr_' in key or 'dora_' in key for key in changed)
    assert any(not torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in dit.items())==joint
    assert all(torch.equal(value,trainer.vae.state_dict()[key]) for key,value in vae.items())
    assert not any('visual.' in key for key in changed)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_generation_text_component_applies_saved_branch_and_restores_encoder(tmp_path,algorithm,decompose):
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    parts=saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,decompose=decompose)
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    encoder=parts['text_encoder'];model=parts['transformer']
    def encode():return encode_prompts(encoder,parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)[0]
    expected=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    baseline=encode();frozen=deepcopy(encoder.state_dict())
    session=make_session(lambda value:value,lambda *args:None)
    load_session(session,[dict(path=str(path),strength=1.)],model,component(model),[text_component(encoder)])
    actual=encode();torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    assert not torch.equal(actual,baseline)
    session.release();torch.testing.assert_close(encode(),baseline,atol=0,rtol=0)
    assert all(torch.equal(value,encoder.state_dict()[key]) for key,value in frozen.items())


def pack_text(tmp_path):
    import json
    from safetensors.torch import load_file
    from core.models.moss_image.conversion import convert_shard
    root=tmp_path/'shared'/'text_encoder';source=root/'model.safetensors';target=root/'packed.safetensors'
    result=convert_shard(source,target,json.loads((root/'config.json').read_text()),expected_keys=load_file(str(source)),
        provenance={'test':True},component='text_encoder')
    target.replace(source)
    assert result['layers']


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_packed_qwen_adapters_receive_gradients_without_training_codes(tmp_path,algorithm,checkpointing):
    saved_components(tmp_path);pack_text(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,checkpointing=checkpointing)
    before=deepcopy(trainer.text_encoder.state_dict())
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    changed={key for key,value in trainer.text_encoder.state_dict().items() if not torch.equal(value,before[key])}
    assert changed and all('lora_' in key or 'hada_' in key or 'lokr_' in key for key in changed)
    codes={key:value for key,value in before.items() if value.dtype==torch.int8}
    assert codes and all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in codes.items())


def test_packed_qwen_dora_is_refused(tmp_path):
    saved_components(tmp_path);pack_text(tmp_path)
    with pytest.raises(ValueError,match='floating Qwen'):owner(tmp_path,tmp_path/'run',decompose=True)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('joint',[False,True])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,1),(2,4,8,2)])
def test_qwen_adapter_weights_and_optimizer_resume_exactly(tmp_path,joint,mnt,gas,total,step,algorithm,decompose):
    import shutil
    saved_components(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',joint=joint,checkpointing=True,algorithm=algorithm,decompose=decompose,
        cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=False,guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    opts=dict(total_steps=total,save_every_n_steps=step,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,
        text_encoding_mode='onthefly_gpu')
    data=dataset(tmp_path);train(baseline,data,**opts)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'run_step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,joint=joint,resume='latest',checkpointing=True,algorithm=algorithm,decompose=decompose,
        cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=False,guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    train(resumed,data,'latest',**opts)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==total//gas
    for name,layer in baseline.lora_layers.items():
        for key,value in layer.export_tensors().items():torch.testing.assert_close(value,resumed.lora_layers[name].export_tensors()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]


def test_null_condition_tracks_live_qwen_weights_without_updating_cache(tmp_path):
    from core.models.moss_image.text_adapters import null_rows
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    before,mask=null_rows(trainer,2,'cpu',torch.float32)
    assert not before.requires_grad and before.shape[0]==2 and mask.dtype==torch.bool
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    after,_=null_rows(trainer,2,'cpu',torch.float32)
    assert not torch.equal(before,after)


@pytest.mark.parametrize('method',['full_finetune','relora','controlnet'])
def test_unported_qwen_methods_remain_explicit(method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='requires LoRA'):preflight_training(dict(train_text_encoder=True),method=method)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_public_te_only_lora_create_edit_and_yaml(tmp_path,monkeypatch,algorithm,decompose):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',algorithm=algorithm,decompose=decompose,extra_training_options=dict(
        train_text_encoder=True,train_unet=False,train_adapter=False,text_encoder_lr=.0003,text_encoding_mode='onthefly_gpu'))


def test_production_generation_applies_te_flags_and_cleans_up(tmp_path):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    parts=saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    original=deepcopy(parts['text_encoder'].state_dict())
    def generate(**options):
        clean=[]
        images,_,_=manager.generate_txt2img(params(**options),step_callback=lambda i,t,value:clean.append(value.clone()))
        return images,clean
    baseline,plain=generate()
    active,conditioned=generate(loras=[dict(path=str(path),strength=1.)])
    assert any(not torch.equal(a,b) for a,b in zip(plain,conditioned))
    inactive,disabled=generate(loras=[dict(path=str(path),strength=1.,apply_to_text_encoder=False)])
    assert all(torch.equal(a,b) for a,b in zip(plain,disabled)) and inactive[0].tobytes()==baseline[0].tobytes()
    final,after=generate()
    assert all(torch.equal(a,b) for a,b in zip(plain,after)) and final[0].tobytes()==baseline[0].tobytes()
    assert all(torch.equal(value,parts['text_encoder'].state_dict()[key]) for key,value in original.items())


def test_te_only_adapter_does_not_install_or_remove_dit_topology(tmp_path):
    from core.models.moss_image.lora import component,make_session
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_control_training_test import equip_unet
    from core.models.moss_image.loader import load_components
    equip_unet(tmp_path,parent=True)
    trainer=owner(tmp_path,tmp_path/'run');train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000001.safetensors'))
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    model=parts['transformer'];before=deepcopy(model.state_dict());spec=deepcopy(model._residual_unet_spec)
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path))],model,component(model),[text_component(parts['text_encoder'])])
    assert model._residual_unet_spec==spec and all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    session.release();assert model._residual_unet_spec==spec
    resumed=owner(tmp_path,tmp_path/'run',resume='latest')
    assert resumed.transformer._residual_unet_spec==spec


@pytest.mark.parametrize('mutation',['text','tokenizer','dit'])
def test_te_resume_refuses_changed_frozen_dependencies(tmp_path,mutation):
    import json
    from safetensors.torch import load_file,save_file
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    if mutation=='tokenizer':
        path=tmp_path/'shared'/'tokenizer'/'tokenizer_config.json'
        value=json.loads(path.read_text());value['chat_template']='user {{ messages[0]["content"] }} assistant assistant'
        path.write_text(json.dumps(value))
    else:
        path=(tmp_path/'shared'/'text_encoder'/'model.safetensors' if mutation=='text' else tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors')
        values=load_file(str(path));values[next(key for key,value in values.items() if value.is_floating_point())].add_(.01)
        save_file(values,str(path))
    with pytest.raises(ValueError,match='same frozen base and tokenizer'):owner(tmp_path,tmp_path/'run',resume='latest')


def test_te_windows_and_missing_component_are_refused_before_mutation(tmp_path):
    from core.models.moss_image.lora import component,make_session
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    parts=saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000001.safetensors'));model=parts['transformer'];te=parts['text_encoder']
    before=deepcopy(te.state_dict())
    with pytest.raises(ValueError,match='loaded text encoder'):
        load_session(make_session(lambda value:value,lambda *a:None),[dict(path=str(path))],model,component(model))
    from core.adapters import AdapterRefusal
    with pytest.raises(AdapterRefusal,match='full step range'):
        load_session(make_session(lambda value:value,lambda *a:None),[dict(path=str(path),step_range=[0,500])],model,component(model),[text_component(te)])
    assert all(torch.equal(value,te.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('profile',['residual','gated_zero','hybrid','parent_hybrid'])
def test_te_only_training_preserves_equipped_topology_payload(tmp_path,profile):
    import json
    from safetensors.torch import save_file
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.residual_unet import restore_topology,native_config,model_topology_metadata
    model=package(tmp_path)
    restore_topology(model,topology(model,'gated' if profile=='gated_zero' else profile))
    root=tmp_path/'base'/'transformer'
    save_file(model.state_dict(),str(root/'diffusion_pytorch_model.safetensors'),metadata=dict(model_type='moss_image',
        moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',checkpointing=True)
    before=deepcopy(trainer.transformer.state_dict());original=deepcopy(trainer.text_encoder.state_dict())
    assert 'rewiring_modules' not in trainer.lora_layers
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
    assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in original.items())
    resumed=owner(tmp_path,tmp_path/'run',resume='latest',checkpointing=True)
    assert resumed.transformer._residual_unet_spec==trainer.transformer._residual_unet_spec


def test_text_groups_inspection_and_block_weights(tmp_path):
    from core.models.moss_image.lora import component,make_session
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    from core.extensions.lora_manager import classify_lora_keys
    from safetensors.torch import load_file
    parts=saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000001.safetensors'));tensor=load_file(str(path))
    info=classify_lora_keys(tensor)
    assert info==dict(arch='moss_image',blocks=['QTE00','QTE01'])
    def encode():return encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)[0]
    baseline=encode()
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path),unet_layer_weights={'QTE00':0.,'QTE01':0.})],
        parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    torch.testing.assert_close(encode(),baseline,atol=0,rtol=0);session.release()


def test_current_null_teacher_avoids_cached_encoder_and_restores_modes(tmp_path,monkeypatch):
    from core.models.moss_image.text_adapters import null_rows
    from core.training import guidance_loss
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    modes=[(module,module.training) for module in trainer.text_encoder.modules()]
    value,_=null_rows(trainer,1,'cpu',torch.float32)
    assert not value.requires_grad and all(module.training==mode for module,mode in modes)
    def stale(*args,**kwargs):raise AssertionError('run-cached teacher encoding used during TE training')
    monkeypatch.setattr(guidance_loss,'null_rows',stale)
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')


@pytest.mark.parametrize('change',[dict(train_unet=True,train_adapter=True),dict(train_unet=False,train_adapter=True)])
def test_qwen_resume_refuses_changed_component_scope(tmp_path,change):
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    from core.training.lora_trainer import LoRATrainer
    with pytest.raises(ValueError,match='same DiT/caption/Qwen'):
        LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),resume_from_checkpoint='latest',
            device='cpu',lora_rank=2,lora_alpha=2,train_text_encoder=True,weight_dtype='fp32',training_dtype='fp32',
            vae_dtype='fp32',mixed_precision=False,train_unet=change['train_unet'],
            train_config=dict(seed=17,train_adapter=change['train_adapter']))


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_bf16_qwen_keeps_adapter_masters_and_gradients_fp32(tmp_path,packed,algorithm):
    saved_components(tmp_path)
    if packed:pack_text(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,dtype='bf16',mixed=True,checkpointing=True,
        guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    initial={name:{key:value.clone() for key,value in layer.export_tensors().items()} for name,layer in trainer.lora_layers.items()}
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    updated=[]
    for name,layer in trainer.lora_layers.items():
        for key,value in layer.export_tensors().items():
            assert value.dtype==torch.float32 and torch.isfinite(value).all()
            updated.append(not torch.equal(value,initial[name][key]))
    assert any(updated)


@pytest.mark.parametrize('joint',[False,True])
def test_qwen_training_previews_keep_live_branches_and_continue_updates(tmp_path,joint):
    from PIL import Image
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=joint)
    branches={name:layer for name,layer in trainer.lora_layers.items() if name.startswith('lora_unet_text_encoder__')}
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu',
        sample_every_n_steps=1,sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=1.,
        sample_image_format='png',sample_prompts=[dict(positive='a cat')])
    assert len(list((trainer.output_dir/'samples').glob('*.png')))>=2
    for file in (trainer.output_dir/'samples').glob('*.png'):
        with Image.open(file) as image:assert image.size==(32,32)
    assert trainer._optimizer_update_step==2
    assert all(trainer.lora_layers[name] is layer for name,layer in branches.items())
    assert all(parameter.requires_grad for layer in branches.values() for parameter in layer.trainable_parameters())
