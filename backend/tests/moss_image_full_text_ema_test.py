"""Full Qwen EMA covers owned parameters and preserves update cadence on resume."""
from copy import deepcopy
import shutil
import pytest
import torch
from moss_image_loader_test import saved_components
from moss_image_full_text_test import owner,dataset,train


@pytest.mark.parametrize('joint',[False,True])
@pytest.mark.parametrize('every',[1,3])
def test_full_text_ema_has_independent_oracle_and_restorable_artifact(tmp_path,monkeypatch,joint,every):
    from core.models.moss_image.loader import load_components
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=joint,use_ema=True,ema_decay=.7,ema_update_every=every)
    initial={};updates=[];setup=trainer._setup_ema;update=trainer._update_ema
    def initialize():
        setup();initial.update({name:value.double().clone() for name,value in trainer.ema_shadow.items()})
        owned={id(p) for module in (trainer.transformer,trainer.text_encoder) for p in module.parameters() if p.requires_grad}
        assert {id(p) for _,p in trainer._ema_param_order}==owned
        assert any(name.startswith('text_encoder.') for name in initial)
        assert not any('visual.' in name for name in initial)
    def observe():
        step=len(updates)+1;updates.append(step)
        if step%every==0:
            decay=.7**every
            for name,param in trainer._ema_param_order:initial[name]=initial[name]*decay+param.detach().double()*(1-decay)
        update()
        for name,value in initial.items():torch.testing.assert_close(trainer.ema_shadow[name].double(),value,atol=1e-6,rtol=1e-6)
    monkeypatch.setattr(trainer,'_setup_ema',initialize);monkeypatch.setattr(trainer,'_update_ema',observe)
    train(trainer,dataset(tmp_path),total_steps=4)
    assert trainer._ema_step_counter==len(updates)==4
    live={name:deepcopy(getattr(trainer,name).state_dict()) for name in ('transformer','text_encoder')}
    trainer._save_ema_checkpoint(4,1)
    assert all(torch.equal(value,getattr(trainer,name).state_dict()[key]) for name,state in live.items() for key,value in state.items())
    path=next(trainer.output_dir.glob('run_ema_step_000004.safetensors'));loaded=load_components(path,torch_dtype=torch.float32)
    for name,_ in trainer._ema_param_order:
        component,key=name.split('.',1)
        assert component in ('transformer','text_encoder')
        torch.testing.assert_close(loaded[component].state_dict()[key],trainer.ema_shadow[name],atol=0,rtol=0)


@pytest.mark.parametrize('joint',[False,True])
@pytest.mark.parametrize('mnt,gas,total,step,every',[(1,1,5,2,3),(2,4,8,4,2)])
def test_full_text_ema_continuation_preserves_counter_and_shadow(tmp_path,joint,mnt,gas,total,step,every):
    saved_components(tmp_path);baseline=owner(tmp_path,tmp_path/'baseline'/'run',joint=joint,use_ema=True,ema_decay=.7,ema_update_every=every)
    data=dataset(tmp_path);options=dict(total_steps=total,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,save_every_n_steps=step)
    train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'run_step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,joint=joint,resume='latest',use_ema=True,ema_decay=.7,ema_update_every=every)
    train(resumed,data,'latest',**options)
    assert baseline._ema_step_counter==resumed._ema_step_counter==total//gas
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('joint',[False,True])
def test_live_preview_does_not_apply_or_change_ema(tmp_path,joint):
    from core.models.moss_image.training_sampling import generate_sample
    from core.models.moss_image.conditioning import encode_prompts
    from core.training.arch.base_arch import SampleContext
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=joint,use_ema=True,ema_decay=.7,ema_update_every=2)
    train(trainer,dataset(tmp_path),total_steps=3)
    before={name:deepcopy(getattr(trainer,name).state_dict()) for name in ('transformer','text_encoder')}
    shadow=deepcopy(trainer.ema_shadow);counter=trainer._ema_step_counter
    rng=torch.get_rng_state();modes=[(module,module.training) for name in ('transformer','text_encoder','vae') for module in getattr(trainer,name).modules()]
    expected,_=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=4096)
    observed=[];hook=trainer.transformer.register_forward_pre_hook(lambda _,args:observed.append(args[2].detach().clone()))
    try:result=generate_sample(trainer,SampleContext(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=1.,seed=19,sampler='euler',schedule_type='uniform'))
    finally:hook.remove()
    assert result is not None and observed
    for value in observed:torch.testing.assert_close(value,expected,atol=1e-6,rtol=1e-6)
    assert all(torch.equal(value,getattr(trainer,name).state_dict()[key]) for name,state in before.items() for key,value in state.items())
    assert all(torch.equal(value,trainer.ema_shadow[key]) for key,value in shadow.items())
    assert trainer._ema_step_counter==counter and torch.equal(rng,torch.get_rng_state())
    assert all(module.training==training for module,training in modes)


@pytest.mark.parametrize('joint',[False,True])
def test_bf16_ema_artifact_preserves_shadow_rounding_and_live_weights(tmp_path,joint):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    saved_components(tmp_path)
    trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',train_unet=joint,
        train_text_encoder=True,weight_dtype='bf16',training_dtype='bf16',output_dtype='bf16',mixed_precision=False,vae_dtype='fp32',
        train_config=dict(seed=17,train_adapter=joint,use_ema=True,ema_decay=.7,ema_update_every=2))
    train(trainer,dataset(tmp_path),total_steps=3)
    before=deepcopy(trainer.text_encoder.state_dict());trainer._save_ema_checkpoint(3,1)
    path=next(trainer.output_dir.glob('run_ema_step_000003.safetensors'));loaded=load_components(path,torch_dtype=torch.bfloat16)
    for name,_ in trainer._ema_param_order:
        component,key=name.split('.',1)
        assert torch.equal(loaded[component].state_dict()[key],trainer.ema_shadow[name].bfloat16())
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())


def test_failed_full_text_ema_writer_restores_live_state(tmp_path,monkeypatch):
    import core.models.common.quantized_export as export
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=True,use_ema=True,ema_decay=.7)
    train(trainer,dataset(tmp_path),total_steps=2)
    before={name:deepcopy(getattr(trainer,name).state_dict()) for name in ('transformer','text_encoder')}
    identities=[id(param) for _,param in trainer._ema_param_order];original=export.ShardWriter.add;seen=[]
    def fail(writer,key,value):
        if key.startswith('text_encoder.language_model.'):
            seen.append(key);raise OSError('injected Qwen write failure')
        return original(writer,key,value)
    monkeypatch.setattr(export.ShardWriter,'add',fail)
    trainer._save_ema_checkpoint(9,1)
    assert seen and trainer.run_name=='run'
    assert identities==[id(param) for _,param in trainer._ema_param_order]
    assert all(torch.equal(value,getattr(trainer,name).state_dict()[key]) for name,state in before.items() for key,value in state.items())
    assert not list(trainer.output_dir.glob('*000009*'))


def test_latest_full_resume_chooses_live_weights_over_ema(tmp_path):
    saved_components(tmp_path);baseline=owner(tmp_path,tmp_path/'run',joint=True,use_ema=True,ema_decay=.7)
    train(baseline,dataset(tmp_path),total_steps=3)
    assert list(baseline.output_dir.glob('run_ema_step_000003.safetensors'))
    resumed=owner(tmp_path,tmp_path/'run',joint=True,resume='latest',use_ema=True,ema_decay=.7)
    assert resumed.model_path.endswith('run_step_000003.safetensors')
    for name in ('transformer','text_encoder'):
        assert all(torch.equal(value,getattr(resumed,name).state_dict()[key]) for key,value in getattr(baseline,name).state_dict().items())


@pytest.mark.parametrize('joint',[False,True])
def test_public_full_text_ema_options_reach_actual_cpu_training(tmp_path,monkeypatch,joint):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from core.training.full_parameter_trainer import FullParameterTrainer
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',return_config=True,
        extra_training_options=dict(train_unet=joint,train_adapter=joint,train_text_encoder=True,text_encoder_lr=.0003,
            use_ema=True,ema_decay=.7,ema_update_every=3,ema_device='cpu'))
    trainer=FullParameterTrainer(model_path=process['model']['name_or_path'],output_dir=str(tmp_path/'api_cpu'),device='cpu',
        train_unet=joint,train_text_encoder=True,text_encoder_lr=config['text_encoder_lr'],weight_dtype='fp32',training_dtype='fp32',
        output_dtype='fp32',mixed_precision=False,vae_dtype='fp32',train_config=config)
    train(trainer,dataset(tmp_path),total_steps=3)
    assert trainer._ema_step_counter==3 and trainer.ema_update_every==3
    assert any(name.startswith('text_encoder.') for name in trainer.ema_shadow)
    assert list(trainer.output_dir.glob('*_ema_step_000003.safetensors'))


def test_sharded_full_text_ema_reloads_and_generates(tmp_path,monkeypatch):
    import core.models.common.quantized_export as export
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',joint=True,use_ema=True,ema_decay=.7,ema_update_every=2)
    monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    train(trainer,dataset(tmp_path),total_steps=2,save_every_n_steps=2)
    path=next(trainer.output_dir.glob('run_ema_step_000002.safetensors.index.json'))
    loaded=load_components(path,torch_dtype=torch.float32)
    for name,_ in trainer._ema_param_order:
        component,key=name.split('.',1)
        assert torch.equal(loaded[component].state_dict()[key],trainer.ema_shadow[name])
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='full-ema',source_type='safetensors',source=str(path))
    images,_,_=manager.generate_txt2img(params(steps=2,cfg_scale=1.,sampler='euler',schedule_type='uniform'))
    assert len(images)==1 and images[0].mode=='RGB'


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid','parent_hybrid'])
def test_equipped_full_text_ema_restores_all_owned_parameters(tmp_path,profile):
    import json
    from safetensors.torch import save_file
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from core.models.moss_image.loader import load_components
    model=package(tmp_path);restore_topology(model,topology(model,profile))
    save_file({key:value.cpu().contiguous() for key,value in model.state_dict().items()},str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',joint=True,use_ema=True,ema_decay=.7,ema_update_every=2)
    train(trainer,dataset(tmp_path),total_steps=3)
    path=next(trainer.output_dir.glob('run_ema_step_000003.safetensors'));loaded=load_components(path,torch_dtype=torch.float32)
    assert loaded['transformer']._residual_unet_spec==trainer.transformer._residual_unet_spec
    for name,_ in trainer._ema_param_order:
        component,key=name.split('.',1)
        assert torch.equal(loaded[component].state_dict()[key],trainer.ema_shadow[name]),name
