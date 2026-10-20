"""Actual native MOSS Full refiner ownership and shared continuation contracts."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from PIL import Image

from core.models.moss_image.local_refiner import configure_training,prepare_training
from core.training.full_parameter_trainer import FullParameterTrainer
from moss_image_local_refiner_test import saved,codec
from moss_image_loader_test import saved_components

OPTIONS=dict(latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,latent_refiner_lr_factor=.3)


@pytest.mark.parametrize('mode',['joint','refiner_only'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,2),(2,4,8,2)])
def test_actual_full_continuation(tmp_path,monkeypatch,mode,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',mnt,gas,total,checkpoint,
        refiner_options=dict(OPTIONS,latent_refiner_training_mode=mode))


def owner(tmp_path,monkeypatch,mode,**extra):
    from api.arch_capabilities import TRAINING_UNSUPPORTED
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    monkeypatch.setitem(TRAINING_UNSUPPORTED,'moss_image',{})
    saved_components(tmp_path)
    return FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(OPTIONS,latent_refiner_training_mode=mode,seed=17,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',**extra))


def dataset(tmp_path):
    path=tmp_path/'image.png';Image.new('RGB',(32,32),(80,110,40)).save(path)
    return SimpleNamespace(unique_id='moss-refiner',dataset_root=tmp_path,
        items=[dict(image_path=str(path),caption='a cat',width=32,height=32)],reload_for_epoch=lambda **kw:None)


def train(trainer,tmp_path,total=2,**options):
    values=dict(num_epochs=12,total_steps=total,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=0,sample_prompts=[],enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    values.update(options)
    trainer.train([dataset(tmp_path)],**values)


@pytest.mark.parametrize('mode',['joint','refiner_only'])
def test_real_training_scope_independent_lr_and_fp32_branch(tmp_path,monkeypatch,mode):
    trainer=owner(tmp_path,monkeypatch,mode)
    model=trainer.transformer
    assert model.local_refiner_training_mode==mode
    groups=trainer.adapter.arch_param_groups()
    branch_group=next(group for group in groups if group['name']=='latent_detail_refiner')
    assert branch_group['lr']==trainer.unet_lr*.3
    assert len({id(p) for group in groups for p in group['params']})==sum(len(group['params']) for group in groups)
    initial={name:p.detach().clone() for name,p in model.named_parameters()}
    vae=deepcopy(trainer.vae.state_dict());te=deepcopy(trainer.text_encoder.state_dict())
    train(trainer,tmp_path)
    changed={name for name,p in model.named_parameters() if not torch.equal(p,initial[name])}
    assert any(name.startswith('latent_detail_refiner.') for name in changed)
    assert any(not name.startswith('latent_detail_refiner.') for name in changed)==(mode=='joint')
    assert all(p.dtype==torch.float32 for p in model.latent_detail_refiner.parameters())
    assert all(torch.equal(value,trainer.vae.state_dict()[name]) for name,value in vae.items())
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[name]) for name,value in te.items())


@pytest.mark.parametrize('action',['off','detach'])
def test_remove_saved_branch_is_explicit_and_complete(tmp_path,action):
    model,path,_,_=saved(tmp_path)
    trainer=SimpleNamespace(transformer=model,model_path=str(path),config=dict(latent_refiner=action),trains_base_weights=True)
    configure_training(trainer)
    assert not hasattr(model,'latent_detail_refiner')
    assert trainer.local_refiner_detached
    assert all('latent_detail_refiner' not in name for name in model.state_dict())


def test_saved_mode_inheritance_and_base_only_gradients(tmp_path):
    _,path,_,_=saved(tmp_path,mode='base_only')
    from core.models.moss_image.model import load_transformer
    model=load_transformer(path,dtype=torch.float32)
    trainer=SimpleNamespace(transformer=model,model_path=str(path),vae=codec(),train_unet=True,trains_base_weights=True,
        config=dict(latent_refiner='inherit',bundle_vae=True,_local_refiner_mode_explicit=False))
    configure_training(trainer);prepare_training(model)
    assert model.local_refiner_training_mode=='base_only'
    assert all(not p.requires_grad for p in model.latent_detail_refiner.parameters())
    from moss_image_native_test import inputs
    model(*inputs()).sample.square().mean().backward()
    assert any(p.grad is not None for p in model.layers.parameters())
    assert all(p.grad is None for p in model.latent_detail_refiner.parameters())


@pytest.mark.parametrize('width,policy',[(9,'preserve'),(3,'truncate')])
def test_width_migration_preserves_manifest_and_pending_guard(tmp_path,width,policy):
    from core.training.local_refiner import guard_resume_state
    model,path,_,_=saved(tmp_path)
    previous=deepcopy(model.local_refiner_manifest)
    trainer=SimpleNamespace(transformer=model,model_path=str(path),train_unet=True,trains_base_weights=True,
        config=dict(latent_refiner='inherit',latent_refiner_width=width,latent_refiner_resize_policy=policy,bundle_vae=True))
    configure_training(trainer)
    assert model.latent_detail_refiner.spec.width==width
    assert trainer.local_refiner_resize['source_manifest']==previous
    assert model.local_refiner_manifest['resizes'][-1]['to_width']==width
    with pytest.raises(ValueError,match='optimizer boundary'):
        guard_resume_state(trainer,dict(global_step=1,gradient_accumulation_steps=2,
            local_refiner_state=dict(manifest=previous,mode='joint')))



def continued(root,source,step,folder,mode,*,action='inherit',width=0,policy='preserve'):
    import shutil
    destination=root/folder/'run';destination.mkdir(parents=True)
    for path in source.output_dir.glob(f'run_step_{step:06d}*'):
        shutil.copy2(path,destination/path.name)
    return FullParameterTrainer(model_path=str(root/'base'),output_dir=str(destination),device='cpu',
        resume_from_checkpoint='latest',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
        mixed_precision=False,attention_backend='native',train_config=dict(OPTIONS,seed=17,
            latent_refiner=action,latent_refiner_width=width,latent_refiner_resize_policy=policy,
            latent_refiner_training_mode=mode,use_ema=True,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))


def test_actual_joint_refiner_base_joint_mode_parking_and_ema(tmp_path,monkeypatch):
    source=owner(tmp_path,monkeypatch,'joint',use_ema=True)
    train(source,tmp_path)
    model=source.transformer
    base=next(p for name,p in model.named_parameters() if name.startswith('layers.'))
    base_name=source._build_ema_param_name_map()[id(base)]
    base_state=deepcopy(source.optimizer.state[base])
    base_weights={name:p.detach().clone() for name,p in model.named_parameters() if not name.startswith('latent_detail_refiner.')}
    branch_only=continued(tmp_path,source,2,'branch','refiner_only')
    train(branch_only,tmp_path,total=4,resume_from_checkpoint='latest')
    assert branch_only._optimizer_update_step==4
    for name,value in base_weights.items():assert torch.equal(value,dict(branch_only.transformer.named_parameters())[name])
    parked=branch_only._local_refiner_parked['entries'][base_name]['state']
    for key,value in base_state.items():torch.testing.assert_close(parked[key],value,rtol=0,atol=0)
    assert set(source.ema_shadow)==set(branch_only.ema_shadow)
    branch_weights=deepcopy(branch_only.transformer.latent_detail_refiner.state_dict())
    base_only=continued(tmp_path,branch_only,4,'base-only','base_only')
    train(base_only,tmp_path,total=6,resume_from_checkpoint='latest')
    assert base_only._optimizer_update_step==6
    for name,value in branch_weights.items():assert torch.equal(value,base_only.transformer.latent_detail_refiner.state_dict()[name])
    live=dict(base_only.transformer.named_parameters())[base_name.split('.',1)[1]]
    assert int(base_only.optimizer.state[live]['step'])==int(base_state['step'])+2
    both=continued(tmp_path,base_only,6,'both','joint')
    train(both,tmp_path,total=8,resume_from_checkpoint='latest')
    assert both._optimizer_update_step==8 and not both._local_refiner_parked['entries']
    assert set(both.ema_shadow)==set(source.ema_shadow)
    assert all(torch.isfinite(value).all() for value in both.ema_shadow.values())


@pytest.mark.parametrize('change',['detach','expand','shrink'])
def test_actual_boundary_change_retains_base_moments_and_valid_export(tmp_path,monkeypatch,change):
    from core.models.moss_image.model import load_transformer
    source=owner(tmp_path,monkeypatch,'joint',use_ema=True)
    train(source,tmp_path)
    if change=='detach':target=continued(tmp_path,source,2,'changed','joint',action='detach')
    else:target=continued(tmp_path,source,2,'changed','joint',width=9 if change=='expand' else 3,
        policy='preserve' if change=='expand' else 'truncate')
    train(target,tmp_path,total=4,resume_from_checkpoint='latest')
    assert target._optimizer_update_step==4
    for name,parameter in target.transformer.named_parameters():
        if name.startswith('latent_detail_refiner.'):
            assert int(target.optimizer.state[parameter]['step'])==2
        else:assert int(target.optimizer.state[parameter]['step'])==4
    latest=target.output_dir/'run_step_000004.safetensors'
    restored=load_transformer(latest,dtype=torch.float32)
    if change=='detach':
        assert not hasattr(restored,'latent_detail_refiner')
        assert all('latent_detail_refiner' not in name for name in target.ema_shadow)
    else:
        assert restored.latent_detail_refiner.spec.width==(9 if change=='expand' else 3)
        for name,value in restored.latent_detail_refiner.state_dict().items():
            assert torch.equal(value,target.transformer.latent_detail_refiner.state_dict()[name])
        assert all(value.shape==dict(target.transformer.named_parameters())[name.split('.',1)[1]].shape
            for name,value in target.ema_shadow.items())



@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_public_full_create_edit_and_yaml(tmp_path,monkeypatch,mode):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',
        extra_training_options=dict(OPTIONS,latent_refiner_training_mode=mode))


@pytest.mark.parametrize('action',['inherit','off','detach'])
def test_public_equipped_create_edit_and_yaml(tmp_path,monkeypatch,action):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    model,path,_,_=saved(tmp_path,mode='base_only')
    _,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',
        model_path_override=str(path),return_config=True,extra_training_options=dict(latent_refiner=action,bundle_vae=True))
    if action=='inherit':assert config['latent_refiner_training_mode']=='base_only'


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_actual_training_png_preview_restores_all_modes(tmp_path,monkeypatch,mode):
    from core.training.arch.base_arch import SampleContext
    from core.models.moss_image.training_sampling import generate_sample
    initial='joint' if mode=='base_only' else mode
    trainer=owner(tmp_path,monkeypatch,initial)
    if mode=='base_only':
        trainer.transformer.local_refiner_training_mode=mode
        with torch.no_grad():trainer.transformer.latent_detail_refiner.out.weight.normal_(std=.01)
        prepare_training(trainer.transformer)
    before=[(module,module.training) for module in trainer.transformer.modules()]
    args=SampleContext(prompt='a cat',negative_prompt='',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=17,
        sampler='euler',schedule_type='uniform')
    result=generate_sample(trainer,args)
    assert isinstance(result,Image.Image) and result.size==(32,32)
    assert all(module.training==mode_before for module,mode_before in before)
    train(trainer,tmp_path,sample_every_n_steps=1,sample_image_format='png',
        sample_prompts=[dict(positive='a cat')],sample_width=32,sample_height=32,
        sample_steps=2,sample_guidance_scale=3.,sample_seed=17)
    paths=list(trainer.output_dir.rglob('*.png'))
    assert paths
    for path in paths:
        with Image.open(path) as preview:assert preview.format=='PNG' and preview.size==(32,32)



@pytest.mark.parametrize('change',['mode','detach','width'])
def test_actual_pending_gas_refuses_scope_changes_without_source_mutation(tmp_path,monkeypatch,change):
    import hashlib
    source=owner(tmp_path,monkeypatch,'joint')
    train(source,tmp_path,total=4,multi_noise_timesteps=2,gradient_accumulation_steps=4,
        max_step_saves_to_keep=4,max_optimizer_saves_to_keep=4)
    original={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.output_dir.glob('run_step_000002*')}
    assert original
    with pytest.raises((ValueError,RuntimeError),match='optimizer boundary'):
        continued(tmp_path,source,2,'invalid','refiner_only' if change=='mode' else 'joint',
            action='detach' if change=='detach' else 'inherit',width=9 if change=='width' else 0)
    assert original=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.output_dir.glob('run_step_000002*')}


def test_packed_native_source_materializes_once_before_refiner_attach(tmp_path,monkeypatch):
    import json,shutil,hashlib
    from core.models.moss_image.conversion import convert_shard
    from core.adapters import count_quantized_linears
    from core.models.moss_image.model import CONFIG_FIELDS,MOSSImageTransformer
    from safetensors.torch import save_file
    from api.arch_capabilities import TRAINING_UNSUPPORTED
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    components=saved_components(tmp_path)
    config={key:components['transformer'].config[key] for key in CONFIG_FIELDS}
    config.update(dim=256,ffn_dim=256,num_heads=4)
    model=MOSSImageTransformer(**config)
    native=tmp_path/'native.safetensors'
    save_file(model.state_dict(),str(native),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(config)))
    convert_shard(native,tmp_path/'packed.safetensors',config,expected_keys=model.state_dict(),provenance={'test':True})
    root=tmp_path/'packed_base'/'transformer';root.mkdir(parents=True)
    shutil.copy2(tmp_path/'packed.safetensors',root/'diffusion_pytorch_model.safetensors')
    (root/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
    packed_hash=hashlib.sha256((tmp_path/'packed.safetensors').read_bytes()).hexdigest()
    trainer=FullParameterTrainer(model_path=str(tmp_path/'packed_base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(OPTIONS,seed=17,full_finetune_dequantize_int8_base=True))
    assert trainer.moss_full_dequantized_from_int8
    assert count_quantized_linears(trainer.transformer)==0
    assert hasattr(trainer.transformer,'latent_detail_refiner')
    train(trainer,tmp_path)
    assert packed_hash==hashlib.sha256((tmp_path/'packed.safetensors').read_bytes()).hexdigest()


@pytest.mark.parametrize('options',[
    dict(bundle_vae=False),dict(train_unet=False),dict(repa_enable=True,latent_refiner_training_mode="refiner_only"),dict(tread_enable=True,tread_drop_ratio=1),
    dict(blockskip_enable=True,blockskip_front=-1),dict(block_skip_rate=.5),dict(blocks_to_swap=1,block_swap_h2d_only=True),dict(torch_compile='invalid',blocks_to_swap=1),
    dict(latent_refiner_lr_factor=True),
    dict(latent_refiner_lr_factor=float('nan')),dict(latent_refiner_width=-1),dict(latent_refiner_training_mode='wrong'),
])
def test_enabled_options_refuse_unaccepted_cross_products(options):
    from core.models.moss_image.local_refiner import validate_options
    values=dict(OPTIONS,training_method='full_finetune');values.update(options)
    with pytest.raises(ValueError):validate_options(values)


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_compiled_host_gradient_refiner_policy_is_accepted(mode):
    from core.models.moss_image.local_refiner import validate_options
    validate_options(dict(OPTIONS,training_method='full_finetune',latent_refiner_training_mode=mode,
        torch_compile='default',blocks_to_swap=1,block_swap_h2d_only=False))


@pytest.mark.parametrize('first_mode,next_mode',[('base_only','refiner_only'),('refiner_only','base_only')])
def test_fresh_equipped_single_scope_keeps_untrained_inactive_ownership(tmp_path,monkeypatch,first_mode,next_mode):
    seed=owner(tmp_path,monkeypatch,'joint')
    with torch.no_grad():seed.transformer.latent_detail_refiner.out.weight.normal_(std=.01)
    artifact=seed.adapter.write_checkpoint(0,0,tmp_path/'equipped.safetensors')
    source=FullParameterTrainer(model_path=str(artifact),output_dir=str(tmp_path/'fresh'/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(OPTIONS,seed=17,latent_refiner='inherit',latent_refiner_training_mode=first_mode,use_ema=True))
    train(source,tmp_path)
    inactive=source._local_refiner_parked['entries']
    assert inactive and all(record['state'] is None for record in inactive.values())
    assert len(source.ema_shadow)==len(list(source.transformer.parameters()))
    target=continued(tmp_path,source,2,'activate',next_mode)
    train(target,tmp_path,total=4,resume_from_checkpoint='latest')
    active_params=[p for group in target.optimizer.param_groups for p in group['params']]
    assert all(int(target.optimizer.state[p]['step'])==2 for p in active_params)
    assert target._optimizer_fresh_param_ids[id(target.optimizer)]=={id(p) for p in active_params}
    assert len(target.ema_shadow)==len(source.ema_shadow)


def test_unseeded_fresh_base_only_checkpoint_and_activation(tmp_path,monkeypatch):
    from core.models.moss_image.model import load_transformer
    target=owner(tmp_path,monkeypatch,'base_only')
    initial=deepcopy(target.transformer.state_dict())
    train(target,tmp_path)
    branch=target.transformer.latent_detail_refiner
    assert not branch.out.weight.count_nonzero()
    assert all(not p.requires_grad for p in branch.parameters())
    assert all(torch.equal(v,target.transformer.state_dict()[k]) for k,v in initial.items() if k.startswith('latent_detail_refiner.'))
    assert any(not torch.equal(v,target.transformer.state_dict()[k]) for k,v in initial.items() if not k.startswith('latent_detail_refiner.'))
    checkpoint=target.output_dir/'run_step_000002.safetensors'
    loaded=load_transformer(checkpoint,dtype=torch.float32)
    assert loaded.local_refiner_saved_mode=='base_only'
    assert not loaded.latent_detail_refiner.out.weight.count_nonzero()
    loaded.local_refiner_training_mode='joint';prepare_training(loaded)
    assert all(p.requires_grad for p in loaded.latent_detail_refiner.parameters())
