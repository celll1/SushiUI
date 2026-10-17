"""Shared-draw sigma-null labels, live conditioning and continuation on CPU."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train
from core.models.moss_image.cfg_null import validate_sigma_schedule,sigma_recipe

OPTIONS=dict(qwen_cfg_null_sigma_schedule=True,cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=True,
    guidance_loss_weight=.5,guidance_loss_mix_mode='stochastic')


def owner(root,folder,scope,*,partition=False,resume=None,dtype='fp32',mixed=False):
    config=dict(seed=17,gradient_checkpointing=True,**OPTIONS)
    if partition:config.update(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2)
    if scope=='control':
        from moss_image_control_training_test import owner as control
        return control(root,folder,resume,train_config=config)
    if scope=='relora':
        from moss_image_relora_accumulation_test import owner as relora
        return relora(root,folder,'joint',gas=2,extra=config,resume=resume)
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    cls=FullParameterTrainer if scope.startswith('full') else LoRATrainer
    live=scope.endswith('live')
    config.update(train_adapter=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu' if live else 'swap_onthefly')
    return cls(model_path=str(root/'base'),output_dir=str(folder),device='cpu',weight_dtype=dtype,training_dtype=dtype,
        vae_dtype='fp32',mixed_precision=mixed,attention_backend='native',train_text_encoder=live,
        resume_from_checkpoint=resume,train_config=config,**({} if cls is FullParameterTrainer else dict(lora_rank=2,lora_alpha=2)))


@pytest.mark.parametrize('scope',['lora','full','lora_live','full_live','control','relora'])
@pytest.mark.parametrize('mnt',[1,2])
@pytest.mark.parametrize('partition',[False,True])
def test_actual_shared_draw_labels_and_conditioning(tmp_path,monkeypatch,scope,mnt,partition,per_mnt=True,dtype='fp32',mixed=False):
    from core.training.ops import moss_image_ops as ops,qwen_image_21_ops as qwen
    from core.training import guidance_loss as guidance
    saved_components(tmp_path);trainer=owner(tmp_path,tmp_path/'run',scope,partition=partition,dtype=dtype,mixed=mixed)
    trainer.config['cfg_uncond_drop_per_mnt']=per_mnt
    draws=iter([.1,.6,.9,.2]);original=qwen.sigma_null_drop_mask;step=ops.train_step;rows=[]
    def draw(*args):
        with monkeypatch.context() as patch:
            patch.setattr(torch,'rand_like',lambda x:torch.full_like(x,next(draws)))
            return original(*args)
    def observe(value,ctx):
        plan=guidance.plan(value,ctx.timesteps,ctx.cfg_drop_mask)
        rows.append((ctx.cfg_drop_mask.tolist(),[False]*len(ctx.latents) if plan is None else plan.selected.tolist()))
        if ctx.cfg_drop_mask.any():
            blank,mask=value.encode_caption('',requires_grad=ctx.text_embeddings.requires_grad)
            valid=ctx.attention_mask[0]
            torch.testing.assert_close(ctx.text_embeddings[0,valid],blank[0,mask.bool()],atol=1e-6,rtol=1e-6)
        if scope.endswith('live') or scope=='relora':assert ctx.text_embeddings.requires_grad
        return step(value,ctx)
    monkeypatch.setattr(qwen,'sigma_null_drop_mask',draw);monkeypatch.setattr(ops,'train_step',observe)
    initial=deepcopy(trainer.text_encoder.state_dict() if scope.endswith('live') or scope=='relora' else trainer.transformer.state_dict())
    train(trainer,dataset(tmp_path),total_steps=4,multi_noise_timesteps=mnt,gradient_accumulation_steps=2,
        text_encoding_mode='onthefly_gpu' if scope.endswith('live') or scope=='relora' else 'swap_onthefly')
    assert rows==[([False],[True]),([True],[False]),([False],[False]),([False],[True])]
    if scope!='control':
        current=trainer.text_encoder.state_dict() if scope.endswith('live') or scope=='relora' else trainer.transformer.state_dict()
        assert any(not torch.equal(value,current[key]) for key,value in initial.items())
    recipe=trainer.arch.training_runtime_recipe(trainer)['sigma_null']
    assert recipe['format']=='moss-sigma-null-shared-draw-v1' and recipe['rate']==.5


@pytest.mark.parametrize('changes',[dict(cfg_uncond_drop_rate=0),dict(cfg_uncond_drop_rate=None),
    dict(guidance_loss_weight=0),dict(guidance_loss_mix_mode='blend'),
    dict(multi_noise_timesteps=2,cfg_uncond_drop_per_mnt=False),dict(qwen_cfg_null_sigma_schedule=1)])
def test_invalid_sigma_options_refused_before_loading(changes):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(OPTIONS,**changes),method='lora')


def test_shared_sigma_probability_boundaries_and_null_gradient():
    from core.training.ops.qwen_image_21_ops import sigma_null_drop_mask
    config=dict(OPTIONS,guidance_loss_weight=0.,guidance_loss_weight_schedule='high_noise_smoothstep',
        guidance_loss_high_noise_weight=1.,guidance_loss_ramp_start=.2,guidance_loss_ramp_end=.8)
    sigma=torch.tensor([0.,.5,1.])
    torch.manual_seed(81);null,draw=sigma_null_drop_mask(config,sigma,.5)
    probability=torch.tensor([0.,.5,1.])
    assert torch.equal(null,(draw>=probability)&(draw<probability+(1-probability)*.5))
    assert not null[-1]
    validate_sigma_schedule(config)
    canonical=sigma_recipe(config)
    legacy={('qwen_'+key if key.startswith('guidance_loss_') else key):value for key,value in config.items()}
    assert sigma_recipe(legacy)==canonical
    assert sigma_recipe({}) is None


@pytest.mark.parametrize('method',['lora','full'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_frozen_conditioner_exact_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,
        regularization_options=OPTIONS)


@pytest.mark.parametrize('mnt',[1,2])
def test_relora_shared_draw_postmerge_continuation(tmp_path,monkeypatch,mnt):
    from moss_image_relora_accumulation_test import test_actual_pending_and_postmerge_continuation
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',mnt,3,2,extra=OPTIONS)


def test_sigma_runtime_and_companion_recipes_bind_settings():
    from core.training.arch.moss_image import MossImageArchHandler
    from core.models.moss_image.relora import resume_recipe
    config=dict(OPTIONS)
    trainer=SimpleNamespace(config=config,train_unet=True,transformer=SimpleNamespace(),relora_merge_every=2,relora_merge_unit='steps',restart_warmup_steps=1,
        optimizer_reset_strategy='full',optimizer_pruning_ratio=.5)
    before=MossImageArchHandler().training_runtime_recipe(trainer)['sigma_null']
    companion=json.loads(resume_recipe(trainer))['sigma_null']
    assert companion==before
    trainer.config=dict(config,guidance_loss_high_noise_weight=.9)
    assert MossImageArchHandler().training_runtime_recipe(trainer)['sigma_null']!=before
    assert json.loads(resume_recipe(trainer))['sigma_null']!=companion


@pytest.mark.parametrize('scope',['lora','lora_live'])
def test_mnt_one_sigma_labels_do_not_require_per_mnt_flag(tmp_path,monkeypatch,scope):
    test_actual_shared_draw_labels_and_conditioning(tmp_path,monkeypatch,scope,1,False,False)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_sigma_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=OPTIONS)


@pytest.mark.parametrize('scope',['lora_live','full_live'])
@pytest.mark.parametrize('mnt',[1,2])
def test_live_conditioner_optimizer_continuation(tmp_path,scope,mnt):
    import shutil
    saved_components(tmp_path);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',scope)
    options=dict(total_steps=8,num_epochs=6,multi_noise_timesteps=mnt,gradient_accumulation_steps=3,
        save_every_n_steps=2,text_encoding_mode='onthefly_gpu')
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    restored=owner(tmp_path,folder,scope,resume='latest');train(restored,data,'latest',**options)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(restored,name).state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=restored.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for slot,items in expected.items():
        for key,value in items.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[slot][key]


@pytest.mark.parametrize('checkpoint',[1,3])
@pytest.mark.parametrize('damage',['rate','schedule','missing','disabled'])
def test_changed_sigma_recipe_refuses_before_step(tmp_path,monkeypatch,checkpoint,damage):
    import shutil
    from moss_image_relora_accumulation_test import owner as make
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.training.ops import moss_image_ops as ops
    saved_components(tmp_path);data=dataset(tmp_path)
    baseline=make(tmp_path,tmp_path/'baseline'/'run','joint',gas=3,every=2,extra=OPTIONS)
    options=dict(total_steps=6,num_epochs=6,multi_noise_timesteps=1,gradient_accumulation_steps=3,
        save_every_n_steps=1,text_encoding_mode='onthefly_gpu',max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20)
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob(f'*step_{checkpoint:06d}*'):shutil.copy2(path,folder/path.name)
    extra=dict(OPTIONS)
    if damage=='missing':
        path=next(folder.glob('*_optimizer.pt'));value=torch.load(path,map_location='cpu',weights_only=False)
        value[RUNTIME_KEY]['recipe'].pop('sigma_null');torch.save(value,path)
    elif damage=='rate':extra['cfg_uncond_drop_rate']=.7
    elif damage=='disabled':extra['qwen_cfg_null_sigma_schedule']=False
    else:extra.update(guidance_loss_weight_schedule='high_noise_smoothstep',guidance_loss_high_noise_weight=.9)
    def forbidden(*args,**kwargs):raise AssertionError('Changed sigma recipe reached training')
    monkeypatch.setattr(ops,'train_step',forbidden)
    with pytest.raises(ValueError):
        restored=make(tmp_path,folder,'joint',gas=3,every=2,extra=extra,resume='latest')
        train(restored,data,'latest',**options)


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('live',[False,True])
@pytest.mark.parametrize('mixed',[False,True])
def test_bf16_and_packed_sigma_conditioning(tmp_path,monkeypatch,packed,live,mixed):
    import sys
    from moss_image_frozen_caption_relora_test import source
    monkeypatch.setattr(sys.modules[__name__],'saved_components',lambda root:source(root,'native',packed=packed))
    test_actual_shared_draw_labels_and_conditioning(tmp_path,monkeypatch,'lora_live' if live else 'lora',2,True,
        dtype='bf16',mixed=mixed)


@pytest.mark.parametrize('conflict',[False,True])
def test_request_guidance_aliases_normalize_before_moss_sigma_preflight(tmp_path,conflict):
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    saved_components(tmp_path)
    options=dict(base_model_path=str(tmp_path/'base'),training_method='lora',cfg_uncond_drop_rate=.5,
        qwen_cfg_null_sigma_schedule=True,qwen_guidance_loss_weight=.5,qwen_guidance_loss_mix_mode='stochastic')
    if conflict:
        with pytest.raises(ValidationError,match='conflicts'):
            TrainingRunCreateRequest(**dict(options,guidance_loss_weight=.2))
    else:
        request=TrainingRunCreateRequest(**options)
        assert request.guidance_loss_weight==.5 and request.guidance_loss_mix_mode=='stochastic'
        assert request.qwen_guidance_loss_weight is None and request.qwen_guidance_loss_mix_mode is None
