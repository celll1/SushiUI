"""Noncrop MOSS concept curriculum: actual geometry, phase cache and continuation."""
from copy import deepcopy
import shutil
import random
import numpy as np
from PIL import Image
from types import SimpleNamespace
import pytest
import torch
from core.training.bucketing import BucketManager
from core.training.concept_batch_order import ConceptOrderConfig
from core.models.moss_image.concept_resolution import prepare
from moss_image_concept_curriculum_test import concept_data
from moss_image_concept_training_test import concept

CURRICULUM=dict(res_curriculum_enable=True,res_curriculum_warmup_steps=1,res_curriculum_warmup_scale=.5)


def test_non_crop_warmup_counts_partial_focus_batches_and_background():
    config=dict(CURRICULUM,res_curriculum_warmup_steps=17)
    data=SimpleNamespace(unique_id='oracle',items=[dict(image_path=str(i),width=256,height=256,
        caption=tag,is_tags_format=True,tag_data=[dict(tag=tag,category='Character' if tag!='other' else 'General')])
        for i,tag in enumerate(['cat']*3+['dog']*2+['other'])])
    trainer=SimpleNamespace(config=config,_rc_normal_res=[128],_arch_pixel_align=lambda:16,
        _get_original_size_for_item=lambda item:(256,256),_seed_orig_size_from_db=lambda item:None,
        _unfittable_buckets=set(),_check_stop_requested=lambda:None,_concept_order_seed=17)
    order=ConceptOrderConfig.parse(dict(concept(),replay_interval=0))
    events=[];plan=prepare(trainer,[data],4,2,2,order,BucketManager(base_resolutions=[128],divisibility=16),lambda **e:events.append(e))
    assert plan.planned==[7]*4 and plan.switch==2
    assert [e['step'] for e in events]==list(range(1,9)) and all(e['total']==8 for e in events)
    assert plan.prepared([(data.items[0],data)],0)[0][0]['width']==64
    assert plan.prepared([(data.items[0],data)],2)[0][0]['width']==128
    assert data.items[0]['width']==256


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('mode,profile,checkpoint,seed',[('max','native',2,17),('random','parent_hybrid',26,-1),('none','parent_hybrid',26,17)])
def test_actual_non_crop_concept_resolution_and_pending_resume(tmp_path,monkeypatch,method,mode,profile,checkpoint,seed,*,plain=False,latent_mode='onthefly_gpu',conditioning=None,epoch_based=False,pixel_strategy='resize'):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from core.training import latent_cache
    from core.training.checkpoint_runtime import parameters
    from core.training.ops import moss_image_ops as ops
    from core.training.concept_exposure import ConceptExposure
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    source(tmp_path,profile,packed=profile!='native')
    settings=dict(concept(seed==-1),replay_interval=2)
    if plain:settings.update(batch_multiplier=1,batch_multiplier_mode='fixed')
    config=dict(CURRICULUM,concept_batch_order=settings,seed=seed,gradient_accumulation_steps=3,
        full_finetune_dequantize_int8_base=profile!='native' and method in ('full','relora'))
    config['bucket_strategy']=pixel_strategy
    if method=='controlnet' and latent_mode=='pre_encoded_cache':config['latent_encoding_mode']=latent_mode
    constructor=dict(conditioning_mode=conditioning) if conditioning else {}
    traces={};exposed=[];native=ops.train_step;record=ConceptExposure.record
    def observe(owner,ctx):
        row={key:getattr(ctx,key).detach().clone() for key in ('latents','text_embeddings','attention_mask','timesteps')}
        if ctx.condition_images is not None:row['conditions']=ctx.condition_images.detach().clone()
        traces.setdefault(id(owner),[]).append(row)
        return native(owner,ctx)
    def observe_exposures(tracker,items,step,passes,*args,**kwargs):
        exposed.append(tuple((item['image_path'],item['width'],item['height'],deepcopy(item.get('_sample_occurrence',{'kind':'base'}))) for item,_ in items))
        return record(tracker,items,step,passes,*args,**kwargs)
    monkeypatch.setattr(ops,'train_step',observe);monkeypatch.setattr(ConceptExposure,'record',observe_exposures)
    from core.training.base_trainer import BaseTrainer
    encode=BaseTrainer.encode_image;pixel_inputs=[]
    def observed_encode(owner,image,*args,**kwargs):
        assert kwargs.get('crop_box') is None
        strategy=kwargs.get('bucket_strategy','crop')
        assert strategy==(pixel_strategy if method=='controlnet' and latent_mode=='pre_encoded_cache' else 'crop' if latent_mode=='pre_encoded_cache' else pixel_strategy)
        width,height=kwargs['target_width'],kwargs['target_height']
        pixels=image.convert('RGB')
        if strategy=='crop':
            scale=max(width/pixels.width,height/pixels.height)
            pixels=pixels.resize((int(pixels.width*scale),int(pixels.height*scale)),Image.Resampling.LANCZOS)
            left,top=(pixels.width-width)//2,(pixels.height-height)//2
            pixels=pixels.crop((left,top,left+width,top+height))
        else:pixels=pixels.resize((width,height),Image.Resampling.LANCZOS)
        expected=np.asarray(pixels,dtype=np.float32)/255*2-1
        native_vae=ops.vae_encode
        def check_pixels(trainer,tensor,**options):
            if trainer is owner:
                actual=tensor[0] if tensor.ndim==4 else tensor
                torch.testing.assert_close(actual,torch.from_numpy(expected).permute(2,0,1),atol=1e-7,rtol=0)
                pixel_inputs.append((owner,width,height))
            return native_vae(trainer,tensor,**options)
        with monkeypatch.context() as local:
            local.setattr(ops,'vae_encode',check_pixels)
            return encode(owner,image,*args,**kwargs)
    monkeypatch.setattr(BaseTrainer,'encode_image',observed_encode)

    args=dict(num_epochs=3 if epoch_based else 8,total_steps=None if epoch_based else 32,batch_size=1,
        save_every_n_steps=2,max_step_saves_to_keep=40,max_optimizer_saves_to_keep=40,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,concept_batch_order=settings,enable_bucketing=mode!='none',base_resolutions=[64,128],
        multi_resolution_mode='random' if mode=='random' else 'max',latent_encoding_mode=latent_mode,
        text_encoding_mode='onthefly_gpu',resume_dataset_change_policy='strict',bucket_strategy=pixel_strategy)
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config,constructor_options=constructor)
    train(baseline,concept_data(tmp_path),**args)
    assert any(owner is baseline for owner,_,_ in pixel_inputs)
    assert baseline.crop_planner is None and baseline._moss_concept_resolution.switch==1
    if method=='controlnet' and latent_mode=='pre_encoded_cache':
        assert baseline._moss_concept_resolution.contract['pixel_transform']['disk']['strategy']==pixel_strategy
    assert baseline._rc_current_phase=='normal'
    original=deepcopy(exposed);exposed.clear()
    if not plain:assert any(occ['kind']=='replay' for batch in original for _,_,_,occ in batch)
    total=sum(baseline._moss_concept_resolution.planned)*2 if epoch_based else 32
    assert len(traces[id(baseline)])==len(original)==total
    from core.models.moss_image.vae_alignment import latent_geometry
    _,stride=latent_geometry(baseline.transformer)
    for row,batch in zip(traces[id(baseline)],original):
        _,w,h,_=batch[0]
        assert row['latents'].shape[-2:]==(h//stride,w//stride)
        if 'conditions' in row:assert row['conditions'].shape[-2:]==(h,w)
    if not epoch_based:assert total==32
    assert len({(w,h) for batch in original for _,w,h,_ in batch})>1
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.iterdir():
        if file.is_file() and (f'step_{checkpoint:06d}' in file.name or 'batch_plan' in file.name):shutil.copy2(file,folder/file.name)
    restored=make_owner(tmp_path,folder,method,resume='latest',extra=config,constructor_options=constructor)
    train(restored,concept_data(tmp_path),'latest',**args)
    if latent_mode=='pre_encoded_cache':assert not any(owner is restored for owner,_,_ in pixel_inputs)
    assert restored._moss_concept_resolution.contract==baseline._moss_concept_resolution.contract
    assert exposed==original[checkpoint:]
    assert len(traces[id(restored)])==total-checkpoint
    for a,b in zip(traces[id(baseline)][checkpoint:],traces[id(restored)]):
        assert a.keys()==b.keys()
        for key,value in a.items():torch.testing.assert_close(value,b[key],atol=0,rtol=0,msg=key)
    for name in ('transformer','text_encoder','controlnet'):
        if not hasattr(baseline,name):continue
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(restored,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    a=baseline.optimizer.state_dict();b=restored.optimizer.state_dict();assert a['param_groups']==b['param_groups'] and a['state'].keys()==b['state'].keys()
    for slot,state in a['state'].items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,b['state'][slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==b['state'][slot][key]
    a=parameters(baseline);b=parameters(restored);assert a.keys()==b.keys()
    if total%3:assert any(p.grad is not None for p in a.values())
    for name,p in a.items():
        if p.grad is None:assert b[name].grad is None
        else:torch.testing.assert_close(p.grad,b[name].grad,atol=1e-6,rtol=1e-6,msg=name)
    assert baseline._concept_exposure.state()==restored._concept_exposure.state()
    assert baseline._latent_encoding_mode==restored._latent_encoding_mode==latent_mode
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
@pytest.mark.parametrize('bucketing',[True,False])
def test_public_non_crop_concept_curriculum(tmp_path,monkeypatch,method,bucketing):
    from api.param_defaults import TRAINING_DEFAULTS
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    settings=dict(deepcopy(TRAINING_DEFAULTS['concept_batch_order']),**concept(True))
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(CURRICULUM,concept_batch_order=settings,enable_bucketing=bucketing,text_encoding_mode='onthefly_gpu'))


@pytest.mark.parametrize('method',['full','lora','relora'])
@pytest.mark.parametrize('latent_mode',['swap_onthefly','pre_encoded_cache'])
def test_random_resolution_latent_cache_and_pending_resume(tmp_path,monkeypatch,method,latent_mode):
    test_actual_non_crop_concept_resolution_and_pending_resume(tmp_path,monkeypatch,method,'random','parent_hybrid',26,-1,latent_mode=latent_mode)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_nonmultiplied_epoch_counted_resolution_curriculum(tmp_path,monkeypatch,method):
    test_actual_non_crop_concept_resolution_and_pending_resume(tmp_path,monkeypatch,method,'max','native',2,17,plain=True,epoch_based=True)


def test_outpaint_non_crop_concept_resolution_resume(tmp_path,monkeypatch):
    test_actual_non_crop_concept_resolution_and_pending_resume(tmp_path,monkeypatch,'controlnet','random','parent_hybrid',26,-1,conditioning='outpaint')

@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('damage',['steps','scale','disabled','bucketing','mode','legacy'])
def test_non_crop_curriculum_contract_change_refuses_before_update(tmp_path,method,damage):
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    source(tmp_path,'native');settings=dict(concept(),replay_interval=2)
    config=dict(CURRICULUM,concept_batch_order=settings,gradient_accumulation_steps=3)
    args=dict(total_steps=4,save_every_n_steps=4,batch_size=1,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        concept_batch_order=settings,enable_bucketing=True,base_resolutions=[64,128],multi_resolution_mode='max',text_encoding_mode='onthefly_gpu')
    baseline=make_owner(tmp_path,tmp_path/'run',method,extra=config);train(baseline,concept_data(tmp_path),**args)
    if damage=='steps':config['res_curriculum_warmup_steps']=7
    elif damage=='scale':config['res_curriculum_warmup_scale']=.75
    elif damage=='disabled':config['res_curriculum_enable']=False
    elif damage=='bucketing':args['enable_bucketing']=False
    elif damage=='mode':args['multi_resolution_mode']='random'
    elif damage=='pixel':args['bucket_strategy']='crop'
    else:
        path=next(baseline.output_dir.glob('*step_000004_optimizer.pt'))
        state=torch.load(path,map_location='cpu',weights_only=True)
        del state[RUNTIME_KEY]['recipe']['concept_resolution_curriculum'];torch.save(state,path)
    restored=make_owner(tmp_path,baseline.output_dir,method,resume='latest',extra=config)
    with pytest.raises(ValueError,match='recipe|runtime|contract'):
        train(restored,concept_data(tmp_path),'latest',**args)
    assert restored._optimizer_update_step==0 and not torch.cuda.is_initialized()


@pytest.mark.parametrize('bucketing',[True,False])
def test_planning_is_rng_isolated_and_keeps_unfittable_geometry(bucketing):
    from core.training.base_trainer import BaseTrainer
    config=dict(CURRICULUM)
    items=[dict(image_path=str(i),width=256,height=256,caption='cat',is_tags_format=True,
        tag_data=[dict(tag='cat',category='Character')]) for i in range(3)]
    data=SimpleNamespace(unique_id='geometry',items=items)
    trainer=SimpleNamespace(config=config,_rc_normal_res=[128,256],_arch_pixel_align=lambda:16,
        _get_original_size_for_item=lambda item:(256,256),_seed_orig_size_from_db=lambda item:None,
        _unfittable_buckets=set(),_check_stop_requested=lambda:None,_concept_order_seed=17,
        _temporal_spec=lambda:None,is_acestep=False,log_prefix='[test]')
    trainer._fit_items_to_base_area=BaseTrainer._fit_items_to_base_area.__get__(trainer)
    trainer._rc_apply_bucketing_grid=BaseTrainer._rc_apply_bucketing_grid.__get__(trainer)
    manager=BucketManager(base_resolutions=[128,256],divisibility=16,multi_resolution_mode='random') if bucketing else None
    state=random.getstate();order=ConceptOrderConfig.parse(concept(True))
    plan=prepare(trainer,[data],3,1,2,order,manager)
    pairs=[(item,data) for item in items];a=plan.prepared(pairs,1)
    assert random.getstate()==state
    random.random();b=plan.prepared(pairs,1);random.setstate(state)
    assert [(item['width'],item['height']) for item,_ in a]==[(item['width'],item['height']) for item,_ in b]
    trainer._unfittable_buckets={(64,64),(128,128)}
    plan.apply(pairs,0,manager)
    assert all((item['width'],item['height']) in trainer._unfittable_buckets for item in items)
    assert plan.prepared(pairs,0)==[]
    if manager is not None:assert manager.buckets=={}


def test_non_crop_pixel_policy_change_refuses_before_update(tmp_path):
    test_non_crop_curriculum_contract_change_refuses_before_update(tmp_path,'lora','pixel')
