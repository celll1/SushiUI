"""Recorded online source pools participate in concept ordering and exposures."""
from copy import deepcopy
import json
import random
import shutil
from types import SimpleNamespace
import pytest
import torch
from core.training.concept_batch_order import ConceptOrderConfig,build_concept_batch_plan
from core.training.sample_occurrence import source_identity,text_buffer_key
from core.models.moss_image import online_concept,online_crop
from moss_image_online_crop_test import owner,data
from moss_image_concept_training_test import concept


def unit(root,*,plain=False,name='run'):
    batches,datasets,ready=data(root)
    settings=dict(concept(),replay_interval=0)
    if plain:settings['batch_multiplier']=1
    trainer=owner(root/name,ready,concept_batch_order=settings)
    trainer._concept_order_seed=17;trainer._crop_plan_fingerprint='fixed';trainer._grad_mnt_online=2
    trainer._danbooru_caption_config=dict(shuffle_tokens=True,shuffle_per_epoch=True,tag_dropout_rate=.2,tag_dropout_per_epoch=True)
    for item in ready:item.tag_data=[dict(tag='cat' if item.post_id==1 else 'dog',category='Character'),dict(tag='solo',category='General')]
    items=[pair for batch in batches for pair in batch]
    datasets[0].caption_config={}
    parsed=ConceptOrderConfig.parse(settings);base=build_concept_batch_plan(items,1,parsed,0,17)
    trainer.crop_planner._batches_per_epoch=[len(base.batches)]*4
    return trainer,items,datasets,parsed,base


@pytest.mark.parametrize('plain',[False,True])
def test_online_tags_classify_and_canonical_exposures_replay_after_move(tmp_path,plain):
    trainer,items,datasets,config,base=unit(tmp_path,plain=plain)
    before=random.getstate();plan=online_concept.prepare(trainer,items,base,datasets,0,1,config)
    assert random.getstate()==before
    assert plan.focus_items==2 and plan.background_items==1
    assert len(plan.batches)==(3 if plain else 5)
    owned=[item for batch in plan.batches for item,_ in batch if item.get('_moss_online')]
    assert len(owned)==(2 if plain else 4) and all(str(source_identity(item)).startswith('danbooru://') for item in owned)
    if not plain:assert sum(item['_sample_occurrence']['kind']=='multiplier' for item in owned)==2
    restored,_,_,_,_=unit(tmp_path,plain=plain,name='copy')
    shutil.copytree(online_crop.root(trainer),online_crop.root(restored),dirs_exist_ok=True)
    restored._moss_online_resume_ref=deepcopy(trainer._moss_online_ref);restored._loaded_checkpoint_path='step_000002.safetensors'
    replay=online_concept.prepare(restored,items,base,datasets,0,1,config)
    assert restored._danbooru_collector.calls==0 and online_concept.rows(plan)==online_concept.rows(replay)
    after=[item for batch in replay.batches for item,_ in batch if item.get('_moss_online')]
    assert [text_buffer_key(item) for item in owned]==[text_buffer_key(item) for item in after]
    assert all(a['image_path']!=b['image_path'] for a,b in zip(owned,after))


@pytest.mark.parametrize('damage',['proof','count','caption','source'])
def test_changed_recorded_concept_plan_refuses(tmp_path,damage):
    trainer,items,datasets,config,base=unit(tmp_path)
    online_concept.prepare(trainer,items,base,datasets,0,1,config)
    value=online_crop._read(trainer,trainer._moss_online_ref,0)
    if damage=='proof':value.pop('concept')
    elif damage=='count':value['concept']['state']['batch_count']+=1
    elif damage=='caption':value['batches'][0][0]['caption']='changed'
    else:value['concept_sources'][0]['tag_data']=[dict(tag='new',category='Character')]
    payload=online_crop.encoded(value);sha=online_crop.digest(payload);name=f'epoch-000000-{sha}.json'
    (online_crop.root(trainer)/name).write_bytes(payload)
    trainer._moss_online_ref=dict(trainer._moss_online_ref,file=name,sha256=sha)
    with pytest.raises(ValueError):online_concept.prepare(trainer,items,base,datasets,0,1,config)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('curriculum',[False,True])
def test_actual_online_concept_pending_resume(tmp_path,monkeypatch,method,curriculum,*,plain=False,randomized=False,repa=False,checkpoint=2,real_worker=False,seed=17,epoch_based=False,regular_mode=None,latent_mode="onthefly_gpu",text_mode="onthefly_gpu",pixel_strategy="resize",control_preprocess=False):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_learning_rates_continuation_test import compare
    from moss_image_control_training_test import train
    from moss_image_concept_curriculum_test import concept_data
    from moss_image_online_crop_test import fake_collector,assert_generation
    from moss_image_crop_augmentation_test import trace_encoding
    from core.training.ops import moss_image_ops as ops
    from core.training.checkpoint_runtime import parameters
    if seed<0:
        from core.training import base_trainer
        resolve=base_trainer.resolve_run_seed;draws=iter((17,91))
        monkeypatch.setattr(base_trainer,'resolve_run_seed',lambda value:(next(draws),True) if int(value)<0 else resolve(value))
    source(tmp_path,'parent_hybrid',packed=True)
    if regular_mode is not None:
        from moss_image_online_resolution_test import trace_regular_encoding
        pixels=trace_regular_encoding(monkeypatch)
    else:pixels=trace_encoding(monkeypatch)
    from core.training import danbooru_image_augment as augmentation
    real_collector=augmentation.DanbooruImageCollector
    created=fake_collector(monkeypatch)
    local=augmentation.DanbooruImageCollector
    class Tagged(local):
        def drain_batch(self,n):
            values=super().drain_batch(n)
            for value in values:value.tag_data=[dict(tag='cat' if value.post_id%2 else 'dog',category='Character'),dict(tag='solo',category='General')]
            return values
    monkeypatch.setattr(augmentation,'DanbooruImageCollector',Tagged)
    if real_worker:
        from moss_image_online_rng_test import worker_factory
        monkeypatch.setattr(augmentation,'DanbooruImageCollector',real_collector)
        created=worker_factory(monkeypatch)
        fetch=augmentation.DanbooruClient.fetch_posts
        def tagged_fetch(*args,**kwargs):
            values=fetch(*args,**kwargs)
            for value in values:value['tag_string_character']='cat' if value['id']%2 else 'dog'
            return values
        monkeypatch.setattr(augmentation.DanbooruClient,'fetch_posts',tagged_fetch)
    settings=dict(concept(randomized),replay_interval=2,background_placement='spread')
    if plain:settings.update(batch_multiplier=1,batch_multiplier_mode='fixed')
    from moss_image_crop_augmentation_test import OPTIONS
    config=dict(OPTIONS,seed=seed,concept_batch_order=settings,danbooru_aug_enable=True,danbooru_aug_queries='cat',
        danbooru_aug_deficiency_enable=False,danbooru_aug_injection_interval=2,gradient_accumulation_steps=3,
        danbooru_aug_tag_dropout_rate=.1,danbooru_aug_shuffle_tags=True,full_finetune_dequantize_int8_base=method in ('full','relora'))
    if curriculum:config.update(res_curriculum_enable=True,res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5)
    if real_worker:config.update(danbooru_aug_max_posts_per_query=100000,danbooru_aug_buffer_size=8)
    if regular_mode is not None:
        config.update(crop_augment_enable=False,enable_bucketing=regular_mode!='none',multi_resolution_mode='random' if regular_mode=='random' else 'max')
    config.update(latent_encoding_mode=latent_mode,text_encoding_mode=text_mode,bucket_strategy=pixel_strategy)
    constructor={}
    if text_mode in ('pre_encoded_cache','cpu_prefetch'):constructor['train_text_encoder']=False
    if method=='controlnet':
        if control_preprocess:
            from core.models.moss_image import control_conditions
            from moss_image_online_crop_test import image_bytes
            from moss_image_online_resolution_test import fit_pixels
            from io import BytesIO
            from PIL import Image
            import numpy as np
            class Processor:
                def __call__(self,image,**kwargs):
                    if pixel_strategy=='random_crop':return image.copy()
                    with Image.open(BytesIO(image_bytes(320,192))) as source:
                        expected=fit_pixels(source,*image.size,pixel_strategy)
                    np.testing.assert_array_equal(np.asarray(image),np.asarray(expected))
                    return image.copy()
            monkeypatch.setattr(control_conditions,'_load_processor',lambda name:Processor())
            constructor.update(condition_preprocessors=['canny'],condition_cache_mode='pre_generate')
        else:constructor['conditioning_mode']='outpaint'
        config.update(constructor)
    teacher_pixels=[]
    if repa:
        from moss_image_repa_test import OPTIONS as REPA,stub_teacher
        if regular_mode is not None and method=='controlnet':
            from moss_image_control_repa_pixels_test import teacher_oracle as teacher_pixel_oracle
        else:
            from moss_image_codec_crop_test import teacher_pixel_oracle
        config.update(REPA);stub_teacher(monkeypatch);teacher_pixels=teacher_pixel_oracle(monkeypatch)
    traced={};native=ops.train_step
    def observe(owner,ctx):
        row={key:getattr(ctx,key).detach().clone() for key in ('latents','text_embeddings','attention_mask','timesteps')}
        if ctx.condition_images is not None:row['conditions']=ctx.condition_images.detach().clone()
        if ctx.loss_weight_map is not None:row['loss_map']=ctx.loss_weight_map.detach().clone()
        if repa:
            assert ctx.repa_pixels is not None
            row['repa_pixels']=ctx.repa_pixels.detach().clone()
        traced.setdefault(id(owner),[]).append(row)
        return native(owner,ctx)
    monkeypatch.setattr(ops,'train_step',observe)
    args=dict(num_epochs=2 if epoch_based else 8,total_steps=None if epoch_based else 44,batch_size=1,save_every_n_steps=2,max_step_saves_to_keep=40,max_optimizer_saves_to_keep=40,
        multi_noise_timesteps=2,gradient_accumulation_steps=3,enable_bucketing=True,base_resolutions=[64,128],
        text_encoding_mode=text_mode,latent_encoding_mode=latent_mode,resume_dataset_change_policy='strict',concept_batch_order=settings)
    if regular_mode is not None:args.update(enable_bucketing=regular_mode!='none',multi_resolution_mode='random' if regular_mode=='random' else 'max')
    args['bucket_strategy']=pixel_strategy
    if latent_mode=='swap_onthefly':args.update(latent_encoding_swap_interval=4,text_encoding_swap_interval=4)
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config,constructor_options=constructor)
    if repa:initial_projector={key:value.detach().clone() for key,value in baseline.repa_projector.state_dict().items()}
    train(baseline,concept_data(tmp_path),**args)
    total=44
    if epoch_based:
        journals=[json.loads(path.read_text()) for path in online_crop.root(baseline).glob('epoch-*.json')]
        assert sorted(value['epoch'] for value in journals)==[0,1]
        total=sum(len(value['batches'])*2 for value in journals)
        assert len(traced[id(baseline)])==total
        if checkpoint=='late':checkpoint=len(next(value for value in journals if value['epoch']==0)['batches'])*2+2
    if checkpoint=='window':
        from core.training.checkpoint_runtime import RUNTIME_KEY
        candidates=[]
        for path in baseline.output_dir.glob('*_optimizer.pt'):
            runtime=torch.load(path,map_location='cpu',weights_only=True)[RUNTIME_KEY]
            point=runtime['architecture_state']['step']
            if point<total and point%3 and any(str(key).startswith('danbooru://') for key in runtime['latent_buffer'] or {}):candidates.append(point)
        assert candidates,'No pending checkpoint retained an owned online latent window'
        checkpoint=min(candidates)
    if regular_mode is not None:
        assert baseline.crop_planner is None and baseline._latent_encoding_mode==latent_mode
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob(f'*step_{checkpoint:06d}*'):shutil.copy2(path,folder/path.name)
    shutil.copytree(online_crop.root(baseline),folder/'.moss-online')
    restored=make_owner(tmp_path,folder,method,resume='latest',extra=config,constructor_options=constructor)
    train(restored,concept_data(tmp_path),'latest',**args)
    assert len(traced[id(baseline)])==total and len(traced[id(restored)])==total-checkpoint and created[1].drains==0
    for left,right in zip(traced[id(baseline)][checkpoint:],traced[id(restored)]):
        for key in left:torch.testing.assert_close(left[key],right[key],atol=0,rtol=0,msg=key)
    compare(baseline,restored)
    if repa:
        assert any(not torch.equal(value,baseline.repa_projector.state_dict()[key]) for key,value in initial_projector.items())
        for name,value in baseline.repa_projector.state_dict().items():
            torch.testing.assert_close(value,restored.repa_projector.state_dict()[name],atol=1e-6,rtol=1e-6,msg=name)
        assert any(row[0] is baseline and '.moss-online' in row[1] for row in teacher_pixels)
        assert any(row[0] is restored and '.moss-online' in row[1] for row in teacher_pixels)
    a=parameters(baseline);b=parameters(restored)
    for name,p in a.items():
        if p.grad is None:assert b[name].grad is None
        else:torch.testing.assert_close(p.grad,b[name].grad,atol=1e-6,rtol=1e-6,msg=name)
    assert baseline._concept_exposure.state()==restored._concept_exposure.state()
    if seed<0:assert baseline.run_seed==restored.run_seed==17 and baseline.run_seed_drawn and restored.run_seed_drawn
    if real_worker:assert all(value.stopped and not value.errors for value in created)
    assert any(row[0] is restored and '.moss-online' in row[4] for row in pixels)
    assert_generation(baseline,method,tmp_path/'base',total)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('variant',['plain','uniform_repa_drawn_seed'])
def test_additional_caption_exposure_and_seed_paths(tmp_path,monkeypatch,method,variant):
    test_actual_online_concept_pending_resume(tmp_path,monkeypatch,method,True,
        plain=variant=='plain',randomized=variant!='plain',repa=variant!='plain',seed=17 if variant=='plain' else -1)


@pytest.mark.parametrize('curriculum',[False,True])
def test_new_eligible_label_merges_partial_batches_and_delays_warmup(tmp_path,curriculum):
    from core.models.moss_image import curriculum_crop
    from core.models.moss_image.priority_crop import prepared
    from moss_image_online_crop_test import image_bytes
    settings=dict(concept(),min_items_per_concept=4,batch_multiplier=1,replay_interval=0)
    trainer=owner(tmp_path/'run',[],concept_batch_order=settings,res_curriculum_enable=curriculum,
        res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5)
    trainer._get_original_size_for_item=lambda item:(128,128)
    trainer._concept_order_seed=17;trainer._crop_plan_fingerprint='test';trainer._grad_mnt_online=2
    trainer._danbooru_inj_interval=6;trainer._danbooru_inj_batch_size=1
    dataset=SimpleNamespace(unique_id='ds',items=[],caption_config={})
    for name in 'abc':
        for index in range(5):
            tags=[dict(tag=name,category='Character')]
            if index==4:tags.append(dict(tag='d',category='Character'))
            dataset.items.append(dict(image_path=f'base-{name}{index}.png',width=128,height=128,
                caption=name,raw_caption=name,tag_data=tags,is_tags_format=True))
    config=ConceptOrderConfig.parse(settings);items=[(item,dataset) for item in dataset.items]
    if curriculum:
        assert curriculum_crop.prepare(trainer,[dataset],2,4,2,None,concept=config)==[6,6]
    else:trainer.crop_planner._batches_per_epoch=[6,6]
    phases=[]
    for epoch in range(2):
        if curriculum:
            trainer.crop_planner.begin_online_epoch(trainer,epoch)
            phases.append(trainer.crop_planner._phases[epoch])
        base_items=prepared(trainer,items,epoch)
        base=build_concept_batch_plan(base_items,4,config,epoch,17)
        assert len(base.batches)==6
        trainer._danbooru_collector=__import__('moss_image_online_crop_test').Collector([
            SimpleNamespace(post_id=epoch+1,image_bytes=image_bytes(128,128),tag_data=[dict(tag='d',category='Character')])])
        plan=online_concept.prepare(trainer,base_items,base,[dataset],epoch,4,config)
        assert len(plan.batches)==4 and all(len(batch)==4 for batch in plan.batches)
        assert set(plan.labels)==set('abcd')
        assert trainer._moss_online_ref['injected_batches']==-2
        assert trainer._moss_online_ref['prefix_injected_batches']==-2*(epoch+1)
        assert trainer._crop_step_offsets[-1]+trainer._moss_online_ref['prefix_injected_batches']*2==20-4*epoch
    if curriculum:assert phases==['warmup','warmup']
    value=online_crop._read(trainer,trainer._moss_online_ref,1)
    if curriculum:
        assert value['curriculum']['prior_batches']==4
        assert value['curriculum']['base_counts']==[6,6]
        trainer.crop_planner.validate_online_journal(value)
    assert not list(online_crop.root(trainer).glob('epoch-000000-*.json'))
    snapshot=online_crop.snapshot(trainer,16)
    online_crop.queue(trainer,snapshot)
    trainer._loaded_checkpoint_path='run_step_000016.safetensors'
    if curriculum:trainer.crop_planner.begin_online_epoch(trainer,1)
    replay_items=prepared(trainer,items,1)
    replay_base=build_concept_batch_plan(replay_items,4,config,1,17)
    calls=trainer._danbooru_collector.calls
    replay=online_concept.prepare(trainer,replay_items,replay_base,[dataset],1,4,config)
    assert len(replay.batches)==4 and trainer._danbooru_collector.calls==calls
    assert trainer._moss_online_ref['prefix_injected_batches']==-4
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_epoch_totals_and_late_pending_resume(tmp_path,monkeypatch,method):
    test_actual_online_concept_pending_resume(tmp_path,monkeypatch,method,True,epoch_based=True,checkpoint='late')


def test_actual_collector_thread_combined_exposures(tmp_path,monkeypatch):
    test_actual_online_concept_pending_resume(tmp_path,monkeypatch,'lora',True,real_worker=True)
