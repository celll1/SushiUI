"""Candidate caps, effective online caption controls and RNG-safe journal replay."""
from copy import deepcopy
from types import SimpleNamespace
import math
import random
import pytest
import torch
import numpy as np
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training import danbooru_image_augment as aug
from core.models.moss_image import online_caption as caption,online_crop as online
from core.training.sample_occurrence import stable_seed


def collector(monkeypatch,limit=3,page_size=200,**changes):
    class Client:
        def __init__(self,**kwargs):self.calls=[]
        def fetch_posts(self,query,**kwargs):
            self.calls.append((query,kwargs));start=(kwargs['page']-1)*page_size
            return [dict(id=i) for i in range(start,start+page_size)]
    monkeypatch.setattr(aug,'DanbooruClient',Client)
    value=aug.DanbooruImageCollector(static_queries=['cat'],bucket_resolutions=[(64,64)],max_posts_per_query=limit,
        buffer_size=2000,**changes)
    value.processed=[]
    def process(post):
        value.processed.append(post['id']);return SimpleNamespace(bucket_w=64,bucket_h=64,tags=['cat'])
    monkeypatch.setattr(value,'_process_post',process)
    return value


@pytest.mark.parametrize('limit',[1,7,199,200,201,257])
@pytest.mark.parametrize('page_size',[1,7,200])
def test_per_query_candidate_budget_is_exact_on_partial_pages(monkeypatch,limit,page_size):
    value=collector(monkeypatch,limit,page_size,min_score=73)
    while 'cat' not in value._exhausted_queries:value._collect_one_page('static','cat')
    assert value.processed==list(range(limit)) and value._query_post_counts['cat']==limit
    assert len(value._client.calls)==math.ceil(limit/page_size)
    before=len(value._client.calls);value._collect_one_page('static','cat');assert len(value._client.calls)==before
    assert all(kw['min_score']==73 for _,kw in value._client.calls)
    value.reset_download_cycle();value._collect_one_page('static','cat')
    assert value.processed[-min(limit,page_size):]==list(range(min(limit,page_size)))


@pytest.mark.parametrize('stage',['fetch','download'])
def test_reset_discards_inflight_old_cycle_result(monkeypatch,stage):
    value=collector(monkeypatch)
    if stage=='fetch':
        original=value._client.fetch_posts
        def fetch(*a,**k):value.reset_download_cycle();return original(*a,**k)
        monkeypatch.setattr(value._client,'fetch_posts',fetch)
    else:
        original=value._process_post
        def process(post):value.reset_download_cycle();return original(post)
        monkeypatch.setattr(value,'_process_post',process)
    value._collect_one_page('static','cat')
    assert value._ready_count==0 and not value._query_pages and not value._query_post_counts
    assert value._total_collected==0


def test_invalid_and_duplicate_candidates_consume_the_budget(monkeypatch):
    value=collector(monkeypatch,3)
    monkeypatch.setattr(value._client,'fetch_posts',lambda *a,**k:[{},dict(id=1),dict(id=1),dict(id=2)])
    value._collect_one_page('static','cat')
    assert value.processed==[1] and value._query_post_counts['cat']==3 and 'cat' in value._exhausted_queries


@pytest.mark.parametrize('keep,tag_keep,wanted',[(0,0,[]),(2,0,['alpha','beta']),(1,3,['alpha','beta','gamma'])])
def test_online_keep_tokens_protects_the_larger_tag_prefix(keep,tag_keep,wanted):
    config=aug.caption_processing_config(dict(danbooru_aug_tag_dropout_rate=1.,danbooru_aug_keep_tokens=keep,
        danbooru_aug_tag_dropout_keep_first_n=tag_keep))
    owner=SimpleNamespace(_danbooru_caption_config=config,run_seed=17)
    tags=[dict(tag=t,category='General') for t in ['alpha','beta','gamma','1girl']]
    result=caption.process(owner,tags,0,'image')
    assert result==', '.join([*wanted,'1girl'])
    config['caption_dropout_rate']=1.;assert caption.process(owner,tags,0,'image')==''


def test_caption_defaults_are_served_not_copied(monkeypatch):
    monkeypatch.setitem(D,'danbooru_aug_keep_tokens',3);monkeypatch.setitem(D,'danbooru_aug_shuffle_tags',True)
    defaults=aug.caption_processing_config({});assert defaults['tag_dropout_keep_first_n']==3 and defaults['shuffle_tokens']
    explicit=aug.caption_processing_config(dict(danbooru_aug_keep_tokens=0,danbooru_aug_shuffle_tags=False))
    assert explicit['tag_dropout_keep_first_n']==0 and not explicit['shuffle_tokens']


@pytest.mark.parametrize('seed',[0,17,2147483647])
def test_whole_caption_draw_has_a_private_source_epoch_run_stream(seed):
    config=aug.caption_processing_config(dict(danbooru_aug_caption_dropout_rate=.4))
    owner=SimpleNamespace(_danbooru_caption_config=config,run_seed=seed)
    tags=[dict(tag='cat',category='General'),dict(tag='dog',category='General')]
    before=random.getstate();numpy=np.random.get_state();cpu=torch.get_rng_state().clone()
    for epoch in range(12):
        rng=random.Random(stable_seed(caption.FORMAT,seed,epoch,'post'))
        wanted='' if rng.random()<.4 else 'cat, dog'
        assert caption.process(owner,tags,epoch,'post')==wanted
        assert caption.process(owner,tags,epoch,'post')==wanted
    assert before==random.getstate() and torch.equal(cpu,torch.get_rng_state())
    assert numpy[0]==np.random.get_state()[0] and np.array_equal(numpy[1],np.random.get_state()[1])


def test_legacy_whole_caption_draw_keeps_its_default_stream():
    from core.training.caption_processor import apply_caption_dropout
    previous=random.getstate()
    try:
        random.seed(17);oracle=random.Random(17)
        for _ in range(8):assert apply_caption_dropout('cat',.4)==('' if oracle.random()<.4 else 'cat')
        assert random.getstate()==oracle.getstate()
    finally:random.setstate(previous)


def test_journal_replay_does_not_consume_dropout_draws(tmp_path):
    from moss_image_online_crop_test import owner,data
    batches,datasets,ready=data(tmp_path)
    options=dict(danbooru_aug_caption_dropout_rate=.5,danbooru_aug_tag_dropout_rate=.7,danbooru_aug_keep_tokens=1)
    first=owner(tmp_path,ready,**options);first.run_seed=17;first._danbooru_caption_config=aug.caption_processing_config(options)
    before=random.getstate();result=online.prepare_epoch(first,batches,datasets,0);assert random.getstate()==before
    again=owner(tmp_path,[],**options);again.run_seed=17;again._danbooru_caption_config=first._danbooru_caption_config
    again._moss_online_resume_ref=deepcopy(first._moss_online_ref)
    replay=online.prepare_epoch(again,batches,datasets,0)
    assert [[x['caption'] for x,_ in b] for b in result]==[[x['caption'] for x,_ in b] for b in replay]
    assert again._danbooru_collector.calls==0 and random.getstate()==before


def test_active_caption_policy_is_bound_but_inert_defaults_stay_compatible():
    defaults=dict(danbooru_aug_enable=True)
    assert caption.recipe(defaults) is None and 'caption_processing' not in online.collector_recipe(defaults)
    active=dict(defaults,danbooru_aug_caption_dropout_rate=.4)
    current=dict(online_collector_rng=online.collector_recipe(active));previous=deepcopy(current)
    previous['online_collector_rng'].pop('caption_processing')
    from core.training.arch.moss_image import MossImageArchHandler
    with pytest.raises(ValueError,match='collector RNG'):MossImageArchHandler().validate_training_runtime_recipe(SimpleNamespace(),previous,current)
    assert online.collector_recipe(dict(active,danbooru_aug_caption_dropout_rate=.3))!=current['online_collector_rng']


@pytest.mark.parametrize('key,value',[
 ('danbooru_aug_caption_dropout_rate',float('nan')),('danbooru_aug_tag_dropout_rate',1.1),('danbooru_aug_tag_dropout_rate',True),
 ('danbooru_aug_keep_tokens',-1),('danbooru_aug_keep_tokens',True),('danbooru_aug_max_posts_per_query',0),
 ('danbooru_aug_max_caption_tags',-1),('danbooru_aug_shuffle_tags','yes')])
def test_invalid_online_caption_options_refuse_before_model_loading(key,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='MOSS'):preflight_training(dict(danbooru_aug_enable=True,**{key:value}),method='lora')


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_dropout_prefix_qwen_pending_training_resume(tmp_path,monkeypatch,method):
    import moss_image_online_crop_test as integration
    from moss_image_online_rng_test import worker_factory
    def factory(patch):
        created=worker_factory(patch)
        parent=aug.DanbooruClient
        class RichClient(parent):
            def fetch_posts(self,query,**kwargs):
                self.posts+=1
                return [dict(id=self.posts,file_ext='png',rating='g',score=200,
                    tag_string_general='cat dog bird tree',tag_string_character='hero')]
        patch.setattr(aug,'DanbooruClient',RichClient)
        return created
    monkeypatch.setattr(integration,'fake_collector',factory)
    integration.test_actual_online_crop_pending_resume(tmp_path,monkeypatch,method,'parent_hybrid',
        checkpoint=2,generation=True,outpaint=method=='controlnet',curriculum=dict(
        danbooru_aug_caption_dropout_rate=.4,danbooru_aug_tag_dropout_rate=.5,danbooru_aug_keep_tokens=2,
        danbooru_aug_shuffle_tags=True,danbooru_aug_shuffle_keep_first_n=1,danbooru_aug_max_caption_tags=5,
        danbooru_aug_include_rating_tag=True,danbooru_quality_tag_enable=True,
        danbooru_quality_tag_thresholds='100 strong quality\n0 standard quality',
        danbooru_aug_max_posts_per_query=100000,danbooru_aug_buffer_size=8))

@pytest.mark.parametrize('rating',[False,True])
@pytest.mark.parametrize('negative',[False,True])
def test_rating_quality_and_caption_cap_are_effective(monkeypatch,rating,negative):
    value=collector(monkeypatch,include_rating_tag=rating,max_caption_tags=2,quality_tag_enable=True,
        quality_tag_thresholds='100 strong quality\n0 ordinary quality\n-100 weak quality',quality_tag_attach_negative=negative)
    post=dict(rating='g',score=150,tag_string_general='red_hair cat dog',tag_string_character='hero')
    tags,flat=value._build_tag_data(post)
    assert len(tags)==3 and flat[-1]=='strong quality' and tags[-1]['category']=='Quality'
    assert tags[0]['category']==('Rating' if rating else 'General')
    assert 'red hair' in flat
    post['score']=-10;tags,flat=value._build_tag_data(post)
    assert ('weak quality' in flat)==negative and len(tags)==(3 if negative else 2)


def test_real_worker_stops_at_candidate_limit_without_training_rng_changes(monkeypatch):
    import threading
    from core.tagger import download_speed_monitor
    monkeypatch.setattr(download_speed_monitor,'get_speed_monitor',lambda:SimpleNamespace(is_in_cooldown=lambda:False,metrics=lambda:{}))
    value=collector(monkeypatch,3,query_rng=random.Random(17));done=threading.Event();original=value._process_post
    def process(post):
        result=original(post)
        if len(value.processed)==3:done.set()
        return result
    monkeypatch.setattr(value,'_process_post',process);before=random.getstate()
    try:
        value.start();assert done.wait(5)
    finally:value.stop()
    assert not value._thread.is_alive() and value._ready_count==3 and value._query_post_counts['cat']==3
    assert len(value._client.calls)==1 and random.getstate()==before


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_worker_consumes_advanced_caption_options_with_isolated_draws(tmp_path,monkeypatch,method):
    import moss_image_online_crop_test as integration
    from moss_image_online_rng_test import worker_factory
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    created=[]
    def factory(patch):
        group=worker_factory(patch);created.append(group);return group
    monkeypatch.setattr(integration,'fake_collector',factory)
    original=caption.process;owners=[]
    def observe(owner,*args):
        state=random.getstate();result=original(owner,*args);assert random.getstate()==state
        owners.append(owner);return result
    monkeypatch.setattr(caption,'process',observe)
    try:
        test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',extra_options=dict(
            danbooru_aug_enable=True,danbooru_aug_caption_dropout_rate=.4,danbooru_aug_keep_tokens=1,danbooru_aug_tag_dropout_rate=.5,
            danbooru_aug_shuffle_tags=True,danbooru_aug_shuffle_keep_first_n=1,
            danbooru_aug_max_posts_per_query=100000,danbooru_aug_buffer_size=8))
        assert owners and all(owner._danbooru_caption_config['tag_dropout_keep_first_n']==1 for owner in owners)
        assert all(c.stopped for group in created for c in group)
    finally:
        for group in created:
            for item in group:item.stop()
    assert not torch.cuda.is_initialized()
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_advanced_caption_concept_resolution_moved_pending_resume(tmp_path,monkeypatch,method):
    import moss_image_learning_rates_test as owners
    from moss_image_online_concept_test import test_actual_online_concept_pending_resume
    make=owners.make_owner
    def configured(*args,extra=None,**kwargs):
        return make(*args,extra=dict(extra or {},danbooru_aug_caption_dropout_rate=.4,
            danbooru_aug_keep_tokens=2,danbooru_aug_tag_dropout_rate=.5,
            danbooru_aug_shuffle_tags=True,danbooru_aug_shuffle_keep_first_n=1),**kwargs)
    monkeypatch.setattr(owners,'make_owner',configured)
    test_actual_online_concept_pending_resume(tmp_path,monkeypatch,method,True,
        regular_mode='random',latent_mode='swap_onthefly',checkpoint='window')
