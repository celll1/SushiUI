"""Effective MOSS online options, real startup failures and client/monitor oracles."""
from contextlib import nullcontext
from types import SimpleNamespace
from urllib.parse import parse_qs,urlparse
import json
import random
import sqlite3
import threading
import pytest
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.moss_image import online_collection as collection
from core.training import danbooru_image_augment as augmentation
from core.tagger import danbooru_client as client_module,download_speed_monitor as speed_module

NUMERIC=['danbooru_aug_weight_static','danbooru_aug_weight_deficiency','danbooru_aug_api_interval']
NONNEGATIVE=['danbooru_aug_deficiency_min_count','danbooru_aug_deficiency_top_k','danbooru_aug_dl_speed_kbps',
    'danbooru_speed_min_slow_seconds','danbooru_speed_cooldown_seconds','danbooru_aug_buffer_size']
POSITIVE=['danbooru_speed_degraded_kbps','danbooru_speed_min_slow_streak','danbooru_aug_injection_interval']


@pytest.mark.parametrize('key',NUMERIC)
@pytest.mark.parametrize('value',[True,-1,float('nan'),float('inf'),'1'])
def test_bad_numeric_collection_options_refuse_before_loading(key,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match=key):preflight_training(dict(danbooru_aug_enable=True,**{key:value}),method='lora')


@pytest.mark.parametrize('key',NONNEGATIVE+POSITIVE+['danbooru_aug_min_score'])
@pytest.mark.parametrize('value',[True,1.5,float('inf'),'1'])
def test_bad_integer_collection_options_refuse_before_loading(key,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match=key):preflight_training(dict(danbooru_aug_enable=True,**{key:value}),method='lora')


@pytest.mark.parametrize('key',NONNEGATIVE+POSITIVE)
def test_negative_collection_options_refuse(key):
    with pytest.raises(ValueError,match=key):collection.validate(dict(danbooru_aug_enable=True,**{key:-1}))


@pytest.mark.parametrize('key',POSITIVE)
def test_positive_thresholds_refuse_zero(key):
    with pytest.raises(ValueError,match=key):collection.validate(dict(danbooru_aug_enable=True,**{key:0}))


@pytest.mark.parametrize('key,value',[('danbooru_aug_queries',None),('danbooru_aug_deficiency_manual',[]),
    ('danbooru_aug_deficiency_enable',1),('danbooru_speed_check_enable','no'),('danbooru_aug_injection_ratio',0),
    ('danbooru_aug_injection_ratio',True),('danbooru_aug_injection_ratio',float('nan'))])
def test_other_active_options_refuse_invalid_values(key,value):
    with pytest.raises(ValueError,match=key):collection.validate(dict(danbooru_aug_enable=True,**{key:value}))


@pytest.mark.parametrize('key',collection.KEYS)
def test_inactive_collection_options_remain_inert(key):
    collection.validate(dict(danbooru_aug_enable=False,**{key:object()}))


@pytest.mark.parametrize('buffer',[None,0,1,32])
def test_valid_zero_limits_and_negative_score_remain_available(buffer):
    collection.validate(dict(danbooru_aug_enable=True,danbooru_aug_buffer_size=buffer,danbooru_aug_min_score=-17,
        **dict.fromkeys(NUMERIC+NONNEGATIVE[:-1],0)))


@pytest.mark.parametrize('mode',['pre_encoded_cache','disk_cache'])
def test_non_crop_online_requires_effective_on_the_fly_latents(mode):
    with pytest.raises(ValueError,match='on-the-fly'):collection.validate(dict(danbooru_aug_enable=True,latent_encoding_mode=mode))
    collection.validate(dict(danbooru_aug_enable=True,latent_encoding_mode=mode,crop_augment_enable=True))


def test_validation_reads_ssot_fallback(monkeypatch):
    monkeypatch.setitem(D,'danbooru_aug_weight_static',float('nan'))
    with pytest.raises(ValueError,match='weight_static'):collection.validate(dict(danbooru_aug_enable=True))
    collection.validate(dict(danbooru_aug_enable=True,danbooru_aug_weight_static=0))


@pytest.mark.parametrize('top_k,expected',[(0,['rare_tag','other_tag','common']), (1,['rare_tag']), (2,['rare_tag','other_tag'])])
def test_deficiency_count_threshold_cap_and_within_image_dedup(top_k,expected):
    value=augmentation.DatasetTagFrequencyAnalyzer()
    value.add_caption_tags(['Rare Tag','rare_tag','common','rating:g','score:50'])
    value.add_caption_tags(['other_tag','common']);value.add_caption_tags(['common'])
    assert value.deficient_queries(4,top_k)==expected
    assert value.deficient_queries(1,top_k)==[]


@pytest.mark.parametrize('static,deficiency',[(0,0),(0,4),(4,0),(2,7)])
def test_query_path_weights_follow_independent_private_rng(static,deficiency):
    rng=random.Random(17);oracle=random.Random(17)
    value=augmentation.DanbooruImageCollector(static_queries=['cat'],deficiency_queries=['rare'],
        bucket_resolutions=[(64,64)],weight_static=static,weight_deficiency=deficiency,query_rng=rng)
    for _ in range(32):
        expected=None if static+deficiency==0 else ('static' if static and oracle.random()*(static+deficiency)<=static else 'deficiency')
        if not static and deficiency:oracle.random()
        assert value._pick_path()==expected
    assert rng.getstate()==oracle.getstate()


@pytest.mark.parametrize('score',[-17,0,53])
def test_signed_min_score_reaches_real_http_query(monkeypatch,score):
    urls=[]
    def get(url,**kwargs):urls.append(url);return SimpleNamespace(status_code=200,json=lambda:[])
    monkeypatch.setattr(client_module.requests,'get',get)
    value=client_module.DanbooruClient()
    monkeypatch.setattr(value,'_api_slot',nullcontext)
    assert value.fetch_posts('cat dog',min_score=score)==[]
    tags=parse_qs(urlparse(urls[0]).query)['tags'][0]
    assert ('score:>='+str(score) in tags)==(score!=0)
    assert tags.startswith('cat dog')


class Clock:
    def __init__(self):self.now=100.;self.sleeps=[]
    def time(self):return self.now
    def sleep(self,value):self.sleeps.append(value);self.now+=value


def test_global_api_spacing_uses_client_interval_and_global_floor(monkeypatch):
    clock=Clock();calls=[]
    monkeypatch.setattr(client_module.time,'monotonic',clock.time);monkeypatch.setattr(client_module.time,'sleep',clock.sleep)
    monkeypatch.setattr(client_module.DanbooruClient,'_global_last_call',90.)
    def get(*a,**k):calls.append(clock.now);clock.now+=.2;return SimpleNamespace(status_code=200,json=lambda:[])
    monkeypatch.setattr(client_module.requests,'get',get)
    first=client_module.DanbooruClient(api_interval=0);second=client_module.DanbooruClient(api_interval=3.)
    first.fetch_posts('cat');second.fetch_posts('dog');first.fetch_posts('bird')
    floor=client_module.DanbooruClient._minimum_api_interval
    assert calls==pytest.approx([100.,103.2,103.4+floor])
    assert clock.sleeps==pytest.approx([3.,floor])


@pytest.mark.parametrize('cap',[0,64])
def test_bandwidth_cap_and_monitor_exclude_only_throttle_sleep(monkeypatch,cap):
    clock=Clock();observed=[];closed=[]
    monkeypatch.setattr(client_module.time,'monotonic',clock.time);monkeypatch.setattr(client_module.time,'sleep',clock.sleep)
    monkeypatch.setattr(speed_module,'get_speed_monitor',lambda:SimpleNamespace(record=lambda *a:observed.append(a)))
    def chunks(**kwargs):clock.now+=.1;yield b'x'*65536
    response=SimpleNamespace(raise_for_status=lambda:None,iter_content=chunks,close=lambda:closed.append(True))
    monkeypatch.setattr(client_module.requests,'get',lambda *a,**k:response)
    result=client_module.DanbooruClient(dl_speed_kbps=cap).download_inmemory(dict(id=1,file_url='https://test/image',file_ext='png'))
    assert result is not None and len(result[0])==65536 and closed==[True]
    assert observed[0][0]==65536 and observed[0][1]==pytest.approx(.1)
    assert sum(clock.sleeps)==pytest.approx(.9 if cap else 0)


def test_slow_streak_duration_disable_reenable_expiry_and_manual_resume(monkeypatch):
    clock=Clock();monkeypatch.setattr(speed_module.time,'time',clock.time)
    value=speed_module.DownloadSpeedMonitor()
    settings=dict(enabled=True,degraded_kbps=100,min_slow_streak=2,min_slow_seconds=5,cooldown_seconds=20)
    value.configure(**settings);value.record(65536,2.)
    clock.now=104.;value.record(65536,2.);assert not value.is_in_cooldown()
    clock.now=105.;value.record(65536,2.);assert value.is_in_cooldown()
    assert value.metrics()['dl_cooldown_remaining_sec']==20 and value.metrics()['dl_cooldown_count']==1
    value.configure(**dict(settings,enabled=False));value.record(0,0,timed_out=True)
    assert not value.is_in_cooldown() and not value.metrics()['dl_cooldown_active']
    assert value.metrics()['dl_cooldown_remaining_sec']==0
    value.configure(**settings);assert value.is_in_cooldown()
    assert value.request_resume() and not value.request_resume() and not value.is_in_cooldown()
    value.record(0,0,timed_out=True);clock.now+=5;value.record(0,0,timed_out=True)
    assert value.is_in_cooldown();clock.now+=21;assert not value.is_in_cooldown()


def test_healthy_download_resets_streak_and_tiny_samples_are_ignored(monkeypatch):
    value=speed_module.DownloadSpeedMonitor();value.configure(degraded_kbps=100,min_slow_streak=2,min_slow_seconds=0,cooldown_seconds=20)
    value.record(65536,2.);value.record(65536,.1);value.record(1,1.)
    assert value.metrics()['dl_slow_streak']==0 and not value.is_in_cooldown()
    value.record(65536,2.);assert not value.is_in_cooldown()
    value.record(0,0,timed_out=True);assert value.is_in_cooldown()


@pytest.mark.parametrize('state',['none','stopped','stop_failed','alive'])
def test_setup_failure_clears_owner_and_reports_cleanup_failure(state):
    error=RuntimeError('setup marker');calls=[]
    def stop():
        calls.append(True)
        if state=='stop_failed':raise RuntimeError('cleanup marker')
    collector=None if state=='none' else SimpleNamespace(stop=stop,_thread=SimpleNamespace(is_alive=lambda:state=='alive'))
    owner=SimpleNamespace(_danbooru_collector=collector)
    with pytest.raises(ValueError,match='setup'+(' and cleanup' if state in ('stop_failed','alive') else '')+' failed') as caught:collection.setup_failed(owner,error)
    assert owner._danbooru_collector is (collector if state in ('stop_failed','alive') else None)
    assert len(calls)==(state!='none')
    if state in ('none','stopped'):assert caught.value.__cause__ is error


CUSTOM=dict(danbooru_aug_enable=True,danbooru_aug_queries='cat\ndog',danbooru_aug_weight_static=2.5,
    danbooru_aug_deficiency_min_count=2,danbooru_aug_deficiency_top_k=1,danbooru_aug_deficiency_manual='manual tag,other tag',
    danbooru_aug_weight_deficiency=7.5,danbooru_aug_min_score=-17,danbooru_aug_api_interval=2.75,
    danbooru_aug_dl_speed_kbps=0,danbooru_speed_check_enable=True,danbooru_speed_degraded_kbps=97,
    danbooru_speed_min_slow_streak=3,danbooru_speed_min_slow_seconds=7,danbooru_speed_cooldown_seconds=19,
    danbooru_aug_max_posts_per_query=100000)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('automatic',[False,True])
@pytest.mark.parametrize('buffer',[None,0,8])
def test_public_options_reach_real_collection_and_monitor(tmp_path,monkeypatch,method,automatic,buffer):
    import moss_image_online_crop_test as integration
    from moss_image_online_rng_test import worker_factory
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    groups=[];client_options=[];fetches=[];monitor_options=[];analyses=[]
    analyze=augmentation.DatasetTagFrequencyAnalyzer.deficient_queries
    def deficiency(owner,**kwargs):analyses.append(kwargs);return analyze(owner,**kwargs)
    monkeypatch.setattr(augmentation.DatasetTagFrequencyAnalyzer,'deficient_queries',deficiency)
    def factory(patch):
        group=worker_factory(patch);groups.append(group);parent=augmentation.DanbooruClient
        class Observed(parent):
            def __init__(self,**kwargs):client_options.append(kwargs);super().__init__(**kwargs)
            def fetch_posts(self,query,**kwargs):fetches.append((query,kwargs));return super().fetch_posts(query,**kwargs)
        patch.setattr(augmentation,'DanbooruClient',Observed)
        monitor=SimpleNamespace(configure=lambda **kwargs:monitor_options.append(kwargs),is_in_cooldown=lambda:False,metrics=lambda:{})
        patch.setattr(speed_module,'get_speed_monitor',lambda:monitor)
        return group
    monkeypatch.setattr(integration,'fake_collector',factory)
    options=dict(CUSTOM,danbooru_aug_deficiency_enable=automatic,danbooru_aug_buffer_size=buffer,danbooru_speed_check_enable=automatic)
    try:
        test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',extra_options=options)
        assert client_options==[dict(api_interval=2.75,dl_speed_kbps=0)]
        assert analyses==([dict(min_count=2,top_k=1)] if automatic else [])
        assert monitor_options==[dict(enabled=automatic,degraded_kbps=97,min_slow_streak=3,min_slow_seconds=7.,cooldown_seconds=19.)]
        value=groups[0][0]
        assert value._static_queries==['cat','dog']
        assert value._deficiency_queries==(['cat'] if automatic else [])+['manual_tag','other_tag']
        assert value._weight_static==2.5 and value._weight_deficiency==7.5 and value._buffer_size==(buffer or 32)
        assert fetches and all(query in value._static_queries+value._deficiency_queries and kw['min_score']==-17 for query,kw in fetches)
        assert all(item.stopped for group in groups for item in group)
    finally:
        for group in groups:
            for item in group:item.stop()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('stage',['constructor','configure','after_start'])
def test_public_nonjournal_startup_failure_is_fatal_and_stops_worker(tmp_path,monkeypatch,method,stage):
    import moss_image_online_crop_test as integration
    from moss_image_online_rng_test import worker_factory
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    groups=[]
    def factory(patch):
        group=worker_factory(patch);groups.append(group);parent=augmentation.DanbooruImageCollector
        class Broken(parent):
            def __init__(self,**kwargs):
                super().__init__(**kwargs)
                if stage=='constructor':raise RuntimeError('startup marker')
            def start(self):super().start();raise RuntimeError('startup marker')
        patch.setattr(augmentation,'DanbooruImageCollector',Broken)
        if stage=='configure':
            def configure(**kwargs):raise RuntimeError('startup marker')
            patch.setattr(speed_module,'get_speed_monitor',lambda:SimpleNamespace(configure=configure))
        return group
    monkeypatch.setattr(integration,'fake_collector',factory)
    try:
        with pytest.raises(SystemExit) as caught:test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',extra_options=dict(CUSTOM,danbooru_aug_buffer_size=8))
        assert caught.value.code==1
        with sqlite3.connect(tmp_path/'test.db') as db:assert db.execute('SELECT status FROM training_runs').fetchone()[0]=='failed'
        assert all(item._thread is None or not item._thread.is_alive() for group in groups for item in group)
        if stage!='constructor':assert all(item.stopped for group in groups for item in group)
    finally:
        for group in groups:
            for item in group:item.stop()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('release',['manual_resume','disable_monitor'])
def test_real_collector_pauses_then_resumes_without_new_training_rng_draws(tmp_path,monkeypatch,release):
    from moss_image_online_crop_test import image_bytes
    blocked=threading.Event();downloaded=threading.Event();calls=[]
    class Client:
        def __init__(self,**kwargs):pass
        def fetch_posts(self,*args,**kwargs):calls.append(True);return [dict(id=1,file_ext='png',tag_string_general='cat')]
        def download_inmemory(self,post):downloaded.set();return image_bytes(64,64),'png',['cat']
    value=speed_module.DownloadSpeedMonitor()
    settings=dict(enabled=True,degraded_kbps=100,min_slow_streak=1,min_slow_seconds=0,cooldown_seconds=60)
    value.configure(**settings);value.record(0,0,timed_out=True)
    original=value.is_in_cooldown
    def cooling():
        result=original()
        if result:blocked.set()
        return result
    monkeypatch.setattr(value,'is_in_cooldown',cooling)
    monkeypatch.setattr(speed_module,'get_speed_monitor',lambda:value)
    monkeypatch.setattr(augmentation,'DanbooruClient',Client)
    collector=augmentation.DanbooruImageCollector(static_queries=['cat'],bucket_resolutions=[(64,64)],
        max_posts_per_query=1,buffer_size=1,control_dir=str(tmp_path),query_rng=random.Random(17))
    class FastStop(threading.Event):
        def wait(self,timeout=None):return super().wait(.005 if timeout is None else min(.005,timeout))
    collector._stop=FastStop();before=random.getstate()
    try:
        collector.start();assert blocked.wait(3) and not calls
        if release=='manual_resume':(tmp_path/'danbooru_control.json').write_text(json.dumps(dict(resume_requested_at=1)),encoding='utf-8')
        else:value.configure(**dict(settings,enabled=False))
        assert downloaded.wait(3)
    finally:collector.stop()
    assert not collector._thread.is_alive() and len(calls)==1 and not original()
    assert not value.metrics()['dl_cooldown_active'] and random.getstate()==before

@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_invalid_collection_options_refuse_without_creating_runs(tmp_path,monkeypatch,method):
    import asyncio
    import httpx
    from fastapi import FastAPI
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from api import routes
    from database.models import TrainingRun
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method)
    engine=create_engine('sqlite:///'+str(tmp_path/'test.db'),connect_args={'check_same_thread':False})
    factory=sessionmaker(bind=engine)
    def database():
        with factory() as db:yield db
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_training_db]=database
    app.dependency_overrides[routes.get_datasets_db]=database
    body=dict(base_model_path=str(tmp_path/'base'),training_method=method,dataset_configs=[dict(dataset_id=1)],
        total_steps=2,epochs=None,optimizer='adamw',sample_every=0,train_text_encoder=False,train_adapter=method!='controlnet',
        adapter_lr=None if method=='controlnet' else .0002,training_dtype='fp32',weight_dtype='fp32',mixed_precision=False,
        full_finetune_dequantize_int8_base=method=='full_finetune',danbooru_aug_enable=True,conditioning_mode='outpaint')
    async def request(payload):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/training/runs',json=payload)
    try:
        for index,(key,value,reason) in enumerate([('danbooru_speed_min_slow_streak',0,'min_slow_streak'),
                ('danbooru_aug_buffer_size',-1,'buffer_size'),('latent_encoding_mode','pre_encoded_cache','on-the-fly')]):
            name='denied-'+str(index)
            response=asyncio.run(request(dict(body,run_name=name,**{key:value})))
            assert response.status_code==422 and reason in response.text,response.text
            assert not (tmp_path/'runs'/name).exists()
        with factory() as db:assert db.query(TrainingRun).count()==1
    finally:engine.dispose()
    assert not torch.cuda.is_initialized()
