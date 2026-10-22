"""Real collector threads must not consume the training RNG streams."""
import random
import threading
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from core.models.moss_image.online_crop import collector_rng,collector_recipe,COLLECTOR_RNG
from moss_image_online_crop_test import image_bytes


def worker_factory(monkeypatch):
    from core.training import danbooru_image_augment as augmentation
    from core.tagger import download_speed_monitor
    original=augmentation.DanbooruImageCollector;created=[];pixels=image_bytes(320,192)
    class Client:
        def __init__(self,**kwargs):self.posts=0
        def fetch_posts(self,query,**kwargs):
            self.posts+=1
            return [dict(id=self.posts,file_ext='png',tag_string_general='cat solo',score=100)]
        def download_inmemory(self,post):return pixels,'png',['cat','solo']
    class FastStop(threading.Event):
        def wait(self,timeout=None):return super().wait(.005 if timeout is None else min(.005,timeout))
    class ObservedCollector(original):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.initial_query_state=self._query_rng.getstate()
            self._stop=FastStop();self._advance=threading.Event();self._target=0
            self.drains=0;self.resets=0;self.stopped=False;self.draws=0;self.errors=[];created.append(self)
        def _pick_query(self,path):
            value=super()._pick_query(path)
            if value is not None:self.draws+=1
            return value
        def _collect_one_page(self,path,query):
            try:super()._collect_one_page(path,query)
            except BaseException as error:self.errors.append(error);self._advance.set();raise
            with self._lock:
                if self.draws>=self._target and self._ready_count>=3:self._advance.set()
        def pulse(self):
            with self._lock:
                self._target=self.draws+3;self._buckets.clear();self._ready_count=0;self._advance.clear()
            assert self._advance.wait(5),'collector worker did not produce its controlled inputs'
            assert not self.errors,self.errors
        def start(self):super().start();self.pulse()
        def stop(self):
            super().stop();self.stopped=True
            assert self._thread is None or not self._thread.is_alive()
        def reset_download_cycle(self):self.resets+=1;return super().reset_download_cycle()
        def drain_batch(self,n):self.drains+=1;return super().drain_batch(n)
    monkeypatch.setattr(augmentation,'DanbooruClient',Client)
    monkeypatch.setattr(augmentation,'DanbooruImageCollector',ObservedCollector)
    monitor=SimpleNamespace(configure=lambda **kwargs:None,is_in_cooldown=lambda:False,metrics=lambda:{})
    monkeypatch.setattr(download_speed_monitor,'get_speed_monitor',lambda:monitor)
    return created


def make_sampler(monkeypatch,rng=None,**options):
    from core.training import danbooru_image_augment as augmentation
    created=worker_factory(monkeypatch)
    value=dict(static_queries=['cat','dog'],deficiency_queries=['rare','bird'],bucket_resolutions=[(128,64)],
        weight_static=1.,weight_deficiency=3.,max_posts_per_query=100000,buffer_size=8)
    value.update(options)
    if rng is not None:value['query_rng']=rng
    return augmentation.DanbooruImageCollector(**value),created


@pytest.mark.parametrize('seed',[0,17,91,2147483647])
def test_private_seed_construction_and_query_oracle(monkeypatch,seed):
    before=random.getstate();rng=collector_rng(seed)
    assert random.getstate()==before and rng.getstate()==collector_rng(seed).getstate()
    collector,_=make_sampler(monkeypatch,rng=rng);oracle=collector_rng(seed)
    for _ in range(32):
        expected='static' if oracle.random()*4<=1 else 'deficiency'
        pool=['cat','dog'] if expected=='static' else ['rare','bird']
        assert collector._pick_path()==expected
        assert collector._pick_query(expected)==oracle.choice(pool)
    assert rng.getstate()==oracle.getstate() and random.getstate()==before
    assert collector_rng(seed).getstate()!=collector_rng(seed+1).getstate()


def test_legacy_collectors_keep_module_rng_default(monkeypatch):
    saved=random.getstate()
    try:
        random.seed(71);oracle=random.Random(71);collector,_=make_sampler(monkeypatch)
        assert collector._query_rng is random
        for _ in range(16):
            expected='static' if oracle.random()*4<=1 else 'deficiency'
            assert collector._pick_path()==expected
            assert collector._pick_query(expected)==oracle.choice(['cat','dog'] if expected=='static' else ['rare','bird'])
        assert random.getstate()==oracle.getstate()
    finally:random.setstate(saved)


@pytest.mark.parametrize('seed',[17,91])
def test_real_worker_preserves_all_training_rng_streams(monkeypatch,seed):
    collector,created=make_sampler(monkeypatch,rng=collector_rng(seed))
    python=random.getstate();numpy=np.random.get_state();torch_state=torch.get_rng_state().clone()
    try:
        collector.start()
        for _ in range(12):collector.pulse()
        assert collector.draws>=39 and collector.get_metrics()['total_collected']>=39
        assert random.getstate()==python
        current=np.random.get_state();assert current[0]==numpy[0] and current[2:]==numpy[2:];np.testing.assert_array_equal(current[1],numpy[1])
        assert torch.equal(torch.get_rng_state(),torch_state) and not torch.cuda.is_initialized()
    finally:
        for item in created:item.stop()


def test_exhausted_pools_do_not_consume_private_rng(monkeypatch):
    collector,_=make_sampler(monkeypatch,rng=collector_rng(17))
    collector._exhausted_queries={'cat','dog','rare','bird'};state=collector._query_rng.getstate()
    assert collector._pick_path() is None and collector._pick_query('static') is None
    assert collector._query_rng.getstate()==state
    collector.update_deficiency_queries(['new']);assert collector._pick_path()=='deficiency'
    assert collector._pick_query('deficiency')=='new'
    collector.reset_download_cycle();assert not collector._exhausted_queries


def test_rng_contract_applies_to_moss_online_with_or_without_crops():
    assert collector_recipe({}) is None
    for cropped in (False,True):
        value=collector_recipe(dict(danbooru_aug_enable=True,crop_augment_enable=cropped))
        assert value['format']==COLLECTOR_RNG and value['future_queries']=='fresh-after-resume'


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_training_with_real_collecting_thread_and_recorded_resume(tmp_path,monkeypatch,method,*,seed=17):
    import moss_image_online_crop_test as integration
    from core.training.ops import moss_image_ops as ops
    created=[];factory=worker_factory
    def install(patch):
        items=factory(patch);created.append(items);return items
    monkeypatch.setattr(integration,'fake_collector',install)
    native=ops.train_step;pulses=[]
    def observe(owner,ctx):
        collector=owner._danbooru_collector
        assert collector.initial_query_state==collector_rng(owner.run_seed).getstate()
        state=random.getstate();collector.pulse();assert random.getstate()==state
        pulses.append(collector.draws)
        return native(owner,ctx)
    monkeypatch.setattr(ops,'train_step',observe)
    options=dict(seed=seed,danbooru_aug_max_posts_per_query=100000,danbooru_aug_buffer_size=8)
    try:
        integration.test_actual_online_crop_pending_resume(tmp_path,monkeypatch,method,'parent_hybrid',
            checkpoint=14,epoch_based=True,curriculum=options,repa=True,generation=True,outpaint=method=='controlnet')
        assert len(pulses)==34
        assert all(isinstance(c._query_rng,random.Random) and c.stopped and c.draws>3 for group in created for c in group)
    finally:
        for group in created:
            for collector in group:collector.stop()


@pytest.mark.parametrize('cropped',[False,True])
@pytest.mark.parametrize('damage',['legacy_contract','configured_seed'])
def test_incompatible_collector_or_seed_refuses_pending_resume(tmp_path,monkeypatch,cropped,damage):
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from moss_image_crop_augmentation_test import OPTIONS,dataset
    source(tmp_path,'native');created=worker_factory(monkeypatch)
    config=dict(OPTIONS,crop_augment_enable=cropped,danbooru_aug_enable=True,danbooru_aug_queries='cat',
        danbooru_aug_deficiency_enable=False,danbooru_aug_injection_interval=1,gradient_accumulation_steps=3,
        danbooru_aug_max_posts_per_query=100000,danbooru_aug_buffer_size=8)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        enable_bucketing=True,base_resolutions=[64,128],text_encoding_mode='onthefly_gpu',latent_encoding_mode='onthefly_gpu')
    try:
        baseline=make_owner(tmp_path,tmp_path/'run','lora',extra=config);train(baseline,dataset(tmp_path),**args)
        if damage=='legacy_contract':
            path=baseline.output_dir/'run_step_000002_optimizer.pt';payload=torch.load(path,map_location='cpu',weights_only=True)
            payload[RUNTIME_KEY]['recipe'].pop('online_collector_rng');torch.save(payload,path)
        else:config['seed']=18
        checkpoint=str(baseline.output_dir/'run_step_000002.safetensors')
        restored=make_owner(tmp_path,baseline.output_dir,'lora',resume=checkpoint,extra=config)
        with pytest.raises(ValueError,match='recipe|runtime|contract|seed'):train(restored,dataset(tmp_path),checkpoint,**args)
        assert restored._optimizer_update_step==0 and not torch.cuda.is_initialized()
    finally:
        for collector in created:collector.stop()



@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_drawn_run_seed_restores_before_private_worker_creation(tmp_path,monkeypatch,method):
    test_actual_training_with_real_collecting_thread_and_recorded_resume(tmp_path,monkeypatch,method,seed=-1)


def test_legacy_journal_without_private_rng_proof_refuses(tmp_path):
    from moss_image_online_crop_test import owner,data
    from core.models.moss_image import online_crop as online
    base,datasets,items=data(tmp_path);trainer=owner(tmp_path/'run',items)
    online.prepare_epoch(trainer,base,datasets,0)
    ref=dict(trainer._moss_online_ref);value=online._read(trainer,ref,0)
    value['policy'].pop('collector_rng')
    payload=online.encoded(value);sha=online.digest(payload);ref.update(file=f'epoch-000000-{sha}.json',sha256=sha)
    (online.root(trainer)/ref['file']).write_bytes(payload)
    with pytest.raises(ValueError,match='policy'):online.queue(trainer,dict(format=online.FORMAT,step=2,epoch_plan=ref))


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_drawn_seed_plain_moss_strict_pending_resume(tmp_path,method):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_learning_rates_continuation_test import compare
    from moss_image_control_training_test import train
    from moss_image_crop_augmentation_test import dataset
    from core.training.checkpoint_runtime import parameters
    source(tmp_path,'parent_hybrid',packed=True)
    config=dict(seed=-1,gradient_accumulation_steps=3,full_finetune_dequantize_int8_base=method in ('full','relora'))
    args=dict(total_steps=8,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        enable_bucketing=True,base_resolutions=[64,128],text_encoding_mode='onthefly_gpu',
        latent_encoding_mode='onthefly_gpu',resume_dataset_change_policy='strict')
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config);train(baseline,dataset(tmp_path),**args)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    restored=make_owner(tmp_path,folder,method,resume='latest',extra=config);train(restored,dataset(tmp_path),'latest',**args)
    assert baseline.run_seed_drawn and restored.run_seed_drawn and baseline.run_seed==restored.run_seed
    assert baseline._resume_plan_signature==restored._resume_plan_signature
    compare(baseline,restored)
    a=parameters(baseline);b=parameters(restored);assert a.keys()==b.keys() and any(p.grad is not None for p in a.values())
    for name,p in a.items():
        if p.grad is None:assert b[name].grad is None
        else:torch.testing.assert_close(p.grad,b[name].grad,atol=1e-6,rtol=1e-6,msg=name)
    assert not torch.cuda.is_initialized()
