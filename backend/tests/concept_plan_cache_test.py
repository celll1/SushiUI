"""Restart memo parity, invalidation and failure recovery on scalar synthetic data."""
from copy import deepcopy
from functools import wraps
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from core.training import concept_batch_order as order,concept_plan_cache as cache
from core.training.bucketing import BucketManager
from core.training.sample_occurrence import occurrence_batches,text_buffer_key


def fixture(n=24):
    ds=SimpleNamespace(unique_id='synthetic',caption_config={})
    return [(dict(image_path=f'synthetic/{i}.png',width=512,height=512,bucket_width=512,bucket_height=512,
        raw_caption=f'hero {i//4}, synthetic',caption=f'processed {i}',is_tags_format=True,
        tag_data=[dict(tag=f'hero_{i//4}',category='Character')],
        _caption_processing_config=dict(normalize_tags=True,shuffle_tokens=True)),ds) for i in range(n)]


def owner(tmp_path):return SimpleNamespace(output_dir=tmp_path,crop_planner=None,arch=SimpleNamespace(name='anima'),_unfittable_buckets=set(),_concept_packing_starts={})


def config(**kwargs):return order.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,**kwargs))


def signature(plan,cfg,seed):
    return dict(state=plan.state(cfg,seed,None),labels=plan.labels,replay=plan.replay,
        batches=[[(item['image_path'],item.get('_sample_occurrence'),item.get('_concept_exposure_groups'),text_buffer_key(item)) for item,_ in batch] for batch in plan.batches])


@pytest.mark.parametrize('extra',[{},dict(batch_multiplier=3),dict(batch_multiplier_mode='uniform_int',batch_multiplier_min=1,batch_multiplier_max=3),dict(batch_multiplier=2,replay_interval=1),dict(replay_interval=1,background_placement='spread'),
    dict(tail_packing_mode='bounded_window',tail_packing_window_batches=4),dict(batch_multiplier=3,replay_interval=2,tail_packing_mode='bounded_window',tail_packing_window_batches=2)])
def test_cold_warm_plan_matches_original_and_rebinds_current_data(tmp_path,extra):
    cfg=config(**extra);pairs=fixture();expected=order.build_concept_batch_plan(deepcopy(pairs),3,cfg,0,185);calls=[]
    def build(*a,**kw):calls.append(1);return order.build_concept_batch_plan(*a,**kw)
    original_rng=random.getstate();cold=cache.cached_epoch_plan(owner(tmp_path),pairs,3,cfg,0,185,build=build)
    fresh=deepcopy(fixture());warm=cache.cached_epoch_plan(owner(tmp_path),fresh,3,cfg,0,185,build=build)
    assert len(calls)==1 and random.getstate()==original_rng
    assert signature(cold,cfg,185)==signature(warm,cfg,185)==signature(expected,cfg,185)
    assert all(ds is fresh[0][1] for batch in warm.batches for _,ds in batch)
    assert all(item['_concept_exposure_groups']==original['_concept_exposure_groups'] for (item,_),(original,_) in zip(fresh,pairs))
    if not cfg.occurrences:
        originals={id(item) for item,_ in fresh};assert all(id(item) in originals for batch in warm.batches for item,_ in batch)
    else:assert [item['caption'] for batch in cold.batches for item,_ in batch]==[item['caption'] for batch in warm.batches for item,_ in batch]
    assert not torch.cuda.is_initialized()


def test_restored_occurrences_preserve_next_updates_rng_and_buffer_keys(tmp_path):
    cfg=config(batch_multiplier=2);pairs=fixture();cold=cache.cached_epoch_plan(owner(tmp_path),pairs,4,cfg,0,185,build=order.build_concept_batch_plan)
    warm=cache.cached_epoch_plan(owner(tmp_path),fixture(),4,cfg,0,185,build=order.build_concept_batch_plan)
    results=[]
    for plan in (cold,warm):
        torch.manual_seed(73);random.seed(19);p=torch.nn.Parameter(torch.ones(1));opt=torch.optim.AdamW([p],lr=.001);keys=[]
        for batch in occurrence_batches(plan.batches[2:4],'cpu'):
            values=[]
            for item,_ in batch:keys.append(text_buffer_key(item));values.append(len(item['caption']))
            value=torch.tensor(values,dtype=torch.float32)+torch.randn(len(values))
            opt.zero_grad();(p*value).square().mean().backward();opt.step()
        results.append((p.detach().clone(),deepcopy(opt.state[p]),torch.get_rng_state(),random.getstate(),keys))
    for a,b in zip(*results):
        if isinstance(a,torch.Tensor):assert torch.equal(a,b)
        elif isinstance(a,dict):
            for name in a:assert torch.equal(a[name],b[name])
        else:assert a==b


@pytest.mark.parametrize('change',['path','caption','tags','aux','geometry','reference','caption_config','dataset_config','seed','epoch','batch','config'])
def test_each_planner_dependency_invalidates(tmp_path,change):
    cfg=config(batch_multiplier=2);pairs=fixture();calls=[]
    def build(*a,**kw):calls.append(1);return order.build_concept_batch_plan(*a,**kw)
    cache.cached_epoch_plan(owner(tmp_path),deepcopy(pairs),4,cfg,0,185,build=build)
    seed=185;epoch=0;size=4
    if change=='path':pairs[0][0]['image_path']='synthetic/new.png'
    elif change=='caption':pairs[0][0]['raw_caption']='new source caption'
    elif change=='tags':pairs[0][0]['tag_data'][0]['tag']='new hero'
    elif change=='aux':pairs[0][0]['_captions_by_type']={'natural_language':dict(content='new alias')}
    elif change=='geometry':pairs[0][0]['bucket_width']=768
    elif change=='reference':pairs[0][0]['reference_images']=['synthetic-reference']
    elif change=='caption_config':pairs[0][0]['_caption_processing_config']['shuffle_tokens']=False
    elif change=='dataset_config':pairs[0][1].caption_config={'keep_tokens':2};pairs[0][0].pop('_caption_processing_config')
    elif change=='seed':seed=186
    elif change=='epoch':epoch=1
    elif change=='batch':size=3
    elif change=='config':cfg=config(batch_multiplier=3)
    cache.cached_epoch_plan(owner(tmp_path),pairs,size,cfg,epoch,seed,build=build)
    assert len(calls)==2


def test_processed_caption_is_read_from_current_items(tmp_path):
    cfg=config();pairs=fixture();calls=[]
    def build(*a,**kw):calls.append(1);return order.build_concept_batch_plan(*a,**kw)
    cache.cached_epoch_plan(owner(tmp_path),pairs,4,cfg,0,185,build=build)
    fresh=fixture();fresh[0][0]['caption']='current caption'
    plan=cache.cached_epoch_plan(owner(tmp_path),fresh,4,cfg,0,185,build=build)
    assert len(calls)==1 and any(item['caption']=='current caption' for batch in plan.batches for item,_ in batch)


def test_tag_lookup_content_and_loaded_function_changes_invalidate(tmp_path,monkeypatch):
    from core.training import tag_group_utils as tags
    from utils.taglist_cache import taglist_cache
    manager=tags.TagGroupManager.__new__(tags.TagGroupManager);manager._normalized_rating_quality=set();manager.tag_groups={'Rating':set()}
    monkeypatch.setattr(tags,'get_tag_group_manager',lambda:manager)
    monkeypatch.setattr(taglist_cache,'_category_map',{'synthetic':'Character'})
    pairs=fixture();pairs[0][0]['tag_data']=None;pairs[0][0]['raw_caption']='synthetic'
    cfg=config();calls=[]
    def build(*a,**kw):calls.append(1);return order.build_concept_batch_plan(*a,**kw)
    for _ in range(2):cache.cached_epoch_plan(owner(tmp_path),deepcopy(pairs),4,cfg,0,185,build=build)
    assert len(calls)==1
    taglist_cache._category_map['synthetic']='General'
    cache.cached_epoch_plan(owner(tmp_path),deepcopy(pairs),4,cfg,0,185,build=build);assert len(calls)==2
    original=order._name
    monkeypatch.setattr(order,'_name',lambda value:original(value))
    cache.cached_epoch_plan(owner(tmp_path),deepcopy(pairs),4,cfg,0,185,build=build);assert len(calls)==3


def test_count_cache_reuses_only_deterministic_geometry(tmp_path):
    pairs=fixture();cfg=config(batch_multiplier=2);manager=BucketManager([512]);calls=[]
    def compute():calls.append(1);return order.count_concept_epochs(lambda epoch:deepcopy(pairs),range(3),4,cfg,185,reuse_geometry=True)
    for _ in range(2):assert cache.cached_counts(owner(tmp_path),pairs,4,cfg,185,range(3),manager,compute)==compute_reference(pairs,cfg)
    assert len(calls)==1
    manager.multi_resolution_mode='random'
    for _ in range(2):cache.cached_counts(owner(tmp_path),pairs,4,cfg,185,range(3),manager,compute)
    assert len(calls)==3


def test_custom_bucket_selection_bypasses_count_cache(tmp_path):
    manager=BucketManager([512]);original=manager.select_bucket
    manager.select_bucket=lambda *a:original(*a)
    calls=[]
    def compute():calls.append(1);return [2]
    for _ in range(2):assert cache.cached_counts(owner(tmp_path),fixture(),4,config(),185,range(1),manager,compute)==[2]
    assert len(calls)==2 and not list(tmp_path.rglob('*.gz'))


@pytest.mark.parametrize('site',[0,1])
def test_actual_bucketed_and_sequential_epoch_calls_restore_current_plan(tmp_path,site):
    import ast
    source=Path(__file__).parents[1]/'core/training/base_trainer.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    nodes=sorted((node for node in ast.walk(tree) if isinstance(node,ast.Assign)
        and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name)
        and node.value.func.id=='cached_epoch_plan'),key=lambda node:node.lineno)
    assert len(nodes)==2
    own=owner(tmp_path);own._concept_order_seed=185
    cfg=config(batch_multiplier=2)
    namespace=dict(self=own,_concept_items=fixture(),batch_size=4,concept_config=cfg,epoch=0,
        cached_epoch_plan=cache.cached_epoch_plan,build_concept_batch_plan=order.build_concept_batch_plan)
    code=compile(ast.fix_missing_locations(ast.Module(body=[nodes[site]],type_ignores=[])),'epoch-wiring','exec')
    exec(code,namespace);cold=signature(namespace['concept_plan'],cfg,185)
    namespace['_concept_items']=fixture();exec(code,namespace)
    assert signature(namespace['concept_plan'],cfg,185)==cold and list(tmp_path.rglob('epoch-*.gz'))


def compute_reference(pairs,cfg):return order.count_concept_epochs(lambda epoch:deepcopy(pairs),range(3),4,cfg,185,reuse_geometry=True)


@pytest.mark.parametrize('case',['moss','duplicate','bytes','object','occurrence','suppressed'])
def test_unsupported_paths_compute_without_persistence(tmp_path,case):
    pairs=fixture();cfg=config();own=owner(tmp_path);calls=[]
    if case=='moss':own.is_moss_image=True
    elif case=='duplicate':pairs.append(pairs[0])
    elif case=='bytes':pairs[0][0]['_danbooru_image_bytes']=b'synthetic'
    elif case=='object':pairs[0][0]['reference_images']=[object()]
    elif case=='occurrence':pairs[0][0]['_sample_occurrence']={}
    def build(*a,**kw):calls.append(1);return 'original'
    if case=='suppressed':
        with cache.suppressed():assert cache.cached_epoch_plan(own,pairs,4,cfg,0,185,build=build)=='original'
    else:assert cache.cached_epoch_plan(own,pairs,4,cfg,0,185,build=build)=='original'
    assert calls==[1] and not list(tmp_path.rglob('*.gz'))


@pytest.mark.parametrize('priority',['off','least_mean'])
def test_refresh_runs_on_the_memoized_plan_with_the_current_carry(tmp_path,priority):
    cfg=config(batch_multiplier=2,tail_packing_mode='bounded_window',refresh_mode='on',refresh_gap_batches=2,
               refresh_window_batches=2,refresh_max_share=0.5,exposure_priority=priority)
    def pairs():
        data=fixture();pool=deepcopy(data[0]);pool[0].update(image_path='synthetic/pool.png',_concept_refresh_only=True,_concept_refresh_concept='hero 0')
        return data+[pool]
    calls=[]
    def build(*a,**kw):calls.append(kw.get('refresh'));return order.build_concept_batch_plan(*a,**kw)
    carries=[None,{'hero 1':40}]
    for carry in carries+carries:
        plan=cache.cached_epoch_plan(owner(tmp_path),pairs(),3,cfg,0,185,build=build,refresh_carry=carry)
        expected=order.build_concept_batch_plan(pairs(),3,cfg,0,185,refresh_carry=carry)
        assert (plan.refresh is None)==(priority!='off')
        assert signature(plan,cfg,185)==signature(expected,cfg,185)
    assert calls==[False]


@pytest.mark.parametrize('damage',['truncated','checksum','schema','index','oversized'])
def test_corrupt_or_oversized_cache_falls_back(tmp_path,monkeypatch,damage):
    cfg=config(batch_multiplier=2);calls=[]
    def build(*a,**kw):calls.append(1);return order.build_concept_batch_plan(*a,**kw)
    cache.cached_epoch_plan(owner(tmp_path),fixture(),4,cfg,0,185,build=build)
    path=next(tmp_path.rglob('epoch-*.gz'));key=path.stem.split('-')[1];store=cache.PlanCache(path.parent)
    if damage=='truncated':path.write_bytes(b'bad')
    elif damage=='checksum':
        raw=gzip.decompress(path.read_bytes());path.write_bytes(gzip.compress(raw[:-1]+b'x'))
    elif damage in ('schema','index'):
        payload=store.load('epoch',key)
        if damage=='schema':payload['meta'].pop('digest')
        else:payload['batches'][0][0][0]=-1
        store.save('epoch',key,payload)
    elif damage=='oversized':monkeypatch.setattr(cache,'MAX_PAYLOAD',128)
    restored=cache.cached_epoch_plan(owner(tmp_path),fixture(),4,cfg,0,185,build=build)
    expected=order.build_concept_batch_plan(fixture(),4,cfg,0,185)
    assert len(calls)==2 and signature(restored,cfg,185)==signature(expected,cfg,185)


def test_io_errors_do_not_repeat_computation_and_cancellation_propagates(tmp_path):
    blocked=tmp_path/'blocked';blocked.write_text('not a directory');calls=[];cfg=config()
    def build(*a,**kw):calls.append(1);return order.build_concept_batch_plan(*a,**kw)
    cache.cached_epoch_plan(owner(blocked),fixture(),4,cfg,0,185,build=build);assert calls==[1]
    def fail(*a,**kw):raise KeyboardInterrupt('stop')
    with pytest.raises(KeyboardInterrupt):cache.cached_epoch_plan(owner(tmp_path/'cancel'),fixture(),4,cfg,0,185,build=fail)


def test_retention_deletes_only_owned_derived_entries(tmp_path,monkeypatch):
    monkeypatch.setattr(cache,'MAX_ENTRIES',2);store=cache.PlanCache(tmp_path)
    kept=tmp_path/'settings.json';kept.write_text('keep')
    for i in range(4):store.save('counts',hashlib.sha256(str(i).encode()).hexdigest(),dict(counts=[i]))
    assert len(list(tmp_path.glob('counts-*.gz')))==2 and kept.read_text()=='keep'
    store.save('../outside','bad',{});assert not list(tmp_path.parent.glob('outside*'))


def test_separate_process_restart_hit_survives_python_hash_seed(tmp_path):
    root=Path(__file__).parents[2];script='''
import sys,json
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,sys.argv[1])
sys.path.insert(0,str(Path(sys.argv[1]).parent))
from tools.run_cpu_contracts import install_cpu_guard
torch,blocked=install_cpu_guard()
from core.training import concept_plan_cache as c,concept_batch_order as o
pairs=[(dict(image_path=str(i),width=32,height=32,is_tags_format=True,tag_data=[dict(tag='hero',category='Character')]),SimpleNamespace(unique_id='test',caption_config={})) for i in range(4)]
calls=[]
def build(*a,**kw):calls.append(1);return o.build_concept_batch_plan(*a,**kw)
plan=c.cached_epoch_plan(SimpleNamespace(output_dir=Path(sys.argv[2])),pairs,2,o.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1)),0,185,build=build)
assert not torch.cuda.is_initialized() and not blocked
print('RESULT',len(calls),plan.digest)
'''
    python=Path(sys.prefix)/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    rows=[]
    for seed in ('17','53'):
        result=subprocess.run([str(python),'-c',script,str(root/'backend'),str(tmp_path)],cwd=root,
            env=dict(os.environ,PYTHONHASHSEED=seed),capture_output=True,text=True,check=True)
        rows.append(next(line.split() for line in result.stdout.splitlines() if line.startswith('RESULT')))
    assert rows[0][1]=='1' and rows[1][1]=='0' and rows[0][2]==rows[1][2]
