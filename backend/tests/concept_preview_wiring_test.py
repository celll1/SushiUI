"""Exercise the trainer's real nested preview functions without loading a model."""
import ast
from copy import deepcopy
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from core.training.bucketing import BucketManager
from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan, count_concept_epochs
from core.training.startup_timing import timed_startup
from concept_count_preview_test import fixture


@pytest.mark.parametrize('mode',['max','random','crop','no-buckets'])
def test_real_trainer_preview_geometry_rng_and_resume_seed(mode):
    pairs=fixture(count=32)
    config=ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=3))
    manager=BucketManager(base_resolutions=[512,768],multi_resolution_mode='random' if mode=='random' else 'max')
    calls=[]
    select=manager.select_bucket
    def selected(w,h):
        calls.append((w,h));return select(w,h)
    manager.select_bucket=selected
    crop=SimpleNamespace(spec_for=lambda e,p,w,h:SimpleNamespace(bucket_w=512+256*(e%2),bucket_h=512)) if mode=='crop' else None
    def fit(items,resolutions):
        for item in items:item['width'],item['height']=512,512
    trainer=SimpleNamespace(crop_planner=crop,_get_original_size_for_item=lambda item:(item['width'],item['height']),
        _unfittable_buckets={(768,768)},_fit_items_to_base_area=fit,_concept_packing_starts={},
        _moss_crop_curriculum=None,_moss_concept_resolution=None)
    source=Path(__file__).parents[1]/'core/training/base_trainer.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    functions=[next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name==name)
               for name in ('_prepare_concept_preview','_preview_concept_counts')]
    namespace=dict(self=trainer,_preview_pairs=deepcopy(pairs),bucket_manager=None if mode=='no-buckets' else manager,
        base_resolutions=[512],_preview_epochs=range(3),concept_config=config,batch_size=4,
        _moss_online_concept=False,count_concept_epochs=count_concept_epochs,timed_startup=timed_startup)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),'trainer-preview','exec'),namespace)
    random.seed(7);state=random.getstate()
    # Reference the old per-epoch geometry/full-plan flow, including random draws.
    expected=[]
    for epoch in range(3):
        prepared=namespace['_prepare_concept_preview'](epoch)
        expected.append(len(build_concept_batch_plan(prepared,4,config,epoch,19).batches))
    rng_after=random.getstate();calls.clear();random.setstate(state)
    progress=[]
    assert namespace['_preview_concept_counts'](19,lambda **event:progress.append(event))==expected
    assert random.getstate()==rng_after
    assert len(calls)==(32 if mode=='max' else 96 if mode=='random' else 0)
    assert namespace['_preview_pairs']==pairs
    assert all(event['phase']=='concept_plan' for event in progress)
    assert any('Preparing item geometry' in event['detail'] and event['step']==event['total']==32 for event in progress)
    assert any('Matching captions and tags' in event['detail'] and event['step']==event['total']>0 for event in progress)
    assert [event['step'] for event in progress if 'Counting batches by epoch' in event['detail']][-1]==3
    assert progress[0]['total']==0 and progress[-1]['step']==progress[-1]['total']==1


def test_report_aggregates_inclusive_spans_and_marks_missing_proof():
    import importlib.util
    path=Path(__file__).parents[2]/'tools/report_training_startup.py'
    spec=importlib.util.spec_from_file_location('startup_report',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.summarize(['historical log'])['first_optimizer_update'] is None
    row='##SUSHI_STARTUP## {"phase":"concept_count_preview","event":"end","wall_s":2.5,"process_cpu_s":2.0,"outcome":"completed"}\n'
    result=module.summarize([row,row])
    assert result['phases']['concept_count_preview']==dict(calls=2,wall_s=5.0,process_cpu_s=4.0,failed_or_cancelled=0)
    result=module.summarize(['##SUSHI_STARTUP## {"phase":"concept_plan_cache","event":"cache","kind":"counts","status":"hit"}'])
    assert result['cache_events']==[dict(phase='concept_plan_cache',kind='counts',status='hit')]
    with pytest.raises(ValueError,match='line 1'):module.summarize(['##SUSHI_STARTUP## broken'])


def test_real_trainer_preview_persists_only_verified_seed_counts(tmp_path,monkeypatch):
    from core.training import concept_batch_order as order
    calls=[];original=order.count_concept_epochs
    def count(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(order,'count_concept_epochs',count)
    pairs=fixture(count=32);config=ConceptOrderConfig.parse(dict(enabled=True,batch_multiplier=3,min_items_per_concept=1))
    manager=BucketManager([512]);trainer=SimpleNamespace(output_dir=tmp_path,crop_planner=None,
        _unfittable_buckets=set(),_concept_packing_starts={},_moss_crop_curriculum=None,_moss_concept_resolution=None)
    tree=ast.parse((Path(__file__).parents[1]/'core/training/base_trainer.py').read_text(encoding='utf-8'))
    functions=[next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name==name)
        for name in ('_prepare_concept_preview','_preview_concept_counts')]
    namespace=dict(self=trainer,_preview_pairs=pairs,bucket_manager=manager,base_resolutions=[512],
        _preview_epochs=range(3),concept_config=config,batch_size=4,_moss_online_concept=False,
        count_concept_epochs=count,timed_startup=timed_startup)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),'trainer-preview','exec'),namespace)
    random.seed(19);state=random.getstate();preview=namespace['_preview_concept_counts']
    first=preview(185);assert preview(185)==first and calls==[1]
    preview(186);assert len(calls)==2 and random.getstate()==state
    # A later provisional seed never authorizes replacing the restored seed.
    assert preview(185)==first and len(calls)==2
