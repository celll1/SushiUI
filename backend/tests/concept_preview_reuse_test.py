"""Count snapshots retain the complete planner's source and RNG contracts."""
from copy import deepcopy
import random

import pytest

from core.training import concept_batch_order as planner
from concept_count_preview_test import fixture


def pairs(*,duplicates=True):
    result=fixture(count=81)
    for item,_ in result:
        item['is_tags_format']=True
    if duplicates:result.extend(deepcopy(result[:3]))
    return result


@pytest.mark.parametrize('seed',[0,11,1305666193])
@pytest.mark.parametrize('variant',[
    {'batch_multiplier':4},
    {'batch_multiplier_mode':'uniform_int','batch_multiplier_min':3,'batch_multiplier_max':5},
    {'batch_multiplier_mode':'uniform_int','batch_multiplier_min':1,'batch_multiplier_max':64},
    {'batch_multiplier':3,'focus_batches':0,'background_placement':'spread'},
    {'replay_interval':2,'batch_multiplier':3},
    {'tail_packing_mode':'bounded_window','batch_multiplier':3},
    {'include':['hero-1'],'exclude':['hero-4'],'batch_multiplier':3},
])
def test_multi_epoch_snapshot_matches_full_execution(seed,variant):
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,focus_batches=2,local_swap_window=2)|variant)
    original=pairs(duplicates=not config.packed);rng=random.getstate();starts={1:2,3:1}
    expected=[]
    for epoch in range(4):
        plan=planner.build_concept_batch_plan(deepcopy(original),4,config,epoch,seed,packing_start_batch=starts.get(epoch,0))
        assert any(label is not None for label in plan.labels)
        expected.append(len(plan.batches))
    actual=planner.count_concept_epochs(lambda _:deepcopy(original),range(4),4,config,seed,reuse_geometry=True,packing_starts=starts)
    assert actual==expected and random.getstate()==rng
    assert original==pairs(duplicates=not config.packed)


@pytest.mark.parametrize('reuse',[True,False])
@pytest.mark.parametrize('fallback',[{},dict(replay_interval=2),dict(tail_packing_mode='bounded_window')])
def test_classification_is_only_reused_within_fixed_exact_preview(monkeypatch,reuse,fallback):
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=3)|fallback)
    calls=[];classify=planner._classification
    def measured(*args,**kwargs):calls.append(args[2]);return classify(*args,**kwargs)
    monkeypatch.setattr(planner,'_classification',measured)
    planner.count_concept_epochs(lambda _:pairs(duplicates=not config.packed),range(3),4,config,17,reuse_geometry=reuse)
    assert calls==[17]*(1 if reuse and not fallback else 3)
    planner.count_concept_epochs(lambda _:pairs(duplicates=not config.packed)[:13],range(2),4,config,91,reuse_geometry=reuse)
    assert calls[-(1 if reuse and not fallback else 2):]==[91]*(1 if reuse and not fallback else 2)


def test_multiplier_draws_preserve_duplicate_identity_values(monkeypatch):
    members=pairs();seed=71;epoch=3
    for variant in (dict(batch_multiplier=4),dict(batch_multiplier_mode='uniform_int',batch_multiplier_min=3,batch_multiplier_max=5)):
        config=planner.ConceptOrderConfig.parse(dict(enabled=True)|variant)
        expected={planner._item_id(pair):(config.batch_multiplier if config.batch_multiplier_mode=='fixed' else
            random.Random(planner.stable_seed(seed,epoch,planner._item_id(pair),'multiplier-v2')).randint(3,5)) for pair in members}
        assert planner._segment_multiplicities(members,config,epoch,seed)==expected
    def forbidden(*args,**kwargs):raise AssertionError('fixed multiplier consumed unnecessary RNG construction')
    monkeypatch.setattr(planner,'stable_seed',forbidden)
    fixed=planner.ConceptOrderConfig.parse(dict(enabled=True,batch_multiplier=4))
    assert set(planner._segment_multiplicities(members,fixed,0,0).values())=={4}


def test_dynamic_geometry_and_metadata_changes_are_not_cached():
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=3))
    def prepare(epoch):
        result=pairs()[:31+epoch]
        for item,_ in result:item['bucket_width']=random.choice([512,768])
        return result
    random.seed(7);initial=random.getstate()
    expected=[len(planner.build_concept_batch_plan(prepare(e),4,config,e,11).batches) for e in range(4)]
    after=random.getstate();random.setstate(initial)
    assert planner.count_concept_epochs(prepare,range(4),4,config,11)==expected
    assert random.getstate()==after
