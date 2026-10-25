"""Count-only previews must preserve full planner and checkpoint semantics."""

from copy import deepcopy
import random
from types import SimpleNamespace

import pytest

from core.training import concept_batch_order as planner


def fixture(seed=11, count=93):
    rng = random.Random(seed)
    datasets = [SimpleNamespace(unique_id=f'ds-{i}') for i in range(3)]
    pairs = []
    for i in range(count):
        item = dict(image_path=f'synthetic/{i}.png', _sample_identity=f'source-{i}',
                    width=rng.choice([512,768]), height=512, bucket_width=rng.choice([512,768]),
                    bucket_height=512, reference_images=['reference'] if i%7==0 else [],
                    tag_data=[dict(tag=f'hero-{j}',category='Character') for j in (i%5,(i+1)%5)] if i%4 else [],
                    raw_caption='synthetic character', is_tags_format=False)
        if i%9==0:
            item['_concept_batch_signature'] = dict(mode='layer', count=i%3)
        pairs.append((item,datasets[i%3]))
    return pairs


@pytest.mark.parametrize('seed', [0,7,183])
@pytest.mark.parametrize('epoch', [0,1,19])
@pytest.mark.parametrize('variant', [
    {}, {'batch_multiplier':4},
    {'batch_multiplier_mode':'uniform_int','batch_multiplier_min':1,'batch_multiplier_max':5},
    {'focus_batches':0,'local_swap_window':0,'background_placement':'spread'},
    {'replay_interval':2,'batch_multiplier':3},
    {'tail_packing_mode':'bounded_window','batch_multiplier':3},
    {'tail_packing_mode':'bounded_window','replay_interval':2},
    {'include':['hero-1'],'exclude':['hero-4'],'min_items_per_concept':2},
])
def test_exact_count_preserves_execution_and_global_rng(seed,epoch,variant):
    config = planner.ConceptOrderConfig.parse(
        dict(enabled=True,min_items_per_concept=1,focus_batches=2,local_swap_window=2)|variant)
    pairs = fixture()
    state = random.getstate()
    expected = planner.build_concept_batch_plan(deepcopy(pairs),4,config,epoch,seed)
    assert planner.count_concept_batches(deepcopy(pairs),4,config,epoch,seed) == len(expected.batches)
    actual = planner.build_concept_batch_plan(deepcopy(pairs),4,config,epoch,seed)
    assert actual.state(config,seed,'crop-fixture') == expected.state(config,seed,'crop-fixture')
    assert actual.batches == expected.batches
    assert random.getstate() == state


def test_fast_count_does_not_materialize_occurrences_or_digest(monkeypatch):
    config = planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=4))
    def forbidden(*args,**kwargs):
        raise AssertionError('count preview materialized execution metadata')
    monkeypatch.setattr(planner,'make_occurrence',forbidden)
    monkeypatch.setattr(planner,'_batch_digest',forbidden)
    assert planner.count_concept_batches(fixture(),4,config,0,3)>0


@pytest.mark.parametrize('count',[0,1,2,15])
@pytest.mark.parametrize('batch_size',[1,4,16])
def test_empty_background_tails_and_max_multiplier(count,batch_size):
    pairs=fixture(count=count)
    for mode in ({'min_items_per_concept':999}, {'min_items_per_concept':1,'batch_multiplier':64}):
        config=planner.ConceptOrderConfig.parse(dict(enabled=True)|mode)
        expected=planner.build_concept_batch_plan(deepcopy(pairs),batch_size,config,2,3)
        assert planner.count_concept_batches(deepcopy(pairs),batch_size,config,2,3)==len(expected.batches)


def test_duplicate_source_identity_and_packing_completed_cursor():
    pairs=fixture(count=20)
    pairs.extend(deepcopy(pairs[:3]))
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=4))
    assert planner.count_concept_batches(deepcopy(pairs),4,config,1,4)==len(
        planner.build_concept_batch_plan(deepcopy(pairs),4,config,1,4).batches)
    pairs=fixture(count=20)
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,
        tail_packing_mode='bounded_window',batch_multiplier=2))
    for start in [0,2,5]:
        expected=planner.build_concept_batch_plan(deepcopy(pairs),4,config,1,4,packing_start_batch=start)
        assert planner.count_concept_batches(deepcopy(pairs),4,config,1,4,packing_start_batch=start)==len(expected.batches)
    with pytest.raises(ValueError):planner.count_concept_batches(pairs,0,config,0,0)


def test_ming_layer_batch_keys_and_supervision_identity():
    pairs=fixture()
    for i,(item,_) in enumerate(pairs):
        item.pop('_concept_batch_signature',None)
        item['_ming_batch_signature']=(bool(item['reference_images']),'rgba',i%3)
        item['_ming_supervision_identity']=f'layer-{i}'
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=3))
    assert planner.count_concept_batches(deepcopy(pairs),4,config,1,9)==len(
        planner.build_concept_batch_plan(deepcopy(pairs),4,config,1,9).batches)


@pytest.mark.parametrize('reuse',[False,True])
@pytest.mark.parametrize('packed',[False,True])
def test_epoch_preview_geometry_ownership_and_packing_starts(reuse,packed):
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,
        batch_multiplier=3,tail_packing_mode='bounded_window' if packed else 'off'))
    calls=[]
    def prepare(epoch):
        calls.append(epoch)
        return fixture()
    actual=planner.count_concept_epochs(prepare,range(4),4,config,7,
                                       reuse_geometry=reuse,packing_starts={1:2,3:4})
    assert calls==([0] if reuse else list(range(4)))
    assert actual==[len(planner.build_concept_batch_plan(fixture(),4,config,epoch,7,
        packing_start_batch={1:2,3:4}.get(epoch,0)).batches) for epoch in range(4)]


def test_dynamic_geometry_keeps_per_epoch_rng_and_filtering():
    config=planner.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=3))
    def prepare(epoch):
        pairs=fixture(count=31+epoch)
        for item,_ in pairs:
            item['bucket_width']=random.choice([512,768,1024])
        return pairs
    random.seed(283)
    state=random.getstate()
    expected=[len(planner.build_concept_batch_plan(prepare(e),4,config,e,7).batches) for e in range(3)]
    expected_rng=random.getstate()
    random.setstate(state)
    assert planner.count_concept_epochs(prepare,range(3),4,config,7)==expected
    assert random.getstate()==expected_rng
