"""Fixed planning-policy admission and scoped patch restoration, without CUDA."""
from pathlib import Path
from types import SimpleNamespace
import json
from copy import deepcopy

import pytest

from core.training import base_trainer as bt,concept_plan_cache as cache
from planning_probe_support import PlanningProfiles
from run_prefill_gpu_batch import build_planning_cases
from prefill_probe_support import BASELINE

ROOT=Path(__file__).parents[2]


@pytest.mark.parametrize('execute',[False,True])
def test_three_full_profiles_plus_two_subset_profiles_reuse_existing_reference(tmp_path,execute):
    cases=build_planning_cases(ROOT,ROOT,tmp_path/'evidence',tmp_path/'planning',execute=execute)
    assert len(cases)==5
    assert [(case['case'],case['policy']) for case in cases]==[
        ('full_metadata','recompute'),('full_metadata','cold'),('full_metadata','restored'),('subset','cold'),('subset','restored')]
    for row in cases:
        assert ('--execute' in row['command'])==execute
        assert ('--planning-cache-from' in row['command'])==(row['policy']=='restored')
        assert ('--compare-final' in row['command'])==(execute and row['case']=='subset')
        assert not any('/start' in arg or '/stop' in arg for arg in row['command'])


@pytest.mark.parametrize('policy',['recompute','cold','restored'])
def test_cache_policy_and_negative_seed_patches_restore_on_exit(tmp_path,policy):
    evidence=tmp_path/'evidence';evidence.mkdir()
    for name in ('initial-private.json','general-fixture-private.json','metadata-sources.json'):
        (evidence/name).write_text('{}')
    args=SimpleNamespace(variant='candidate',baseline=BASELINE,case='full_metadata',measurement='quiet',
        planning_policy=policy,planning_cache_from=tmp_path/'cold' if policy=='restored' else None,
        output=tmp_path/'new',execute=False,profile='combined',evidence=evidence)
    original=bt.resolve_run_seed;receipt={}
    import torch
    with PlanningProfiles() as profiles:
        profiles.validate(args,ROOT);profiles.bind(args,ROOT,bt,receipt,torch)
        assert cache._suppressed.get()==(policy=='recompute')
        profiles.record(dict(phase='worker_imports_and_config',event='ready'))
        assert bt.resolve_run_seed(-1)[0]==(185011 if policy=='restored' else 185010)
        assert bt.resolve_run_seed(73)==(73,False)
        assert receipt['hub_upload_disabled']
    assert bt.resolve_run_seed is original and not cache._suppressed.get()


def test_full_metadata_refuses_heavy_diagnostics_and_missing_warm_source(tmp_path):
    args=SimpleNamespace(variant='candidate',baseline=BASELINE,case='full_metadata',measurement='diagnostic',
        output=tmp_path/'new',planning_policy='restored',planning_cache_from=None,execute=False)
    with pytest.raises(ValueError):PlanningProfiles().validate(args,ROOT)


def collection_fixture():
    from prefill_probe_test import fixture
    _,source,source_logs=fixture();reference=source['diagnostic-combined']
    reference.update(preview_counts=[[4,4]],concept_plan_state=dict(digest='stable'),hub_upload_disabled=True)
    batch=dict(execute=True,complete=True,lifecycle_posts=0,cases=[]);receipts={};logs={}
    for scope,policies in (('full_metadata',('recompute','cold','restored')),('subset',('cold','restored'))):
        for policy in policies:
            label=scope+'-'+policy
            row=deepcopy(reference);row.update(planning_policy=policy,planning_cache_suppressed=policy=='recompute',
                plans=[dict(digest='stable',seed=185)],planning_cache_events=[],planning_cache_bytes=1,elapsed_without_diagnostics_s=10)
            if policy=='restored':row.update(planning_cache_events=[dict(kind='counts',status='hit'),dict(kind='epoch',status='hit')],planning_cache_import={'v1/payload.gz':'sha'})
            if scope=='full_metadata':row.update(metadata_boundary_reached=True,updates=[],encodings=[],startup_events=[])
            receipts[label]=row;logs[label]=source_logs['diagnostic-combined']
            batch['cases'].append(dict(label=label,policy=policy,case=scope,state='passed',exit_code=0,driver_samples=[dict(memory_mib=1)]))
    return batch,receipts,logs,reference


def test_planning_collection_requires_physical_and_calibrated_equivalence():
    from collect_planning_gpu import collect
    batch,receipts,logs,reference=collection_fixture()
    assert collect(batch,receipts,logs,reference)['accepted']


@pytest.mark.parametrize('damage',['dry','failed','source','state','counts','warm','numeric','nan','optimizer','uploads','pixel'])
def test_planning_collector_rejects_incomplete_or_changed_evidence(damage):
    from collect_planning_gpu import collect
    batch,receipts,logs,reference=collection_fixture();row=receipts['subset-restored']
    if damage=='dry':batch['execute']=False
    elif damage=='failed':batch['cases'][0]['state']='failed'
    elif damage=='source':row['runtime_source_sha256']['source']='changed'
    elif damage=='state':row['concept_plan_state']['digest']='changed'
    elif damage=='counts':receipts['full_metadata-restored']['preview_counts'][-1]=[3]
    elif damage=='warm':row['planning_cache_events']=[]
    elif damage=='numeric':row['numeric_comparison']['max_abs']=1.
    elif damage=='nan':row['peak_vram_allocated']=float('nan')
    elif damage=='optimizer':logs['subset-restored']='no restore'
    elif damage=='uploads':row['hub_upload_disabled']=False
    elif damage=='pixel':receipts['full_metadata-cold']['updates']=[dict(loss=.1)]
    with pytest.raises(ValueError):collect(batch,receipts,logs,reference)
