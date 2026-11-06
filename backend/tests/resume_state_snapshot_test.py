"""Complete continuation metadata survives failed loads and same-step saves."""
import json
from pathlib import Path
import random
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.training import resume_state as recovery
from core.training.concept_batch_order import ConceptOrderConfig
from resume_epoch_bookkeeping_test import StateHarness
from concept_dataset_restart_test import context, guard


def test_snapshot_preserves_every_version_and_reuses_identical_bytes(tmp_path):
    source = tmp_path/'run_step_000040_state.json'
    first = b'{"batch_idx":42,"concept_batch_plan":{"permutation":[2,0,1]}}'
    second = b'{"batch_idx":0,"concept_batch_plan":null}'
    initial = recovery.snapshot_state(source, first)
    assert recovery.snapshot_state(source, first) == initial
    later = recovery.snapshot_state(source, second)
    assert initial != later and initial.read_bytes() == first and later.read_bytes() == second


def test_corrupt_snapshot_is_refused_without_overwrite(tmp_path):
    source = tmp_path/'state.json'
    snapshot = recovery.snapshot_state(source, b'original')
    snapshot.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        recovery.snapshot_state(source, b'original')
    assert snapshot.read_bytes() == b'corrupt'


def test_real_load_saves_complete_raw_state_before_an_admission_error(tmp_path, monkeypatch):
    owner = StateHarness(tmp_path)
    owner.save_training_state(40, 0, 42)
    path = owner._resume_sidecar_path(40, '_state.json')
    raw = path.read_bytes()
    from core.training import anima_experiments
    def reject(*args):
        raise ValueError('synthetic admission failure')
    monkeypatch.setattr(anima_experiments, 'restore', reject)
    with pytest.raises(ValueError, match='synthetic admission'):
        owner.load_training_state(40)
    assert path.read_bytes() == raw
    assert [p.read_bytes() for p in (tmp_path/'.resume_state_history').glob('*.json')] == [raw]


@pytest.mark.parametrize('operation', ['load', 'overwrite'])
def test_snapshot_io_failure_aborts_before_source_state_is_changed(tmp_path, monkeypatch, operation):
    owner = StateHarness(tmp_path)
    owner.save_training_state(40, 0, 42)
    path = owner._resume_sidecar_path(40, '_state.json')
    raw = path.read_bytes()
    def fail(*args):
        raise OSError('synthetic snapshot disk failure')
    monkeypatch.setattr(recovery, 'snapshot_state', fail)
    with pytest.raises(OSError, match='snapshot disk'):
        if operation == 'load': owner.load_training_state(40)
        else: owner.save_training_state(40, 0, 0)
    assert path.read_bytes() == raw


def test_same_step_write_keeps_old_cursor_and_permutation_in_snapshot(tmp_path):
    owner = StateHarness(tmp_path)
    owner._concept_batch_plan_state = {'permutation':[2,0,1]}
    owner.save_training_state(40, 0, 42)
    path = owner._resume_sidecar_path(40, '_state.json')
    original = path.read_bytes()
    owner._concept_batch_plan_state = None
    owner.save_training_state(40, 0, 0)
    assert json.loads(path.read_bytes())['batch_idx'] == 0
    assert [p.read_bytes() for p in (tmp_path/'.resume_state_history').glob('*.json')] == [original]


def test_snapshot_sync_failure_leaves_no_half_written_backup(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError('synthetic fsync failure')
    monkeypatch.setattr(recovery.os,'fsync',fail)
    with pytest.raises(OSError,match='fsync'):
        recovery.snapshot_state(tmp_path/'state.json',b'original')
    assert list((tmp_path/'.resume_state_history').iterdir()) == []


def request_for(state):
    return dict(version=1,mode='new_data_epoch',from_step=state['global_step'],
                stop_step=88415,seed=123,source_digest=recovery.state_digest(state))


def test_real_load_validates_request_and_consumed_receipt_does_not_restart_again(tmp_path):
    owner=StateHarness(tmp_path)
    owner.save_training_state(116,0,0)
    path=owner._resume_sidecar_path(116,'_state.json')
    state=json.loads(path.read_bytes())
    request=request_for(state)
    state[recovery.RESTART_KEY]=request
    path.write_text(json.dumps(state),encoding='utf-8')
    loaded=owner.load_training_state(116)
    assert owner._pending_data_epoch_restart == request and loaded['global_step'] == 116
    owner._pending_data_epoch_restart=None
    owner._data_epoch_restart_receipt=request
    owner.save_training_state(117,0,1)
    owner.load_training_state(117)
    assert owner._pending_data_epoch_restart is None and owner._data_epoch_restart_receipt == request


@pytest.mark.parametrize('change', ['digest','step','mode','version','seed','stop','extra','boolean_step'])
def test_recovery_request_must_match_the_complete_saved_state(change):
    state = dict(global_step=116, batch_idx=0)
    request = request_for(state)
    if change == 'digest': state['batch_idx'] = 1
    elif change == 'step': request['from_step'] = 117
    elif change == 'mode': request['mode'] = 'implicit'
    elif change == 'version': request['version'] = True
    elif change == 'seed': request['seed'] = -1
    elif change == 'stop': request['stop_step'] = 116
    elif change == 'extra': request['extra'] = True
    else:
        state['global_step'] = True
        request.update(from_step=1,source_digest=recovery.state_digest(state))
    state[recovery.RESTART_KEY] = request
    with pytest.raises(ValueError,match='recovery request'):
        recovery.validate_restart(state)


def test_authorized_epoch_restart_uses_real_admission_and_keeps_training_history(guard, tmp_path):
    scope = context(tmp_path,changed=False)
    cfg = ConceptOrderConfig.parse(dict(enabled=True,exposure_priority='least_mean',batch_multiplier=2))
    scope.update(concept_config=cfg,gradient_accumulation_steps=1,update_total_steps_callback=lambda target:None)
    state = scope['resume_training_state']
    state.update(global_step=116,concept_batch_plan=None,gradient_accumulation_steps=1,random_state=random.getstate(),
        concept_exposure=dict(mode='concept',counts={'synthetic':9},
            item_history=dict(version=1,start_step=7,counts={'a'*64:4})))
    owner = scope['self']
    owner._pending_data_epoch_restart = request_for(state)
    owner._reanchor_lr_schedule_total = lambda *args:None
    scope['_preview_concept_counts'] = lambda seed:[77]*5
    optimizer = owner.optimizer
    exec(guard,scope)
    assert scope['resume_training_state'] is None
    assert (scope['start_epoch'],scope['resume_batch_idx'],scope['global_step']) == (0,0,116)
    assert scope['actual_total_steps'] == 88415 and scope['batches_per_epoch'] == 77
    assert owner.optimizer is optimizer and owner._concept_order_seed == 123
    assert dict(owner._concept_exposure.counts) == {'synthetic':9}
    assert dict(owner._concept_exposure.item_counts) == {'a'*64:4}
    assert owner._concept_exposure.item_history_start_step == 7
    assert owner._pending_data_epoch_restart is None and owner._data_epoch_restart_receipt['from_step'] == 116


@pytest.mark.parametrize('change', ['strict','gas','saved_gas','mnt','saved_mnt','pending','ledger','online','runtime','crop','packed','stop_target'])
def test_epoch_recovery_refuses_pending_work_and_nonstatic_policies(change):
    state=dict(global_step=116,gradient_accumulation_steps=1,multi_noise_timesteps=1,random_state=random.getstate())
    owner=SimpleNamespace(_pending_data_epoch_restart=request_for(state),log_prefix='[test]')
    args=dict(policy='existing',gas=1,multi_noise_timesteps=1,concept=None)
    if change == 'strict': args['policy']='strict'
    elif change == 'gas': args['gas']=2
    elif change == 'saved_gas': state['gradient_accumulation_steps']=2
    elif change == 'mnt': args['multi_noise_timesteps']=2
    elif change == 'saved_mnt': state['multi_noise_timesteps']=2
    elif change == 'pending': state['occurrence_gradients']={'file':'pending'}
    elif change == 'ledger': state['resume_batch_plan']={'version':1}
    elif change == 'online': state['moss_online_plan']={'version':1}
    elif change == 'runtime': owner._pending_training_runtime={'version':1}
    elif change == 'crop': owner.crop_planner=object()
    elif change == 'packed': args['concept']=SimpleNamespace(packed=True)
    else: args['stop_step']=88416
    before=random.getstate()
    with pytest.raises(ValueError,match='clean update boundary'):
        recovery.consume_restart(owner,state,**args)
    assert random.getstate() == before
