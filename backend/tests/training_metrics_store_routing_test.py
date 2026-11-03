"""The unchanged metrics API reads legacy and run-owned stores correctly."""

import asyncio

import pytest
import torch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

torch.cuda.get_device_capability = lambda *args, **kwargs: (8, 9)
torch.cuda._lazy_init = lambda *args, **kwargs: None
torch._C._cuda_init = lambda *args, **kwargs: None

from api.routes import (  # noqa: E402
    _resolve_training_epoch,
    get_tagger_training_metrics,
    get_training_checkpoints,
    get_training_metrics_db,
    get_training_run,
)
from database.models import (  # noqa: E402
    TaggerTrainingMetrics,
    TaggerTrainingRun,
    TrainingBase,
    TrainingCheckpoint,
    TrainingMetrics,
    TrainingRun,
)
from database.training_detail_store import (  # noqa: E402
    RUN_DB_V2,
    initialize_tagger_detail_database,
    initialize_run_detail_database,
    open_tagger_detail_session,
    open_run_detail_session,
)


def _central(tmp_path, *, v2):
    engine = create_engine(f"sqlite:///{tmp_path / 'central.db'}")
    TrainingBase.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    run = TrainingRun(
        run_id="run-uuid",
        run_name="run",
        training_method="lora",
        base_model_path="model",
        output_dir=str(tmp_path),
        total_steps=10,
        detail_store=RUN_DB_V2 if v2 else None,
        detail_schema_version=2 if v2 else None,
        detail_state="ready" if v2 else None,
        detail_db_name="training_run.db" if v2 else None,
    )
    db.add(run)
    db.flush()
    db.add(TrainingMetrics(run_id=run.id, step=1, loss=0.1))
    db.commit()
    return db, run


def _metrics(db, run):
    return asyncio.run(get_training_metrics_db(run.id, 1000, db))


def test_legacy_metrics_stay_in_central_database(tmp_path):
    central, run = _central(tmp_path, v2=False)
    assert _metrics(central, run)["loss"][0]["value"] == 0.1
    central.close()


@pytest.mark.parametrize('v2',[False,True])
def test_allocator_diagnostics_preserve_signed_deltas_and_absent_history(tmp_path,v2):
    central,run=_central(tmp_path,v2=v2)
    if v2:initialize_run_detail_database(run)
    target=open_run_detail_session(run) if v2 else central
    values=dict(activation_dispatch_allocator_slack_gib=4.,
        activation_dispatch_allocator_slack_next_gib=4.,activation_dispatch_oom_retried=1.,
        activation_dispatch_cache_trimmed=0.,activation_dispatch_trim_capacity_delta_gib=-.25,
        activation_dispatch_allocator_observed_gib=9.)
    target.add(TrainingMetrics(run_id=run.id,step=2,loss=.1,extra_metrics=values));target.commit()
    payload=_metrics(central,run)
    for name,value in values.items():
        points=payload['extra_metrics'][name]
        assert len(points)==1 and points[0]['step']==2 and points[0]['value']==value
        assert name in payload['extra_metric_defs']
    assert payload['extra_metric_defs']['activation_dispatch_trim_capacity_delta_gib']['range']=={'kind':'auto'}
    if v2:target.close()
    central.close()


@pytest.mark.parametrize('v2', [False, True])
def test_constraint_metrics_keep_zero_values_and_registered_chart_units(tmp_path, v2):
    central, run = _central(tmp_path, v2=v2)
    if v2:
        initialize_run_detail_database(run)
        target = open_run_detail_session(run)
    else:
        target = central
    values = dict(anima_mlp_radius_ratio_max=1.2, anima_mlp_radius_limit=1.,
                  anima_mlp_projected_fraction=0., anima_cfg_penalty_loss=0.,
                  anima_cfg_cap_loss=0., anima_cfg_extra_rms_max=.02, anima_cfg_rms_limit=.025)
    target.add(TrainingMetrics(run_id=run.id, step=2, loss=.1, extra_metrics=values))
    target.commit()
    payload = _metrics(central, run)
    for name, value in values.items():
        assert payload['extra_metrics'][name][0]['value'] == value
        assert payload['extra_metrics'][name][0]['step'] == 2
    defs = payload['extra_metric_defs']
    assert defs['anima_mlp_radius_ratio_max']['scale_group'] == 'anima_mlp_radius_ratio'
    assert defs['anima_cfg_penalty_loss']['scale_group'] == 'loss_scale'
    assert defs['anima_cfg_cap_loss']['scale_group'] != 'loss_scale'
    assert defs['anima_cfg_extra_rms_max']['scale_group'] == defs['anima_cfg_rms_limit']['scale_group']
    assert 'anima_cfg_extra_rms_mean' not in payload['extra_metrics']
    if v2:
        target.close()
    central.close()


def test_v2_metrics_come_from_run_database(tmp_path):
    central, run = _central(tmp_path, v2=True)
    initialize_run_detail_database(run)
    local = open_run_detail_session(run)
    local.add(TrainingMetrics(run_id=run.id, step=1, loss=0.2))
    local.commit()
    local.close()

    assert _metrics(central, run)["loss"][0]["value"] == 0.2
    central.close()


@pytest.mark.parametrize("v2", [False, True])
def test_nonzero_reconstruction_monitor_reaches_metrics_api(tmp_path, v2):
    central, run = _central(tmp_path, v2=v2)
    if v2:
        initialize_run_detail_database(run)
    store = open_run_detail_session(run) if v2 else central
    store.add(TrainingMetrics(run_id=run.id, step=2, loss=.2, recon_loss=.37))
    store.commit()
    if v2:
        store.close()
    point = next(p for p in _metrics(central, run)["recon_loss"] if p["step"] == 2)
    assert point["value"] == .37
    central.close()


def test_v2_metrics_returns_both_rollback_sessions(tmp_path):
    central, run = _central(tmp_path, v2=True)
    initialize_run_detail_database(run)
    local = open_run_detail_session(run)
    local.add_all([
        TrainingMetrics(run_id=run.id, resume_seq=0, step=8, loss=0.8),
        TrainingMetrics(run_id=run.id, resume_seq=0, step=9, loss=0.9),
        TrainingMetrics(run_id=run.id, resume_seq=1, step=8, loss=1.8),
    ])
    local.commit()
    local.close()

    data = _metrics(central, run)
    assert [(p["resume_seq"], p["step"], p["value"]) for p in data["loss"]] == [
        (0, 8, 0.8), (1, 8, 1.8), (0, 9, 0.9),
    ]
    assert data["resume_markers"] == [{"resume_seq": 1, "step": 8}]
    central.close()


def test_v2_epoch_status_comes_from_run_database(tmp_path):
    central, run = _central(tmp_path, v2=True)
    run.current_step = 3
    run.config_yaml = "config:\n  process:\n    - train:\n        epochs: 4\n"
    central.commit()
    initialize_run_detail_database(run)
    local = open_run_detail_session(run)
    local.add(TrainingMetrics(run_id=run.id, step=3, epoch=1, loss=0.2))
    local.commit()
    local.close()

    assert _resolve_training_epoch(run, central) == (2, 4)
    central.close()


def test_missing_v2_database_falls_back_to_retained_central_rows(tmp_path):
    central, run = _central(tmp_path, v2=True)
    assert _metrics(central, run)["loss"][0]["value"] == 0.1
    central.close()


def test_empty_v2_database_falls_back_to_first_central_batch(tmp_path):
    central, run = _central(tmp_path, v2=True)
    initialize_run_detail_database(run)
    assert _metrics(central, run)["loss"][0]["value"] == 0.1
    central.close()


def test_v2_checkpoint_endpoints_read_run_database(tmp_path):
    central, run = _central(tmp_path, v2=True)
    initialize_run_detail_database(run)
    local = open_run_detail_session(run)
    local.add(TrainingCheckpoint(
        run_id=run.id,
        checkpoint_name="step-4",
        step=4,
        file_path=str(tmp_path / "step-4.safetensors"),
    ))
    local.commit()
    local.close()

    checkpoints = asyncio.run(get_training_checkpoints(run.id, central))
    detail = asyncio.run(get_training_run(run.id, central))

    assert checkpoints["checkpoints"][0]["step"] == 4
    assert detail["checkpoint_paths"] == [str(tmp_path / "step-4.safetensors")]
    central.close()


def test_empty_v2_checkpoint_store_falls_back_to_retained_central_rows(tmp_path):
    central, run = _central(tmp_path, v2=True)
    central.add(TrainingCheckpoint(
        run_id=run.id,
        checkpoint_name="rollout-step-2",
        step=2,
        file_path=str(tmp_path / "rollout-step-2.safetensors"),
    ))
    central.commit()
    initialize_run_detail_database(run)

    checkpoints = asyncio.run(get_training_checkpoints(run.id, central))
    detail = asyncio.run(get_training_run(run.id, central))

    assert checkpoints["checkpoints"][0]["step"] == 2
    assert detail["checkpoint_paths"] == [
        str(tmp_path / "rollout-step-2.safetensors")
    ]
    central.close()


def test_tagger_metrics_come_from_run_database(tmp_path):
    engine = create_engine("sqlite:///:memory:")
    TrainingBase.metadata.create_all(engine)
    central = sessionmaker(bind=engine)()
    run = TaggerTrainingRun(
        run_id="tagger-uuid",
        run_name="tagger",
        vision_encoder_path="model",
        output_dir=str(tmp_path),
        detail_store=RUN_DB_V2,
        detail_schema_version=2,
        detail_state="ready",
        detail_db_name="tagger_training_run.db",
    )
    central.add(run)
    central.add(TaggerTrainingMetrics(
        run_id=run.run_id, resume_seq=0, step=1, loss=0.1
    ))
    central.commit()
    initialize_tagger_detail_database(run)
    local = open_tagger_detail_session(run)
    local.add(TaggerTrainingMetrics(
        run_id=run.run_id, resume_seq=0, step=1, loss=0.2
    ))
    local.commit()
    local.close()

    data = get_tagger_training_metrics(run.run_id, 0, 2000, central)
    assert data[0]["loss"] == 0.2
    central.close()


def test_unknown_tagger_metrics_preserve_legacy_empty_response(tmp_path):
    engine = create_engine("sqlite:///:memory:")
    TrainingBase.metadata.create_all(engine)
    central = sessionmaker(bind=engine)()
    assert get_tagger_training_metrics("missing", 0, 2000, central) == []
    central.close()


@pytest.mark.parametrize("v2", [False, True])
def test_dataset_reset_timeline_and_coincident_resume_are_read_only(tmp_path, v2):
    from datetime import datetime
    central, run = _central(tmp_path, v2=v2)
    run.current_step = 102
    run.resumed_from_step = 100
    run.last_resumed_at = datetime.now()
    central.commit()
    if v2:
        initialize_run_detail_database(run)
    store = open_run_detail_session(run) if v2 else central
    store.add_all([TrainingMetrics(run_id=run.id, step=100, epoch=0, loss=.1),
                   TrainingMetrics(run_id=run.id, step=101, resume_seq=1, epoch=0, loss=.2),
                   TrainingMetrics(run_id=run.id, step=102, resume_seq=1, epoch=0, loss=.3)])
    store.commit()
    count_before = store.query(TrainingMetrics).count()
    logs = tmp_path/'logs'; logs.mkdir()
    (logs/'training_1.log').write_text('global_step=100 and optimizer state, restarting epoch bookkeeping from a fresh boundary.\nMetrics resume_seq = 1')
    data = _metrics(central, run)
    assert data['epoch_context']['display_epoch'] == 2
    assert data['epoch_context']['dataset_epoch'] == 1
    assert data['epoch_boundaries'][0]['step'] == 100
    assert data['resume_markers'] == [dict(resume_seq=1, step=100)]
    assert store.query(TrainingMetrics).count() == count_before
    assert run.current_step == 102
    assert _resolve_training_epoch(run, central)[0] == 1
    if v2:
        store.close()
    central.close()


@pytest.mark.parametrize("v2", [False, True])
def test_sparse_builtin_and_extra_series_survive_small_budget(tmp_path, v2):
    central, run = _central(tmp_path, v2=v2)
    run.current_step = 1000
    central.commit()
    if v2:
        initialize_run_detail_database(run)
    store = open_run_detail_session(run) if v2 else central
    store.add_all([TrainingMetrics(run_id=run.id,step=step,loss=step/1000,
        param_update_norm_unet=step if step % 100 == 0 else None,
        extra_metrics={'unregistered_probe':step*2} if step % 100 == 0 else None)
        for step in range(2,1001)])
    store.commit()
    data = asyncio.run(get_training_metrics_db(run.id,10,central))
    assert [p['step'] for p in data['param_update_norm_unet']] == list(range(100,1001,100))
    assert [p['step'] for p in data['extra_metrics']['unregistered_probe']] == list(range(100,1001,100))
    assert data['extra_metric_defs']['unregistered_probe']['label']=='unregistered_probe'
    assert data['loss'][0]['step']==(2 if v2 else 1)
    assert data['loss'][-1]['step']==1000
    if v2:
        store.close()
    central.close()
