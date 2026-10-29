"""Metric-row compatibility, bounded queries and ordered final flushes on CPU."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, select, tuple_
from sqlalchemy.orm import Session, sessionmaker

from database.models import TrainingBase, TrainingMetrics, TrainingRun
from database.training_metrics import merge_metric_rows, DIFFUSION_INSERT_VALUES, DIFFUSION_REQUIRED_FIELDS

GOLDEN=json.loads((Path(__file__).parent/"fixtures/training_metric_writer_golden.json").read_text(encoding="utf-8"))


def make_database(tmp_path, *, file=False):
    engine=create_engine("sqlite:///"+str(tmp_path/"metrics.db") if file else "sqlite:///:memory:")
    TrainingBase.metadata.create_all(engine)
    factory=sessionmaker(bind=engine)
    with factory() as seed:
        for run_id in (1,2):
            seed.add(TrainingRun(id=run_id,run_id="fixture-"+str(run_id),run_name="fixture-"+str(run_id),
                training_method="lora",base_model_path="fixture",output_dir=str(tmp_path),total_steps=1000))
        seed.add_all([TrainingMetrics(**values,timestamp=datetime(2000,1,1)) for values in GOLDEN["initial"]])
        seed.commit()
    return engine,factory


def scalar_rows(session):
    columns=[column.name for column in TrainingMetrics.__table__.columns if column.name not in ("id","timestamp")]
    return [{name:getattr(row,name) for name in columns} for row in session.query(TrainingMetrics).order_by(
        TrainingMetrics.run_id,TrainingMetrics.resume_seq,TrainingMetrics.step)]


def wire_catalog(monkeypatch, factory, *, fail_commit=False):
    import database
    from database import training_detail_store as detail
    import api.websocket
    sessions=[];closed=[];broadcasts=[];original_open=detail.open_training_history_session
    def tracked(db,label):
        original_close=db.close
        def close():closed.append(label);original_close()
        db.close=close
        if fail_commit:
            def fail():raise RuntimeError("synthetic commit failure")
            db.commit=fail
        return db
    def get():
        db=tracked(factory(),"catalog");sessions.append(db);return iter([db])
    def opened(catalog,run_id):
        db,owned,mode=original_open(catalog,run_id)
        if owned:tracked(db,"history")
        return db,owned,mode
    monkeypatch.setattr(database,"get_training_db",get)
    monkeypatch.setattr(detail,"open_training_history_session",opened)
    monkeypatch.setattr(api.websocket,"manager",SimpleNamespace(send_training_metrics=lambda **values:broadcasts.append(values)))
    return closed,broadcasts


def prepare_owned_store(factory):
    from database.training_detail_store import RUN_DB_V2,initialize_run_detail_database,open_run_detail_session
    with factory() as catalog:
        run=catalog.get(TrainingRun,1);run.detail_store=RUN_DB_V2;run.detail_schema_version=2
        run.detail_state="ready";run.detail_db_name="training_run.db";catalog.commit()
        initialize_run_detail_database(run)
        with open_run_detail_session(run) as local:
            local.add_all([TrainingMetrics(**values,timestamp=datetime(2000,1,1))
                          for values in GOLDEN["initial"] if values["run_id"]==1])
            local.commit()


@pytest.mark.parametrize("v2",[False,True])
def test_base_writer_matches_prechange_scalars_and_routes_its_store(tmp_path,monkeypatch,v2):
    from core.training.base_trainer import BaseTrainer
    from database.training_detail_store import RUN_DB_V2,initialize_run_detail_database,open_run_detail_session
    engine,factory=make_database(tmp_path)
    if v2:prepare_owned_store(factory)
    closed,broadcasts=wire_catalog(monkeypatch,factory)
    BaseTrainer._flush_metrics_to_db(SimpleNamespace(run_id=1,log_prefix="[test]"),GOLDEN["diffusion"])
    with factory() as catalog:
        if v2:
            with open_run_detail_session(catalog.get(TrainingRun,1)) as local:
                assert scalar_rows(local)==[row for row in GOLDEN["expected_diffusion"]["rows"] if row["run_id"]==1]
            assert len(catalog.query(TrainingMetrics).all())==len(GOLDEN["initial"])
        else:assert scalar_rows(catalog)==GOLDEN["expected_diffusion"]["rows"]
    assert broadcasts==GOLDEN["expected_diffusion"]["broadcasts"]
    assert closed==(["history","catalog"] if v2 else ["catalog"])
    engine.dispose()


@pytest.mark.parametrize("v2",[False,True])
def test_vae_writer_keeps_its_nullable_and_column_policies(tmp_path,monkeypatch,v2):
    from core.training.vae.vae_trainer import VaeTrainer
    engine,factory=make_database(tmp_path)
    if v2:prepare_owned_store(factory)
    closed,broadcasts=wire_catalog(monkeypatch,factory)
    trainer=SimpleNamespace(run_id=1,resume_seq=1,log_prefix="[test]")
    for batch in GOLDEN["vae_batches"]:
        trainer._metrics_buffer={int(key):dict(entry) for key,entry in batch.items()}
        VaeTrainer._flush_metrics(trainer)
        assert not trainer._metrics_buffer
    from database.training_detail_store import open_run_detail_session
    with factory() as catalog:
        db=open_run_detail_session(catalog.get(TrainingRun,1)) if v2 else catalog
        try:
            expected=GOLDEN["expected_vae"]["rows"]
            assert scalar_rows(db)==([row for row in expected if row["run_id"]==1] if v2 else expected)
            assert db.query(TrainingMetrics).filter_by(run_id=1,resume_seq=1,step=1).one().timestamp==datetime(2000,1,1)
        finally:
            if v2:db.close()
    assert not broadcasts and closed==(["history","catalog"]*2 if v2 else ["catalog","catalog"])
    engine.dispose()


def test_new_duplicate_keys_merge_extra_and_keep_first_epoch(tmp_path):
    engine,factory=make_database(tmp_path)
    with factory() as db:
        merge_metric_rows(db,1,[{"step":9,"resume_seq":3,"epoch":4,"loss":None,"extra":{"keep":1}},
            {"step":9,"resume_seq":3,"epoch":99,"loss":0,"extra":{"add":2}}],insert_values=DIFFUSION_INSERT_VALUES)
        db.commit()
        row=db.query(TrainingMetrics).filter_by(run_id=1,resume_seq=3,step=9).one()
        assert row.epoch==4 and row.loss==0 and row.recon_loss==0 and row.extra_metrics=={"keep":1,"add":2}
    engine.dispose()


def test_read_queries_and_bind_count_are_bounded_for_a_large_buffer(tmp_path):
    engine,factory=make_database(tmp_path);reads=[]
    def record(conn,cursor,statement,parameters,context,executemany):
        if statement.lstrip().upper().startswith("SELECT") and "TRAINING_METRICS" in statement.upper():
            reads.append(len(parameters))
    event.listen(engine,"before_cursor_execute",record)
    with factory() as db:
        merge_metric_rows(db,1,[{"step":step,"resume_seq":8,"loss":.5} for step in range(1000)])
        db.commit()
    event.remove(engine,"before_cursor_execute",record)
    assert len(reads)==4 and max(reads)<=513
    engine.dispose()


def test_prefetch_uses_the_run_resume_step_index(tmp_path):
    engine,_=make_database(tmp_path)
    query=select(TrainingMetrics).where(TrainingMetrics.run_id==1,
        tuple_(TrainingMetrics.resume_seq,TrainingMetrics.step).in_([(0,1),(1,1)]))
    with engine.connect() as db:
        sql=str(query.compile(engine,compile_kwargs={"literal_binds":True}))
        plans=[row[-1] for row in db.exec_driver_sql("EXPLAIN QUERY PLAN "+sql)]
    assert any("run_id=?" in plan and "resume_seq=?" in plan and "step=?" in plan for plan in plans)
    engine.dispose()


def test_required_fields_fail_before_mutating_and_rollback_is_caller_owned(tmp_path):
    engine,factory=make_database(tmp_path)
    with factory() as db:
        before=scalar_rows(db)
        with pytest.raises(KeyError):
            merge_metric_rows(db,1,[{"step":30,"loss":1}],required_fields=DIFFUSION_REQUIRED_FIELDS)
        assert scalar_rows(db)==before
        with pytest.raises(TypeError):
            merge_metric_rows(db,1,[{"step":1,"loss":1,"extra":[]},{"step":2,"loss":2,"extra":1}])
        db.rollback();assert scalar_rows(db)==before
    engine.dispose()


@pytest.mark.parametrize("vae",[False,True])
@pytest.mark.parametrize("v2",[False,True])
def test_failed_commit_is_nonfatal_closes_sessions_and_never_broadcasts(tmp_path,monkeypatch,capsys,vae,v2):
    from core.training.base_trainer import BaseTrainer
    from core.training.vae.vae_trainer import VaeTrainer
    engine,factory=make_database(tmp_path)
    if v2:prepare_owned_store(factory)
    closed,broadcasts=wire_catalog(monkeypatch,factory,fail_commit=True)
    from database.training_detail_store import open_run_detail_session
    with factory() as catalog:
        if v2:
            with open_run_detail_session(catalog.get(TrainingRun,1)) as local:before_local=scalar_rows(local)
        before=scalar_rows(catalog)
    trainer=SimpleNamespace(run_id=1,resume_seq=1,log_prefix="[test]",_metrics_buffer={10:{"loss":3,"extra":{}}})
    if vae:VaeTrainer._flush_metrics(trainer)
    else:BaseTrainer._flush_metrics_to_db(trainer,GOLDEN["diffusion"])
    with factory() as catalog:
        assert scalar_rows(catalog)==before
        if v2:
            with open_run_detail_session(catalog.get(TrainingRun,1)) as local:assert scalar_rows(local)==before_local
    assert closed==(["history","catalog"] if v2 else ["catalog"]) and not broadcasts
    assert "synthetic commit failure" in capsys.readouterr().out
    engine.dispose()


def bare_logger():
    return SimpleNamespace(run_id=1,log_prefix="[test]",_metrics_buffer=[],_metrics_flush_interval=10,
        _extra_metrics={},_db_futures=[],_feed_lr_trigger_signals=lambda *args:None)


def test_force_flush_waits_for_the_older_async_write():
    from core.training.base_trainer import BaseTrainer
    logger=bare_logger();started=threading.Event();release=threading.Event();drained=threading.Event();writes=[];errors=[]
    def old():started.set();assert release.wait(5);writes.append("old")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(old);assert started.wait(5)
        class Observed:
            def result(self):drained.set();return future.result()
        logger._db_futures=[Observed()]
        logger._flush_metrics_to_db=lambda buffer:writes.append("new")
        def forced():
            try:BaseTrainer._log_metrics_to_db(logger,step=1,loss=2,force_flush=True)
            except BaseException as exc:errors.append(exc)
        thread=threading.Thread(target=forced);thread.start()
        try:
            assert drained.wait(5);assert writes==[]
        finally:release.set();thread.join(5)
    assert not thread.is_alive() and not errors and writes==["old","new"]
    assert logger._db_futures==[]


def test_failed_older_future_does_not_abort_a_force_flush(capsys):
    from core.training.base_trainer import BaseTrainer
    logger=bare_logger();written=[]
    class Failed:
        def result(self):raise RuntimeError("earlier metadata failure")
    logger._db_futures=[Failed()];logger._flush_metrics_to_db=lambda buffer:written.append(buffer)
    BaseTrainer._log_metrics_to_db(logger,step=4,loss=.3,force_flush=True)
    assert len(written)==1 and logger._db_futures==[]
    assert "earlier metadata failure" in capsys.readouterr().out


def test_cleanup_drains_before_the_final_buffer():
    from core.training.base_trainer import BaseTrainer
    events=[]
    logger=SimpleNamespace(run_id=1,log_prefix="[test]",_metrics_buffer=[{"step":1}],
        _shutdown_db_executor=lambda:events.append("drain"),_flush_metrics_to_db=lambda buffer:events.append("write"),
        _layer_offload_conductors=lambda:())
    BaseTrainer.cleanup(logger)
    assert events==["drain","write"] and logger._metrics_buffer==[]


def test_normal_flush_remains_deferred_and_keeps_the_buffer_cadence():
    from core.training.base_trainer import BaseTrainer
    logger=bare_logger();logger._metrics_flush_interval=2;jobs=[];written=[]
    class Future:
        def done(self):return False
    class Executor:
        def submit(self,fn,buffer):jobs.append((fn,buffer));return Future()
    logger._db_executor=Executor();logger._flush_metrics_to_db=lambda buffer:written.append(buffer)
    BaseTrainer._log_metrics_to_db(logger,step=0,loss=.5)
    assert not jobs and len(logger._metrics_buffer)==1
    BaseTrainer._log_metrics_to_db(logger,step=1,loss=.4)
    assert len(jobs)==1 and logger._metrics_buffer==[] and not written
    jobs[0][0](jobs[0][1])
    assert [entry["step"] for entry in written[0]]==[0,1]
