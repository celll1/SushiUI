"""Synchronous metrics metadata service; workers own every database session."""
from collections import OrderedDict
import threading
from fastapi import HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models import TrainingRun

_EPOCH_ROWS_LOCK = threading.Lock()
_EPOCH_ROWS_CACHE: "OrderedDict[tuple, list]" = OrderedDict()
_EPOCH_ROWS_MAX = 32


def _read_epoch_rows_cached(metrics_db, run_id, step_cap):
    from database.models import TrainingMetrics
    from api.training_metrics_reader import _db_identity, _raw_sqlite_connection

    raw_conn = _raw_sqlite_connection(metrics_db)
    cache_key = None
    if raw_conn is not None:
        row_count, max_id = raw_conn.execute(
            "SELECT COUNT(*), MAX(id) FROM training_metrics WHERE run_id = ? AND step <= ?",
            (run_id, step_cap),
        ).fetchone()
        cache_key = (_db_identity(metrics_db), int(run_id), int(step_cap), int(row_count or 0), max_id)
        with _EPOCH_ROWS_LOCK:
            hit = _EPOCH_ROWS_CACHE.get(cache_key)
            if hit is not None:
                _EPOCH_ROWS_CACHE.move_to_end(cache_key)
                return hit

    rows = metrics_db.query(
        TrainingMetrics.resume_seq, TrainingMetrics.epoch,
        func.min(TrainingMetrics.step), func.max(TrainingMetrics.step),
    ).filter(
        TrainingMetrics.run_id == run_id,
        TrainingMetrics.epoch.isnot(None),
        TrainingMetrics.step <= step_cap,
    ).group_by(TrainingMetrics.resume_seq, TrainingMetrics.epoch).all()

    if cache_key is not None:
        plain = [tuple(r) for r in rows]
        with _EPOCH_ROWS_LOCK:
            _EPOCH_ROWS_CACHE[cache_key] = plain
            _EPOCH_ROWS_CACHE.move_to_end(cache_key)
            while len(_EPOCH_ROWS_CACHE) > _EPOCH_ROWS_MAX:
                _EPOCH_ROWS_CACHE.popitem(last=False)
        return plain
    return rows


def read_metrics_owned(engine, run_id, max_points):
    with Session(bind=engine, autoflush=False) as db:
        return read_metrics_payload(db, run_id, max_points)


def read_metrics_payload(db, run_id, max_points):
    from database.models import TrainingMetrics
    from core.training.metric_registry import EXTRA_METRIC_DEFS

    def _resume_markers_with_catalog_fallback(rows):
        markers = [
            {"resume_seq": int(rs), "step": int(step)}
            for rs, step in rows if rs and int(rs) > 0 and step is not None
        ]
        fallback_step = run.resumed_from_step
        if (
            run.last_resumed_at is not None
            and fallback_step is not None
            and not any(marker["step"] in (int(fallback_step), int(fallback_step) + 1) for marker in markers)
        ):
            # Older writers may retain the restart boundary only in the catalogue.
            next_seq = max((marker["resume_seq"] for marker in markers), default=0) + 1
            markers.append({"resume_seq": next_seq, "step": int(fallback_step)})
        if fallback_step is not None:
            for marker in markers:
                if marker["step"] == int(fallback_step) + 1:
                    marker["step"] = int(fallback_step)
        return sorted(markers, key=lambda marker: (marker["step"], marker["resume_seq"]))

    run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")

    metrics_db = db
    owns_metrics_db = False
    try:
        from database.training_detail_store import (
            RUN_DB_V2,
            detail_store_kind,
            open_run_detail_session,
        )
        if detail_store_kind(run) == RUN_DB_V2 and run.detail_state == "ready":
            try:
                metrics_db = open_run_detail_session(run)
                owns_metrics_db = True
            except Exception:
                # Keep the retained central rollback copy when the output drive is unavailable.
                metrics_db = db

        result = metrics_db.query(
            func.min(TrainingMetrics.step),
            func.max(TrainingMetrics.step)
        ).filter(TrainingMetrics.run_id == run_id).first()

        min_step, max_step = result
        if min_step is None and owns_metrics_db:
            # The central mirror can commit before the first run-owned batch.
            central_bounds = db.query(
                func.min(TrainingMetrics.step),
                func.max(TrainingMetrics.step)
            ).filter(TrainingMetrics.run_id == run_id).first()
            if central_bounds[0] is not None:
                metrics_db.close()
                metrics_db = db
                owns_metrics_db = False
                min_step, max_step = central_bounds
        if min_step is None or max_step is None:
            # No metrics yet
            response = {
                "loss": [],
                "recon_loss": [],
                "learning_rate": [],
                "grad_norm": [],
                "grad_norm_text_encoder": [],
                "grad_norm_unet": [],
                "grad_norm_vision_encoder": [],
                "param_update_norm_unet": [],
                "param_update_norm_te1": [],
                "param_update_norm_te2": [],
                "param_update_norm_ve": [],
                "param_cumulative_drift_unet": [],
                "param_cumulative_drift_te1": [],
                "param_cumulative_drift_te2": [],
                "param_cumulative_drift_ve": [],
                "epoch_boundaries": [],
                "epoch_context": None,
                "resume_markers": _resume_markers_with_catalog_fallback([]),
            }
            return response

        from api.training_metrics_reader import read_metric_series
        series = read_metric_series(metrics_db, run_id, max_points, min_step, max_step)
        extra_series = series["extra_metrics"]

        from core.training.epoch_timeline import epoch_timeline, read_dataset_resets
        step_cap = run.current_step if run.current_step is not None else max_step
        epoch_rows = _read_epoch_rows_cached(metrics_db, run_id, step_cap)
        timeline = epoch_timeline(epoch_rows, read_dataset_resets(run.output_dir))

        resume_rows = metrics_db.query(
            TrainingMetrics.resume_seq, func.min(TrainingMetrics.step)
        ).filter(
            TrainingMetrics.run_id == run_id,
        ).group_by(TrainingMetrics.resume_seq).order_by(TrainingMetrics.resume_seq.asc()).all()
        resume_markers = _resume_markers_with_catalog_fallback(resume_rows)

        response = {
            **series,
            "extra_metric_defs": {
                # Unknown keys keep frontend family inference instead of forcing "other".
                k: EXTRA_METRIC_DEFS.get(k, {"label": k, "dashed": True})
                for k in extra_series
            },
            **timeline,
            "resume_markers": resume_markers,
        }
        return response

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to read metrics from DB: {str(e)}")
    finally:
        if owns_metrics_db:
            metrics_db.close()
