"""Bounded metric-row merging; callers own routing, commit and session lifetime."""
from datetime import datetime

from sqlalchemy import tuple_
from sqlalchemy.orm import Session

from database.models import TrainingMetrics

METRIC_COLUMNS = (
    "loss", "recon_loss", "learning_rate", "grad_norm", "grad_norm_text_encoder",
    "grad_norm_text_encoder_1", "grad_norm_text_encoder_2", "grad_norm_unet",
    "grad_norm_vision_encoder", "param_update_norm_unet", "param_update_norm_te1",
    "param_update_norm_te2", "param_update_norm_ve", "param_cumulative_drift_unet",
    "param_cumulative_drift_te1", "param_cumulative_drift_te2", "param_cumulative_drift_ve",
)
DIFFUSION_REQUIRED_FIELDS = (
    "step", "loss", "recon_loss", "learning_rate", "grad_norm",
    "grad_norm_text_encoder", "grad_norm_unet",
)
DIFFUSION_INSERT_VALUES = {"loss": 0.0, "recon_loss": 0.0, "learning_rate": 0.0}
# One run bind + two binds/key stays below SQLite's older 999-bind limit.
_READ_KEYS_PER_QUERY = 256


def merge_metric_rows(
    db: Session, run_id: int, entries, *, columns=METRIC_COLUMNS,
    insert_values=None, update_timestamps=False, required_fields=(),
) -> None:
    entries = list(entries)
    if not entries:
        return
    # Keep caller-specific required-field failures before mutating rows.
    for entry in entries:
        for key in ("step", *required_fields):
            entry[key]
    keys = list(dict.fromkeys((entry.get("resume_seq", 0), entry["step"]) for entry in entries))
    rows = {}
    for start in range(0, len(keys), _READ_KEYS_PER_QUERY):
        found = db.query(TrainingMetrics).filter(
            TrainingMetrics.run_id == run_id,
            tuple_(TrainingMetrics.resume_seq, TrainingMetrics.step).in_(keys[start:start + _READ_KEYS_PER_QUERY]),
        ).all()
        rows.update(((row.resume_seq, row.step), row) for row in found)

    insert_values = insert_values or {}
    for entry in entries:
        key = (entry.get("resume_seq", 0), entry["step"])
        row = rows.get(key)
        is_new = row is None
        if is_new:
            row = TrainingMetrics(run_id=run_id, resume_seq=key[0], step=key[1], epoch=entry.get("epoch"))
            db.add(row)
            rows[key] = row
        for column in columns:
            value = entry.get(column)
            if value is not None:
                setattr(row, column, value)
            elif is_new and column in insert_values:
                setattr(row, column, insert_values[column])
        extra = entry.get("extra")
        if extra:
            row.extra_metrics = {**(row.extra_metrics or {}), **extra}
        if not is_new and update_timestamps:
            row.timestamp = datetime.now()
