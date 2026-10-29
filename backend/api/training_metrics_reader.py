"""Bounded per-series sampling; sparse probes do not depend on loss timestamps."""
import math

SERIES_FIELDS = (
    "loss", "recon_loss", "learning_rate", "grad_norm",
    "grad_norm_text_encoder", "grad_norm_text_encoder_1", "grad_norm_text_encoder_2",
    "grad_norm_unet", "grad_norm_vision_encoder", "param_update_norm_unet",
    "param_update_norm_te1", "param_update_norm_te2", "param_update_norm_ve",
    "param_cumulative_drift_unet", "param_cumulative_drift_te1",
    "param_cumulative_drift_te2", "param_cumulative_drift_ve",
)


def _valid(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


class SeriesSampler:
    """Keep sparse series whole, bucket extrema and every session's endpoints."""
    def __init__(self, max_points, min_step, max_step):
        if max_points < 1:
            raise ValueError("max_points must be positive")
        self.limit = max_points
        self.start = min_step
        self.span = max(1, max_step - min_step + 1)
        self.bins = max(1, (max_points - 2) // 2)
        self.small = []
        self.buckets = {}
        self.edges = {}

    def add(self, step, resume, value, timestamp):
        if not _valid(value):
            return
        point = (step, resume, value, timestamp)
        if self.small is not None:
            self.small.append(point)
            if len(self.small) > self.limit:
                self.small = None
        bucket = min(self.bins - 1, (step - self.start) * self.bins // self.span)
        previous = self.buckets.get(bucket)
        if previous is None:
            self.buckets[bucket] = (point, point)
        else:
            low, high = previous
            self.buckets[bucket] = (point if value < low[2] else low,
                                    point if value >= high[2] else high)
        if resume not in self.edges:
            self.edges[resume] = (point, point)
        else:
            self.edges[resume] = (self.edges[resume][0], point)

    def finish(self):
        points = self.small
        if points is None:
            # Endpoints are additive: rollback sessions must never disappear.
            points = [p for pair in (*self.buckets.values(), *self.edges.values()) for p in pair]
        unique = {(p[0], p[1]): p for p in points}
        return [dict(step=step, resume_seq=resume, value=value,
                     timestamp=timestamp.isoformat() if timestamp else None)
                for (step, resume), (_, _, value, timestamp) in sorted(unique.items())]


def read_metric_series(db, run_id, max_points, min_step, max_step):
    from database.models import TrainingMetrics as Metric
    builtins = {name: SeriesSampler(max_points, min_step, max_step) for name in SERIES_FIELDS}
    extras = {}
    columns = [Metric.step, Metric.resume_seq, Metric.timestamp,
               *(getattr(Metric, name) for name in SERIES_FIELDS), Metric.extra_metrics]
    rows = db.query(*columns).filter(
        Metric.run_id == run_id, Metric.step >= min_step, Metric.step <= max_step,
    ).order_by(Metric.step, Metric.resume_seq).yield_per(1000)
    for row in rows:
        step, resume, timestamp = row[:3]
        resume = resume or 0
        for name, value in zip(SERIES_FIELDS, row[3:-1]):
            if value is not None:
                builtins[name].add(step, resume, value, timestamp)
        extra = row[-1]
        if isinstance(extra, dict):
            for name, value in extra.items():
                if _valid(value):
                    if name not in extras:
                        extras[name] = SeriesSampler(max_points, min_step, max_step)
                    extras[name].add(step, resume, value, timestamp)
    return {**{name: sampler.finish() for name, sampler in builtins.items()},
            "extra_metrics": {name: sampler.finish() for name, sampler in extras.items()}}
