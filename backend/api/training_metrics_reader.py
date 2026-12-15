"""Bounded per-series sampling; sparse probes do not depend on loss timestamps."""
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import threading

SERIES_FIELDS = (
    "loss", "recon_loss", "learning_rate", "grad_norm",
    "grad_norm_text_encoder", "grad_norm_text_encoder_1", "grad_norm_text_encoder_2",
    "grad_norm_unet", "grad_norm_vision_encoder", "param_update_norm_unet",
    "param_update_norm_te1", "param_update_norm_te2", "param_update_norm_ve",
    "param_cumulative_drift_unet", "param_cumulative_drift_te1",
    "param_cumulative_drift_te2", "param_cumulative_drift_ve",
)

_SERIES_CACHE_LOCK = threading.Lock()
_SERIES_MEM_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_SERIES_MEM_MAX = 16
_DISK_CACHE_MIN_ROWS = 5000
_CACHE_SCHEMA_VERSION = 1


def _valid(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _format_timestamp(ts):
    if ts is None:
        return None
    if hasattr(ts, "isoformat"):
        return ts.isoformat()
    # Match datetime.isoformat() for raw SQLite DATETIME strings ("YYYY-MM-DD HH:MM:SS(.000000)").
    s = str(ts)
    if len(s) >= 19 and s[10] == " ":
        s = s[:10] + "T" + s[11:]
    if s.endswith(".000000"):
        s = s[:-7]
    return s


class SeriesSampler:
    """Keep sparse series whole, bucket extrema and every session's endpoints."""
    __slots__ = ("limit", "start", "span", "bins", "small", "buckets", "edges", "_last_resume", "_last_edge")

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
        self._last_resume = None
        self._last_edge = None

    def add(self, step, resume, value, timestamp):
        if not (isinstance(value, (int, float)) and math.isfinite(value)):
            return
        point = None
        if self.small is not None:
            point = (step, resume, value, timestamp)
            self.small.append(point)
            if len(self.small) > self.limit:
                self.small = None

        bucket = (step - self.start) * self.bins // self.span
        if bucket >= self.bins:
            bucket = self.bins - 1
        pair = self.buckets.get(bucket)
        if pair is None:
            if point is None:
                point = (step, resume, value, timestamp)
            self.buckets[bucket] = [point, point]
        else:
            if value < pair[0][2]:
                if point is None:
                    point = (step, resume, value, timestamp)
                pair[0] = point
            if value >= pair[1][2]:
                if point is None:
                    point = (step, resume, value, timestamp)
                pair[1] = point

        # Rows arrive ordered by (resume_seq, step), so most calls hit the same resume.
        if resume == self._last_resume and self._last_edge is not None:
            self._last_edge[1] = (step, resume, value, timestamp) if point is None else point
        else:
            edge = self.edges.get(resume)
            if point is None:
                point = (step, resume, value, timestamp)
            if edge is None:
                edge = [point, point]
                self.edges[resume] = edge
            else:
                edge[1] = point
            self._last_resume = resume
            self._last_edge = edge

    def finish(self):
        points = self.small
        if points is None:
            # Endpoints are additive: rollback sessions must never disappear.
            points = [p for pair in (*self.buckets.values(), *self.edges.values()) for p in pair]
        unique = {(p[0], p[1]): p for p in points}
        return [
            dict(
                step=step,
                resume_seq=resume,
                value=value,
                timestamp=_format_timestamp(timestamp),
            )
            for (step, resume), (_, _, value, timestamp) in sorted(unique.items())
        ]


def _db_identity(db) -> str:
    try:
        bind = db.get_bind()
        url = getattr(bind, "url", None)
        if url is not None:
            db_name = getattr(url, "database", None)
            if db_name and db_name != ":memory:":
                return os.path.normcase(os.path.abspath(str(db_name)))
            return f"{url}:{id(bind)}"
    except Exception:
        pass
    return f"session:{id(db)}"


def _disk_cache_path(key: tuple) -> Path | None:
    try:
        from config.settings import settings
        cache_dir = Path(settings.cache_dir) / "training_metrics_cache"
        digest = hashlib.sha256(json.dumps(key, default=str).encode("utf-8")).hexdigest()[:24]
        return cache_dir / f"v{_CACHE_SCHEMA_VERSION}_{digest}.json"
    except Exception:
        return None


def _get_cached_series(key: tuple, allow_disk: bool):
    with _SERIES_CACHE_LOCK:
        hit = _SERIES_MEM_CACHE.get(key)
        if hit is not None:
            _SERIES_MEM_CACHE.move_to_end(key)
            return hit
    if allow_disk:
        path = _disk_cache_path(key)
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("_key") == list(key) and isinstance(data.get("series"), dict):
                    series = data["series"]
                    with _SERIES_CACHE_LOCK:
                        _SERIES_MEM_CACHE[key] = series
                        _SERIES_MEM_CACHE.move_to_end(key)
                        while len(_SERIES_MEM_CACHE) > _SERIES_MEM_MAX:
                            _SERIES_MEM_CACHE.popitem(last=False)
                    return series
            except Exception:
                pass
    return None


def _put_cached_series(key: tuple, series: dict, allow_disk: bool) -> None:
    with _SERIES_CACHE_LOCK:
        _SERIES_MEM_CACHE[key] = series
        _SERIES_MEM_CACHE.move_to_end(key)
        while len(_SERIES_MEM_CACHE) > _SERIES_MEM_MAX:
            _SERIES_MEM_CACHE.popitem(last=False)
    if allow_disk:
        path = _disk_cache_path(key)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps({"_key": list(key), "series": series}, separators=(",", ":")),
                    encoding="utf-8",
                )
                os.replace(tmp, path)
            except Exception:
                pass


def _raw_sqlite_connection(db):
    try:
        bind = db.get_bind()
        if getattr(bind.dialect, "name", None) != "sqlite":
            return None
        return db.connection().connection.driver_connection
    except Exception:
        return None


def read_metric_series(db, run_id, max_points, min_step, max_step):
    from database.models import TrainingMetrics as Metric

    raw_conn = _raw_sqlite_connection(db)
    cache_key = None
    allow_disk = False
    if raw_conn is not None:
        row_count, max_id = raw_conn.execute(
            "SELECT COUNT(*), MAX(id) FROM training_metrics WHERE run_id = ? AND step >= ? AND step <= ?",
            (run_id, min_step, max_step),
        ).fetchone()
        db_id = _db_identity(db)
        allow_disk = bool(row_count and row_count >= _DISK_CACHE_MIN_ROWS and not db_id.startswith("sqlite:///:memory:"))
        cache_key = (db_id, int(run_id), int(max_points), int(min_step), int(max_step), int(row_count or 0), max_id)
        cached = _get_cached_series(cache_key, allow_disk=allow_disk)
        if cached is not None:
            return cached

    builtins_list = [SeriesSampler(max_points, min_step, max_step) for _ in SERIES_FIELDS]
    extras = {}
    n_fields = len(SERIES_FIELDS)
    loads = json.loads
    isfinite = math.isfinite

    if raw_conn is not None:
        # ORDER BY resume_seq, step uses idx_run_resume_step (zero temp B-tree sort);
        # SeriesSampler.finish() sorts final points by (step, resume_seq).
        cols_sql = ", ".join(["step", "resume_seq", "timestamp", *SERIES_FIELDS, "extra_metrics"])
        cur = raw_conn.execute(
            f"SELECT {cols_sql} FROM training_metrics "
            "WHERE run_id = ? AND step >= ? AND step <= ? "
            "ORDER BY resume_seq, step",
            (run_id, min_step, max_step),
        )
        while True:
            batch = cur.fetchmany(8192)
            if not batch:
                break
            for row in batch:
                step = row[0]
                resume = row[1] or 0
                timestamp = row[2]
                for i in range(n_fields):
                    value = row[3 + i]
                    if value is not None:
                        builtins_list[i].add(step, resume, value, timestamp)
                raw_extra = row[-1]
                if raw_extra:
                    extra = loads(raw_extra) if isinstance(raw_extra, str) else raw_extra
                    if isinstance(extra, dict):
                        for name, value in extra.items():
                            if isinstance(value, (int, float)) and isfinite(value):
                                smp = extras.get(name)
                                if smp is None:
                                    smp = SeriesSampler(max_points, min_step, max_step)
                                    extras[name] = smp
                                smp.add(step, resume, value, timestamp)
    else:
        columns = [Metric.step, Metric.resume_seq, Metric.timestamp,
                   *(getattr(Metric, name) for name in SERIES_FIELDS), Metric.extra_metrics]
        rows = db.query(*columns).filter(
            Metric.run_id == run_id, Metric.step >= min_step, Metric.step <= max_step,
        ).order_by(Metric.resume_seq, Metric.step).yield_per(1000)
        for row in rows:
            step, resume, timestamp = row[:3]
            resume = resume or 0
            for i in range(n_fields):
                value = row[3 + i]
                if value is not None:
                    builtins_list[i].add(step, resume, value, timestamp)
            extra = row[-1]
            if isinstance(extra, dict):
                for name, value in extra.items():
                    if _valid(value):
                        smp = extras.get(name)
                        if smp is None:
                            smp = SeriesSampler(max_points, min_step, max_step)
                            extras[name] = smp
                        smp.add(step, resume, value, timestamp)

    result = {
        **{name: sampler.finish() for name, sampler in zip(SERIES_FIELDS, builtins_list)},
        "extra_metrics": {name: sampler.finish() for name, sampler in extras.items()},
    }
    if cache_key is not None:
        _put_cached_series(cache_key, result, allow_disk=allow_disk)
    return result
