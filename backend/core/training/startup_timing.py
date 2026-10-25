"""Host-only startup spans; never synchronize or inspect CUDA tensors."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import math
import time


_active = ContextVar("training_startup_timing", default=None)
_depth = ContextVar("training_startup_depth", default=0)


class StartupTiming:
    def __init__(self, started=None, *, emit=print, clock=time.perf_counter,
                 cpu_clock=time.process_time, utc_clock=time.time):
        self.clock, self.cpu_clock, self.utc_clock = clock, cpu_clock, utc_clock
        self.started = started or (clock(), cpu_clock(), utc_clock())
        self.emit = emit
        self.finished = False

    def record(self, phase, event, **fields):
        row = dict(phase=phase, event=event, utc=self.utc_clock(),
                   elapsed_s=max(0.0, self.clock() - self.started[0]),
                   cpu_s=max(0.0, self.cpu_clock() - self.started[1]),
                   depth=_depth.get(), **fields)
        try:
            self.emit("##SUSHI_STARTUP## " + json.dumps(row, allow_nan=False))
        except Exception:
            pass  # Diagnostics must not mask a training failure or a completed update.

    @contextmanager
    def stage(self, phase):
        wall, cpu = self.clock(), self.cpu_clock()
        self.record(phase, "begin")
        token = _depth.set(_depth.get() + 1)
        outcome = "completed"
        try:
            yield
        except BaseException:
            outcome = "failed_or_cancelled"
            raise
        finally:
            _depth.reset(token)
            self.record(phase, "end", outcome=outcome,
                        wall_s=max(0.0, self.clock() - wall),
                        process_cpu_s=max(0.0, self.cpu_clock() - cpu))


def begin_startup(started=None):
    timing = StartupTiming(started)
    _active.set(timing)
    timing.record("worker_imports_and_config", "ready")
    return timing


@contextmanager
def startup_stage(phase):
    timing = _active.get()
    if timing is None or timing.finished:
        yield
    else:
        with timing.stage(phase):
            yield


def timed_startup(phase):
    def decorate(function):
        @wraps(function)
        def measured(*args, **kwargs):
            with startup_stage(phase):
                return function(*args, **kwargs)
        return measured
    return decorate


def finish_startup(step, loss):
    timing = _active.get()
    if timing is not None and not timing.finished and math.isfinite(loss):
        timing.record("first_optimizer_update", "completed", step=int(step), loss=float(loss))
        timing.finished = True
        _active.set(None)
