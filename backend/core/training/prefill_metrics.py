"""Bounded startup workload summaries; host clocks only, no tensor inspection."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256
import time

from . import startup_timing


_current = ContextVar('prefill_workload', default=None)


class PrefillWorkload:
    def __init__(self):
        self.operations = {}
        self.counts = Counter()
        self.shapes = Counter()
        self.sources = set()

    def add(self, name, seconds):
        calls, wall = self.operations.get(name, (0, 0.))
        self.operations[name] = (calls + 1, wall + max(0., seconds))

    @contextmanager
    def stage(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - started)

    def summary(self):
        return dict(counts=dict(self.counts), unique_sources=len(self.sources),
            unique_sources_capped=bool(self.counts['source_overflow']),
            shapes=dict(self.shapes), operations={name:dict(calls=calls,wall_s=wall)
                for name,(calls,wall) in sorted(self.operations.items())},
            scope='Host durations; decode worker time overlaps consumer work; CUDA dispatch/copy may include waits, not kernel time')


@contextmanager
def prefill_workload(phase):
    timing = startup_timing._active.get()
    if timing is None or timing.finished:
        yield
        return
    scope = PrefillWorkload()
    token = _current.set(scope)
    try:
        yield
    finally:
        _current.reset(token)
        timing.record(phase, 'workload', workload=scope.summary())


def prefill_work(name):
    scope = _current.get()
    return scope.stage(name) if scope is not None else nullcontext()


def prefill_count(name, value=1):
    scope = _current.get()
    if scope is not None:
        scope.counts[name] += value


def prefill_duration(name, seconds):
    scope = _current.get()
    if scope is not None:
        scope.add(name, seconds)


def prefill_clock():
    return time.perf_counter() if _current.get() is not None else None


def prefill_since(name, started):
    if started is not None:
        prefill_duration(name, time.perf_counter() - started)


def prefill_image(identity, width, height):
    scope = _current.get()
    if scope is None:
        return
    scope.counts['image_requests'] += 1
    if width and height:
        scope.counts['target_pixels'] += int(width) * int(height)
        shape = f'{int(width)}x{int(height)}'
        scope.shapes[shape if shape in scope.shapes or len(scope.shapes) < 64 else 'other'] += 1
    digest = sha256(repr(identity).encode()).digest()
    if digest in scope.sources or len(scope.sources) < 8192:
        scope.sources.add(digest)
    else:
        scope.counts['source_overflow'] += 1
