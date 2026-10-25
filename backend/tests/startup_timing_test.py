"""Startup diagnostics preserve failures and never touch CUDA or training state."""

import json
import math

import pytest

from core.training import startup_timing as timing


def test_nested_spans_finish_once_and_remain_finite(monkeypatch):
    rows=[]
    ticks=iter(range(1000))
    clock=lambda:next(ticks)/10
    watch=timing.StartupTiming(emit=rows.append,clock=clock,cpu_clock=clock,utc_clock=clock)
    token=timing._active.set(watch)
    try:
        @timing.timed_startup('outer')
        def work():
            with timing.startup_stage('inner'):return 23
        assert work()==23
        timing.finish_startup(99,float('nan'))
        assert not watch.finished
        timing.finish_startup(100,0.2)
        timing.finish_startup(101,0.3)
        with timing.startup_stage('after_finished'):pass
    finally:timing._active.reset(token)
    data=[json.loads(row.split(' ',1)[1]) for row in rows]
    assert [(r['phase'],r['event']) for r in data]==[
        ('outer','begin'),('inner','begin'),('inner','end'),('outer','end'),('first_optimizer_update','completed')]
    assert data[-1]['step']==100
    assert data[1]['depth']==1
    assert all(math.isfinite(v) for row in data for v in row.values() if isinstance(v,float))


@pytest.mark.parametrize('failure',[RuntimeError,KeyboardInterrupt])
def test_error_and_cancellation_are_not_swallowed(failure):
    rows=[]
    watch=timing.StartupTiming(emit=rows.append)
    with pytest.raises(failure):
        with watch.stage('failed'):raise failure('synthetic')
    assert json.loads(rows[-1].split(' ',1)[1])['outcome']=='failed_or_cancelled'
    assert timing._depth.get()==0


def test_broken_output_does_not_abort_work():
    def broken(row):raise OSError('closed log')
    watch=timing.StartupTiming(emit=broken)
    with watch.stage('still_runs'):pass


def test_disabled_stage_is_noop():
    token=timing._active.set(None)
    try:
        with timing.startup_stage('inactive'):pass
        timing.finish_startup(1,0.1)
    finally:timing._active.reset(token)
