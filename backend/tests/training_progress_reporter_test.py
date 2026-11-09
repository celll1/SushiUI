from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from core.training.train_runner import (  # noqa: E402
    TrainingProgressReporter,
    _apply_training_progress,
    make_training_progress_callback,
)


def test_apply_training_progress_preserves_training_fields():
    run = SimpleNamespace(loss=None, learning_rate=None)

    _apply_training_progress(run, "training", 4, 10, 2, 0.25, 1e-4, None)

    assert run.phase == "training"
    assert run.phase_progress == 40.0
    assert run.phase_detail == "Epoch 2, Step 4/10"
    assert run.current_step == 4
    assert run.loss == 0.25
    assert run.learning_rate == 1e-4
    assert run.progress == 40.0


def test_initializing_progress_preserves_validation_detail_and_default():
    run = SimpleNamespace()
    _apply_training_progress(run, "initializing", 64, 128, detail="Validating Ming images: 64/128")
    assert run.phase_detail == "Validating Ming images: 64/128" and run.phase_progress == 50.
    _apply_training_progress(run, "initializing", 64, 128)
    assert run.phase_detail == "Loading dataset: 64/128 items"


def test_concept_plan_progress_does_not_advance_training_steps():
    run = SimpleNamespace(current_step=185, progress=20.0)
    _apply_training_progress(run, "concept_plan", 0, 0, detail="Preparing caption matcher")
    assert run.phase_progress is None and run.phase_detail == "Preparing caption matcher"
    _apply_training_progress(run, "concept_plan", 30000, 120000, detail="Matching captions")
    assert run.phase == "concept_plan" and run.phase_progress == 25.0
    assert run.phase_detail == "Matching captions"
    assert run.current_step == 185 and run.progress == 20.0


def test_reporter_coalesces_pending_snapshots_and_flushes_latest():
    run = SimpleNamespace(loss=None, learning_rate=None)
    first_commit_started = threading.Event()
    release_first_commit = threading.Event()
    commits = []

    class Session:
        def get(self, _model, _run_id):
            return run

        def commit(self):
            commits.append(run.current_step)
            if len(commits) == 1:
                first_commit_started.set()
                assert release_first_commit.wait(timeout=2)

        def rollback(self):
            raise AssertionError("rollback should not be needed")

        def close(self):
            pass

    reporter = TrainingProgressReporter(7, session_factory=Session)
    try:
        reporter.publish("training", 1, 10)
        assert first_commit_started.wait(timeout=2)
        reporter.publish("training", 2, 10)
        reporter.publish("training", 3, 10)
        release_first_commit.set()
        reporter.flush()
        assert commits == [1, 3]
        assert run.current_step == 3
    finally:
        release_first_commit.set()
        reporter.close()


def test_callback_publishes_without_touching_a_database():
    calls = []
    reporter = SimpleNamespace(publish=lambda *args: calls.append(args))
    trainer = SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[{"lr": 2e-4}]))
    callback = make_training_progress_callback(reporter, trainer)

    callback("training", 5, 20, epoch=1, loss=0.5, detail="ignored")

    assert calls == [("training", 5, 20, 1, 0.5, 2e-4, "ignored")]


def test_resolution_planning_progress_preserves_training_position():
    run=SimpleNamespace(current_step=7,progress=35.,loss=.2,learning_rate=.001)
    _apply_training_progress(run,'resolution_precompute',3,6)
    assert run.phase=='resolution_precompute' and run.phase_progress==50.
    assert run.phase_detail=='Planning resolution curriculum: 3/6'
    assert (run.current_step,run.progress,run.loss,run.learning_rate)==(7,35.,.2,.001)
    _apply_training_progress(run,'training',8,20,2,.1,.0005)
    assert run.current_step==8 and run.progress==40. and run.phase_detail=='Epoch 2, Step 8/20'
