"""Route-level contract of POST /training/runs/{id}/start and /stop.

Run with:
    venv/Scripts/python.exe -m pytest backend/tests/training_start_route_test.py -q

The handler is called directly with a fake DB session — no TestClient, no
lifespan, no model. Covers the three things the release commit added at the
route layer and that no test reached before: the pre-training VRAM release
happening AT ALL and under the lifecycle gate, the live-child refusal, and the
stop escape hatch the refusal points the user at.
"""

import asyncio
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import api.routes as routes
from core.model_state_coordinator import ModelStateBusyError, model_state_coordinator
from core.training.training_process import TrainingProcessManager
from fastapi import HTTPException


class _FakeQuery:
    def __init__(self, run):
        self._run = run

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self._run


class _FakeDb:
    def __init__(self, run):
        self.run = run
        self.commits = 0

    def query(self, _model):
        return _FakeQuery(self.run)

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass

    def close(self):
        pass


def _make_run(tmp_path, status="created", config_yaml=""):
    output_dir = str(tmp_path)
    run = types.SimpleNamespace(
        id=1,
        run_name="run",
        status=status,
        error_message=None,
        started_at=None,
        last_resumed_at=None,
        resumed_from_step=None,
        current_step=0,
        warnings=[],
        output_dir=output_dir,
        config_yaml=config_yaml,
        dataset_configs=[],
        dataset_id=None,
    )
    run.to_dict = lambda: {"id": run.id, "status": run.status, "warnings": run.warnings}
    with open(os.path.join(output_dir, "run_config.yaml"), "w", encoding="utf-8") as f:
        f.write("config: {}\n")
    return run


class _FakeProcess:
    def __init__(self):
        self.process = None
        self.is_running = False
        self.started = False

    async def start(self, **kwargs):
        self.progress_callback = kwargs["progress_callback"]
        self.started = True
        self.process = types.SimpleNamespace(returncode=None, pid=1234)
        self.is_running = True

    async def stop(self):
        self.is_running = False


def _patch_common(monkeypatch, tmp_path, release=None):
    """Isolate the handler: fresh process registry, no WebSocket, recorded release."""
    manager = TrainingProcessManager()
    created = {}

    def _create_process(run_id, config_path, output_dir, gpu_index=None):
        if manager.is_live(run_id):
            raise RuntimeError("live")
        proc = _FakeProcess()
        manager.processes[run_id] = proc
        created["process"] = proc
        created["gpu_index"] = gpu_index
        return proc

    monkeypatch.setattr(manager, "create_process", _create_process)
    monkeypatch.setattr(routes, "training_process_manager", manager)
    monkeypatch.setattr(routes.manager, "send_training_log", lambda **kwargs: None)

    calls = []

    def _release(reason=""):
        if release is not None:
            return release(reason)
        calls.append({"reason": reason,
                      "mutation": model_state_coordinator.snapshot()["mutation"],
                      "started": created.get("process") is not None
                      and created["process"].started})
        return {"components": ["unet"], "freed_bytes": 1024,
                "keep_hot_cleared": [], "auxiliary": []}

    fake_pipeline_module = types.SimpleNamespace(
        pipeline_manager=types.SimpleNamespace(release_gpu_memory=_release))
    monkeypatch.setitem(sys.modules, "core.pipeline", fake_pipeline_module)
    return manager, calls, created


def test_start_releases_backend_vram_before_spawning(monkeypatch, tmp_path):
    manager, calls, created = _patch_common(monkeypatch, tmp_path)
    run = _make_run(tmp_path)

    result = asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert len(calls) == 1
    assert "training run 1 start" in calls[0]["reason"]
    # Released BEFORE the child was spawned, not after.
    assert calls[0]["started"] is False
    assert created["process"].started is True
    assert result["message"] == "Training started"


def test_the_lifecycle_gate_is_released_after_the_start(monkeypatch, tmp_path):
    """A held gate would refuse every later generation and model load."""
    _patch_common(monkeypatch, tmp_path)
    run = _make_run(tmp_path)

    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert model_state_coordinator.snapshot()["mutation"] is None


def test_release_holds_the_gate_while_it_runs(monkeypatch, tmp_path):
    seen = {}

    def _release(reason=""):
        seen["mutation"] = model_state_coordinator.snapshot()["mutation"]
        return {"components": [], "freed_bytes": 0, "keep_hot_cleared": [], "auxiliary": []}

    _patch_common(monkeypatch, tmp_path, release=_release)
    run = _make_run(tmp_path)
    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))
    assert seen["mutation"] == "training run 1 start"


def test_a_blocked_gate_warns_but_still_starts_the_run(monkeypatch, tmp_path):
    def _release(reason=""):
        raise ModelStateBusyError("Cannot start x; blocked by: 1 generation request.")

    manager, _calls, created = _patch_common(monkeypatch, tmp_path, release=_release)
    logged = []
    monkeypatch.setattr(routes.manager, "send_training_log",
                        lambda **kwargs: logged.append(kwargs))
    run = _make_run(tmp_path)

    result = asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert result["message"] == "Training started"
    assert created["process"].started is True
    assert any(w.get("code") == "pre_training_vram_release_failed" for w in run.warnings)
    assert any(entry.get("code") == "pre_training_vram_release_failed" for entry in logged)


def test_start_refuses_a_run_with_a_live_child(monkeypatch, tmp_path):
    manager, _calls, _created = _patch_common(monkeypatch, tmp_path)
    manager.processes[1] = types.SimpleNamespace(
        process=types.SimpleNamespace(returncode=None, pid=9), is_running=True)
    run = _make_run(tmp_path)

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))
    assert excinfo.value.status_code == 409


def test_start_refuses_a_registered_but_unspawned_entry(monkeypatch, tmp_path):
    manager, _calls, _created = _patch_common(monkeypatch, tmp_path)
    manager.processes[1] = types.SimpleNamespace(process=None, is_running=False)
    run = _make_run(tmp_path, status="starting")

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))
    assert excinfo.value.status_code == 409
    # The other request's entry must still be there, NOT reaped.
    assert 1 in manager.processes


def test_resume_marker_uses_latest_checkpoint_step(monkeypatch, tmp_path):
    _patch_common(monkeypatch, tmp_path)
    config_yaml = """
config:
  process:
  - train:
      resume_from_checkpoint: latest
"""
    run = _make_run(tmp_path, status="stopped", config_yaml=config_yaml)
    run.started_at = routes.datetime.utcnow()
    run.current_step = 0
    checkpoint = tmp_path / "run_step_002560"
    checkpoint.mkdir()
    (checkpoint / "chimera.json").write_text("{}", encoding="utf-8")

    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert run.resumed_from_step == 2560


def test_start_promotes_a_pruned_resume_ancestor_to_latest(monkeypatch, tmp_path):
    _patch_common(monkeypatch, tmp_path)
    missing = tmp_path / "run_step_002956"
    config_yaml = f"""
config:
  process:
  - train:
      resume_from_checkpoint: {missing}
"""
    run = _make_run(tmp_path, status="completed", config_yaml=config_yaml)
    run.started_at = routes.datetime.utcnow()
    checkpoint = tmp_path / "run_step_005550"
    checkpoint.mkdir()
    (checkpoint / "chimera.json").write_text("{}", encoding="utf-8")

    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert run.resumed_from_step == 5550
    assert "resume_from_checkpoint: latest" in run.config_yaml
    config_on_disk = (tmp_path / "run_config.yaml").read_text(encoding="utf-8")
    assert "resume_from_checkpoint: latest" in config_on_disk


def test_start_refuses_missing_resume_without_a_newer_survivor(monkeypatch, tmp_path):
    _manager, _calls, created = _patch_common(monkeypatch, tmp_path)
    missing = tmp_path / "run_step_005550"
    config_yaml = f"""
config:
  process:
  - train:
      resume_from_checkpoint: {missing}
"""
    run = _make_run(tmp_path, status="completed", config_yaml=config_yaml)
    run.started_at = routes.datetime.utcnow()

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert excinfo.value.status_code == 409
    assert "Refusing to start from step 0" in excinfo.value.detail
    assert run.status == "completed"
    assert created == {}


def test_a_failed_start_removes_its_own_unspawned_entry(monkeypatch, tmp_path):
    """Corollary of the rule above: an entry that reads as live forever would
    make the run permanently unstartable, which is worse than what it replaced.
    The request that registered it owns its removal."""
    manager, _calls, created = _patch_common(monkeypatch, tmp_path)

    async def _boom(**kwargs):
        raise RuntimeError("spawn failed")

    run = _make_run(tmp_path)
    db = _FakeDb(run)

    original = manager.create_process

    def _create_and_break(run_id, config_path, output_dir):
        proc = original(run_id, config_path, output_dir)
        proc.start = _boom
        return proc

    monkeypatch.setattr(manager, "create_process", _create_and_break)

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(routes.start_training_run(run_id=1, db=db))
    assert excinfo.value.status_code == 500
    assert 1 not in manager.processes
    assert manager.is_live(1) is False


# ------------------------------------------------------------------ stop


def test_stop_is_allowed_whenever_a_child_is_live(monkeypatch, tmp_path):
    manager, _calls, _created = _patch_common(monkeypatch, tmp_path)
    child = _FakeProcess()
    child.process = types.SimpleNamespace(returncode=None, pid=11)
    child.is_running = True
    manager.processes[1] = child
    run = _make_run(tmp_path, status="failed")

    result = asyncio.run(routes.stop_training_run(run_id=1, db=_FakeDb(run)))

    assert result["message"] == "Training stopped"
    assert run.status == "stopped"
    assert 1 not in manager.processes


def test_stop_writes_cooperative_flag_after_backend_lost_child(monkeypatch, tmp_path):
    _patch_common(monkeypatch, tmp_path)
    run = _make_run(tmp_path, status="running")

    result = asyncio.run(routes.stop_training_run(run_id=1, db=_FakeDb(run)))

    assert result["message"] == "Training stopped"
    assert (tmp_path / ".stop_training").is_file()


def test_stop_still_refuses_a_dead_run(monkeypatch, tmp_path):
    manager, _calls, _created = _patch_common(monkeypatch, tmp_path)
    run = _make_run(tmp_path, status="failed")
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(routes.stop_training_run(run_id=1, db=_FakeDb(run)))
    assert excinfo.value.status_code == 400


# ---------------------------------------------------- double-start refusal


class _FakeChild:
    def __init__(self, returncode=None, pid=4242):
        self.returncode = returncode
        self.pid = pid


def test_create_process_refuses_to_overwrite_a_live_process():
    manager = TrainingProcessManager()
    existing = types.SimpleNamespace(process=_FakeChild(returncode=None), is_running=True)
    manager.processes[7] = existing

    assert manager.is_live(7) is True
    with pytest.raises(RuntimeError) as excinfo:
        manager.create_process(run_id=7, config_path="c.yaml", output_dir="out")
    assert "already has a live training process" in str(excinfo.value)
    assert manager.processes[7] is existing


def test_is_live_is_false_only_for_an_exited_or_absent_process():
    manager = TrainingProcessManager()
    manager.processes[1] = types.SimpleNamespace(process=_FakeChild(returncode=0), is_running=True)
    assert manager.is_live(1) is False
    assert manager.is_live(99) is False


def test_a_registered_but_unspawned_entry_counts_as_live():
    manager = TrainingProcessManager()
    manager.processes[2] = types.SimpleNamespace(process=None, is_running=False)
    assert manager.is_live(2) is True
    with pytest.raises(RuntimeError):
        manager.create_process(run_id=2, config_path="c.yaml", output_dir="out")



def _gpu_yaml(gpu_index):
    return f"config:\n  process:\n  - train:\n      gpu_index: {gpu_index}\n"


def _patch_device_count(monkeypatch, count):
    import torch
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)


def test_gpu_index_reaches_the_child(monkeypatch, tmp_path):
    manager, calls, created = _patch_common(monkeypatch, tmp_path)
    _patch_device_count(monkeypatch, 2)
    run = _make_run(tmp_path, config_yaml=_gpu_yaml(1))

    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert created["gpu_index"] == 1


def test_no_gpu_index_leaves_the_child_unpinned(monkeypatch, tmp_path):
    manager, calls, created = _patch_common(monkeypatch, tmp_path)
    run = _make_run(tmp_path, config_yaml="config: {}\n")

    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert created["gpu_index"] is None


def test_a_gpu_index_this_machine_lacks_is_refused(monkeypatch, tmp_path):
    manager, calls, created = _patch_common(monkeypatch, tmp_path)
    _patch_device_count(monkeypatch, 2)
    run = _make_run(tmp_path, config_yaml=_gpu_yaml(5))
    db = _FakeDb(run)

    with pytest.raises(routes.CustomValidationError):
        asyncio.run(routes.start_training_run(run_id=1, db=db))

    # Rejected before the row was touched and before anything was registered.
    assert run.status == "created"
    assert run.started_at is None
    assert created == {}
    assert manager.get_process(1) is None


def test_a_run_pinned_elsewhere_does_not_release_the_generation_vram(monkeypatch, tmp_path):
    manager, calls, created = _patch_common(monkeypatch, tmp_path)
    _patch_device_count(monkeypatch, 2)
    run = _make_run(tmp_path, config_yaml=_gpu_yaml(1))

    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert calls == []
    assert created["process"].started is True


def test_a_run_pinned_to_the_generation_gpu_still_releases(monkeypatch, tmp_path):
    """The backend generates on bare "cuda" = visible index 0, so an explicit 0
    contends exactly as "Auto" does."""
    manager, calls, created = _patch_common(monkeypatch, tmp_path)
    _patch_device_count(monkeypatch, 2)
    run = _make_run(tmp_path, config_yaml=_gpu_yaml(0))

    asyncio.run(routes.start_training_run(run_id=1, db=_FakeDb(run)))

    assert len(calls) == 1


@pytest.mark.parametrize('worker_status,diagnostic,expected_status,expected_message',[
    ('failed','precise worker contract refusal','failed','precise worker contract refusal'),
    ('starting',None,'failed','Training process exited with error'),
    ('starting','','failed','Training process exited with error'),
    ('stopped','user stop context','stopped','user stop context')])
def test_failure_monitor_preserves_worker_diagnostic_and_clears_stale_attempt(monkeypatch,tmp_path,
        worker_status,diagnostic,expected_status,expected_message):
    import database
    _,_,created=_patch_common(monkeypatch,tmp_path)
    run=_make_run(tmp_path,status='failed');run.error_message='stale previous failure'
    db=_FakeDb(run)
    monkeypatch.setattr(database,'TrainingSessionLocal',lambda:db)
    monkeypatch.setattr(routes,'executor',types.SimpleNamespace(submit=lambda fn,*args:fn(*args)))
    asyncio.run(routes.start_training_run(run_id=1,db=db))
    assert run.error_message is None
    run.status=worker_status;run.error_message=diagnostic
    created['process'].progress_callback(-1,0.,0.)
    assert run.status==expected_status and run.error_message==expected_message
