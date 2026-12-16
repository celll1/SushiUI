"""Frontend rebuild/restart job: server discovery, build swap and restore, refusals (no real processes started)."""

import asyncio
import time

import pytest
from fastapi import BackgroundTasks, HTTPException

from api import frontend_restart as fr


class _Proc:
    def __init__(self, pid, name, cmdline, cwd, parent=None):
        self.pid, self._name, self._cmdline, self._cwd, self._parent = pid, name, cmdline, cwd, parent
        self.kids = []
        if parent is not None:
            parent.kids.append(self)

    def name(self):
        return self._name

    def cmdline(self):
        return self._cmdline

    def cwd(self):
        return self._cwd

    def parents(self):
        chain, node = [], self._parent
        while node is not None:
            chain.append(node)
            node = node._parent
        return chain

    def children(self, recursive=False):
        out = []
        for kid in self.kids:
            out.append(kid)
            if recursive:
                out.extend(kid.children(recursive=True))
        return out


def _tree(frontend, mode="start"):
    launcher = _Proc(1, "cmd.exe", ["cmd", "/c", "start.bat"], str(frontend.parent))
    console = _Proc(2, "cmd.exe", ["cmd", "/k", "npm run start"], str(frontend), launcher)
    npm = _Proc(3, "node.exe", ["node", "npm-cli.js", "run", "start"], str(frontend), console)
    shell = _Proc(4, "cmd.exe", ["cmd.exe", "/d", "/s", "/c", "next start"], str(frontend), npm)
    server = _Proc(5, "node.exe", ["node", str(frontend / "node_modules/.bin/../next/dist/bin/next"), mode],
                   str(frontend), shell)
    other = _Proc(6, "node.exe", ["node", "/elsewhere/next/dist/bin/next", "start"], "/elsewhere")
    return [launcher, console, npm, shell, server, other]


def test_discovery_finds_the_server_and_its_launch_chain(monkeypatch, tmp_path):
    procs = _tree(tmp_path)
    monkeypatch.setattr(fr.psutil, "process_iter", lambda: iter(procs))
    servers = fr.find_servers(tmp_path)
    assert [(proc.pid, mode) for proc, mode in servers] == [(5, "prod")]
    root = fr.launch_root(servers[0][0], tmp_path)
    assert root.pid == 2 and [p.pid for p in root.children(recursive=True)] == [3, 4, 5]
    dev = _tree(tmp_path, mode="dev")
    monkeypatch.setattr(fr.psutil, "process_iter", lambda: iter(dev))
    assert [mode for _, mode in fr.find_servers(tmp_path)] == ["dev"]


def _frontend(tmp_path):
    build = tmp_path / ".next"
    (build / "cache").mkdir(parents=True)
    (build / "BUILD_ID").write_text("old")
    (build / ".build_fingerprint").write_text("stamp")
    (build / "cache" / "entry").write_text("cached")
    return tmp_path


def _run_job(monkeypatch, frontend, *, changed=True, build_ok=True, force=False, servers=()):
    calls = []

    def run_logged(command, frontend_dir=None, timeout=None):
        calls.append(command[-1])
        if command[-1] == "check":
            if changed is None:
                raise FileNotFoundError("node")
            return 1 if changed else 0
        if command[-1] == "build":
            assert (frontend / ".next" / "cache" / "entry").read_text() == "cached"
            assert (frontend / ".next.previous" / "BUILD_ID").read_text() == "old"
            (frontend / ".next" / "BUILD_ID").write_text("new")
            return 0 if build_ok else 1
        if command[-1] == "write":
            (frontend / ".next" / ".build_fingerprint").write_text("stamp")
        return 0

    monkeypatch.setattr(fr, "find_servers", lambda frontend_dir=None: list(servers))
    monkeypatch.setattr(fr, "run_logged", run_logged)
    monkeypatch.setattr(fr, "stop_servers", lambda found, frontend_dir=None: calls.append("stop"))
    monkeypatch.setattr(fr, "start_server", lambda frontend_dir=None: calls.append("start"))
    monkeypatch.setattr(fr, "wait_ready", lambda *a, **k: True)
    monkeypatch.setattr(fr, "wait_port_free", lambda *a, **k: True)
    monkeypatch.setattr(fr, "answers", lambda *a, **k: False)
    fr._set(state="idle")
    first = fr.start(force, frontend)
    deadline = time.monotonic() + 10
    while fr.is_active() and time.monotonic() < deadline:
        time.sleep(0.01)
    return first, fr.status(), calls


def test_a_changed_frontend_is_stopped_rebuilt_and_started(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    first, final, calls = _run_job(monkeypatch, frontend)
    assert first["state"] in fr.ACTIVE_STATES + ("done",)
    assert calls == ["check", "stop", "build", "write", "start"]
    assert final["state"] == "done" and final["rebuilt"] is True and final["message"] == "Rebuilt and restarted"
    assert (frontend / ".next" / "BUILD_ID").read_text() == "new"
    assert (frontend / ".next" / "cache" / "entry").read_text() == "cached"
    assert not (frontend / ".next.previous").exists()


def test_a_failed_build_serves_the_previous_build_again(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    _, final, calls = _run_job(monkeypatch, frontend, build_ok=False)
    assert calls == ["check", "stop", "build", "start"]
    assert final["state"] == "failed" and final["rebuilt"] is False and "previous build" in final["message"]
    assert (frontend / ".next" / "BUILD_ID").read_text() == "old"
    assert (frontend / ".next" / "cache" / "entry").read_text() == "cached"
    assert not (frontend / ".next.previous").exists()


def test_an_unchanged_frontend_is_only_restarted_unless_forced(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    _, final, calls = _run_job(monkeypatch, frontend, changed=False)
    assert calls == ["check", "stop", "start"] and final["rebuilt"] is False
    assert (frontend / ".next" / "BUILD_ID").read_text() == "old"
    _, final, calls = _run_job(monkeypatch, frontend, changed=False, force=True)
    assert calls == ["stop", "build", "write", "start"] and final["rebuilt"] is True


def test_an_exception_after_the_stop_restores_and_starts_a_server(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    monkeypatch.setattr(fr, "set_aside", lambda frontend_dir=None: (_ for _ in ()).throw(PermissionError("locked")))
    _, final, calls = _run_job(monkeypatch, frontend)
    assert calls == ["check", "stop", "start"] and final["state"] == "failed"
    assert "locked" in final["message"] and "started again" in final["message"]
    assert (frontend / ".next" / "BUILD_ID").read_text() == "old"


def test_an_interrupted_build_is_recovered_before_the_next_job(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    (frontend / ".next").rename(frontend / ".next.previous")
    (frontend / ".next" / "server").mkdir(parents=True)
    _, final, calls = _run_job(monkeypatch, frontend, changed=False)
    assert calls == ["check", "stop", "start"] and final["state"] == "done"
    assert (frontend / ".next" / "BUILD_ID").read_text() == "old" and not (frontend / ".next.previous").exists()
    assert "interrupted" in " ".join(final["log_tail"])


def test_a_build_id_without_the_stamp_is_not_a_finished_build(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    (frontend / ".next").rename(frontend / ".next.previous")
    (frontend / ".next").mkdir()
    (frontend / ".next" / "BUILD_ID").write_text("partial")
    _, final, _ = _run_job(monkeypatch, frontend, changed=False)
    assert final["state"] == "done" and (frontend / ".next" / "BUILD_ID").read_text() == "old"


def test_a_locked_cache_retries_without_losing_the_previous_build(monkeypatch, tmp_path):
    from pathlib import Path
    frontend = _frontend(tmp_path)
    real, failed = Path.rename, []

    def flaky(self, target):
        if Path(target).name == "cache" and not failed:
            failed.append(target)
            raise PermissionError("busy")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    monkeypatch.setattr(fr.time, "sleep", lambda seconds: None)
    _, final, calls = _run_job(monkeypatch, frontend)
    assert failed and calls == ["check", "stop", "build", "write", "start"] and final["state"] == "done"
    assert (frontend / ".next" / "BUILD_ID").read_text() == "new"


def test_a_failed_first_build_says_there_was_nothing_to_restore(monkeypatch, tmp_path):
    import shutil
    frontend = _frontend(tmp_path)
    shutil.rmtree(frontend / ".next")

    def run_logged(command, frontend_dir=None, timeout=None):
        return 1

    monkeypatch.setattr(fr, "find_servers", lambda frontend_dir=None: [])
    monkeypatch.setattr(fr, "stop_servers", lambda found, frontend_dir=None: None)
    monkeypatch.setattr(fr, "start_server", lambda frontend_dir=None: None)
    monkeypatch.setattr(fr, "wait_ready", lambda *a, **k: True)
    monkeypatch.setattr(fr, "wait_port_free", lambda *a, **k: True)
    monkeypatch.setattr(fr, "answers", lambda *a, **k: False)
    monkeypatch.setattr(fr, "run_logged", run_logged)
    fr._set(state="idle")
    fr.start(False, frontend)
    deadline = time.monotonic() + 10
    while fr.is_active() and time.monotonic() < deadline:
        time.sleep(0.01)
    final = fr.status()
    assert final["state"] == "failed" and "there was no previous build" in final["message"]


def test_an_error_before_the_stop_leaves_the_running_server_alone(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    _, final, calls = _run_job(monkeypatch, frontend, changed=None, servers=[(object(), "prod")])
    assert calls == ["check"] and final["state"] == "failed" and "started again" not in final["message"]


def test_a_foreign_server_on_the_port_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(fr, "find_servers", lambda frontend_dir=None: [])
    monkeypatch.setattr(fr, "answers", lambda *a, **k: True)
    fr._set(state="idle")
    with pytest.raises(fr.FrontendRestartRefused):
        fr.start(False, tmp_path)
    assert fr.status()["state"] == "idle"


def test_status_carries_the_backend_address(monkeypatch, tmp_path):
    info = tmp_path / ".port_info"
    info.write_text('{"port": 8001, "host": "0.0.0.0"}')
    monkeypatch.setattr(fr, "PORT_INFO", info)
    assert fr.status()["backend_port"] == 8001 and fr.status()["backend_host"] == "0.0.0.0"
    monkeypatch.setattr(fr, "PORT_INFO", tmp_path / "missing")
    assert (fr.status()["backend_host"], fr.status()["backend_port"]) == ("127.0.0.1", 8000)


def test_a_development_server_is_left_alone(monkeypatch, tmp_path):
    frontend = _frontend(tmp_path)
    first, final, calls = _run_job(monkeypatch, frontend, servers=[(object(), "dev")])
    assert first["state"] == final["state"] == "dev" and calls == []


def test_refusals_while_a_job_runs(monkeypatch, tmp_path):
    from api import routes
    monkeypatch.setattr(fr, "find_servers", lambda frontend_dir=None: [])
    monkeypatch.setattr(fr, "answers", lambda *a, **k: False)
    fr._set(state="building")
    try:
        with pytest.raises(fr.FrontendRestartBusy):
            fr.start(False, tmp_path)
        with pytest.raises(HTTPException) as refused:
            asyncio.run(routes.restart_backend(BackgroundTasks()))
        assert refused.value.status_code == 409 and "frontend" in refused.value.detail
    finally:
        fr._set(state="idle")
