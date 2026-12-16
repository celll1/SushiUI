"""Rebuild (when its inputs changed) and restart the production frontend that start.bat serves.

The server is stopped before the build, so the served ``.next`` is never rebuilt under a running server. The previous
build is kept as ``.next.previous`` (its compiler cache moves into the new build) until the new build succeeds; when
the build fails, or the job fails after the stop, the previous build is restored and a server started again.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import psutil

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
PORT_INFO = Path(__file__).resolve().parents[1] / ".port_info"
FRONTEND_URL = "http://127.0.0.1:3000/"
SERVER_TITLE = "SD WebUI Frontend (prod)"
CHECK_TIMEOUT_SECONDS = 120
BUILD_TIMEOUT_SECONDS = 1800
READY_TIMEOUT_SECONDS = 180
PORT_FREE_TIMEOUT_SECONDS = 15
LOG_LINES = 200
ACTIVE_STATES = ("stopping", "building", "starting")
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class FrontendRestartBusy(RuntimeError):
    pass


class FrontendRestartRefused(RuntimeError):
    pass


_lock = threading.Lock()
_state = {"state": "idle", "mode": None, "rebuilt": None, "message": None, "started_at": None, "finished_at": None}
_log: deque = deque(maxlen=LOG_LINES)


def backend_address() -> dict:
    """The host and port this backend listens on (``.port_info``), for a page whose frontend proxy is down."""
    try:
        info = json.loads(PORT_INFO.read_text(encoding="utf-8"))
        return {"backend_host": str(info.get("host") or "127.0.0.1"), "backend_port": int(info["port"])}
    except (OSError, ValueError, KeyError, TypeError):
        return {"backend_host": "127.0.0.1", "backend_port": 8000}


def status() -> dict:
    with _lock:
        return dict(_state, log_tail=list(_log), **backend_address())


def is_active() -> bool:
    with _lock:
        return _state["state"] in ACTIVE_STATES


def _set(**changes) -> None:
    with _lock:
        _state.update(changes)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(proc, attribute) -> str:
    try:
        value = getattr(proc, attribute)()
    except (psutil.Error, OSError):
        return ""
    return " ".join(value) if isinstance(value, list) else (value or "")


def _same_dir(path: str, directory: Path) -> bool:
    return bool(path) and os.path.normcase(os.path.abspath(path)) == os.path.normcase(str(directory))


def find_servers(frontend_dir: Path = FRONTEND_DIR) -> list:
    """``(process, "prod" | "dev")`` for each Node process running ``next start`` / ``next dev`` in ``frontend_dir``."""
    found = []
    for proc in psutil.process_iter():
        if not _text(proc, "name").lower().startswith("node"):
            continue
        words = _text(proc, "cmdline").replace("\\", "/").split()
        if not any(word.strip('"').endswith("/next") or word.strip('"').endswith("next/dist/bin/next")
                   for word in words):
            continue
        if not _same_dir(_text(proc, "cwd"), frontend_dir):
            continue
        mode = "prod" if "start" in words else "dev" if "dev" in words else None
        if mode:
            found.append((proc, mode))
    return found


def launch_root(proc, frontend_dir: Path = FRONTEND_DIR):
    """The outermost ancestor still part of the launch (the ``cmd /k "npm run start"`` console, npm), so its window
    closes with the server; the walk stops at a process outside ``frontend_dir`` or without npm/next in its command."""
    root = proc
    for parent in proc.parents():
        command = _text(parent, "cmdline").lower()
        if not _same_dir(_text(parent, "cwd"), frontend_dir) or not ("npm" in command or "next" in command):
            break
        root = parent
    return root


def _kill(members) -> None:
    for member in members:
        try:
            member.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(list(members), timeout=10)
    for member in alive:
        try:
            member.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=5)


def stop_servers(servers, frontend_dir: Path = FRONTEND_DIR) -> None:
    victims = {}
    for proc, _ in servers:
        try:
            root = launch_root(proc, frontend_dir)
            members = [root, *root.children(recursive=True)]
        except psutil.Error:
            members = [proc]
        for member in members:
            victims[member.pid] = member
    _kill(victims.values())


def _kill_tree(pid: int) -> None:
    try:
        root = psutil.Process(pid)
        _kill([root, *root.children(recursive=True)])
    except psutil.Error:
        pass


def _npm(*args) -> list:
    return ["cmd", "/c", "npm", *args] if os.name == "nt" else ["npm", *args]


def _read_into_log(stream) -> None:
    try:
        for line in stream:
            _log.append(line.rstrip())
    except (OSError, ValueError):
        pass


def run_logged(command, frontend_dir: Path = FRONTEND_DIR, timeout: float = BUILD_TIMEOUT_SECONDS) -> int:
    """Run ``command`` in ``frontend_dir`` with its output in the status log; its process tree is killed after
    ``timeout`` seconds (exit code -1)."""
    _log.append(f"$ {' '.join(command)}")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(command, cwd=frontend_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                            creationflags=flags)
    reader = threading.Thread(target=_read_into_log, args=(proc.stdout,), daemon=True)
    reader.start()
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _log.append(f"Stopped after {timeout:g} s")
        _kill_tree(proc.pid)
        return -1
    finally:
        reader.join(timeout=5)
        proc.stdout.close()


def answers(url: str = FRONTEND_URL) -> bool:
    try:
        with _NO_PROXY.open(url, timeout=5) as response:
            return response.status < 500
    except Exception:
        return False


def wait_ready(url: str = FRONTEND_URL, timeout: float = READY_TIMEOUT_SECONDS) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if answers(url):
            return True
        time.sleep(1)
    return False


def wait_port_free(url: str = FRONTEND_URL, timeout: float = PORT_FREE_TIMEOUT_SECONDS) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not answers(url):
            return True
        time.sleep(0.5)
    return False


def start_server(frontend_dir: Path = FRONTEND_DIR) -> None:
    if os.name == "nt":
        subprocess.Popen(f'cmd /k "title {SERVER_TITLE}&& npm run start"', cwd=frontend_dir,
                         creationflags=subprocess.CREATE_NEW_CONSOLE, close_fds=True)
    else:
        subprocess.Popen(_npm("run", "start"), cwd=frontend_dir, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def _retry(action, attempts: int = 5, delay: float = 1.0):
    """One idempotent step; Windows refuses a rename or delete while a just-killed process or a scanner holds a file."""
    for attempt in range(attempts):
        try:
            return action()
        except OSError:
            if attempt + 1 == attempts:
                raise
            time.sleep(delay)


def _complete(build: Path) -> bool:
    """A finished build: the fingerprint stamp is written only after ``next build`` succeeded (Next writes BUILD_ID
    before static generation)."""
    return (build / "BUILD_ID").is_file() and (build / ".build_fingerprint").is_file()


def prepare(frontend_dir: Path = FRONTEND_DIR) -> bool:
    """Settle a ``.next.previous`` left by an earlier job: restore it over an unfinished ``.next`` (True), or delete
    it when ``.next`` is a finished build."""
    build, previous = frontend_dir / ".next", frontend_dir / ".next.previous"
    if not previous.exists():
        return False
    if _complete(build):
        _retry(lambda: shutil.rmtree(previous))
        return False
    restore(frontend_dir)
    return True


def set_aside(frontend_dir: Path = FRONTEND_DIR) -> None:
    """``.next`` -> ``.next.previous`` (after ``prepare``), with the compiler cache moved into a fresh ``.next``;
    a cache that cannot be moved is left behind and the build runs without it."""
    build, previous = frontend_dir / ".next", frontend_dir / ".next.previous"
    if previous.exists():
        raise FileExistsError(f"{previous} still exists")
    if not build.exists():
        return
    _retry(lambda: build.rename(previous))
    if (previous / "cache").is_dir():
        build.mkdir(exist_ok=True)
        try:
            _retry(lambda: (previous / "cache").rename(build / "cache"))
        except OSError as exc:
            _log.append(f"The compiler cache stays with the previous build ({exc}); building without it")


def restore(frontend_dir: Path = FRONTEND_DIR) -> bool:
    """Put ``.next.previous`` back as ``.next`` (with the cache), discarding the current one; False without one."""
    build, previous = frontend_dir / ".next", frontend_dir / ".next.previous"
    if not previous.exists():
        return False
    if (build / "cache").is_dir() and not (previous / "cache").exists():
        _retry(lambda: (build / "cache").rename(previous / "cache"))
    if build.exists():
        _retry(lambda: shutil.rmtree(build))
    _retry(lambda: previous.rename(build))
    return True


def _start_when_free(frontend_dir: Path) -> bool:
    """Start a server once port 3000 is free; False (nothing started) when something else keeps answering there."""
    if not wait_port_free():
        return False
    start_server(frontend_dir)
    return True


def _job(servers, force: bool, frontend_dir: Path) -> None:
    stopped = started = False
    try:
        rebuild = force or run_logged(["node", "scripts/build-fingerprint.cjs", "check"], frontend_dir,
                                      CHECK_TIMEOUT_SECONDS) != 0
        stop_servers(servers, frontend_dir)
        stopped = True
        if prepare(frontend_dir):
            _log.append("Restored the previous build left by an interrupted restart")
        note = ""
        if rebuild:
            _set(state="building")
            set_aside(frontend_dir)
            if run_logged(_npm("run", "build"), frontend_dir) != 0:
                restored = restore(frontend_dir)
                previous = "the previous build" if restored else "the failed build (there was no previous build)"
                started = _start_when_free(frontend_dir)
                if not started:
                    message = f"The build failed; {previous} was not started: port 3000 is in use"
                elif wait_ready():
                    message = f"The build failed; {previous} is served again"
                else:
                    message = f"The build failed; {previous} was started but did not answer"
                _set(state="failed", rebuilt=False, finished_at=_now(), message=message)
                return
            if run_logged(["node", "scripts/build-fingerprint.cjs", "write"], frontend_dir,
                          CHECK_TIMEOUT_SECONDS) != 0:
                note = " (the build fingerprint was not written, so the next start rebuilds again)"
            shutil.rmtree(frontend_dir / ".next.previous", ignore_errors=True)
        _set(state="starting", rebuilt=rebuild)
        started = _start_when_free(frontend_dir)
        if not started:
            _set(state="failed", finished_at=_now(), message="Port 3000 is still in use; the frontend was not started")
        elif wait_ready():
            _set(state="done", finished_at=_now(),
                 message=("Rebuilt and restarted" if rebuild else "Frontend files unchanged; restarted") + note)
        else:
            _set(state="failed", finished_at=_now(),
                 message=f"The frontend did not answer within {READY_TIMEOUT_SECONDS} s{note}")
    except Exception as exc:
        _log.append(f"{type(exc).__name__}: {exc}")
        message = f"{type(exc).__name__}: {exc}"
        if not started and (stopped or not servers):
            try:
                if (frontend_dir / ".next.previous").exists() and not _complete(frontend_dir / ".next"):
                    restore(frontend_dir)
                if _start_when_free(frontend_dir):
                    message += "; a server was started again" + ("" if wait_ready() else " but did not answer")
                else:
                    message += "; port 3000 is in use, so no server was started"
            except Exception as again:
                _log.append(f"{type(again).__name__}: {again}")
                message += "; the frontend could not be started again, start it with start.bat"
        _set(state="failed", finished_at=_now(), message=message)


def start(force: bool = False, frontend_dir: Path = FRONTEND_DIR) -> dict:
    """Start a rebuild-and-restart job; a development server (hot reload) is left alone."""
    if is_active():
        raise FrontendRestartBusy("A frontend restart is already running")
    servers = find_servers(frontend_dir)
    if not servers and answers():
        raise FrontendRestartRefused(
            "Port 3000 answers, but no next start runs from this checkout's frontend directory; restart that server "
            "yourself")
    with _lock:
        if _state["state"] in ACTIVE_STATES:
            raise FrontendRestartBusy("A frontend restart is already running")
        _log.clear()
        if any(mode == "dev" for _, mode in servers):
            _state.update(state="dev", mode="dev", rebuilt=False, started_at=_now(), finished_at=_now(),
                          message="The frontend runs as a development server, which reloads changes itself")
            return dict(_state, log_tail=[], **backend_address())
        _state.update(state="stopping", mode="prod", rebuilt=None, started_at=_now(), finished_at=None,
                      message=None)
    threading.Thread(target=_job, args=(servers, bool(force), frontend_dir), daemon=True,
                     name="frontend-restart").start()
    return status()
