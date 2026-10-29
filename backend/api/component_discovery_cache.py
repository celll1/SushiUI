"""Short-lived, copied metadata snapshots with cancellation-safe scan sharing."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
import os
import threading
import time


@dataclass
class _Snapshot:
    value: object = None
    at: float = 0
    generation: int = 0
    pending: dict = field(default_factory=dict)


class DiscoveryCache:
    def __init__(self, *, ttl_seconds, max_entries, clock=time.monotonic):
        self.ttl = ttl_seconds
        self.limit = max_entries
        self.clock = clock
        self._states = OrderedDict()
        self._lock = threading.RLock()

    def _prune(self):
        for key in list(self._states):
            if len(self._states) <= self.limit:
                break
            if not self._states[key].pending:
                del self._states[key]

    async def get(self, key, build, *, force=False):
        loop = asyncio.get_running_loop()
        with self._lock:
            state = self._states.setdefault(key, _Snapshot())
            self._states.move_to_end(key)
            if not force and state.value is not None and self.clock() - state.at < self.ttl:
                return deepcopy(state.value)
            record = state.pending.get(loop)
            if record is None or (force and not record[2]):
                state.generation += 1
                generation = state.generation
                if force:
                    state.value = None
                task = asyncio.create_task(asyncio.to_thread(build))
                record = (task, generation, force)
                state.pending[loop] = record

                def finished(done):
                    with self._lock:
                        if state.pending.get(loop) is record:
                            del state.pending[loop]
                        if not done.cancelled() and done.exception() is None and generation == state.generation:
                            state.value, state.at = done.result(), self.clock()
                        self._prune()

                task.add_done_callback(finished)
            task = record[0]
        # A disconnected reader must not cancel another reader's scan.
        return deepcopy(await asyncio.shield(task))


def directory_stamps(roots):
    stamps = []
    for root in roots:
        try:
            stat = os.stat(root)
            stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except OSError:
            stamp = None
        stamps.append((os.path.normcase(os.path.abspath(root)), stamp))
    return tuple(stamps)


class CatalogSnapshot(dict):
    def __init__(self, catalog, revision):
        super().__init__(catalog)
        self.revision = revision
