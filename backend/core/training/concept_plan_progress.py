"""Report measured concept planning work through the existing training phase callback."""

from contextlib import contextmanager
from contextvars import ContextVar


_progress = ContextVar("concept_plan_progress", default=None)


@contextmanager
def concept_plan_progress(callback, title):
    token = _progress.set((callback, title) if callback is not None else None)
    try:
        report("Preparing")
        yield
        report("Complete", 1, 1)
    finally:
        _progress.reset(token)


def report(operation, done=0, total=0, unit=None):
    active = _progress.get()
    if active is None:
        return
    callback, title = active
    detail = f"{title} · {operation}"
    if unit and total:
        detail += f" · {done:,}/{total:,} {unit}"
    callback(phase="concept_plan", step=done, total=total, detail=detail)


def track(items, operation, unit="items"):
    if _progress.get() is None:
        yield from items
        return
    total = len(items)
    interval = max(1000, (total + 99) // 100)
    report(operation, 0, total, unit)
    for done, item in enumerate(items, 1):
        yield item
        if done % interval == 0 or done == total:
            report(operation, done, total, unit)
