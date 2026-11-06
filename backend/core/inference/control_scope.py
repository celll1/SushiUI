"""Request-owned hooks for condition branches composed with any model/adapters."""
from contextlib import contextmanager
from contextvars import ContextVar


_STEP = ContextVar("sushi_control_step", default=None)
_ACTIVE = ContextVar("sushi_control_active", default=False)


def control_step(index, total):
    if type(index) is not int or type(total) is not int or not 0 <= index < total:
        raise ValueError("Control step requires an index inside the sampling schedule")
    if _ACTIVE.get():
        _STEP.set(index / max(1, total - 1))


def control_progress():
    return _STEP.get()


@contextmanager
def owned_control_hooks():
    """Remove only this request's hooks, including partially installed stacks."""
    handles = []
    token = _STEP.set(None)
    active = _ACTIVE.set(True)
    try:
        yield handles
    finally:
        for handle in reversed(handles):
            handle.remove()
        _STEP.reset(token)
        _ACTIVE.reset(active)
