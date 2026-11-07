"""Immutable spatial ownership shared by block hooks and checkpoint replay."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class SpatialExecution:
    box: object
    height: int
    width: int


_SPATIAL = ContextVar('partition_spatial_execution',default=None)


def current_spatial_execution():
    return _SPATIAL.get()


@contextmanager
def spatial_execution(box,height,width):
    token=_SPATIAL.set(SpatialExecution(box,height,width))
    try:
        yield
    finally:
        _SPATIAL.reset(token)
