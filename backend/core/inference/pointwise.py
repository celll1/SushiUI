"""Tensor-only inference fusion; never capture models, weights or CUDA graphs."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import torch

_ACTIVE = ContextVar("pointwise_fusion", default=None)

def _modulate(x, scale, shift):
    return x * (1 + scale) + shift

def _residual(x, gate, value):
    return x + gate * value

@lru_cache(maxsize=2)
def _compiled(kind):
    return torch.compile(_modulate if kind == "modulate" else _residual,
        fullgraph=True, dynamic=True,
        options={"emulate_precision_casts": True, "triton.cudagraphs": False})

@contextmanager
def fusion_scope(record):
    token = _ACTIVE.set(record)
    try:
        yield
    finally:
        _ACTIVE.reset(token)

def _dispatch(kind, eager, *args):
    if torch.is_grad_enabled():
        return eager(*args)
    record = _ACTIVE.get()
    if record is None or not args[0].is_cuda:
        return eager(*args)
    if record.get("failed"):
        return eager(*args)
    try:
        value = _compiled(kind)(*args)
    except Exception as error:
        if isinstance(error, torch.OutOfMemoryError) or any(text in str(error).lower()
                for text in ("cuda error:", "out of memory")):
            raise
        record["failed"] = type(error).__name__ + ": " + str(error)[:300]
        from core.keep_hot import _add_generation_warning
        _add_generation_warning("Anima pointwise fusion fell back to eager: " + record["failed"],
                                "anima_fusion_fallback")
        return eager(*args)
    record["calls"] = record.get("calls", 0) + 1
    return value

def modulate(x, scale, shift):
    return _dispatch("modulate", _modulate, x, scale, shift)

def gated_residual(x, gate, value):
    return _dispatch("residual", _residual, x, gate, value)
