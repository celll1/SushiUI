"""Weight-free CNN pointwise fusion with tensor-free native backward state."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
from torch.nn import functional as F

_ACTIVE = ContextVar('rewiring_pointwise', default=None)


def _condition(value, semantic, time, scale):
    semantic = F.interpolate(semantic, size=value.shape[-2:], mode='nearest')
    if scale != 1.:
        semantic = semantic * scale
    return value + semantic.to(value) + time.to(value)


def _detail(image, low):
    return image - F.interpolate(low.to(image), size=image.shape[-2:], mode='nearest')


def _difference(final, initial, dtype):
    return (final.float() - initial.float()).to(dtype)


FUNCTIONS = dict(condition=_condition, detail=_detail, difference=_difference)


@lru_cache(maxsize=3)
def _compiled(kind):
    return torch.compile(FUNCTIONS[kind], fullgraph=True, dynamic=True,
        options={'emulate_precision_casts': True, 'triton.cudagraphs': False, 'freezing': False})


@contextmanager
def fusion_scope(record, *, device_types=('cuda',)):
    token = _ACTIVE.set((record, device_types) if record is not None else None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _resize_backward(gradient, shape):
    return torch.ops.aten.upsample_nearest2d_backward.default(
        gradient, list(gradient.shape[-2:]), list(shape), None, None)


class _ForwardFusion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kind, record, *args):
        ctx.kind = kind
        ctx.meta = [(tuple(value.shape), value.dtype) for value in args if isinstance(value, torch.Tensor)]
        ctx.scalar = args[-1] if kind in ('condition', 'difference') else None
        result = _compiled(kind)(*args)
        record['calls'] = record.get('calls', 0) + 1
        record['rewiring_calls'] = record.get('rewiring_calls', 0) + 1
        return result

    @staticmethod
    def backward(ctx, gradient):
        # Native reductions preserve eager resize/broadcast gradients; no input is saved.
        if ctx.kind == 'condition':
            semantic_shape, semantic_dtype = ctx.meta[1]
            time_shape, time_dtype = ctx.meta[2]
            semantic = gradient.to(semantic_dtype)
            if ctx.scalar != 1.:
                semantic = semantic * ctx.scalar
            semantic = _resize_backward(semantic, semantic_shape)
            time = gradient.sum_to_size(time_shape).to(time_dtype)
            return None, None, gradient, semantic, time, None
        if ctx.kind == 'detail':
            shape, dtype = ctx.meta[1]
            low = _resize_backward(-gradient, shape).to(dtype)
            return None, None, gradient, low
        final = gradient.float().to(ctx.meta[0][1])
        initial = (-gradient.float()).to(ctx.meta[1][1])
        return None, None, final, initial, None


def _dispatch(kind, *args):
    eager = FUNCTIONS[kind]
    if torch.compiler.is_compiling():
        return eager(*args)
    active = _ACTIVE.get()
    if active is None or args[0].device.type not in active[1]:
        return eager(*args)
    record = active[0]
    failures = record.setdefault('rewiring_failed', {})
    if kind in failures:
        return eager(*args)
    try:
        return _ForwardFusion.apply(kind, record, *args)
    except Exception as error:
        from torch.utils.checkpoint import _StopRecomputationError
        if isinstance(error, (torch.OutOfMemoryError, _StopRecomputationError)) or any(
                text in str(error).lower() for text in ('cuda error:', 'out of memory')):
            raise
        failures[kind] = type(error).__name__ + ': ' + str(error)[:300]
        return eager(*args)


def condition(value, semantic, time, scale):
    return _dispatch('condition', value, semantic, time, scale)


def detail(image, low):
    return _dispatch('detail', image, low)


def difference(final, initial, dtype):
    return _dispatch('difference', final, initial, dtype)
