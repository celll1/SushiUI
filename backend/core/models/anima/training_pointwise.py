"""Weight-free DiT fusion with selectable normalization and reduction policy."""
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import lru_cache, wraps
from types import FunctionType

import torch
from torch.nn import functional as F
from api.param_defaults import TRAINING_DEFAULTS
from core.inference.pointwise import modulate, gated_residual as inference_residual

_ACTIVE = ContextVar('anima_training_pointwise', default=None)


def _modulate(x, scale, shift, dtype):
    gain = 1 + scale
    value = x * gain + shift
    return (value if dtype is None else value.to(dtype)), gain


def _norm_modulate(x, scale, shift, epsilon, dtype):
    scale, shift = _broadcast_conditioner(x, scale), _broadcast_conditioner(x, shift)
    normalized = F.layer_norm(x, (x.shape[-1],), eps=epsilon)
    value = normalized * (1 + scale) + shift
    return value if dtype is None else value.to(dtype)


def _modulate_backward(gradient, x, gain, product_dtype, output_dtype):
    added = gradient.to(output_dtype)
    product = added.to(product_dtype)
    return product * gain, product * x, added


def _residual(x, gate, value):
    return x + gate * value


def _broadcast_conditioner(x, value):
    return value.reshape(-1, 1, x.shape[-1]) if x.ndim == 3 and value.ndim == 1 else value


def _fused_residual(x, gate, value):
    return _residual(x, _broadcast_conditioner(x, gate), value)


class _Viewless(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.detach()

    @staticmethod
    def backward(ctx, gradient):
        return gradient


def _residual_backward(gradient, gate, value, product_dtype):
    product = gradient.to(product_dtype)
    return product * value, product * gate


FUNCTIONS = dict(modulate=_modulate, residual=_residual,
                 modulate_backward=_modulate_backward, residual_backward=_residual_backward,
                 fused_norm=_norm_modulate, fused_residual=_fused_residual)


# Unbounded: an evicted family recompiles from scratch and inductor never frees the old modules.
@lru_cache(maxsize=None)
def _compiled(kind, signature=()):
    function = FUNCTIONS[kind]
    # Structural families share kernels across resolutions without sharing guard budgets.
    isolated = FunctionType(function.__code__.replace(), function.__globals__, function.__name__)
    return torch.compile(isolated, fullgraph=True, dynamic=True,
        options={'emulate_precision_casts': True, 'triton.cudagraphs': False, 'freezing': False})


def _call(kind, *args):
    tensors = [value for value in args if isinstance(value, torch.Tensor)]
    spatial = tensors and all(value.ndim == 5 and value.shape[1] == 1 for value in tensors)
    if spatial:
        output_shape = torch.broadcast_shapes(*(value.shape for value in tensors))
        gain_shape = args[1].shape if kind == 'modulate' else None
        args = tuple(value.reshape(value.shape[0], -1, value.shape[-1])
                     if isinstance(value, torch.Tensor) else value for value in args)
        tensors = [value for value in args if isinstance(value, torch.Tensor)]
    if kind in ('fused_norm', 'fused_residual') and tensors[0].ndim == 3:
        # AOT can drop singleton gradient axes; independent flat conditioners avoid it.
        indices = (1, 2) if kind == 'fused_norm' else (1,)
        args = tuple(value.clone(memory_format=torch.contiguous_format).reshape(-1)
                     if index in indices and isinstance(value, torch.Tensor)
                     and value.ndim == 3 and value.shape[1] == 1 else value
                     for index, value in enumerate(args))
    # AOT otherwise guards hidden base shapes even when the visible layout is identical.
    views = {}
    for value in args:
        if isinstance(value, torch.Tensor) and value._base is not None and id(value) not in views:
            views[id(value)] = _Viewless.apply(value)
    args = tuple(views.get(id(value), value) for value in args)
    tensors = [value for value in args if isinstance(value, torch.Tensor)]
    # Only token length varies inside a batch/channel/layout compiler family.
    for value in tensors:
        torch._dynamo.mark_static(value, [axis for axis in range(value.ndim)
            if axis != 1 or value.ndim != 3 or value.shape[axis] == 1])
    devices = sorted({value.device.type for value in tensors})
    objects, storages = {}, {}
    signature = (torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
        tuple((device, torch.is_autocast_enabled(device), torch.get_autocast_dtype(device)) for device in devices),
        tuple((value.device, value.dtype, value.requires_grad, value.is_leaf,
               tuple(None if axis == 1 and value.ndim == 3 and size != 1 else size
                     for axis, size in enumerate(value.shape)), _layout_signature(value),
               objects.setdefault(id(value), len(objects)),
               storages.setdefault(value.untyped_storage()._cdata, len(storages))) for value in tensors),
        tuple(value for value in args if not isinstance(value, torch.Tensor)))
    result = _compiled(kind, signature)(*args)
    if not spatial:
        return result
    if kind == 'modulate':
        return result[0].reshape(output_shape), result[1].reshape(gain_shape)
    if isinstance(result, tuple):
        return tuple(value.reshape(output_shape) for value in result)
    return result.reshape(output_shape)


def _layout_signature(value):
    expected, layout, dynamic = 1, [], False
    for axis in sorted(range(value.ndim), key=lambda axis: (value.stride(axis), axis)):
        step = divmod(value.stride(axis), expected)
        # Strides outside the token axis scale with token length; only their density is structural.
        layout.append((axis, step == (1, 0)) if dynamic else (axis, *step))
        dynamic = dynamic or (value.ndim == 3 and axis == 1 and value.shape[1] != 1)
        expected *= max(1, value.shape[axis])
    return tuple(layout)


@contextmanager
def fusion_scope(record, *, device_types=('cuda',), mode=None):
    mode = TRAINING_DEFAULTS['anima_fusion_mode'] if mode is None else mode
    if mode not in ('native_norm', 'fused_norm'):
        raise ValueError('Unknown Anima fusion mode')
    token = _ACTIVE.set((record, device_types, mode) if record is not None else None)
    try:
        if record is not None and mode == 'fused_norm':
            from torch._functorch import config
            # Partition backward is outside autocast and may revisit shared conditioning graphs.
            with config.patch(backward_pass_autocast='off', donated_buffer=False):
                yield
        else:
            yield
    finally:
        _ACTIVE.reset(token)


def _record(x):
    if torch.compiler.is_compiling():
        return None
    active = _ACTIVE.get()
    return active[0] if active is not None and x.device.type in active[1] else None


def checkpoint_callable(function):
    from core.inference.partition_context import current_spatial_execution
    if torch.compiler.is_compiling() or (_ACTIVE.get() is None and current_spatial_execution() is None):
        return function
    context = copy_context()
    @wraps(function)
    def replay(*args, **kwargs):
        # CUDA autograd workers do not inherit the forward thread's ContextVars.
        return context.copy().run(function, *args, **kwargs)
    return replay


def _backward(record, kind, *args):
    # No AOT backward autocast or buffer-donation policy is inferred for these pure functions.
    result = _call(kind, *args)
    record['dit_backward_calls'] = record.get('dit_backward_calls', 0) + 1
    return result


class _Modulation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, record, x, scale, shift, dtype):
        value, gain = _call('modulate', x, scale, shift, dtype)
        ctx.save_for_backward(x, gain)
        ctx.record = record
        ctx.meta = [(tuple(v.shape), v.dtype) for v in (x, scale, shift)]
        ctx.product_dtype = torch.promote_types(x.dtype, gain.dtype)
        ctx.output_dtype = torch.promote_types(ctx.product_dtype, shift.dtype)
        return value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        x, gain = ctx.saved_tensors
        partials = _backward(ctx.record, 'modulate_backward', gradient, x, gain,
                             ctx.product_dtype, ctx.output_dtype)
        gradients = [value.sum_to_size(shape).to(dtype) for value, (shape, dtype) in zip(partials, ctx.meta)]
        return None, *gradients, None


class _Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, record, x, gate, value):
        ctx.save_for_backward(gate, value)
        ctx.record = record
        ctx.meta = [(tuple(v.shape), v.dtype) for v in (x, gate, value)]
        ctx.product_shape = torch.broadcast_shapes(gate.shape, value.shape)
        return _call('residual', x, gate, value)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        gate, value = ctx.saved_tensors
        product_gradient = gradient.sum_to_size(ctx.product_shape)
        gate_gradient, value_gradient = _backward(ctx.record, 'residual_backward', product_gradient, gate, value,
                                                 torch.promote_types(gate.dtype, value.dtype))
        partials = (gradient, gate_gradient, value_gradient)
        gradients = [part.sum_to_size(shape).to(dtype) for part, (shape, dtype) in zip(partials, ctx.meta)]
        return None, *gradients


def _dispatch(record, kind, args, fallback):
    failures = record.setdefault('dit_failed', {})
    if kind in failures:
        return fallback()
    try:
        if kind.startswith('fused_'):
            value = _call(kind, *args)
            if value.requires_grad:
                def count_backward(gradient):
                    record['dit_backward_calls'] = record.get('dit_backward_calls', 0) + 1
                    return gradient
                value.register_hook(count_backward)
        else:
            value = (_Modulation if kind == 'modulate' else _Residual).apply(record, *args)
    except Exception as error:
        from torch.utils.checkpoint import _StopRecomputationError
        if isinstance(error, (torch.OutOfMemoryError, _StopRecomputationError)) or any(
                text in str(error).lower() for text in ('cuda error:', 'out of memory')):
            raise
        if kind in record.get('dit_succeeded', ()):
            raise RuntimeError(f'Anima fusion {kind} failed after a successful specialization; '
                               'cannot change saved tensors during checkpoint replay') from error
        failures[kind] = type(error).__name__ + ': ' + str(error)[:300]
        return fallback()
    record['calls'] = record.get('calls', 0) + 1
    record['dit_calls'] = record.get('dit_calls', 0) + 1
    record.setdefault('dit_succeeded', {})[kind] = True
    return value


def normalized_modulation(x, norm, scale, shift, *, linear_inputs=(), consumer=None):
    record = _record(x)
    if record is None:
        return modulate(norm(x), scale, shift)
    if torch.broadcast_shapes(x.shape, scale.shape, shift.shape) != x.shape:
        return modulate(norm(x), scale, shift)
    dtype = None
    if (linear_inputs and (len(linear_inputs) == 1 or _ACTIVE.get()[2] == 'fused_norm')
            and torch.is_autocast_enabled(x.device.type)
            and all(t.dtype != torch.float64 for t in (x, scale, shift))
            and (consumer is None or not any((consumer._forward_hooks, consumer._forward_pre_hooks,
                 consumer._backward_hooks, consumer._backward_pre_hooks)) and 'forward' not in consumer.__dict__)
            and all(type(layer) is torch.nn.Linear and 'forward' not in layer.__dict__
                    and not any((layer._forward_hooks, layer._forward_pre_hooks, layer._backward_hooks,
                                 layer._backward_pre_hooks)) for layer in linear_inputs)):
        # Move only the immediate native Linear autocast boundary into this region.
        dtype = torch.get_autocast_dtype(x.device.type)
    if (_ACTIVE.get()[2] == 'fused_norm' and type(norm) is torch.nn.LayerNorm
            and not norm.elementwise_affine and 'forward' not in norm.__dict__
            and norm.normalized_shape == (x.shape[-1],)
            and not any((norm._forward_hooks, norm._forward_pre_hooks, norm._backward_hooks,
                         norm._backward_pre_hooks))):
        return _dispatch(record, 'fused_norm', (x, scale, shift, norm.eps, dtype),
                         lambda: modulate(norm(x), scale, shift))
    normalized = norm(x)
    if normalized.dtype == torch.float64:
        dtype = None
    fallback = lambda: modulate(normalized, scale, shift)
    return _dispatch(record, 'modulate', (normalized, scale, shift, dtype), fallback)


def gated_residual(x, gate, value):
    record = _record(x)
    fallback = lambda: inference_residual(x, gate, value)
    if record is None:
        return fallback()
    kind = 'fused_residual' if _ACTIVE.get()[2] == 'fused_norm' else 'residual'
    return _dispatch(record, kind, (x, gate, value), fallback)
