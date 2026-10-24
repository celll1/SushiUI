"""Backend-preserving ConvRot GEMM with independently owned Triton tuning."""
from __future__ import annotations

import importlib.metadata
import logging
import threading

import torch


# PR2475 expands search only; the installed Comfy-Kitchen JIT bodies are reused.
CONFIG_SPECS = (
    (128, 256, 64, 3, 8),
    (64, 256, 32, 4, 4),
    (128, 128, 32, 4, 4),
    (128, 64, 32, 4, 4),
    (64, 128, 32, 4, 4),
    (128, 32, 32, 4, 4),
    (64, 128, 128, 3, 4),
    (128, 128, 128, 3, 8),
    (128, 64, 128, 3, 4),
    (128, 128, 64, 3, 4),
)
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_TUNERS = None
_INITIALIZED = False
_REGISTRY = None
_LOCK = threading.Lock()
_LAUNCH_LOCK = threading.Lock()
_LOG = logging.getLogger(__name__)
_KERNEL_NAMES = ("_int8_matmul_dequant_kernel", "_int8_matmul_dequant_per_row_kernel")


def _config_spec(config):
    values = config.kwargs
    if values.get("group_size_m") != 8:
        raise ValueError("Unexpected INT8 GEMM grouping")
    return tuple(values[name] for name in ("block_m", "block_n", "block_k")) + (
        config.num_stages, config.num_warps,
    )


def _make_tuners(kernels, triton, specs=CONFIG_SPECS):
    if importlib.metadata.version("comfy-kitchen") != "0.2.28":
        raise ValueError("Unvalidated Comfy-Kitchen private GEMM ABI")
    result = []
    for name in _KERNEL_NAMES:
        original = getattr(kernels, name)
        if tuple(_config_spec(c) for c in original.configs) != CONFIG_SPECS[:6]:
            raise ValueError("Installed INT8 launch candidates changed")
        if original.keys != ["m", "n", "k"]:
            raise ValueError("Installed INT8 autotune key changed")
        config_list = [triton.Config(
            dict(block_m=m, block_n=n, block_k=k, group_size_m=8),
            num_stages=stages, num_warps=warps,
        ) for m, n, k, stages, warps in specs]
        result.append(triton.autotune(configs=config_list, key=["m", "n", "k"])(original.fn))
    return tuple(result)


def _expanded_tuners(kernels):
    global _TUNERS, _INITIALIZED
    if _INITIALIZED:
        return _TUNERS
    with _LOCK:
        if not _INITIALIZED:
            try:
                import triton
                _TUNERS = _make_tuners(kernels, triton)
            except (ImportError, AttributeError, ValueError) as exc:
                _LOG.warning("ConvRot expanded tuning unavailable; keeping original backend: %s", exc)
            _INITIALIZED = True
    return _TUNERS


def _validate_index_range(m, n, k, weight):
    # The reused JIT uses int32 row offsets; never launch past their safe range.
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError("Triton ConvRot GEMM requires nonempty matrices")
    if max(m * k, m * n, n * k, (n - 1) * weight.stride(0) + (k - 1) * weight.stride(1)) >= 2**31:
        raise ValueError("Triton ConvRot INT8 exceeds int32 indexing; use the native CUDA backend")


def _triton_linear(kernels, tuners, x, weight, weight_scale, bias, out_dtype, groupsize):
    shape = x.shape
    x_2d = x.reshape(-1, shape[-1])
    m, k = x_2d.shape
    n = weight.shape[0]
    _validate_index_range(m, n, k, weight)
    h = kernels._build_hadamard(groupsize, device=x.device, dtype=x.dtype)
    rotated = kernels._rotate_activation(x_2d, h, groupsize)
    codes, scales = kernels.triton_quantize_rowwise(rotated)
    output = torch.empty((m, n), device=x.device, dtype=out_dtype)
    per_channel = weight_scale.numel() != 1
    weight_scale = weight_scale.reshape(n).contiguous() if per_channel else weight_scale.reshape(1)

    def grid(meta):
        return ((m + meta["block_m"] - 1) // meta["block_m"] *
                ((n + meta["block_n"] - 1) // meta["block_n"]),)

    tuner = tuners[int(per_channel)]
    # Autotuner.nargs is mutable and can retain CUDA operands after a failure.
    with _LAUNCH_LOCK:
        try:
            tuner[grid](
                a_ptr=codes, b_ptr=weight, c_ptr=output,
                a_scale_ptr=scales, b_scale_ptr=weight_scale, bias_ptr=bias if bias is not None else x,
                m=m, n=n, k=k,
                stride_am=codes.stride(0), stride_ak=codes.stride(1),
                stride_bk=weight.stride(1), stride_bn=weight.stride(0),
                stride_cm=output.stride(0), stride_cn=output.stride(1), has_bias=bias is not None,
            )
        finally:
            if hasattr(tuner, "nargs"):
                tuner.nargs = None
    return output.reshape(*shape[:-1], n)


def _run_backend(implementation, kwargs):
    if implementation.__module__ == "comfy_kitchen.backends.triton.quantization":
        from comfy_kitchen.backends.triton import quantization as kernels
        if implementation is kernels.int8_linear:
            tuners = _expanded_tuners(kernels)
            if tuners is not None:
                return _triton_linear(kernels, tuners, kwargs['x'], kwargs['weight'],
                    kwargs['weight_scale'], kwargs['bias'], kwargs['out_dtype'], kwargs['convrot_groupsize'])
    return implementation(**kwargs)


def _dispatch(x, weight, weight_scale, bias, dtype_code, groupsize):
    from comfy_kitchen.registry import registry
    kwargs = dict(x=x, weight=weight, weight_scale=weight_scale, bias=bias,
                  out_dtype=_DTYPES[dtype_code], convrot=True, convrot_groupsize=groupsize,
                  input_act=None)
    return _run_backend(registry.get_implementation("int8_linear", kwargs=kwargs), kwargs)


@torch.library.custom_op("sushiui::convrot_int8_linear", mutates_args=())
def _convrot_op(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    bias: torch.Tensor | None, dtype_code: int, groupsize: int,
) -> torch.Tensor:
    return _dispatch(x, weight, weight_scale, bias, dtype_code, groupsize)


@_convrot_op.register_fake
def _convrot_fake(x, weight, weight_scale, bias, dtype_code, groupsize):
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=_DTYPES[dtype_code])


def int8_linear(x, weight, weight_scale, bias=None, out_dtype=None,
                convrot=False, convrot_groupsize=256):
    global _REGISTRY
    if x.device.type != "cuda" or not convrot:
        from comfy_kitchen import int8_linear as original
        return original(x, weight, weight_scale, bias=bias, out_dtype=out_dtype or x.dtype,
                        convrot=convrot, convrot_groupsize=convrot_groupsize)
    dtype = out_dtype or x.dtype
    if torch.compiler.is_compiling():
        return _convrot_op(x, weight, weight_scale, bias, _DTYPES.index(dtype), convrot_groupsize)
    if _REGISTRY is None:
        from comfy_kitchen.registry import registry
        _REGISTRY = registry
    kwargs = dict(x=x, weight=weight, weight_scale=weight_scale, bias=bias,
                  out_dtype=dtype, convrot=True, convrot_groupsize=convrot_groupsize,
                  input_act=None)
    implementation = _REGISTRY.get_implementation("int8_linear", kwargs=kwargs)
    if implementation.__module__ != "comfy_kitchen.backends.triton.quantization":
        return implementation(**kwargs)
    return _run_backend(implementation, kwargs)
