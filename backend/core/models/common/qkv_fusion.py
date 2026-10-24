"""Request-owned concatenation for matching frozen ConvRot projections."""
from __future__ import annotations

import weakref
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn
from .convrot_int8_linear import ConvRotInt8Linear


_ACTIVE = ContextVar('convrot_qkv_request', default=None)


@contextmanager
def qkv_scope(enabled=True):
    owner = object() if enabled else None
    token = _ACTIVE.set(owner)
    try:
        yield owner
    finally:
        _ACTIVE.reset(token)


def request_qkv(module):
    if torch.compiler.is_compiling():
        return None
    current = _ACTIVE.get()
    return module if current is not None and module.owner_token is current else None


def _tensor_identity(value):
    try:
        version = value._version
    except RuntimeError:
        version = None
    return value.data_ptr(), tuple(value.shape), value.dtype, value.device, version


def validate_qkv(projections):
    if len(projections) != 3 or any(type(m) is not ConvRotInt8Linear for m in projections):
        raise ValueError("QKV fusion requires three unwrapped ConvRot INT8 projections")
    first = projections[0]
    for module in projections:
        if (module.training or module.bias is not None or module._force_dequant
                or module.compute_dtype != torch.bfloat16 or 'forward' in module.__dict__
                or module._forward_hooks or module._forward_pre_hooks or module._backward_hooks):
            raise ValueError("QKV fusion requires plain BF16 inference projections without hooks, bias or overrides")
        if (module.in_features != first.in_features or module.convrot_groupsize != first.convrot_groupsize
                or module.weight.device != first.weight.device or module.weight.dtype != torch.int8
                or tuple(module.weight.shape) != (module.out_features, module.in_features)
                or module.weight_scale.dtype != torch.float32 or module.weight_scale.numel() != module.out_features
                or module.weight_scale.device != module.weight.device):
            raise ValueError("QKV fusion projection layouts differ")
    return sum(m.weight.nbytes + m.weight_scale.nbytes for m in projections)


class FusedConvRotQKV(nn.Module):
    def __init__(self, projections, *, owner_token=None):
        super().__init__()
        self.owner_token = owner_token
        self.extra_bytes = validate_qkv(projections)
        self.output_sizes = tuple(m.out_features for m in projections)
        self.groupsize = projections[0].convrot_groupsize
        self._sources = tuple((weakref.ref(m), _tensor_identity(m.weight), _tensor_identity(m.weight_scale)) for m in projections)
        self.register_buffer('weight', torch.cat([m.weight for m in projections], 0).contiguous(), persistent=False)
        self.register_buffer('scale', torch.cat([m.weight_scale.reshape(-1) for m in projections], 0).contiguous(), persistent=False)
        self.calls = 0
        self.eval()

    def forward(self, value):
        if torch.is_grad_enabled() or self.training or value.dtype != torch.bfloat16:
            raise RuntimeError("Fused ConvRot QKV is BF16 inference-only")
        for reference, weight_id, scale_id in self._sources:
            source = reference()
            if (source is None or source.training or source._force_dequant
                    or _tensor_identity(source.weight) != weight_id or _tensor_identity(source.weight_scale) != scale_id):
                raise RuntimeError("Fused QKV source changed during its request")
        from core.models.common.convrot_gemm import int8_linear
        result = int8_linear(value, self.weight, self.scale, bias=None,
            out_dtype=value.dtype, convrot=True, convrot_groupsize=self.groupsize)
        self.calls += 1
        return result.split(self.output_sizes, dim=-1)
