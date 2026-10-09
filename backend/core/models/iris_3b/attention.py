"""Instance-local native Iris attention routing through SushiUI dispatch."""
from contextlib import contextmanager
from types import FunctionType,MethodType
import torch
from core.attention import dispatch_attention
from core.attention.config import normalize_backend,validate_backend
from core.attention.contracts import AttentionMode
from core.attention.registry import BACKENDS
from .vendor.nn.attention import SelfAttention,JointAttention
from .vendor.models.blocks.single_stream import SingleStreamBlock

_MISSING=object()


def validate_selection(backend):
    selection=validate_backend(backend,param="Iris attention backend")
    canonical=normalize_backend(selection)
    if canonical not in BACKENDS:
        raise ValueError(f"Iris requires a dense shared attention backend, got {selection!r}")
    return canonical


def install_attention(model,backend,*,nag=None):
    selected=validate_selection(backend)
    snapshots=[]
    for module in model.modules():
        if not isinstance(module,(SelfAttention,JointAttention,SingleStreamBlock)):continue
        def scaled(q,k,v,backend=None,attn_mask=None,enable_gqa=False,_module=module):
            # Match SDPA autocast before the shared dispatch validates Q/K/V.
            if torch.is_autocast_enabled(q.device.type):
                eligible=(torch.float16,torch.bfloat16,torch.float32)
                if all(t.dtype in eligible for t in (q,k,v)):
                    dtype=torch.get_autocast_dtype(q.device.type)
                    q,k,v=(t.to(dtype=dtype) for t in (q,k,v))
            mode=AttentionMode.TRAINING if torch.is_grad_enabled() else AttentionMode.INFERENCE
            out=dispatch_attention(q,k,v,backend=selected,attn_mask=attn_mask,
                                   enable_gqa=enable_gqa,mode=mode,layout="BHSD")
            if nag is not None and isinstance(_module,(JointAttention,SingleStreamBlock)):
                from .nag import guide_attention
                out=guide_attention(out,nag)
            return out
        original=type(module).forward
        # Isolate kernel lookup without changing vendor or process-wide globals.
        namespace=dict(original.__globals__,scaled_dot_product=scaled)
        routed=FunctionType(original.__code__,namespace,original.__name__,
                            original.__defaults__,original.__closure__)
        routed.__kwdefaults__=original.__kwdefaults__
        snapshots.append((module,module.__dict__.get("forward",_MISSING)))
        module.forward=MethodType(routed,module)
    if not snapshots:raise ValueError("Iris native attention modules were not found")
    return snapshots


@contextmanager
def attention_backend(model,backend,*,nag=None):
    snapshots=install_attention(model,backend,nag=nag)
    try:yield
    finally:
        for module,previous in snapshots:
            if previous is _MISSING:module.__dict__.pop("forward",None)
            else:module.forward=previous
