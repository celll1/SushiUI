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


def validate_query_chunk_tokens(value):
    if type(value) is not int or value < 0:
        raise ValueError("Iris full-KV query chunk requires a nonnegative integer")
    return value


def full_kv_attention(q,k,v,*,backend,attn_mask,enable_gqa,mode,query_chunk_tokens,sparse_prefix_tokens=None):
    # Vendor 2D masks are Q/K matrices; the conduit treats 2D as batch/key.
    if attn_mask is not None and attn_mask.ndim==2:
        attn_mask=attn_mask[None,None]
    rows=q.shape[-2]
    chunk=query_chunk_tokens
    if not chunk or chunk>=rows:
        return dispatch_attention(q,k,v,backend=backend,attn_mask=attn_mask,
            enable_gqa=enable_gqa,mode=mode,layout="BHSD",
            sparse_site="joint" if sparse_prefix_tokens is not None else None,
            sparse_exact=(0,sparse_prefix_tokens or 0))
    if attn_mask is not None and attn_mask.ndim>=2 and attn_mask.shape[-2] not in (1,rows):
        raise ValueError("Iris query-dependent mask length disagrees with query rows")
    outputs=[]
    for start in range(0,rows,chunk):
        end=min(rows,start+chunk)
        mask=attn_mask
        if mask is not None and mask.ndim>=2 and mask.shape[-2]!=1:
            mask=mask[...,start:end,:]
        outputs.append(dispatch_attention(q[...,start:end,:],k,v,backend=backend,attn_mask=mask,
            enable_gqa=enable_gqa,mode=mode,layout="BHSD",
            sparse_site="joint" if sparse_prefix_tokens is not None else None,
            sparse_exact=(0,sparse_prefix_tokens or 0)))
    return torch.cat(outputs,dim=-2)


def install_attention(model,backend,*,nag=None,query_chunk_tokens=None):
    from api.param_defaults import TRAINING_DEFAULTS
    if query_chunk_tokens is None:
        query_chunk_tokens=TRAINING_DEFAULTS["qwen_full_kv_query_chunk_tokens"]
    validate_query_chunk_tokens(query_chunk_tokens)
    selected=validate_selection(backend)
    from .negative_attention import ATTRIBUTE as ROUTED
    trunk={id(module) for block in getattr(model,"blocks",()) for module in block.modules()
           if isinstance(module,(JointAttention,SingleStreamBlock))}
    snapshots=[]
    for module in model.modules():
        if not isinstance(module,(SelfAttention,JointAttention,SingleStreamBlock)):continue
        def scaled(q,k,v,backend=None,attn_mask=None,enable_gqa=False,sparse_prefix_tokens=None,_module=module,_trunk=id(module) in trunk):
            # Match SDPA autocast before the shared dispatch validates Q/K/V.
            if torch.is_autocast_enabled(q.device.type):
                eligible=(torch.float16,torch.bfloat16,torch.float32)
                if all(t.dtype in eligible for t in (q,k,v)):
                    dtype=torch.get_autocast_dtype(q.device.type)
                    q,k,v=(t.to(dtype=dtype) for t in (q,k,v))
            mode=AttentionMode.TRAINING if torch.is_grad_enabled() else AttentionMode.INFERENCE
            routed=getattr(model,ROUTED,None) if _trunk else None
            if routed is not None:
                out=routed.attend(q,k,v,backend=selected,mode=mode,enable_gqa=enable_gqa,
                    query_chunk_tokens=query_chunk_tokens)
            elif getattr(_module,"_iris_style_info",None) is not None:
                from .style_attention import dispatch_style
                out=dispatch_style(_module,full_kv_attention,q,k,v,backend=selected,attn_mask=attn_mask,
                    enable_gqa=enable_gqa,mode=mode,query_chunk_tokens=query_chunk_tokens)
            else:
                out=full_kv_attention(q,k,v,backend=selected,attn_mask=attn_mask,
                    enable_gqa=enable_gqa,mode=mode,query_chunk_tokens=query_chunk_tokens,
                    sparse_prefix_tokens=sparse_prefix_tokens)
            if nag is not None and isinstance(_module,(JointAttention,SingleStreamBlock)):
                from .nag import guide_attention
                out=guide_attention(out,nag)
            return out
        original=type(module).forward
        # Give Dynamo a distinct code object for each isolated kernel namespace.
        namespace=dict(original.__globals__,scaled_dot_product=scaled)
        routed=FunctionType(original.__code__.replace(),namespace,original.__name__,
                            original.__defaults__,original.__closure__)
        routed.__kwdefaults__=original.__kwdefaults__
        snapshots.append((module,module.__dict__.get("forward",_MISSING)))
        module.forward=MethodType(routed,module)
    if not snapshots:raise ValueError("Iris native attention modules were not found")
    return snapshots


@contextmanager
def attention_backend(model,backend,*,nag=None,query_chunk_tokens=None):
    snapshots=install_attention(model,backend,nag=nag,query_chunk_tokens=query_chunk_tokens)
    try:yield
    finally:
        for module,previous in snapshots:
            if previous is _MISSING:module.__dict__.pop("forward",None)
            else:module.forward=previous
