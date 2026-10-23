"""MOSS dense kernel selection and full-context query slicing."""
from core.attention.config import normalize_backend,validate_backend
from core.attention.registry import BACKENDS
from .vendor.pipeline_moss_image import _Block,_TextBlock


def select_backend(value,*,training):
    if value=='auto':return 'native'
    requested=validate_backend(value,param='attention_backend' if training else 'attention_type')
    backend=normalize_backend(requested)
    if backend not in BACKENDS:raise ValueError('MOSS requires a dense attention backend')
    if training and not BACKENDS[backend].trainable:raise ValueError(f'MOSS {backend} attention has no backward kernel')
    return backend


def install_attention(model,value,*,training,query_chunk_tokens=None):
    backend=select_backend(value,training=training)
    chunk=validate_query_chunk(query_chunk_tokens)
    count=0
    for module in model.modules():
        if isinstance(module,(_Block,_TextBlock)):
            module._attention_backend=backend
            module._attention_query_chunk_tokens=chunk
            count+=1
    if not count:raise ValueError('MOSS native attention blocks were not found')
    return backend


def validate_query_chunk(value=None):
    from api.param_defaults import TRAINING_DEFAULTS
    if value is None:value=TRAINING_DEFAULTS['qwen_full_kv_query_chunk_tokens']
    if type(value) is not int or value<0:raise ValueError('MOSS full-KV query chunk must be a nonnegative integer')
    return value


def query_chunk_recipe(config):
    count=validate_query_chunk(config.get('qwen_full_kv_query_chunk_tokens'))
    return dict(format='moss-full-kv-query-chunks-v1',tokens=count,scope='caption-and-joint',rope='before-query-split') if count else None


from .performance import timed


@timed("attention.full_kv")
def full_kv_attention(q,k,v,*,query_chunk_tokens=None,**kwargs):
    from core.attention import dispatch_attention
    import torch
    count=validate_query_chunk(query_chunk_tokens)
    if not count or count>=q.shape[-2]:return dispatch_attention(q,k,v,layout='BHSD',**kwargs)
    if kwargs.get('is_causal') or kwargs.get('dropout_p',0):
        raise ValueError('MOSS full-KV query chunks require noncausal attention without dropout')
    mask=kwargs.pop('attn_mask',None)
    # The conduit treats rank-two masks as per-batch key padding.
    if mask is not None and mask.ndim>=3 and mask.shape[-2] not in (1,q.shape[-2]):
        raise ValueError('MOSS full-KV query mask disagrees with query rows')
    outputs=[]
    for start in range(0,q.shape[-2],count):
        end=min(start+count,q.shape[-2])
        part_mask=mask[...,start:end,:] if mask is not None and mask.ndim>=3 and mask.shape[-2]!=1 else mask
        outputs.append(dispatch_attention(q[...,start:end,:],k,v,layout='BHSD',attn_mask=part_mask,**kwargs))
    return torch.cat(outputs,dim=-2)
