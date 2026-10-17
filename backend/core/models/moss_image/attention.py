"""MOSS dense kernel selection through the shared attention contract."""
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


def install_attention(model,value,*,training):
    backend=select_backend(value,training=training)
    count=0
    for module in model.modules():
        if isinstance(module,(_Block,_TextBlock)):
            module._attention_backend=backend
            count+=1
    if not count:raise ValueError('MOSS native attention blocks were not found')
    return backend
