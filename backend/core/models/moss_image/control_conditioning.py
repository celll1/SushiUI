"""Per-component ownership for partially frozen Control initializers."""
from contextlib import contextmanager
import json

KEY='moss_control_conditioning_ownership'
FORMAT='component-updates-v1'
COMPONENTS=('caption','qwen_language','qwen_visual')


def component(name):
    from .control_text import PREFIX,BRIDGE_PREFIX
    if name.startswith(BRIDGE_PREFIX):return 'caption'
    if name.startswith(PREFIX+'visual__'):return 'qwen_visual'
    if name.startswith(PREFIX):return 'qwen_language'
    raise ValueError('Unknown MOSS Control conditioning target: '+name)


def selected_config(config):
    from api.param_defaults import TRAINING_DEFAULTS as D
    return config.get('train_adapter') is True or any(config.get(key,D[key]) for key in ('train_text_encoder','train_image_encoder'))


def requested(owner):
    from .vision_training import active
    return {name for name,enabled in [('caption',owner.config.get('train_adapter') is True),
        ('qwen_language',bool(owner.train_text_encoder)),('qwen_visual',active(owner))] if enabled}


def read(metadata,tensors=None):
    from .control_text import UPDATE,payload_digest
    raw=metadata.get(KEY)
    if raw is None:
        if metadata.get(UPDATE)=='mixed':raise ValueError('MOSS mixed conditioning ownership is missing')
        return None
    try:
        value=json.loads(raw);states=value['components'];digest=value['frozen_payload_sha256']
        if (not isinstance(value,dict) or set(value)!={'format','components','frozen_payload_sha256'}
                or value['format']!=FORMAT or not isinstance(states,dict) or not states or not set(states)<=set(COMPONENTS)
                or set(states.values())!={'trainable','frozen'} or metadata.get(UPDATE)!='mixed'
                or not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError()
        if tensors is not None:
            if {component(key) for key in tensors}!=set(states):raise ValueError()
            frozen={key:t for key,t in tensors.items() if states[component(key)]=='frozen'}
            if payload_digest(frozen,metadata)!=digest:raise ValueError('MOSS frozen conditioning payload changed')
        return value
    except (TypeError,ValueError,KeyError) as error:
        raise ValueError('Invalid MOSS Control component ownership or frozen payload') from error


@contextmanager
def installation(adapter,path):
    owner=adapter.trainer;wanted=requested(owner)
    adapter.conditioning_components=None
    if not path or not wanted:
        yield;return
    from safetensors import safe_open
    from .control_text import PREFIX,BRIDGE_PREFIX,UPDATE
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata() or {}
        present={component(key) for key in handle.keys() if key.startswith((PREFIX,BRIDGE_PREFIX))}
    saved=read(metadata)
    resuming=bool(getattr(owner,'_controlnet_resume_path',None))
    if resuming:
        if saved is not None:expected={key for key,value in saved['components'].items() if value=='trainable'}
        else:expected=present if metadata.get(UPDATE,'trainable')=='trainable' else set()
        if wanted!=expected:raise ValueError('MOSS Control continuation requires the saved conditioning ownership')
    if not present:
        yield;return
    union=present|wanted
    states={key:'trainable' if key in wanted else 'frozen' for key in union}
    if 'frozen' not in states.values():
        yield;return
    adapter.conditioning_components=states
    old_config=dict(owner.config)
    sentinel=object();attributes={key:getattr(owner,key,sentinel) for key in ('train_text_encoder','train_image_encoder')}
    try:
        owner.config.update(train_adapter='caption' in union,train_text_encoder='qwen_language' in union,train_image_encoder='qwen_visual' in union)
        owner.train_text_encoder='qwen_language' in union;owner.train_image_encoder='qwen_visual' in union
        if 'qwen_visual' in union:
            from .vision_adapters import configure
            configure(owner)
        yield
    finally:
        owner.config.clear();owner.config.update(old_config)
        for key,value in attributes.items():
            if value is sentinel:delattr(owner,key)
            else:setattr(owner,key,value)
    if not wanted.intersection({'qwen_language','qwen_visual'}):owner.text_encoder.eval()
    for name,layer in adapter.text_layers.items():
        if states[component(name)]=='frozen':
            for parameter in layer.trainable_parameters():parameter.requires_grad_(False)


def mutable_layers(adapter):
    states=getattr(adapter,'conditioning_components',None)
    return adapter.text_layers if states is None else {name:layer for name,layer in adapter.text_layers.items() if states[component(name)]=='trainable'}


@contextmanager
def frozen_precision(adapter,tensors):
    import torch
    states=getattr(adapter,'conditioning_components',None)
    if states is None:
        yield;return
    data=[];attributes=[]
    try:
        for name,layer in adapter.text_layers.items():
            if states.get(component(name))!='frozen':continue
            values=[value for key,value in tensors.items() if key.startswith(name+'.') and not key.endswith('.alpha') and value.is_floating_point()]
            if not values:continue
            dtype=values[0].dtype
            for value in values[1:]:dtype=torch.promote_types(dtype,value.dtype)
            if hasattr(layer,'lora_dtype'):
                attributes.append((layer,layer.lora_dtype));layer.lora_dtype=dtype
            for parameter in layer.trainable_parameters():
                data.append((parameter,parameter.data));parameter.data=parameter.data.to(dtype=dtype)
        yield
    except BaseException:
        for parameter,previous in reversed(data):parameter.data=previous
        for layer,previous in reversed(attributes):layer.lora_dtype=previous
        raise


def payload(adapter,tensors):
    import torch
    raw=getattr(adapter,'frozen_conditioning_tensors',None) or {}
    for key,value in raw.items():
        current=tensors.get(key)
        if current is None or current.shape!=value.shape or not torch.equal(current,value.to(current)):
            raise ValueError('MOSS frozen conditioning runtime weights changed')
    return dict(tensors,**raw)


def bind(adapter,tensors):
    states=getattr(adapter,'conditioning_components',None)
    if states is None:return
    from .control_text import payload_digest,export
    raw={key:t.detach().cpu().clone() for key,t in tensors.items() if states[component(key)]=='frozen'}
    previous=getattr(adapter,'frozen_conditioning_tensors',None),getattr(adapter,'conditioning_record',None)
    adapter.frozen_conditioning_tensors=raw;adapter.conditioning_record=None
    try:values,_=export(adapter,0,0)
    finally:
        adapter.frozen_conditioning_tensors,adapter.conditioning_record=previous
    record=dict(format=FORMAT,components=states,frozen_payload_sha256=payload_digest(raw,values))
    owner=adapter.trainer
    from .text_adapters import bind_frozen_identity
    from api.param_defaults import TRAINING_DEFAULTS as D
    import hashlib
    recipe=dict(ownership=record,base_sha256=bind_frozen_identity(owner),
        max_sequence_length=owner.config.get('moss_image_max_sequence_length',D['moss_image_max_sequence_length']),
        weight_dtype=str(owner.weight_dtype),training_dtype=str(owner.training_dtype),lora_dtype=str(owner.lora_dtype),mixed_precision=owner.mixed_precision)
    signature='moss-control-mixed:'+hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    adapter.frozen_conditioning_tensors=raw;adapter.conditioning_record=record
    owner._moss_control_conditioning_recipe=recipe;owner._text_conditioner_cache_signature=signature


def metadata(adapter,values,tensors):
    record=getattr(adapter,'conditioning_record',None)
    if record is None:return values
    from .control_text import UPDATE
    result=dict(values,**{KEY:json.dumps(record,sort_keys=True),UPDATE:'mixed'})
    read(result,tensors)
    return result
