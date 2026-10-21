"""Lossless Full checkpoints for frozen FP8 complements and floating owners."""
from copy import deepcopy
import torch
from torch import nn
from . import fp8_base as fp8

KEY='moss_fp8_full'
FORMAT='decoded-weight-scale-v1'
SCALES='moss_fp8_resume_scales.'


def record(metadata):
    if KEY not in metadata:return None
    if metadata[KEY]!=FORMAT:raise ValueError('Unsupported MOSS FP8 Full encoding')
    value=fp8.read_record(metadata)
    if value is None or value['format']!=fp8.OWNED_FORMAT:raise ValueError('MOSS FP8 Full requires an ownership declaration')
    return value


def validate_function(codes,scale,bias,function):
    if (list(codes.shape)!=function['shape'] or scale.dtype!=torch.float32
            or scale.shape!=(codes.shape[0],) or not torch.isfinite(scale).all() or not torch.all(scale>0)
            or not torch.isfinite(codes.float()).all()
            or fp8.digest(codes)!=function['codes'] or fp8.digest(scale)!=function['scale']
            or (None if bias is None else fp8.digest(bias))!=function['bias']):
        raise ValueError('MOSS FP8 frozen function payload differs')


def recover_codes(weight,scale,bias,item,kind):
    if list(weight.shape)!=item['function']['shape']:
        raise ValueError('MOSS FP8 Full frozen projection shape differs')
    if scale.shape!=(weight.shape[0],) or not torch.isfinite(scale).all() or not torch.all(scale>0):
        raise ValueError('MOSS FP8 Full scales must be finite positive rows')
    if weight.dtype!=torch.float32 or scale.dtype!=torch.float32 or bias is not None and bias.dtype!=torch.float32:
        raise ValueError('MOSS FP8 Full requires precise frozen weights/scales/biases')
    codes=(weight/scale[:,None]).to(fp8.DTYPES[kind])
    validate_function(codes,scale,bias,item['function'])
    if not torch.equal(weight,codes.float()*scale[:,None]):raise ValueError('MOSS FP8 Full decoded weight differs')
    return codes


def prepare_export(metadata,headers,get_tensor,paths):
    value=record(metadata)
    scales={key for key in headers if key.startswith(SCALES)}
    if value is None:
        if scales or fp8.KEY in metadata:raise ValueError('MOSS export requires a complete FP8 Full encoding')
        return
    if sorted([*value['targets'],*value['float_targets']])!=paths:
        raise ValueError('MOSS export FP8 native ownership differs')
    if scales!={SCALES+path for path in value['targets']}:raise ValueError('MOSS export FP8 scales are incomplete')
    for path,item in value['targets'].items():
        weight=get_tensor(path+'.weight');scale=get_tensor(SCALES+path)
        bias=get_tensor(path+'.bias') if path+'.bias' in headers else None
        recover_codes(weight,scale,bias,item,value['dtype'])
    json_origin=dict(encoding=metadata.pop(KEY),record=metadata.pop(fp8.KEY))
    import json
    metadata['moss_export_fp8_origin']=json.dumps(json_origin,sort_keys=True)
    for key in scales:headers.pop(key)


def precise_key(key,value):
    if key.startswith(SCALES):return True
    if value is None:return False
    return key.removesuffix('.weight').removesuffix('.bias') in value['targets']


def metadata(trainer):
    value=getattr(trainer,'_moss_fp8_record',None)
    if value is None:return {}
    return dict(fp8.metadata(trainer),**{KEY:FORMAT})


def state_items(trainer):
    value=getattr(trainer,'_moss_fp8_record',None)
    targets={} if value is None else value['targets']
    for key,tensor in trainer.transformer.state_dict().items():
        path=key.removesuffix('.weight')
        if key.endswith('.weight') and path in targets:
            layer=trainer.transformer.get_submodule(path)
            if not isinstance(layer,fp8.FrozenFP8Linear):raise ValueError('MOSS FP8 Full frozen target was replaced')
            validate_function(layer.weight,layer.weight_scale,layer.bias,targets[path]['function'])
            yield key,tensor.float()*layer.weight_scale[:,None]
        elif key.endswith('.weight_scale') and key.removesuffix('.weight_scale') in targets:
            yield SCALES+key.removesuffix('.weight_scale'),tensor
        else:yield key,tensor


def restore(model,metadata,state,dtype):
    value=record(metadata)
    scales={key for key in state if key.startswith(SCALES)}
    if value is None:
        if scales:raise ValueError('Orphan MOSS FP8 Full scale tensors')
        return
    paths=fp8.native_paths(model)
    if sorted([*value['targets'],*value['float_targets']])!=paths:
        raise ValueError('MOSS FP8 Full native ownership differs')
    if scales!={SCALES+path for path in value['targets']}:raise ValueError('MOSS FP8 Full scales are incomplete')
    replacements=[]
    for path,item in value['targets'].items():
        weight=state[path+'.weight'];scale=state[SCALES+path]
        bias=state.get(path+'.bias')
        original=model.get_submodule(path)
        if tuple(weight.shape)!=(original.out_features,original.in_features) or ((bias is None)!=(original.bias is None)):
            raise ValueError('MOSS FP8 Full projection shape/bias differs')
        codes=recover_codes(weight,scale,bias,item,value['dtype'])
        layer=fp8.FrozenFP8Linear(codes,scale,bias,compute_dtype=dtype)
        fp8.retain_hooks(layer,original)
        replacements.append((path,layer))
    for path,layer in replacements:
        parent,slot=path.rsplit('.',1) if '.' in path else ('',path)
        setattr(model.get_submodule(parent) if parent else model,slot,layer)
        state[path+'.weight']=layer.weight
        state[path+'.weight_scale']=state.pop(SCALES+path)
    model._moss_fp8_record=deepcopy(value)


def _materialize(model,paths,dtype):
    for path in paths:
        original=model.get_submodule(path)
        if not isinstance(original,fp8.FrozenFP8Linear):continue
        layer=nn.Linear(original.in_features,original.out_features,bias=original.bias is not None,
            device='meta',dtype=dtype).to_empty(device=original.weight.device)
        with torch.no_grad():
            layer.weight.copy_((original.weight.float()*original.weight_scale[:,None]).to(dtype))
            if layer.bias is not None:layer.bias.copy_(original.bias.to(dtype))
        layer.requires_grad_(False);fp8.retain_hooks(layer,original)
        parent,slot=path.rsplit('.',1) if '.' in path else ('',path)
        setattr(model.get_submodule(parent) if parent else model,slot,layer)


def configure_existing(trainer,value,kind):
    from .partition_offload import trainer_method
    from .fp8_ownership import float_paths
    method=trainer_method(trainer)
    paths=fp8.native_paths(trainer.transformer)
    floating=float_paths(trainer,paths,method)
    resume=bool(getattr(trainer,'resume_from_checkpoint',None))
    if method=='lora' and trainer.config.get('weight_decompose'):
        raise ValueError('MOSS inherited FP8 base does not support weight decomposition')
    if kind is None and method in ('lora','controlnet'):
        trainer._moss_fp8_record=deepcopy(value)
        return True
    material={torch.float32:'fp32',torch.bfloat16:'bf16',torch.float16:'fp16'}[trainer.weight_dtype]
    same=kind==value['dtype'] and floating==value.get('float_targets') and material==value['material_dtype']
    adapter_resume=method in ('lora','controlnet','relora') and getattr(trainer,'_manages_own_resume',False)
    # Adapter continuation checks the rebuilt FP8 policy before loading saved factors.
    if resume and not same and not adapter_resume:raise ValueError('MOSS FP8 Full ownership/dtype policy differs; start a fresh run')
    if same:
        trainer._moss_fp8_record=deepcopy(value)
        return True
    # Materialize before reapplying the run's native Linear ownership.
    _materialize(trainer.transformer,value['targets'],trainer.weight_dtype)
    trainer.transformer.__dict__.pop('_moss_fp8_record',None)
    trainer.__dict__.pop('_moss_fp8_record',None)
    return kind is None
