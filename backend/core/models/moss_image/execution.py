"""Declared decoded or BF16 kernel execution for packed MOSS checkpoints."""
import json
from copy import deepcopy
import torch

KEY='moss_dit_execution'
FORMAT='convrot-decoded-weight-v1'
OPTIMIZED_FORMAT='convrot-bf16-kernel-v1'


def _packed(model):
    from .convrot_training import packed
    return packed(model)


def validate_record(record,targets):
    if (not isinstance(record,dict) or set(record)!={'format','targets'}
            or not isinstance(record.get('format'),str) or record['format'] not in (FORMAT,OPTIMIZED_FORMAT)
            or not isinstance(record['targets'],list) or not record['targets']
            or any(not isinstance(name,str) or not name for name in record['targets'])
            or len(set(record['targets']))!=len(record['targets'])):
        raise ValueError('Invalid MOSS packed DiT execution declaration')
    if set(record['targets'])!=set(targets):
        raise ValueError('MOSS packed DiT execution targets must match the loaded ConvRot layers')


def read(metadata):
    if KEY not in metadata:return None
    try:record=json.loads(metadata[KEY])
    except (TypeError,ValueError) as exc:raise ValueError('Invalid MOSS packed DiT execution JSON') from exc
    validate_record(record,record.get('targets',[]) if isinstance(record,dict) else [])
    return record


def validate_load(metadata,dtype):
    record=read(metadata)
    if record is None:return
    from .convrot_training import read_record
    base=read_record(metadata)
    optimized=record['format']==OPTIMIZED_FORMAT
    if optimized and dtype!=torch.bfloat16:raise ValueError('MOSS optimized packed artifact requires BF16 compute')
    if optimized and base is None:raise ValueError('MOSS optimized packed artifact requires its base-function declaration')
    if base is not None and (set(base['targets'])!=set(record['targets']) or base['base_function']!=('convrot_bf16' if optimized else 'dequantized')):
        raise ValueError('MOSS packed artifact execution and base-function declarations differ')


def _validate(model,record):
    packed=_packed(model)
    validate_record(record,packed)
    return packed


def restore(model,metadata):
    record=read(metadata)
    if record is None:return
    packed=_validate(model,record)
    optimized=record['format']==OPTIMIZED_FORMAT
    validate_load(metadata,next(iter(packed.values())).compute_dtype)
    for module in packed.values():module._force_dequant=not optimized
    for handle in getattr(model,'_moss_saved_convrot_activation_hooks',[]):handle.remove()
    model._moss_saved_convrot_activation_hooks=[]
    if optimized:
        from core.models.common.quantized_frozen_training import enable_frozen_training_fused
        if enable_frozen_training_fused(model,label='MOSS saved ConvRot')!=len(packed):
            raise ValueError('MOSS optimized artifact has unsupported packed layers')
        from .convrot_training import _require_bf16
        model._moss_saved_convrot_activation_hooks=[module.register_forward_pre_hook(_require_bf16) for module in packed.values()]
    from .convrot_training import read_record
    model._moss_source_convrot_record=read_record(metadata)
    model._moss_dit_execution=deepcopy(record)


def configure_training(trainer):
    model=trainer.transformer
    packed=_packed(model)
    if not packed:
        model.__dict__.pop('_moss_dit_execution',None)
        model.__dict__.pop('_moss_source_convrot_record',None)
        return
    current=getattr(model,'_moss_dit_execution',None)
    if isinstance(current,dict) and current.get('format')==OPTIMIZED_FORMAT:
        metadata_for(model)
        return
    from .vision_training import active
    if active(trainer) or trainer.train_text_encoder or trainer.train_unet or trainer.config.get('train_adapter') is True or current is not None:
        record=dict(format=FORMAT,targets=sorted(packed))
        source=getattr(model,'_moss_source_convrot_record',None)
        restore(model,{KEY:json.dumps(record)})
        if source is not None and set(source['targets'])==set(packed):model._moss_source_convrot_record=source


def metadata_for(model):
    record=getattr(model,'_moss_dit_execution',None)
    if record is None:return {}
    packed=_validate(model,record)
    optimized=record['format']==OPTIMIZED_FORMAT
    if any(bool(getattr(module,'_force_dequant',False))==optimized for module in packed.values()):
        raise ValueError('MOSS packed DiT execution policy was changed before export')
    result={KEY:json.dumps(record,sort_keys=True)}
    if optimized:
        from .convrot_training import KEY as BASE_KEY,FORMAT as BASE_FORMAT,refiner_execution
        if any(module.compute_dtype!=torch.bfloat16 or module._frozen_training_fused is not True for module in packed.values()):
            raise ValueError('MOSS optimized packed artifact requires frozen BF16 kernel execution')
        report=getattr(model,'_moss_convrot_report',None)
        if report is not None:
            if not refiner_execution(model):raise ValueError('MOSS optimized packed artifact has an invalid training policy')
        elif any(module._frozen_training_cached_backward or module._frozen_training_prefetch_backward for module in packed.values()):
            raise ValueError('MOSS optimized packed artifact has an undeclared backward cache')
        result[BASE_KEY]=json.dumps(dict(format=BASE_FORMAT,base_function='convrot_bf16',targets=sorted(packed)),sort_keys=True)
    return result


def receipt(model):
    record=getattr(model,'_moss_dit_execution',None)
    return dict(policy='convrot_bf16' if record['format']==OPTIMIZED_FORMAT else 'decoded_weight',**deepcopy(record)) if record is not None else dict(policy='native',targets=[])
