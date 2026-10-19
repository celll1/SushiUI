"""Full checkpoints retain decoded execution through frozen packed components."""
import json
from copy import deepcopy
from core.models.common.convrot_int8_linear import ConvRotInt8Linear

KEY='moss_dit_execution'
FORMAT='convrot-decoded-weight-v1'


def _packed(model):
    return {name:module for name,module in model.named_modules() if isinstance(module,ConvRotInt8Linear)}


def validate_record(record,targets):
    if (not isinstance(record,dict) or set(record)!={'format','targets'} or record['format']!=FORMAT
        or not isinstance(record['targets'],list) or not record['targets']
        or any(not isinstance(name,str) or not name for name in record['targets'])
        or len(set(record['targets']))!=len(record['targets'])):
        raise ValueError('Invalid MOSS packed DiT execution declaration')
    if set(record['targets'])!=set(targets):
        raise ValueError('MOSS packed DiT execution targets must match the loaded ConvRot layers')


def _validate(model,record):
    packed=_packed(model)
    validate_record(record,packed)
    return packed


def restore(model,metadata):
    if KEY not in metadata:return
    try:record=json.loads(metadata[KEY])
    except (TypeError,ValueError) as exc:raise ValueError('Invalid MOSS packed DiT execution JSON') from exc
    packed=_validate(model,record)
    for module in packed.values():module._force_dequant=True
    model._moss_dit_execution=deepcopy(record)


def configure_training(trainer):
    model=trainer.transformer
    packed=_packed(model)
    if not packed:
        if hasattr(model,'_moss_dit_execution'):del model._moss_dit_execution
        return
    from .vision_training import active
    if active(trainer) or trainer.train_text_encoder or trainer.train_unet or trainer.config.get('train_adapter') is True or getattr(model,'_moss_dit_execution',None) is not None:
        record=dict(format=FORMAT,targets=sorted(packed))
        restore(model,{KEY:json.dumps(record)})


def metadata_for(model):
    record=getattr(model,'_moss_dit_execution',None)
    if record is None:return {}
    packed=_validate(model,record)
    if not all(getattr(module,'_force_dequant',False) for module in packed.values()):
        raise ValueError('MOSS packed DiT execution policy was changed before export')
    return {KEY:json.dumps(record,sort_keys=True)}


def receipt(model):
    record=getattr(model,'_moss_dit_execution',None)
    return dict(policy='decoded_weight',**deepcopy(record)) if record is not None else dict(policy='native',targets=[])
