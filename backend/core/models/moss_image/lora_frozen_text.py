"""Frozen inherited Qwen branches remain part of the self-contained adapter."""
import hashlib
import json
import torch
from .control_text import PREFIX,payload_digest

UPDATE='moss_text_update'
PAYLOAD='moss_text_payload_sha256'
RANK='moss_text_rank'
ALPHA='moss_text_alpha'


def mode(metadata):
    value=metadata.get(UPDATE,'trainable')
    if value not in ('trainable','frozen'):
        raise ValueError('Invalid MOSS text adapter update mode')
    if UPDATE in metadata and metadata.get('moss_lora_layout')!='paths-v2':
        raise ValueError('MOSS text update mode requires Qwen adapter targets')
    if value=='frozen':
        identity=metadata.get(PAYLOAD)
        if not isinstance(identity,str) or len(identity)!=64 or any(char not in '0123456789abcdef' for char in identity):
            raise ValueError('Invalid MOSS frozen text payload identity')
    if (RANK in metadata or ALPHA in metadata) and value!='frozen':
        raise ValueError('Independent MOSS text rank requires frozen Qwen ownership')
    if value!='frozen' and PAYLOAD in metadata:
        raise ValueError('Trainable MOSS text adapter cannot declare a frozen payload')
    return value


def rank_alpha(metadata):
    import math
    if (RANK in metadata)!=(ALPHA in metadata):raise ValueError('MOSS frozen text rank/alpha must be paired')
    try:
        rank=int(metadata.get(RANK,metadata['lora_rank']))
        alpha=float(metadata.get(ALPHA,metadata['lora_alpha']))
        if rank<1 or rank>int(metadata['lora_rank']) or not math.isfinite(alpha) or alpha<0:raise ValueError()
    except (KeyError,TypeError,ValueError,OverflowError) as exc:
        raise ValueError('Invalid MOSS frozen text rank/alpha') from exc
    return rank,alpha


def digest(tensors,metadata):
    rank_alpha(metadata)
    # Preserve the spelling used by legacy frozen ordinary-LoRA checkpoints.
    values=dict(metadata,lora_rank=metadata.get(RANK,metadata['lora_rank']),
        lora_alpha=metadata.get(ALPHA,metadata['lora_alpha']))
    return payload_digest(tensors,values)


def validate(tensors,metadata):
    if mode(metadata)!='frozen':return
    text={key:value for key,value in tensors.items() if key.startswith(PREFIX)}
    if (not text or any(not value.is_floating_point() or not torch.isfinite(value).all() for value in text.values())
            or metadata.get(PAYLOAD)!=digest(text,metadata)):
        raise ValueError('MOSS frozen text adapter payload identity differs')


def prepare(trainer,metadata,*,initializing):
    saved=mode(metadata)
    present=metadata.get('moss_lora_layout')=='paths-v2'
    from .vision_training import active as visual_active
    from .vision_adapters import read as read_visual
    visual_record=read_visual(metadata)
    selected=bool(trainer.train_text_encoder or visual_active(trainer))
    if visual_record is not None and selected and (not visual_active(trainer) or bool(trainer.train_text_encoder)!=visual_record['language']):
        raise ValueError('MOSS visual initialization must preserve the complete Qwen adapter ownership')
    frozen=present and not selected and (initializing or saved=='frozen')
    if (selected and not present or present and not selected and not frozen
            or not initializing and present and (saved=='trainable')!=selected):
        raise ValueError('MOSS continuation requires the same Qwen adapter ownership')
    trainer._moss_lora_frozen_text=frozen
    trainer._moss_frozen_visual_record=visual_record if frozen else None
    if frozen:
        trainer._moss_frozen_text_rank,trainer._moss_frozen_text_alpha=rank_alpha(metadata)
        trainer._moss_frozen_text_alpha_spelling=metadata.get(ALPHA,metadata['lora_alpha'])
        from .relora_materialization import read_record
        material=read_record(metadata)
        trainer._moss_frozen_text_materialized=bool(material and any(name.startswith('text_encoder.') for name in material['targets']))
        if visual_record is not None:
            trainer._moss_visual_record=None
            from .vision_adapters import configure_frozen
            configure_frozen(trainer,visual_record)
        if saved=='frozen':bind_metadata(trainer,metadata)
    return present


def install(trainer):
    if not getattr(trainer,'_moss_lora_frozen_text',False):return
    from .text_adapters import install_training
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    adapter=MossImageLoRAAdapter(trainer,trainer._moss_frozen_text_rank,trainer._moss_frozen_text_alpha,trainer.lora_dtype)
    trainer._moss_frozen_text_adapter=adapter
    before=set(trainer.lora_layers)
    install_training(adapter,trainer.lora_layers)
    for name in trainer.lora_layers:
        if name in before:continue
        trainer.lora_layers[name]._moss_frozen_qwen=True
        trainer.adapter.lora_components[name]=adapter.lora_components[name]
    trainer.text_encoder.requires_grad_(False).eval()
    if getattr(trainer,'_moss_frozen_visual_record',None):
        from core.models.moss_image.full_text import configure_packed_language
        configure_packed_language(trainer.text_encoder)


def split(layers):
    frozen={name:layer for name,layer in layers.items() if getattr(layer,'_moss_frozen_qwen',False)}
    return {name:layer for name,layer in layers.items() if name not in frozen},frozen


def export(adapter,layers):
    from core.training.adapters.base_adapter import BaseLoRAAdapter
    _,frozen=split(layers)
    if not frozen:return {}
    text_adapter=adapter.trainer._moss_frozen_text_adapter
    return BaseLoRAAdapter.export_state_dict(text_adapter,frozen)


def metadata(adapter,layers,values):
    if not getattr(adapter.trainer,'_moss_lora_frozen_text',False):return values
    text=export(adapter,layers)
    trainer=adapter.trainer
    values=dict(values,**{UPDATE:'frozen',RANK:str(trainer._moss_frozen_text_rank),ALPHA:trainer._moss_frozen_text_alpha_spelling})
    return dict(values,**{PAYLOAD:digest(text,{**adapter.adapter_spec.metadata(),**values})})


def bind(trainer):
    if not getattr(trainer,'_moss_lora_frozen_text',False):return
    bind_metadata(trainer,trainer.adapter.checkpoint_metadata(trainer.lora_layers,0,0))


def bind_metadata(trainer,values):
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    recipe=dict(format='lora-qwen-frozen-v1',payload_sha256=values[PAYLOAD],
        base_sha256=values['moss_text_base_sha256'],scope=json.loads(values['moss_text_scope']),
        max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),
        weight_dtype=str(trainer.weight_dtype),training_dtype=str(trainer.training_dtype),
        lora_dtype=str(trainer.lora_dtype),mixed_precision=trainer.mixed_precision)
    trainer._moss_frozen_text_recipe=recipe
    trainer._text_conditioner_cache_signature='moss-lora-frozen-text:'+hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()


def prepare_restore(trainer,tensors,metadata):
    selected=bool(getattr(trainer,'_moss_lora_frozen_text',False))
    if (mode(metadata)=='frozen')!=selected:raise ValueError('MOSS continuation requires the same Qwen adapter ownership')
    if not selected:return [],set()
    validate(tensors,metadata)
    expected=export(trainer.adapter,trainer.lora_layers)
    actual={key:value for key,value in tensors.items() if key.startswith(PREFIX)}
    if set(actual)!=set(expected):raise ValueError('MOSS frozen Qwen resume target ownership differs')
    prepared=[]
    _,layers=split(trainer.lora_layers)
    for name,layer in layers.items():
        for key,target in layer.branch_tensors().items():
            saved=actual[name+'.'+key]
            if saved.dtype!=target.dtype or saved.shape!=target.shape or not torch.isfinite(saved).all():
                raise ValueError('MOSS frozen Qwen resume shape/dtype/value differs')
            prepared.append((target,saved.to(target)))
        if name+'.alpha' in expected and not torch.equal(actual[name+'.alpha'],expected[name+'.alpha']):
            raise ValueError('MOSS frozen Qwen resume alpha differs')
    return prepared,set(expected)


def initialize_trainable(trainer,tensors,metadata):
    if not trainer.train_text_encoder or mode(metadata)!='frozen':return tensors
    rank,alpha=rank_alpha(metadata)
    target_rank=trainer.lora_rank;target_alpha=float(trainer.lora_alpha)
    if rank==target_rank and alpha==target_alpha:return tensors
    if not trainer.adapter.adapter_spec.is_ordinary_lora or rank>target_rank or target_alpha<=0:
        raise ValueError('MOSS re-enabled Qwen requires ordinary LoRA with sufficient rank and positive alpha')
    result=dict(tensors)
    for name in trainer.lora_layers:
        if not name.startswith(PREFIX):continue
        down=tensors[name+'.lora_down.weight'];up=tensors[name+'.lora_up.weight']
        saved_alpha=tensors[name+'.alpha']
        if (down.ndim!=2 or up.ndim!=2 or down.shape[0]!=rank or up.shape[1]!=rank
                or saved_alpha.numel()!=1 or float(saved_alpha)!=alpha):
            raise ValueError('MOSS re-enabled Qwen source rank/alpha differs')
        padded_down=trainer.lora_layers[name].branch_tensors()['lora_down.weight'].detach().to(down).clone()
        padded_down[:rank]=down
        padded_up=up.new_zeros(up.shape[0],target_rank);padded_up[:,:rank]=up*((alpha/rank)/(target_alpha/target_rank))
        result[name+'.lora_down.weight']=padded_down
        result[name+'.lora_up.weight']=padded_up
        result[name+'.alpha']=saved_alpha.new_tensor(target_alpha)
    return result
