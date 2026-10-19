"""Frozen inherited Qwen branches remain part of the self-contained adapter."""
import hashlib
import json
import torch
from .control_text import PREFIX,payload_digest

UPDATE='moss_text_update'
PAYLOAD='moss_text_payload_sha256'


def mode(metadata):
    value=metadata.get(UPDATE,'trainable')
    if value not in ('trainable','frozen'):
        raise ValueError('Invalid MOSS text adapter update mode')
    if UPDATE in metadata and metadata.get('moss_lora_layout')!='paths-v2':
        raise ValueError('MOSS text update mode requires Qwen adapter targets')
    if value!='frozen' and PAYLOAD in metadata:
        raise ValueError('Trainable MOSS text adapter cannot declare a frozen payload')
    return value


def validate(tensors,metadata):
    if mode(metadata)!='frozen':return
    text={key:value for key,value in tensors.items() if key.startswith(PREFIX)}
    if (not text or any(not value.is_floating_point() or not torch.isfinite(value).all() for value in text.values())
            or metadata.get(PAYLOAD)!=payload_digest(text,metadata)):
        raise ValueError('MOSS frozen text adapter payload identity differs')


def prepare(trainer,metadata,*,initializing):
    saved=mode(metadata)
    present=metadata.get('moss_lora_layout')=='paths-v2'
    selected=bool(trainer.train_text_encoder)
    frozen=present and not selected and (initializing or saved=='frozen')
    if (selected and not present or present and not selected and not frozen
            or not initializing and present and (saved=='trainable')!=selected):
        raise ValueError('MOSS continuation requires the same Qwen adapter ownership')
    if frozen and hasattr(trainer,'relora_merge_every'):
        raise ValueError('MOSS frozen Qwen inheritance currently requires ordinary LoRA training')
    trainer._moss_lora_frozen_text=frozen
    return present


def install(trainer):
    if not getattr(trainer,'_moss_lora_frozen_text',False):return
    from .text_adapters import install_training
    install_training(trainer.adapter,trainer.lora_layers)
    trainer.text_encoder.requires_grad_(False).eval()


def metadata(adapter,layers,values):
    if not getattr(adapter.trainer,'_moss_lora_frozen_text',False):return values
    text=adapter.export_state_dict({name:layer for name,layer in layers.items() if name.startswith(PREFIX)})
    return dict(values,**{UPDATE:'frozen',PAYLOAD:payload_digest(text,{**adapter.adapter_spec.metadata(),**values})})


def bind(trainer):
    if not getattr(trainer,'_moss_lora_frozen_text',False):return
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    adapter=trainer.adapter
    values=adapter.checkpoint_metadata(trainer.lora_layers,0,0)
    recipe=dict(format='lora-qwen-frozen-v1',payload_sha256=values[PAYLOAD],
        base_sha256=values['moss_text_base_sha256'],scope=json.loads(values['moss_text_scope']),
        max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),
        weight_dtype=str(trainer.weight_dtype),training_dtype=str(trainer.training_dtype),
        lora_dtype=str(trainer.lora_dtype),mixed_precision=trainer.mixed_precision)
    trainer._moss_frozen_text_recipe=recipe
    trainer._text_conditioner_cache_signature='moss-lora-frozen-text:'+hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
