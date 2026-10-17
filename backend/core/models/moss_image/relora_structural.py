"""Structural ReLoRA weights train continuously outside Linear merge cycles."""
import torch
from core.adapters.full_module import FullModulePayload


def split_layers(layers):
    linear={};payloads={}
    for name,layer in layers.items():
        if isinstance(layer,FullModulePayload):
            if name not in {'rewiring_modules','moss_unet_gates'}:
                raise ValueError('Unknown MOSS ReLoRA structural payload')
            if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in layer.branch_tensors().values()):
                raise ValueError('MOSS ReLoRA structural payload requires finite FP32 tensors')
            payloads[name]=layer
        else:linear[name]=layer
    return linear,payloads


def recipe(trainer):
    if not hasattr(trainer,'relora_merge_every'):return None
    _,payloads=split_layers(getattr(trainer,'lora_layers',{}))
    if not payloads:return None
    from .text_adapters import ownership
    return dict(format='structural-relora-v1',base_sha256=trainer._moss_relora_base_digest,
        topology=trainer.transformer._residual_unet_spec,scope=ownership(trainer),
        conditioner=getattr(trainer,'_moss_external_conditioner_cache_recipe',None) or getattr(trainer,'_moss_frozen_text_recipe',None),
        payloads={name:{key:list(value.shape) for key,value in layer.branch_tensors().items()} for name,layer in payloads.items()},
        optimizer_policy='preserve-structural-state')


def prepare_restore(trainer,payloads,metadata,tensors):
    from core.rewiring.training_adapters import validate_hybrid_payload_resume
    record=validate_hybrid_payload_resume(trainer,trainer.lora_layers,metadata,tensors)
    prepared=[]
    for name,layer in payloads.items():
        for key,target in layer.branch_tensors().items():
            saved=tensors[name+'.'+key]
            if saved.dtype!=torch.float32 or saved.shape!=target.shape or not torch.isfinite(saved).all():
                raise ValueError('Invalid MOSS ReLoRA structural resume tensor')
            prepared.append((target,saved))
    return prepared,record
