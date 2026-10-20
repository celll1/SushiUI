"""Owned SigLIP2 references share native dataset/cache ownership."""
from pathlib import Path
import torch
from api.param_defaults import MOSS_IMAGE_OPTIONS,TRAINING_DEFAULTS as D
from core.models.common.vision_processor_artifact import describe
from .external_artifact import current,inspect_source
from .external_generation import receipt as generation_receipt
from .external_vision import encode_reference_prompts

from .reference_contract import EXTERNAL_FORMAT as FORMAT,POLICY


def source(config):
    selected=config.get('_moss_external_reference_source')
    if selected and inspect_source(selected) is not None:return str(selected)
    if config.get('vision_encoder_path'):return str(config['vision_encoder_path'])
    candidates=[config.get('_moss_external_reference_source'),config.get('resume_from_checkpoint'),
        config.get('moss_adapter_initialization_path'),config.get('controlnet_pretrained_path'),
        config.get('base_model_path') or config.get('model_path')]
    for path in candidates:
        if path and (Path(path).is_file() or Path(path).is_dir()) and inspect_source(path) is not None:return str(path)
    return None


def processor(trainer):
    vision=current(trainer)
    if vision is None:return None
    from .external_training import active
    mutable=active(trainer)
    if mutable and getattr(trainer,'_moss_external_training_prepared',False):
        owner=getattr(trainer,'moss_external_parameters',None)
        if (owner is None or trainer.vision_encoder is not vision
                or {id(parameter) for parameter in owner.parameters()}!={id(parameter) for parameter in vision.parameters()}
                or any(not parameter.requires_grad or parameter.dtype!=torch.float32 for parameter in vision.parameters())):
            raise ValueError('MOSS mutable VE ownership changed during training')
    if not mutable and (any(parameter.requires_grad for parameter in vision.parameters()) or any(module.training for module in vision.model.modules())):
        raise ValueError('MOSS inherited reference VE must remain frozen and in evaluation mode')
    record=vision._moss_external_record
    if describe(vision.processor,vision.model.config.patch_size)['sha256']!=record['processor_sha256']:
        raise ValueError('MOSS external reference processor changed during training')
    versions=tuple((name,id(parameter),parameter._version,parameter.dtype) for name,parameter in vision.named_parameters())
    previous=getattr(trainer,'_moss_external_reference_binding',None)
    if not mutable and previous is not None and previous[0] is vision and previous[1]!=versions:
        raise ValueError('MOSS frozen external reference weights changed during training')
    trainer._moss_external_reference_binding=(vision,versions)
    path=getattr(trainer,'_moss_external_source',None)
    if not path:raise ValueError('MOSS external reference asset has no source identity')
    receipt=generation_receipt(vision,target_dim=trainer.transformer.config.text_dim,path=path)
    return vision.processor,receipt


def encode(trainer,prompts,references,*,requires_grad=False,drop_mask=None,reconstruction_mask=None):
    processor(trainer)
    vision=current(trainer);device=next(trainer.text_encoder.parameters()).device
    original=vision.device
    from .external_training import active
    mutable=active(trainer)
    if mutable and any(parameter.device!=device for parameter in vision.parameters()):trainer._ve_set_device(device)
    try:
        vision.to(device)
        result=encode_reference_prompts(trainer.text_encoder,trainer.tokenizer,prompts,references,vision,
            device=device,max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),
            train_text_encoder=requires_grad and trainer.train_text_encoder,
            train_vision_encoder=requires_grad and mutable,gradient_routing=trainer.config.get('gradient_routing_ve',D['gradient_routing_ve']),
            drop_mask=drop_mask,reconstruction_mask=reconstruction_mask)
        if requires_grad and mutable and not result[0].requires_grad:result[0].requires_grad_(True)
        return result
    finally:
        if not mutable or not requires_grad:vision.to(original)
