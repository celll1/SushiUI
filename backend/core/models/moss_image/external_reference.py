"""Frozen owned SigLIP2 references share native dataset/cache ownership."""
from pathlib import Path
import torch
from api.param_defaults import MOSS_IMAGE_OPTIONS
from core.models.common.vision_processor_artifact import describe
from .external_artifact import current,inspect_source
from .external_generation import receipt as generation_receipt
from .external_vision import encode_reference_prompts

from .reference_contract import EXTERNAL_FORMAT as FORMAT,POLICY


def source(config):
    candidates=[config.get('_moss_external_reference_source'),config.get('resume_from_checkpoint'),
        config.get('moss_adapter_initialization_path'),config.get('controlnet_pretrained_path'),
        config.get('base_model_path') or config.get('model_path')]
    for path in candidates:
        if path and (Path(path).is_file() or Path(path).is_dir()) and inspect_source(path) is not None:return str(path)
    return None


def processor(trainer):
    vision=current(trainer)
    if vision is None:return None
    if any(parameter.requires_grad for parameter in vision.parameters()) or any(module.training for module in vision.model.modules()):
        raise ValueError('MOSS inherited reference VE must remain frozen and in evaluation mode')
    record=vision._moss_external_record
    if describe(vision.processor,vision.model.config.patch_size)['sha256']!=record['processor_sha256']:
        raise ValueError('MOSS external reference processor changed during training')
    versions=tuple((name,id(parameter),parameter._version,parameter.dtype) for name,parameter in vision.named_parameters())
    previous=getattr(trainer,'_moss_external_reference_binding',None)
    if previous is not None and previous[0] is vision and previous[1]!=versions:
        raise ValueError('MOSS frozen external reference weights changed during training')
    trainer._moss_external_reference_binding=(vision,versions)
    path=getattr(trainer,'_moss_external_source',None)
    if not path:raise ValueError('MOSS external reference asset has no source identity')
    receipt=generation_receipt(vision,target_dim=trainer.transformer.config.text_dim,path=path)
    return vision.processor,receipt


def encode(trainer,prompts,references,*,requires_grad=False,drop_mask=None):
    processor(trainer)
    vision=current(trainer);device=next(trainer.text_encoder.parameters()).device
    original=vision.device
    try:
        vision.to(device)
        return encode_reference_prompts(trainer.text_encoder,trainer.tokenizer,prompts,references,vision,
            device=device,max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),
            train_text_encoder=requires_grad,drop_mask=drop_mask)
    finally:vision.to(original)
