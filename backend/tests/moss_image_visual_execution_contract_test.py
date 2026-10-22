"""Reject decoded visual/optimized DiT conflicts before installing branches."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import convrot_training as policy,vision_adapters as visual
from moss_image_convrot_training_test import model


def entry(*,optimized=False,vision=False,targets=None,**options):
    metadata={}
    if optimized:metadata[policy.KEY]=json.dumps(dict(format=policy.FORMAT,base_function='convrot_bf16',targets=['layers.0.q']))
    if vision:metadata.update(moss_lora_layout='paths-v2',**{visual.KEY:json.dumps(dict(format=visual.FORMAT,language=False,
        targets=['text_encoder.visual.proj'],execution_targets=targets or ['layers.0.q']))})
    return SimpleNamespace(metadata=metadata,strength=1.,apply_to_unet=True,apply_to_text_encoder=True,**options)


@pytest.mark.parametrize('combined',[False,True])
@pytest.mark.parametrize('text_only',[False,True])
def test_visual_decoded_and_optimized_conflict_refuses_before_install(combined,text_only):
    base=model();before=deepcopy(base.state_dict());pointers={name:value.data_ptr() for name,value in base.named_buffers()}
    files=[entry(optimized=True,vision=True)] if combined else [entry(optimized=True),entry(vision=True)]
    if text_only:files[-1].apply_to_unet=False
    with pytest.raises(ValueError,match='conflicting ConvRot base functions'):policy.validate_generation(files,base)
    assert all(torch.equal(value,base.state_dict()[key]) for key,value in before.items())
    assert pointers=={name:value.data_ptr() for name,value in base.named_buffers()}


@pytest.mark.parametrize('kind',['text_targets','zero_strength','disabled','decoded'])
def test_nonconflicting_visual_execution_remains_accepted(kind):
    base=model();first=entry(optimized=True);second=entry(vision=True)
    if kind=='text_targets':second=entry(vision=True,targets=['text_encoder.language_model.layers.0.q'])
    if kind=='zero_strength':second.strength=0.
    if kind=='disabled':second.apply_to_unet=second.apply_to_text_encoder=False
    if kind=='decoded':
        data=json.loads(first.metadata[policy.KEY]);data['base_function']='dequantized';first.metadata[policy.KEY]=json.dumps(data)
    policy.validate_generation([first,second],base)
