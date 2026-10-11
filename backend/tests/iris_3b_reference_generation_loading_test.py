"""Public generation bundle selection and atomic multimodal TE overrides."""
from copy import deepcopy
from shutil import copytree
from pathlib import Path

import pytest
import torch
from PIL import Image

from iris_3b_reference_artifacts_test import fixture, optimizer, update
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_encoder_override_test import owner
from iris_3b_generation_test import request
from core.models.iris_3b.loader import load_components, save_model
from core.models.iris_3b.training_references import reference_capable
from api.generation_overrides import plan_overrides, apply_overrides
from api.error_handlers import ValidationError


def bundle(tmp_path, sharded=False):
    model,cfg,encoder=fixture(tmp_path)
    update(model,cfg,encoder,optimizer(encoder))
    encoder.reference_model.eval().requires_grad_(False)
    path=save_model(model,cfg,tmp_path/'learned.safetensors',reference_encoder=encoder,
        max_shard_bytes=100000 if sharded else None)
    return model,cfg,encoder,path


@pytest.mark.parametrize('sharded',[False,True])
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint'])
def test_public_generation_keeps_trained_decoder_and_vision(tmp_path,sharded,operation):
    model,cfg,encoder,path=bundle(tmp_path,sharded)
    actual=owner();actual.iris_3b_components=load_components(path,dtype=torch.float32)
    expected=owner();expected.iris_3b_components=dict(transformer=model,config=cfg,text_encoder=encoder)
    loaded=actual.iris_3b_components['text_encoder']
    assert reference_capable(loaded)
    assert loaded.reference_model.training is False
    assert all(not p.requires_grad for p in loaded.reference_model.parameters())
    for original,target in [(encoder.decoder,loaded.decoder),(encoder.vision,loaded.vision)]:
        for key,value in original.state_dict().items():assert torch.equal(value,target.state_dict()[key])
    params=request()|dict(steps=2,cfg_scale=3.)
    images=[] if operation=='txt2img' else [Image.new('RGB',(8,12),'red')]
    if operation=='inpaint':images.append(Image.new('L',(8,12),128))
    method='_generate_'+operation+'_iris_3b'
    result=getattr(actual,method)(params,*images)
    oracle=getattr(expected,method)(params,*images)
    assert result[0].tobytes()==oracle[0].tobytes()
    assert result[1:]==oracle[1:]
    assert next(loaded.vision.parameters()).device.type=='cpu'
    assert next(loaded.decoder.parameters()).device.type=='cpu'
    assert not torch.cuda.is_initialized()


def test_compatible_text_override_preserves_learned_vision_and_restores_bundle(tmp_path):
    _,_,encoder,path=bundle(tmp_path)
    instance=owner();instance.iris_3b_components=load_components(path,dtype=torch.float32)
    before=instance.iris_3b_components['text_encoder']
    source=Path(encoder.cfg.pretrained)
    alternate=tmp_path/'alternate';copytree(source,alternate)
    from transformers import Qwen3VLForConditionalGeneration
    candidate=Qwen3VLForConditionalGeneration.from_pretrained(alternate,local_files_only=True)
    with torch.no_grad():candidate.model.language_model.embed_tokens.weight.add_(.2)
    candidate.save_pretrained(alternate)
    expected_decoder=deepcopy(candidate.model.language_model.state_dict())
    apply_overrides(instance,plan_overrides(instance,None,str(alternate)))
    replacement=instance.iris_3b_components['text_encoder']
    assert replacement is not before and reference_capable(replacement)
    assert replacement.conditioning_recipe()==before.conditioning_recipe()
    for key,value in before.vision.state_dict().items():assert torch.equal(value,replacement.vision.state_dict()[key])
    for key,value in expected_decoder.items():assert torch.equal(value,replacement.decoder.state_dict()[key])
    assert replacement.reference_model.training is False
    assert all(not p.requires_grad for p in replacement.reference_model.parameters())
    image=instance._generate_txt2img_iris_3b(request()|{'text_encoder_path':str(alternate)})[0]
    assert image.size==(8,12)
    apply_overrides(instance,plan_overrides(instance,None,None))
    assert instance.iris_3b_components['text_encoder'] is before
    assert instance.iris_3b_components['reference_recipe']==before.conditioning_recipe()


def test_incompatible_reference_processor_override_is_atomic(tmp_path):
    _,_,encoder,path=bundle(tmp_path)
    instance=owner();instance.iris_3b_components=load_components(path,dtype=torch.float32)
    before=dict(instance.iris_3b_components);config=before['config'].text_encoder
    alternate=tmp_path/'alternate';copytree(Path(encoder.cfg.pretrained),alternate)
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(alternate,local_files_only=True)
    processor.image_processor.image_mean=[.1,.2,.3]
    processor.save_pretrained(alternate)
    with pytest.raises(ValidationError,match='could not be loaded'):
        apply_overrides(instance,plan_overrides(instance,None,str(alternate)))
    assert all(instance.iris_3b_components[key] is value for key,value in before.items())
    assert before['config'].text_encoder is config
    assert instance._original_te==[] and instance._override_te_path is None
