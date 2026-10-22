"""Packed fixed Qwen generation must retain serialized floating adapter factors."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.text_adapters import component as text_component
from core.models.moss_image.topology_adapter import load_session
from core.models.moss_image.conditioning import encode_prompts
from moss_image_decoder_rebind_test import source
from moss_image_text_training_test import pack_text
from moss_image_adapter_initialization_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_lora_frozen_text_test import encoded


@pytest.mark.parametrize('method',['lora','relora'])
def test_packed_fixed_qwen_generation_matches_frozen_training_and_releases(tmp_path,method):
    model,_=source(tmp_path);pack_text(tmp_path)
    old=owner(model,tmp_path/'old',text=True)
    train(old,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    seed=next(old.output_dir.glob('*step_000001.safetensors'))
    fresh=owner(model,tmp_path/'new',path=seed,method=method)
    before=deepcopy(fresh.text_encoder.state_dict());expected=encoded(fresh)
    assert any(value.dtype==torch.int8 for value in before.values())
    train(fresh,dataset(tmp_path),total_steps=3)
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
    saved=next(fresh.output_dir.glob('*step_000003.safetensors'))
    parts=load_components(model,torch_dtype=torch.float32)
    model_before=deepcopy(parts['transformer'].state_dict());text_before=deepcopy(parts['text_encoder'].state_dict())
    session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        actual=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=12)[0]
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    finally:session.release()
    assert all(torch.equal(value,parts['text_encoder'].state_dict()[key]) for key,value in text_before.items())
    assert all(torch.equal(value,parts['transformer'].state_dict()[key]) for key,value in model_before.items())
