"""A separate Qwen Vision source retains decoder ownership and recipe."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import pytest
import torch
from safetensors.torch import load_file,save_file
from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.reference_loading import select_training_vision


def alternate(tmp_path):
    _,_,encoder=fixture(tmp_path)
    original=encoder.cfg.pretrained
    path=tmp_path/'other_qwen'
    shutil.copytree(original,path)
    weights=load_file(str(path/'model.safetensors'))
    for key,value in weights.items():
        if key.startswith('model.visual.'):
            value.add_(.002)
        else:
            value.add_(.4)
    save_file(weights,str(path/'model.safetensors'))
    return encoder,path,weights


def test_distinct_vision_preserves_decoder_tokenizer_recipe_and_rng(tmp_path):
    from PIL import Image
    owner,path,weights=alternate(tmp_path)
    before=deepcopy(owner.decoder.state_dict())
    oldvision=deepcopy(owner.vision.state_dict())
    rng=torch.get_rng_state().clone()
    selected=select_training_vision(owner,str(path))
    assert torch.equal(rng,torch.get_rng_state())
    assert selected.decoder is owner.decoder and selected.tokenizer is owner.tokenizer
    assert selected.cfg is owner.cfg
    assert selected.conditioning_recipe()==owner.conditioning_recipe()
    for key,value in before.items():assert torch.equal(value,selected.decoder.state_dict()[key])
    for key,value in oldvision.items():
        assert torch.equal(value,owner.vision.state_dict()[key])
        assert torch.equal(weights['model.visual.'+key],selected.vision.state_dict()[key])
    assert any(not torch.equal(value,selected.vision.state_dict()[key]) for key,value in oldvision.items())
    with Image.new('RGB',(8,8),'red') as image:
        result=selected.encode(['red fox'],[[image]])
        assert torch.isfinite(result.embeddings).all()
    assert not torch.cuda.is_initialized()


def test_invalid_source_is_atomic_and_keeps_decoder(tmp_path):
    owner,path,_=alternate(tmp_path)
    before=deepcopy(owner.reference_model.state_dict())
    (path/'config.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='Qwen3-VL'):
        select_training_vision(owner,str(path))
    for key,value in before.items():assert torch.equal(value,owner.reference_model.state_dict()[key])


def test_trainable_decoder_cannot_be_promoted_during_training(tmp_path):
    owner,path,_=alternate(tmp_path)
    owner.decoder.requires_grad_(True)
    with pytest.raises(ValueError,match='frozen eval decoder'):
        select_training_vision(owner,str(path))
    assert all(p.requires_grad for p in owner.decoder.parameters())


def test_changed_processor_recipe_refuses_atomically(tmp_path):
    owner,path,_=alternate(tmp_path)
    before=deepcopy(owner.reference_model.state_dict())
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    processor.image_processor.do_rescale=not processor.image_processor.do_rescale
    processor.save_pretrained(path)
    with pytest.raises(ValueError,match='preserve the conditioning recipe'):
        select_training_vision(owner,str(path))
    for key,value in before.items():assert torch.equal(value,owner.reference_model.state_dict()[key])


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_source_request_yaml_edit_roundtrip(tmp_path,method):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from core.models.iris_3b.loader import save_model
    model,cfg,_=fixture(tmp_path)
    base=save_model(model,cfg,tmp_path/'native.safetensors')
    req=TrainingRunCreateRequest(base_model_path=str(base),training_method=method,total_steps=4,
        use_reference_images=True,vision_encoder_path=cfg.text_encoder.pretrained)
    values=req.model_dump();values['_explicit_fields']=sorted(req.model_fields_set)
    generate=getattr(TrainingConfigGenerator, 'generate_'+('full_finetune' if method=='full_finetune' else method)+'_config')
    raw=generate(values,run_name='source',base_model_path=str(base),output_dir=str(tmp_path/'output'))
    process=yaml.safe_load(raw)['config']['process'][0]
    assert process['train']['vision_encoder_path']==cfg.text_encoder.pretrained
    assert _extract_request_params_from_yaml(process,job=method)['vision_encoder_path']==cfg.text_encoder.pretrained
    schema=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']['vision_encoder_path']
    field=TrainingRunCreateRequest.model_fields['vision_encoder_path']
    assert schema['description']==field.description
    assert schema['default']==field.default==TRAINING_DEFAULTS['vision_encoder_path']


from iris_3b_full_vision_training_test import reference_package


@pytest.mark.parametrize('method',['full_finetune','lora','relora','standard','lllite'])
def test_public_shared_source_train_save_and_latest(reference_package,tmp_path,method):
    from core.models.iris_3b.loader import inspect_package,load_reference_components
    from core.models.iris_3b.relora_artifacts import native_base
    if method=='full_finetune':
        from iris_3b_full_vision_training_test import construct,train
        options=dict(denoiser=True,decoder=True)
    elif method=='lora':
        from iris_3b_reference_lora_training_test import construct,train
        options=dict(mode='mixed')
    elif method=='relora':
        from iris_3b_reference_relora_training_test import construct,train
        options=dict(mode='mixed',strategy='full_reset')
    else:
        from iris_3b_reference_control_training_test import construct,train
        options=dict(kind=method,decoder=True)
    root,data=reference_package
    cfg=inspect_package(root)[0]
    source=tmp_path/'other_qwen'
    shutil.copytree(cfg.text_encoder.pretrained,source)
    weights=load_file(str(source/'model.safetensors'))
    for key,value in weights.items():
        value.add_(.002 if key.startswith('model.visual.') else .4)
    save_file(weights,str(source/'model.safetensors'))
    options.update(vision_encoder_path=str(source),gradient_routing_ve=True,cfg_uncond_drop_rate=0.)
    owner=construct(root,tmp_path/'run',**options)
    resumed=None
    try:
        assert owner.iris_3b_encoder._iris_training_vision_source==str(source.resolve())
        for key,value in owner.iris_3b_encoder.vision.state_dict().items():
            assert torch.equal(value,weights['model.visual.'+key])
        with native_base(owner.iris_3b_encoder.decoder) as decoder:before=deepcopy(decoder.state_dict())
        if method=='relora':
            with pytest.raises(KeyboardInterrupt):train(owner,data,4,stop_after=2)
        else:train(owner,data,2)
        resumed=construct(root,tmp_path/'run',resume='latest',**options)
        train(resumed,data,4)
        with native_base(resumed.iris_3b_encoder.decoder) as decoder:
            for key,value in before.items():assert torch.equal(value,decoder.state_dict()[key])
        assert (resumed.output_dir/'run_step_000004.safetensors').is_file()
        if method=='full_finetune':
            loaded=load_reference_components(resumed.output_dir/'run_step_000004.safetensors',dtype=torch.float32)
            for key,value in resumed.iris_3b_encoder.vision.state_dict().items():
                assert torch.equal(value,loaded['text_encoder'].vision.state_dict()[key])
    finally:
        if resumed is not None:resumed.cleanup()
        owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','relora','standard','lllite'])
def test_frozen_source_receipt_detects_changed_vision(reference_package,tmp_path,method):
    from core.models.iris_3b.reference_resume import capture,validate,STATE_KEY
    from core.models.iris_3b.loader import inspect_package
    if method=='lora':
        from iris_3b_reference_lora_training_test import construct
        options=dict(mode='mixed')
    elif method=='relora':
        from iris_3b_reference_relora_training_test import construct
        options=dict(mode='mixed',strategy='full_reset')
    else:
        from iris_3b_reference_control_training_test import construct
        options=dict(kind=method,decoder=True)
    root,_=reference_package
    source=inspect_package(root)[0].text_encoder.pretrained
    owner=construct(root,tmp_path/'run',vision_encoder_path=source,**options)
    try:
        saved=capture(owner)
        with torch.no_grad():next(owner.iris_3b_encoder.vision.parameters()).add_(.002)
        with pytest.raises(ValueError,match='ownership changed on resume'):
            validate(owner,{STATE_KEY:saved})
    finally:owner.cleanup()


def test_runtime_source_change_refuses_before_updates(reference_package,tmp_path):
    from core.models.iris_3b.loader import inspect_package
    from iris_3b_full_vision_training_test import construct,train
    root,data=reference_package
    source=inspect_package(root)[0].text_encoder.pretrained
    other=tmp_path/'other_source';shutil.copytree(source,other)
    owner=construct(root,tmp_path/'run',denoiser=True,decoder=True,vision_encoder_path=source)
    before=deepcopy(owner.iris_3b_encoder.reference_model.state_dict())
    try:
        with pytest.raises(ValueError,match='not selected during model preparation'):
            train(owner,data,2,vision_encoder_path=str(other))
        for key,value in before.items():assert torch.equal(value,owner.iris_3b_encoder.reference_model.state_dict()[key])
    finally:owner.cleanup()


def test_preserve_checkpoint_vision_validates_source_without_weight_reload(tmp_path,monkeypatch):
    owner,path,_=alternate(tmp_path)
    with torch.no_grad():
        for value in owner.vision.parameters():value.add_(.007)
    before=deepcopy(owner.vision.state_dict())
    monkeypatch.setattr('core.models.iris_3b.reference_source.load_vision',
        lambda *a,**kw:pytest.fail('Resume reloaded source Vision weights'))
    selected=select_training_vision(owner,str(path),preserve_vision_weights=True)
    assert selected.vision is owner.vision and selected.decoder is owner.decoder
    assert selected.tokenizer is owner.tokenizer and selected.cfg is owner.cfg
    for name,value in before.items():assert torch.equal(value,selected.vision.state_dict()[name])
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    processor.image_processor.do_rescale=not processor.image_processor.do_rescale
    processor.save_pretrained(path)
    with pytest.raises(ValueError,match='preserve the conditioning recipe'):
        select_training_vision(owner,str(path),preserve_vision_weights=True)
    for name,value in before.items():assert torch.equal(value,owner.vision.state_dict()[name])


def test_dense_vision_resume_refuses_missing_bundle_before_component_load(tmp_path,monkeypatch):
    from core.models.iris_3b.loader import save_model,load_reference_training_components
    model,cfg,_=fixture(tmp_path)
    base=save_model(model,cfg,tmp_path/'native.safetensors')
    monkeypatch.setattr('core.models.iris_3b.loader.load_reference_components',
        lambda *a,**kw:pytest.fail('Incomplete Vision resume reached component loading'))
    with pytest.raises(ValueError,match='complete Vision checkpoint'):
        load_reference_training_components(base,preserve_checkpoint_vision=True)
