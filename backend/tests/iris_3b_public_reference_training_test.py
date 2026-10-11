"""Full reference admission through public config/runner without boundary substitutes."""
import pytest
import yaml
from pathlib import Path
from iris_3b_full_vision_training_test import reference_package, cpu_threads
from api.routes import TrainingRunCreateRequest
from core.models.iris_3b.training_contract import validate_training_components
from core.training.train_runner import _assert_training_scope_is_nonempty, _apply_reference_training_contract, _prepare_training_process_config
from core.training.training_config import TrainingConfigGenerator


@pytest.mark.parametrize('vision,decoder,denoiser', [(True,False,False),(True,True,False),(True,True,True),(False,False,True)])
def test_public_request_yaml_and_runner_accept_real_reference_scopes(reference_package,tmp_path,vision,decoder,denoiser):
    root,_=reference_package
    request=TrainingRunCreateRequest(base_model_path=root,training_method='full_finetune',
        use_reference_images=True,train_vision_encoder=vision,train_text_encoder=decoder,train_unet=denoiser,
        iris_reference_max_tokens=8,total_steps=2)
    document=yaml.safe_load(TrainingConfigGenerator.generate_full_finetune_config(request.model_dump(),
        run_name='public',base_model_path=root,output_dir=str(tmp_path/'run')))
    config=document['config']['process'][0]['train']
    assert config['use_reference_images'] and config['train_vision_encoder']==vision
    _assert_training_scope_is_nonempty('full_finetune',config,architecture='iris_3b')
    _apply_reference_training_contract(root,config,method='full_finetune')
    assert config['iris_reference_max_tokens']==8
    process,train,network,method=_prepare_training_process_config(document,root)
    assert method=='full_finetune'
    assert train is config and process['train'] is train
    assert train['use_reference_images'] and train['train_vision_encoder']==vision


@pytest.mark.parametrize('method', ['lora','relora','controlnet'])
@pytest.mark.parametrize('key', ['use_reference_images','train_vision_encoder'])
def test_other_methods_refuse_active_reference_flags_before_loader(method,key):
    if method in ('lora','relora','controlnet') and key=='use_reference_images':
        validate_training_components(dict(training_method=method,**{key:True}));return
    with pytest.raises(ValueError,match='requires full_finetune'):
        validate_training_components(dict(training_method=method,**{key:True}))


@pytest.mark.parametrize('value', ['true',1,None,[],{}])
def test_full_vision_scope_does_not_normalize_invalid_raw_flag(value):
    with pytest.raises(ValueError,match='requires a boolean'):
        _assert_training_scope_is_nonempty('full_finetune',dict(train_unet=False,train_text_encoder=False,
            train_vision_encoder=value,use_reference_images=True),architecture='iris_3b')


def test_capability_full_reference_scope_agrees_with_public_contract():
    # Assert through the same exported refusal helper used by callers.
    from api.arch_capabilities import training_feature_unsupported_reason
    assert training_feature_unsupported_reason('iris_3b','reference_images','full_finetune') is None
    assert training_feature_unsupported_reason('iris_3b','reference_images','lora') is None
    from api.arch_capabilities import training_required_values
    assert training_required_values('iris_3b','lora')['train_vision_encoder']['value'] is False
    assert 'train_vision_encoder' not in training_required_values('iris_3b','full_finetune')
    assert training_feature_unsupported_reason('iris_3b','reference_images','relora') is None
    assert training_required_values('iris_3b','relora')['train_vision_encoder']['value'] is False
    assert training_feature_unsupported_reason('iris_3b','reference_images','controlnet') is None
    assert training_required_values('iris_3b','controlnet')['train_vision_encoder']['value'] is False

@pytest.mark.parametrize('method',['lora','relora','controlnet'])
@pytest.mark.parametrize('decoder,denoiser',[(False,True),(True,False),(True,True)])
def test_public_lora_reference_yaml_reaches_actual_runner_dispatch(reference_package,tmp_path,decoder,denoiser,method):
    root,_=reference_package
    request=TrainingRunCreateRequest(base_model_path=root,training_method=method,use_reference_images=True,
        train_vision_encoder=False,train_text_encoder=decoder,train_unet=denoiser,iris_reference_max_tokens=8,
        sample_prompts=[dict(positive='red fox',reference_image_paths=['one.png'])],total_steps=2)
    generate={'lora':TrainingConfigGenerator.generate_lora_config,'relora':TrainingConfigGenerator.generate_relora_config,
              'controlnet':TrainingConfigGenerator.generate_controlnet_config}[method]
    document=yaml.safe_load(generate(request.model_dump(),run_name='public',
        base_model_path=root,output_dir=str(tmp_path/'run'),sample_prompts=request.sample_prompts))
    process,train,network,method=_prepare_training_process_config(document,root)
    assert method in ('lora','relora','controlnet') and train['use_reference_images'] and not train['train_vision_encoder']
    _assert_training_scope_is_nonempty(method,train,architecture='iris_3b')
    _apply_reference_training_contract(root,train,method=method)
    assert train['iris_reference_max_tokens']==8
    assert process['sample']['prompts'][0]['reference_image_paths']==['one.png']


@pytest.mark.parametrize('method,decoder,vision,references,accepted',[
    ('full_finetune',False,True,True,True),('full_finetune',True,False,False,True),
    ('lora',True,False,False,True),('full_finetune',False,False,False,False),
    ('full_finetune',False,True,False,False),('lora',False,True,True,False)])
def test_explicit_frozen_bridge_keeps_iris_conditioner_scopes(reference_package,method,decoder,vision,references,accepted):
    from api.routes import _check_adapter_params
    from fastapi import HTTPException
    root,_=reference_package
    values=dict(base_model_path=root,training_method=method,
        train_unet=False,train_text_encoder=decoder,train_adapter=False,
        train_vision_encoder=vision,use_reference_images=references,total_steps=2)
    if accepted:_check_adapter_params(TrainingRunCreateRequest(**values))
    else:
        with pytest.raises((HTTPException,ValueError),
                match='adapter-only training|requires use_reference_images|requires full_finetune'):
            _check_adapter_params(TrainingRunCreateRequest(**values))


def test_frozen_bridge_contract_and_vision_only_example_match_openapi():
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    schema=spec['components']['schemas']['TrainingRunCreateRequest']['properties']['train_adapter']
    field=TrainingRunCreateRequest.model_fields['train_adapter']
    assert field.description==schema['description']
    assert field.default==schema['default']
    example=spec['paths']['/training/runs']['post']['requestBody']['content']['application/json']['examples']['iris_vision_only']['value']
    request=TrainingRunCreateRequest(**example)
    assert not request.train_unet and not request.train_text_encoder and request.train_adapter is False
    assert request.train_vision_encoder and request.use_reference_images and request.cfg_uncond_drop_rate==0.
