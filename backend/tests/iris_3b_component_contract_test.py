"""Unsupported Iris component requests fail before native/TE weight loading."""
from pathlib import Path
import pytest
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_native_test import fixture_model
from core.models.iris_3b.loader import save_model
from api.routes import TrainingRunCreateRequest

OPTIONS = [dict(train_text_encoder=True),dict(train_image_encoder=True),
           dict(train_vision_encoder=True),dict(use_reference_images=True),
           dict(gradient_routing_ve=True),dict(vision_encoder_path='unused-vision')]


@pytest.fixture
def package(tmp_path):
    model,cfg,_,_=fixture_model()
    return save_model(model,cfg,tmp_path/'iris.safetensors')


@pytest.mark.parametrize('method',['lora','relora','full_finetune','controlnet'])
@pytest.mark.parametrize('options',OPTIONS)
@pytest.mark.parametrize('strict',[False,True])
def test_api_component_refusal(package,method,options,strict):
    if options==dict(train_text_encoder=True):
        assert TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
            strict_validation=strict,**options).train_text_encoder
        return
    if options == dict(use_reference_images=True):
        assert TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
            strict_validation=strict,**options).use_reference_images
        return
    pattern = 'Iris train_vision_encoder requires' if method == 'full_finetune' and options == dict(train_vision_encoder=True) else 'Iris dense Vision training requires' if options==dict(train_vision_encoder=True) else 'Iris gradient_routing_ve requires' if options==dict(gradient_routing_ve=True) else 'Iris vision_encoder_path requires' if 'vision_encoder_path' in options else 'Iris .* integration is pending'
    with pytest.raises(ValueError,match=pattern):
        TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
            strict_validation=strict,**options)


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('options',OPTIONS)
def test_direct_trainer_refuses_before_load(package,tmp_path,monkeypatch,method,options):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*args,**kwargs):
        raise AssertionError('Unsupported components reached weight loading')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    monkeypatch.setattr('core.models.iris_3b.loader.load_reference_training_components',forbidden)
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    args={k:v for k,v in options.items() if k in ('train_text_encoder','train_image_encoder')}
    expected=AssertionError if options==dict(train_text_encoder=True) or options==dict(use_reference_images=True) else ValueError
    pattern='weight loading' if expected is AssertionError else 'Iris train_vision_encoder requires' if method=='full_finetune' and options==dict(train_vision_encoder=True) else 'Iris dense Vision training requires' if options==dict(train_vision_encoder=True) else 'Iris gradient_routing_ve requires' if options==dict(gradient_routing_ve=True) else 'Iris vision_encoder_path requires' if 'vision_encoder_path' in options else 'Iris .* integration is pending'
    with pytest.raises(expected,match=pattern):
        cls(model_path=str(package),output_dir=str(tmp_path/'out'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
            train_config=dict(options,strict_validation=False),**args)


def test_diagnostic_reference_is_not_reference_conditioning(package):
    request=TrainingRunCreateRequest(base_model_path=str(package),training_method='full_finetune',
        convergence_diagnostics_enable=True,sample_prompts=[dict(positive='fox',negative='',
            reference_image_path='temp_img://diagnostic.png')])
    assert request.use_reference_images is False
    assert request.sample_prompts[0]['reference_image_path']=='temp_img://diagnostic.png'


def test_request_schema_constraint_agrees():
    import yaml
    public=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    assert public['components']['schemas']['TrainingRunCreateRequest']['description']==TrainingRunCreateRequest.model_json_schema()['description']



@pytest.mark.parametrize('key',['train_text_encoder','train_image_encoder'])
@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_config_only_component_request_cannot_be_masked_by_constructor_defaults(package,tmp_path,monkeypatch,key,method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*args,**kwargs):
        raise AssertionError('Config-only unsupported request reached weight loading')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    expected=AssertionError if key=='train_text_encoder' else ValueError
    pattern='weight loading' if expected is AssertionError else 'Iris .* integration is pending'
    with pytest.raises(expected,match=pattern):
        cls(model_path=str(package),output_dir=str(tmp_path/'out'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config={key:True})


@pytest.mark.parametrize('key', ['train_image_encoder', 'train_vision_encoder',
                                 'use_reference_images', 'gradient_routing_ve'])
@pytest.mark.parametrize('value', [0, 1, None, '', 'false', [], {}])
def test_raw_component_flags_do_not_silently_bypass_validation(key, value):
    from core.models.iris_3b.training_contract import validate_training_components
    with pytest.raises(ValueError, match=f'Iris {key} requires a boolean'):
        validate_training_components({key: value})


@pytest.mark.parametrize('value', [False, 0, 1, [], {}])
def test_raw_vision_path_type_is_checked(value):
    from core.models.iris_3b.training_contract import validate_training_components
    with pytest.raises(ValueError, match='Iris vision_encoder_path requires a string or null'):
        validate_training_components({'vision_encoder_path': value})


def test_default_and_disabled_components_preserve_native_text_training():
    from core.models.iris_3b.training_contract import validate_training_components
    for method in ('lora', 'relora', 'full_finetune', 'controlnet'):
        for path in (None, ''):
            validate_training_components(dict(training_method=method, train_text_encoder=True,
                train_image_encoder=False, train_vision_encoder=False, use_reference_images=False,
                gradient_routing_ve=False, vision_encoder_path=path))


@pytest.mark.parametrize('method', ['lora', 'full_finetune'])
@pytest.mark.parametrize('key', ['train_image_encoder', 'train_vision_encoder',
                                 'use_reference_images', 'gradient_routing_ve'])
@pytest.mark.parametrize('value', [0, None, '', []])
def test_malformed_config_flags_refuse_before_component_loading(package, tmp_path, monkeypatch, method, key, value):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*args, **kwargs):
        raise AssertionError('Malformed component flags reached weight loading')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components', forbidden)
    cls = FullParameterTrainer if method == 'full_finetune' else LoRATrainer
    with pytest.raises(ValueError, match=f'Iris {key} requires a boolean'):
        cls(model_path=str(package), output_dir=str(tmp_path / 'out'), device='cpu',
            weight_dtype='fp32', training_dtype='fp32', mixed_precision=False,
            train_config={key: value, 'strict_validation': False})
