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


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('options',OPTIONS)
@pytest.mark.parametrize('strict',[False,True])
def test_api_component_refusal(package,method,options,strict):
    if method=='full_finetune' and options==dict(train_text_encoder=True):
        assert TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
            strict_validation=strict,**options).train_text_encoder
        return
    with pytest.raises(ValueError,match='Iris .* integration is pending'):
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
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    args={k:v for k,v in options.items() if k in ('train_text_encoder','train_image_encoder')}
    expected=AssertionError if method=='full_finetune' and options==dict(train_text_encoder=True) else ValueError
    pattern='weight loading' if expected is AssertionError else 'Iris .* integration is pending'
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
    expected=AssertionError if method=='full_finetune' and key=='train_text_encoder' else ValueError
    pattern='weight loading' if expected is AssertionError else 'Iris .* integration is pending'
    with pytest.raises(expected,match=pattern):
        cls(model_path=str(package),output_dir=str(tmp_path/'out'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config={key:True})
