"""Native Iris objective detection and pre-load API/trainer validation."""
from dataclasses import replace
from pathlib import Path
import pytest
import torch
import yaml
from omegaconf import OmegaConf
from safetensors.torch import save_file
from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
from core.model_loader import ModelLoader
from core.models.iris_3b.loader import save_model,configuration
from core.models.iris_3b.training_contract import validate_training_objective
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.training_config import TrainingConfigGenerator
from iris_3b_native_test import fixture_model
from iris_3b_full_trainer_test import setup,cpu_threads


BAD=[('ddpm','auto'),('add_noise','velocity'),('flow','epsilon'),
     ('flow','sample'),('auto','unknown')]


@pytest.fixture
def package(tmp_path):
    model,cfg,_,_=fixture_model()
    return save_model(model,cfg,tmp_path/'base.safetensors')


@pytest.mark.parametrize('noise',['auto','flow'])
@pytest.mark.parametrize('target',['auto','velocity'])
@pytest.mark.parametrize('strict',[False,True])
def test_native_objective_choices(noise,target,strict):
    validate_training_objective(dict(noise_process=noise,prediction_target=target,strict_validation=strict))


@pytest.mark.parametrize('format',['directory','single','sharded','legacy_labels'])
def test_detector_uses_native_configuration(tmp_path,format):
    model,cfg,_,_=fixture_model()
    if format=='directory':
        path=tmp_path/'official';path.mkdir()
        OmegaConf.save(OmegaConf.create(configuration(cfg)),path/'config.yaml')
        save_file(model.state_dict(),str(path/'model.safetensors'))
    else:
        extra={'modelspec.noise_process':'ddpm','modelspec.prediction_type':'epsilon'} if format=='legacy_labels' else None
        path=save_model(model,cfg,tmp_path/'saved.safetensors',
                        max_shard_bytes=100000 if format=='sharded' else None,extra_metadata=extra)
    assert ModelLoader.detect_prediction_config(str(path),'iris_3b')==dict(
        noise_process='flow',prediction_target='velocity',source='iris_native_config')


def test_invalid_native_flow_has_no_generic_fallback(tmp_path):
    model,cfg,_,_=fixture_model()
    cfg=replace(cfg,flow=replace(cfg.flow,prediction='x'))
    path=save_model(model,cfg,tmp_path/'bad.safetensors')
    with pytest.raises(ValueError,match='native velocity'):
        ModelLoader.detect_prediction_config(str(path),'iris_3b')


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('noise,target',BAD)
@pytest.mark.parametrize('strict',[False,True])
def test_api_refuses_incompatible_objective(package,method,noise,target,strict):
    with pytest.raises(ValueError,match='Iris .* requires auto or'):
        TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
            noise_process=noise,prediction_target=target,strict_validation=strict)


@pytest.mark.parametrize('noise,target',BAD)
@pytest.mark.parametrize('strict',[False,True])
def test_direct_trainer_refuses_before_component_load(package,monkeypatch,noise,target,strict):
    def forbidden(*args,**kwargs):
        raise AssertionError('Invalid objective reached Iris component/TE loading')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    with pytest.raises(ValueError,match='Iris .* requires auto or'):
        FullParameterTrainer(model_path=str(package),output_dir=str(Path(package).parent/'run'),
            device='cpu',weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
            train_config=dict(noise_process=noise,prediction_target=target,strict_validation=strict))


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('noise',['auto','flow'])
@pytest.mark.parametrize('target',['auto','velocity'])
@pytest.mark.parametrize('strict',[False,True])
def test_request_yaml_edit_preserves_objective(package,tmp_path,method,noise,target,strict):
    values=dict(noise_process=noise,prediction_target=target,strict_validation=strict)
    request=TrainingRunCreateRequest(base_model_path=str(package),training_method=method,total_steps=1,**values)
    generator=TrainingConfigGenerator()
    generate=generator.generate_lora_config if method=='lora' else generator.generate_full_finetune_config
    config=yaml.safe_load(generate(request.model_dump(),run_name='objective',base_model_path=str(package),
        output_dir=str(tmp_path/'out'),dataset_configs=[{'dataset_id':1,'path':str(tmp_path)}],sample_prompts=[]))
    process=config['config']['process'][0]
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in values.items():
        assert process['train'][key]==restored[key]==value


def test_raw_full_generator_defaults_to_native_auto(package,tmp_path):
    text=TrainingConfigGenerator().generate_full_finetune_config({'total_steps':1},run_name='objective',
        base_model_path=str(package),output_dir=str(tmp_path/'out'),
        dataset_configs=[{'dataset_id':1,'path':str(tmp_path)}],sample_prompts=[])
    assert yaml.safe_load(text)['config']['process'][0]['train']['noise_process']=='auto'


@pytest.mark.parametrize('strict',[False,True])
def test_actual_native_full_training_keeps_velocity_contract(tmp_path,monkeypatch,strict):
    initial,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    owner=FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/'actual'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(seed=17,noise_process='flow',prediction_target='velocity',strict_validation=strict))
    try:
        assert (owner.noise_process,owner.prediction_target)==('flow','velocity')
        before=owner.transformer.final_layer.linear.weight.detach().clone()
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',optimizer_type='adamw')
        assert not torch.equal(before,owner.transformer.final_layer.linear.weight)
        saved=owner.output_dir/'actual_step_000001.safetensors'
        assert saved.is_file()
        assert ModelLoader.detect_prediction_config(str(saved),'iris_3b')['prediction_target']=='velocity'
    finally:owner.cleanup()


def test_openapi_objective_contract_matches_runtime_schema():
    spec=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    public=spec['components']['schemas']['TrainingRunCreateRequest']['properties']
    runtime=TrainingRunCreateRequest.model_json_schema()['properties']
    for key in ['noise_process','prediction_target','strict_validation']:
        for attribute in ['default','description']:
            assert public[key][attribute]==runtime[key][attribute]
