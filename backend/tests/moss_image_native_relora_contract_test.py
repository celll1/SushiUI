"""Public and preload contracts for configured native MOSS ReLoRA."""
import json
from copy import deepcopy
import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.training_options import preflight_training,artifact_topology
from moss_image_native_relora_test import native
from moss_image_native_structural_adapter_test import assert_generation
from moss_image_frozen_text_execution_test import owner,data,train


@pytest.mark.parametrize('boundary',['equipped','parent','no_training_targets','extended_algorithm','wrong_base',
    'inherit_edits','bf16_weights','bf16_training','bf16_factors','amp','h2d_only','no_preset'])
def test_invalid_native_relora_contract_refuses_before_component_load(tmp_path,monkeypatch,boundary):
    if boundary=='equipped':
        from moss_image_frozen_caption_relora_test import source
        source(tmp_path,'gated');spec=artifact_topology(tmp_path/'base')
    else:spec=native(tmp_path,'gated')
    config=dict(base_model_path=str(tmp_path/'base'),training_method='relora',dit_rewiring_mode='configure',
        dit_rewiring_spec=spec,train_unet=True,train_adapter=True,train_text_encoder=False,
        weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False,
        gradient_checkpointing=True,optimizer='adamw')
    if boundary=='parent':
        from moss_image_parent_grid_test import parent_spec
        from core.models.moss_image.model import load_transformer
        config['dit_rewiring_spec']=parent_spec(load_transformer(tmp_path/'base',dtype=torch.float32))
    elif boundary=='no_training_targets':config.update(train_unet=False,train_adapter=False,train_text_encoder=False)
    elif boundary=='extended_algorithm':config['adapter_algorithm']='loha'
    elif boundary=='wrong_base':config['dit_rewiring_spec']=dict(spec,base_config_sha256='0'*64)
    elif boundary=='inherit_edits':config['dit_rewiring_mode']='inherit'
    elif boundary=='bf16_weights':config['weight_dtype']='bf16'
    elif boundary=='bf16_training':config['training_dtype']='bf16'
    elif boundary=='bf16_factors':config['lora_dtype']='bf16'
    elif boundary=='amp':config['mixed_precision']=True
    elif boundary=='h2d_only':config.update(blocks_to_swap=3,block_swap_h2d_only=True)
    elif boundary=='no_preset':config['dit_rewiring_spec']=None
    from core.models.moss_image import loader
    def forbidden(*args,**kwargs):raise AssertionError('invalid policy must refuse before component load')
    monkeypatch.setattr(loader,'load_components',forbidden)
    with pytest.raises(ValueError):preflight_training(config,method='relora')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['gated','hybrid'])
def test_public_native_relora_configuration_enters_learning_and_generation(tmp_path,monkeypatch,profile):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    spec=native(tmp_path,profile)
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'relora',
        model_path_override=str(tmp_path/'base'),return_config=True,extra_training_options=dict(
            dit_rewiring_mode='configure',dit_rewiring_spec=spec,train_unet=True,train_adapter=True,
            train_text_encoder=True,weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',
            mixed_precision=False,lora_rank=2,lora_alpha=2,gradient_checkpointing=True,
            gradient_accumulation_steps=3,multi_noise_timesteps=2,relora_merge_every=2,restart_warmup_steps=0,
            text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly'))
    assert config['dit_rewiring_mode']=='configure' and config['dit_rewiring_spec']==spec
    trainer=owner(tmp_path,tmp_path/'public','relora',None,'cpu',text=True,override=config)
    assert trainer.relora_merge_every==process['network']['relora']['merge_every']==2
    assert trainer.restart_warmup_steps==process['network']['relora']['restart_warmup_steps']==0
    train(trainer,data(tmp_path),total_steps=6,num_epochs=6,save_every_n_steps=6,
        gradient_accumulation_steps=3,multi_noise_timesteps=2,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    assert trainer._optimizer_update_step==2 and trainer._moss_relora_history
    assert_generation(tmp_path,trainer,trainer.output_dir/'public_step_000006.safetensors')


def test_native_relora_default_preset_learns_merges_and_generates(tmp_path):
    from api.param_defaults import DIT_REWIRING_PRESETS
    from core.models.moss_image.model import MOSSImageTransformer,CONFIG_FIELDS,load_transformer
    native(tmp_path,'gated')
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    config={key:model.config[key] for key in CONFIG_FIELDS}
    config['num_layers']=DIT_REWIRING_PRESETS['moss_image']['block_count']
    model=MOSSImageTransformer(**config)
    folder=tmp_path/'base'/'transformer'
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
    save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
    import yaml
    from pathlib import Path
    from api.routes import TrainingRunCreateRequest
    document=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    example=document['paths']['/training/runs']['post']['requestBody']['content']['application/json']['examples']['moss_native_structural_relora']['value']
    request=TrainingRunCreateRequest(**dict(example,base_model_path=str(tmp_path/'base')))
    assert request.dit_rewiring_mode=='configure' and request.dit_rewiring_spec is None
    preflight_training(request.model_dump(),method='relora')
    trainer=owner(tmp_path,tmp_path/'preset','relora',None,'cpu',override=dict(dit_rewiring_mode='configure'))
    assert trainer.transformer._residual_unet_spec['preserve_output']=='gated_teacher_v1'
    assert trainer.transformer._residual_unet_spec['streams'][0]['block_count']==config['num_layers']
    train(trainer,data(tmp_path),total_steps=6,num_epochs=6,save_every_n_steps=6,
        gradient_accumulation_steps=3,multi_noise_timesteps=2,base_resolutions=[64],text_encoding_mode='pre_encoded_cache')
    assert trainer._moss_relora_history
    assert_generation(tmp_path,trainer,trainer.output_dir/'preset_step_000006.safetensors')


@pytest.mark.parametrize('flag',['training_method','_rewiring_training_method'])
@pytest.mark.parametrize('profile',['gated','hybrid'])
def test_shared_feature_contract_accepts_api_and_worker_method_fields(tmp_path,flag,profile):
    from core.rewiring.training import validate_training_features,supports_configured_training
    spec=native(tmp_path,profile)
    validate_training_features(dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,
        train_unet=True,**{flag:'relora'}),'moss_image')
    assert supports_configured_training('moss_image','relora')
    for architecture in ('anima','ming_image_01','qwen_image_21','sdxl'):
        assert not supports_configured_training(architecture,'relora')
    assert not supports_configured_training('moss_image','controlnet')
