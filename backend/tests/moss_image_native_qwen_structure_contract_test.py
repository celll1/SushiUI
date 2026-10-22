"""Public API and documented preset for Qwen-only native structure training."""
import json
from pathlib import Path
import pytest
import torch
import yaml
from safetensors.torch import save_file
from moss_image_native_relora_test import native
from moss_image_adapter_initialization_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_native_structural_adapter_test import assert_generation


@pytest.mark.parametrize('profile,algorithm,decompose',[
    ('residual','lora',False),('gated','loha',False),('hybrid','lokr',False),('gated_hybrid','lora',True)])
def test_public_qwen_only_structure_learning_and_generation(tmp_path,monkeypatch,profile,algorithm,decompose):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    spec=native(tmp_path,profile)
    _,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'lora',
        model_path_override=str(tmp_path/'base'),return_config=True,algorithm=algorithm,decompose=decompose,
        extra_training_options=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,
            train_unet=False,train_adapter=False,train_text_encoder=True,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,gradient_checkpointing=True,
            text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
            gradient_accumulation_steps=3,multi_noise_timesteps=2))
    actual=owner(tmp_path/'base',tmp_path/'public',algorithm=algorithm,decompose=decompose,text=True,dit=False,options=config)
    train(actual,dataset(tmp_path),total_steps=4,num_epochs=4,save_every_n_steps=4,
        gradient_accumulation_steps=3,multi_noise_timesteps=2,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    assert actual._optimizer_update_step==1
    assert_generation(tmp_path,actual,actual.output_dir/'public_step_000004.safetensors')
    assert not torch.cuda.is_initialized()


def test_openapi_qwen_only_42_layer_preset(tmp_path):
    from api.param_defaults import DIT_REWIRING_PRESETS
    from api.routes import TrainingRunCreateRequest
    from core.models.moss_image.training_options import preflight_training
    from core.models.moss_image.model import MOSSImageTransformer,CONFIG_FIELDS,load_transformer
    native(tmp_path,'gated')
    base=load_transformer(tmp_path/'base',dtype=torch.float32)
    config={key:base.config[key] for key in CONFIG_FIELDS}
    config['num_layers']=DIT_REWIRING_PRESETS['moss_image']['block_count']
    model=MOSSImageTransformer(**config);folder=tmp_path/'base'/'transformer'
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
    save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    example=spec['paths']['/training/runs']['post']['requestBody']['content']['application/json']['examples']['moss_native_qwen_structure_lora']['value']
    request=TrainingRunCreateRequest(**dict(example,base_model_path=str(tmp_path/'base')))
    preflight_training(request.model_dump(),method='lora')
    actual=owner(tmp_path/'base',tmp_path/'preset',text=True,dit=False,dtype=request.weight_dtype,options=request.model_dump())
    assert len(actual.transformer.layers)==42 and actual.adapter.carries_native_structure
    assert all(not p.requires_grad for p in actual.transformer.parameters())
    train(actual,dataset(tmp_path),total_steps=2,save_every_n_steps=2,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    assert_generation(tmp_path,actual,actual.output_dir/'preset_step_000002.safetensors')
    assert not torch.cuda.is_initialized()
