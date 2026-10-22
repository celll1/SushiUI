"""OpenAPI's frozen native preset retains the public 42-block graph."""
import json
from pathlib import Path
import torch
import yaml
from safetensors.torch import save_file
from moss_image_native_relora_test import native
from moss_image_relora_accumulation_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_native_structural_adapter_test import assert_generation


def test_public_frozen_native_preset_learns_without_dit_ownership(tmp_path):
    from api.param_defaults import DIT_REWIRING_PRESETS
    from api.routes import TrainingRunCreateRequest
    from core.models.moss_image.training_options import preflight_training
    from core.models.moss_image.model import MOSSImageTransformer,CONFIG_FIELDS,load_transformer
    native(tmp_path,'gated')
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    config={key:model.config[key] for key in CONFIG_FIELDS}
    config['num_layers']=DIT_REWIRING_PRESETS['moss_image']['block_count']
    model=MOSSImageTransformer(**config)
    folder=tmp_path/'base'/'transformer'
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
    save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
    document=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    example=document['paths']['/training/runs']['post']['requestBody']['content']['application/json']['examples']['moss_native_frozen_structure_relora']['value']
    request=TrainingRunCreateRequest(**dict(example,base_model_path=str(tmp_path/'base')))
    assert request.dit_rewiring_spec is None and not request.train_unet
    preflight_training(request.model_dump(),method='relora')
    actual=owner(tmp_path,tmp_path/'preset','caption_text',gas=3,extra=request.model_dump())
    assert actual.transformer._residual_unet_spec['preserve_output']=='gated_teacher_v1'
    assert len(actual.transformer.layers)==config['num_layers']==42
    frozen={key:value.detach().clone() for key,value in actual.transformer.state_dict().items() if not key.startswith('text_embedder.')}
    train(actual,dataset(tmp_path),total_steps=6,num_epochs=6,save_every_n_steps=6,
        gradient_accumulation_steps=3,multi_noise_timesteps=2,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    assert actual._moss_relora_history
    assert all(torch.equal(value,actual.transformer.state_dict()[key]) for key,value in frozen.items())
    assert_generation(tmp_path,actual,actual.output_dir/'preset_step_000006.safetensors')
    assert not torch.cuda.is_initialized()
