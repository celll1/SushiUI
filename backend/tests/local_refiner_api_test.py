"""OpenAPI/default/config parity and omission semantics for the shared refiner."""
from pathlib import Path

import pytest
import yaml

from api.param_defaults import TRAINING_DEFAULTS
from api.routes import TrainingRunCreateRequest
from core.training.training_config import TrainingConfigGenerator


KEYS = ("latent_refiner", "latent_refiner_profile", "latent_refiner_width", "latent_refiner_resize_policy",
        "latent_refiner_training_mode", "latent_refiner_lr_factor")


def test_ssot_and_openapi_request_defaults_match():
    from api.arch_capabilities import TRAINING_FEATURE_PARAMS
    schema = yaml.safe_load((Path(__file__).resolve().parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    matches = [v["properties"] for v in schema["components"]["schemas"].values()
               if isinstance(v, dict) and "latent_refiner" in v.get("properties", {})]
    assert matches
    assert set(KEYS)<=set(TRAINING_FEATURE_PARAMS['latent_refiner'])
    for key in KEYS:
        assert TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]
        assert all(properties[key]["default"] == TRAINING_DEFAULTS[key] for properties in matches)
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(training_method="full_finetune", base_model_path="test", latent_refiner_lr_factor=0)


@pytest.mark.parametrize("explicit", [False, True])
def test_config_carries_settings_and_distinguishes_default_from_explicit_mode(explicit):
    request = TrainingRunCreateRequest(training_method="full_finetune", base_model_path="test", total_steps=2,
        latent_refiner="attach", latent_refiner_profile="image_p2_k128_l4",
        **({"latent_refiner_training_mode": "refiner_only"} if explicit else {}))
    params = request.model_dump()
    params["_explicit_fields"] = list(request.model_fields_set)
    text = TrainingConfigGenerator.generate_full_finetune_config(params, run_name="test", base_model_path="test",
        output_dir="output", dataset_path="dataset")
    config = yaml.safe_load(text)["config"]["process"][0]["train"]
    assert config["latent_refiner"] == "attach"
    assert config["latent_refiner_profile"] == "image_p2_k128_l4"
    assert config["_local_refiner_mode_explicit"] == explicit


@pytest.mark.parametrize('width',[1,65,192,513])
def test_arbitrary_width_and_resize_policy_reach_yaml(width):
    request=TrainingRunCreateRequest(training_method='full_finetune',base_model_path='test',total_steps=2,
        latent_refiner='attach',latent_refiner_width=width,latent_refiner_resize_policy='truncate')
    text=TrainingConfigGenerator.generate_full_finetune_config(request.model_dump(),run_name='test',
        base_model_path='test',output_dir='output',dataset_path='dataset')
    train=yaml.safe_load(text)['config']['process'][0]['train']
    assert train['latent_refiner_width']==width
    assert train['latent_refiner_resize_policy']=='truncate'


@pytest.mark.parametrize('width',[-1,True,1.5,'128'])
def test_invalid_widths_are_rejected_at_api_boundary(width):
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(training_method='full_finetune',base_model_path='test',latent_refiner_width=width)


def test_schema_http_exposes_width_defaults_without_starting_backend():
    import asyncio
    import httpx
    from fastapi import FastAPI
    from api.schema_routes import router
    app=FastAPI()
    app.include_router(router,prefix='/api/v1')
    async def get():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.get('/api/v1/schema/training-defaults')
    response=asyncio.run(get())
    assert response.status_code==200
    assert response.json()['latent_refiner_width']==TRAINING_DEFAULTS['latent_refiner_width']
    assert response.json()['latent_refiner_resize_policy']==TRAINING_DEFAULTS['latent_refiner_resize_policy']
