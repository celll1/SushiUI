"""OpenAPI/default/config parity and omission semantics for the shared refiner."""
from pathlib import Path

import pytest
import yaml

from api.param_defaults import TRAINING_DEFAULTS
from api.routes import TrainingRunCreateRequest
from core.training.training_config import TrainingConfigGenerator


KEYS = ("latent_refiner", "latent_refiner_profile", "latent_refiner_training_mode", "latent_refiner_lr_factor")


def test_ssot_and_openapi_request_defaults_match():
    schema = yaml.safe_load((Path(__file__).resolve().parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    matches = [v["properties"] for v in schema["components"]["schemas"].values()
               if isinstance(v, dict) and "latent_refiner" in v.get("properties", {})]
    assert matches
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
