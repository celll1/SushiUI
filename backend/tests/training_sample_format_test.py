"""Sample format survives config generation, resume and live edits."""
import pytest

from api.param_defaults import TRAINING_DEFAULTS
from api.routes import TrainingLiveSampleConfigUpdate
from core.training.training_config import _build_sample_section
from core.training.train_runner import _resolve_training_sample_config
from core.training.training_sample_rpc import sample_filename


@pytest.mark.parametrize("arch", ["sdxl", "anima", "qwen_image_21", "ming_image_01", "moss_image"])
@pytest.mark.parametrize("image_format", ["webp", "png"])
def test_sample_format_round_trip(arch, image_format):
    sample = _build_sample_section({"sample_image_format": image_format}, None, arch)
    assert sample["image_format"] == image_format
    restored = _resolve_training_sample_config({"sample": sample}, arch)
    assert restored["image_format"] == image_format
    for request in (None, "abc123"):
        name = sample_filename(430, 2, request, image_format=restored["image_format"])
        assert name.endswith("."+image_format)
        assert ("_ondemand_abc123" in name) == bool(request)


def test_legacy_configs_keep_the_default_webp():
    resolved = _resolve_training_sample_config({}, "anima")
    assert resolved["image_format"] == TRAINING_DEFAULTS["sample_image_format"] == "webp"
    assert sample_filename(12, 0) == "step_000012_sample_0.webp"


def test_invalid_sample_formats_are_rejected():
    with pytest.raises(ValueError, match="image_format"):
        sample_filename(12, 0, image_format="jpeg")
    with pytest.raises(ValueError):
        TrainingLiveSampleConfigUpdate(expected_revision=0, sample_every=1,
            prompts=[{"positive":"image"}], width=64, height=64, sample_steps=2,
            guidance_scale=1., seed=1, image_format="jpeg")


def test_invalid_yaml_format_is_refused_before_model_inspection():
    from core.training.train_runner import _prepare_training_process_config
    config={"config":{"process":[{"train":{},"sample":{"image_format":"jpeg"}}]}}
    with pytest.raises(ValueError,match="image_format"):
        _prepare_training_process_config(config,"missing-model-that-must-not-load")
