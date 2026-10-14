"""Training CFG controls through YAML, shared dispatch and saved previews."""
from dataclasses import replace
from api.training_media import _params_from_xmp as sample_metadata
import pytest
import torch
from PIL import Image

from iris_3b_full_trainer_test import setup, cpu_threads
from core.models.iris_3b.guidance import CONTROL_KEYS
from core.training.arch.base_arch import SampleContext
from core.training.ops import iris_3b_ops


def controls(kind):
    return dict(cfg_schedule_type=kind, cfg_schedule_min=0., cfg_schedule_max=1.7,
                cfg_schedule_power=2.5, cfg_rescale_snr_alpha=.4,
                dynamic_threshold_percentile=50., dynamic_threshold_mimic_scale=.01)


@pytest.mark.parametrize("kind", ["constant", "linear", "quadratic", "cosine", "exponential", "snr_based"])
def test_yaml_runner_roundtrip_preserves_guidance_and_zero_bounds(kind):
    from core.training.training_config import _build_sample_section
    from core.training.train_runner import _resolve_training_sample_config
    values = controls(kind)
    params = {"sample_"+key:value for key,value in values.items()}
    params.update(sample_sampler="heun", sample_width=32, sample_height=32,
                  sample_steps=2, sample_cfg_scale=1., sample_seed=17, sample_every=1)
    section = _build_sample_section(params, [{"positive":"fox", "negative":"cat"}], "iris_3b")
    for key,value in values.items():
        assert section[key] == value
    resolved = _resolve_training_sample_config({"sample":section}, arch="iris_3b")
    for key,value in values.items():
        assert resolved[key] == value
    assert resolved["sampler"] == "heun"
    assert (resolved["width"], resolved["height"], resolved["sample_steps"],
            resolved["guidance_scale"], resolved["seed"], resolved["sample_every"]) == (32,32,2,1.,17,1)
    for key in ("sensenova_cfg_norm",):
        assert key not in section


@pytest.mark.parametrize("method", ["full", "lora"])
@pytest.mark.parametrize("kind", ["constant", "linear", "quadratic", "cosine", "exponential", "snr_based"])
def test_real_training_preview_consumes_controls_and_records_webp(tmp_path, monkeypatch, method, kind):
    from core.training.lora_trainer import LoRATrainer
    owner, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    if method == "lora":
        owner.cleanup()
        owner = LoRATrainer(model_path=str(root), output_dir=str(tmp_path/"adapter"),
            device="cpu", weight_dtype="fp32", training_dtype="fp32", vae_dtype="fp32",
            mixed_precision=False, attention_backend="native", lora_rank=4, lora_alpha=6,
            train_config={"seed":17, "text_encoding_mode":"pre_encoded_cache"})
    values = controls(kind)
    calls = []
    original = iris_3b_ops.sample
    def sampled(model, cfg, positive, negative, **kwargs):
        assert {key:kwargs["guidance"][key] for key in CONTROL_KEYS} == values
        assert (negative is not None) == (kind != "constant")
        assert kwargs["sampler"] == "heun" and kwargs["seed"] == 17
        calls.append(1)
        result = original(model, cfg, positive, negative, **kwargs)
        assert torch.isfinite(result).all()
        return result
    monkeypatch.setattr(iris_3b_ops, "sample", sampled)
    try:
        owner.train([data], num_epochs=1, total_steps=1, batch_size=1,
            optimizer_type="adamw", save_every_n_steps=1, sample_every_n_steps=1,
            sample_prompts=[{"positive":"red fox", "negative":"blue cat"}],
            sample_width=32, sample_height=32, sample_steps=2, sample_sampler="heun",
            sample_guidance_scale=1., sample_seed=17, **{"sample_"+key:value for key,value in values.items()},
            enable_bucketing=False, base_resolutions=[32], text_encoding_mode="pre_encoded_cache",
            latent_encoding_mode="onthefly_gpu")
        paths = list(owner.output_dir.rglob("step_*_sample_*.webp"))
        assert calls and paths
        for path in paths:
            with Image.open(path) as image:
                assert image.size == (32,32) and image.mode == "RGB"
                for key,value in values.items():
                    assert sample_metadata(image.info.get("xmp"))[key] == str(value)
                assert sample_metadata(image.info.get("xmp"))["sampler"] == "heun"
                assert sample_metadata(image.info.get("xmp"))["prompt"] == "red fox"
                assert sample_metadata(image.info.get("xmp"))["negative_prompt"] == "blue cat"
                assert sample_metadata(image.info.get("xmp"))["schedule_type"] == "sgm_uniform"
                assert sample_metadata(image.info.get("xmp"))["nag_enable"] == "False"
        assert owner.transformer.training
        assert next(owner.iris_3b_encoder.decoder.parameters()).device.type == "cpu"
        assert list(owner.output_dir.glob("*step_000001.safetensors"))
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()


def test_sample_rejects_invalid_controls_before_encoding_and_restores_on_cancel(tmp_path, monkeypatch):
    owner, _, _ = setup(tmp_path, monkeypatch, "cpu_prefetch")
    ctx = SampleContext(prompt="fox", width=32, height=32, num_inference_steps=2,
                        guidance_scale=1., seed=17, **controls("linear"))
    try:
        original_mode = owner.transformer.training
        original_device = next(owner.iris_3b_encoder.decoder.parameters()).device
        encoded = []
        original = owner.iris_3b_encoder.encode
        def encode(prompts):
            encoded.append(prompts)
            return original(prompts)
        monkeypatch.setattr(owner.iris_3b_encoder, "encode", encode)
        with pytest.raises(ValueError):
            owner.arch.sample(owner, replace(ctx, cfg_schedule_min=float("nan")))
        assert encoded == []
        def stop():
            raise RuntimeError("owner cancelled preview")
        monkeypatch.setattr(owner, "_check_stop_requested", stop)
        with pytest.raises(RuntimeError, match="owner cancelled preview"):
            owner.arch.sample(owner, ctx)
        assert owner.transformer.training == original_mode
        assert next(owner.iris_3b_encoder.decoder.parameters()).device == original_device
    finally:
        owner.cleanup()
