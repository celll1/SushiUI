"""Iris override preflight and atomic lifecycle with local toy Qwen3-VL weights."""

import json
from dataclasses import replace
from types import MethodType

import pytest
import torch

from api.error_handlers import ValidationError
from api.generation_overrides import plan_overrides, apply_overrides
from api.arch_capabilities import arch_supports_feature
from core.models.iris_3b.encoder_override import inspect_encoder
from core.pipeline import DiffusionPipelineManager
from iris_3b_generation_test import manager, request


def owner():
    instance = manager()
    cfg = instance.iris_3b_components["config"]
    cfg.text_encoder = replace(cfg.text_encoder, dtype="float32", attn_implementation="eager")
    instance.is_iris_3b_model = True
    instance.current_model_info = {"type": "iris_3b"}
    instance._override_te_path = None
    instance._original_te = []
    instance.iris_3b_components["tokenizer"] = object()
    instance.load_override_te = MethodType(DiffusionPipelineManager.load_override_te, instance)
    instance.load_override_vae = lambda *args, **kwargs: None
    return instance


def write_config(path, data=None):
    path.mkdir(parents=True, exist_ok=True)
    content = {"model_type": "qwen3_vl", "text_config": {"hidden_size": 32, "num_hidden_layers": 2}}
    (path / "config.json").write_text(json.dumps(content if data is None else data), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("data", [
    [], {"model_type": "qwen3"},
    {"model_type": "qwen3_vl", "text_config": {"hidden_size": 64, "num_hidden_layers": 2}},
    {"model_type": "qwen3_vl", "text_config": {"hidden_size": True, "num_hidden_layers": 2}},
    {"model_type": "qwen3_vl", "text_config": {"hidden_size": 32, "num_hidden_layers": 1}},
    {"model_type": "qwen3_vl", "text_config": {"hidden_size": 32, "num_hidden_layers": "2"}},
    {"model_type": "qwen3_vl", "text_config": {"hidden_size": 32, "num_hidden_layers": 2}, "quantization_config": {"bits": 8}},
])
def test_header_mismatch_refused_before_weight_load(tmp_path, monkeypatch, data):
    instance = owner()
    before = instance.iris_3b_components["text_encoder"]
    from core.models.iris_3b import loader
    def forbidden(*args, **kwargs):
        raise AssertionError("weight load reached")
    monkeypatch.setattr(loader, "load_text_encoder", forbidden)
    path = write_config(tmp_path / "bad", data)
    with pytest.raises(ValidationError):
        plan_overrides(instance, None, path)
    assert instance.iris_3b_components["text_encoder"] is before
    assert instance._original_te == []


def test_missing_and_malformed_configs_refused(tmp_path):
    instance = owner()
    for path in (tmp_path / "missing", tmp_path / "malformed"):
        path.mkdir()
    (tmp_path / "malformed" / "config.json").write_text("{", encoding="utf-8")
    for path in (tmp_path / "missing", tmp_path / "malformed"):
        with pytest.raises(ValidationError):
            plan_overrides(instance, None, str(path))


def save_encoder(path, seed):
    from transformers import PreTrainedTokenizerFast, Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    tokenizer = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "red": 2, "fox": 3,
                                    "blue": 4, "dog": 5, "[EOS]": 6}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]",
                                   unk_token="[UNK]", eos_token="[EOS]")
    cfg = Qwen3VLConfig(
        text_config={"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 2, "num_attention_heads": 4,
                     "num_key_value_heads": 4, "head_dim": 8,
                     "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 4, "out_hidden_size": 32,
                       "num_position_embeddings": 16, "deepstack_visual_indexes": []})
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Qwen3VLForConditionalGeneration(cfg)
    model.save_pretrained(path)
    fast.save_pretrained(path)
    return str(path)


def test_real_local_qwen_switch_default_restore_cache_and_native_generation(tmp_path):
    from core.inference.prompt_embedding_cache import generation_prompt_cache
    generation_prompt_cache.clear()
    instance = owner()
    original = instance.iris_3b_components["text_encoder"]
    original_tokenizer = instance.iris_3b_components["tokenizer"]
    original_cfg = instance.iris_3b_components["config"].text_encoder
    first = save_encoder(tmp_path / "a", 17)
    second = save_encoder(tmp_path / "b" / "text_encoder", 19)
    plan = plan_overrides(instance, None, first)
    assert plan["te"] == first and arch_supports_feature("iris_3b", "te_override")
    assert apply_overrides(instance, plan)["text_encoder_override_path"] == first
    a = instance.iris_3b_components["text_encoder"]
    encoding_a = a.encode(["red fox"])
    assert encoding_a.embeddings.shape == (1, 8, 2, 32)
    assert a.decoder.training is False and not any(p.requires_grad for p in a.decoder.parameters())
    assert next(a.decoder.parameters()).device.type == "cpu"
    params = request() | {"text_encoder_path": first}
    image = instance._generate_txt2img_iris_3b(params)[0]
    assert image.size == (8, 12)
    apply_overrides(instance, plan)
    assert instance.iris_3b_components["text_encoder"] is a
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes() == image.tobytes()
    apply_overrides(instance, plan_overrides(instance, None, str(tmp_path / "b")))
    b = instance.iris_3b_components["text_encoder"]
    assert b is not a and len(instance._original_te) == 1
    assert not torch.equal(encoding_a.embeddings, b.encode(["red fox"]).embeddings)
    assert instance.iris_3b_components["config"].text_encoder.pretrained == second
    assert instance._generate_txt2img_iris_3b(request() | {"text_encoder_path": str(tmp_path / "b")})[0].size == (8, 12)
    apply_overrides(instance, plan_overrides(instance, None, None))
    assert instance.iris_3b_components["text_encoder"] is original
    assert instance.iris_3b_components["tokenizer"] is original_tokenizer
    assert instance.iris_3b_components["config"].text_encoder is original_cfg
    assert instance._override_te_path is None and instance._original_te == []
    apply_overrides(instance, plan_overrides(instance, None, None))
    assert instance.iris_3b_components["text_encoder"] is original
    generation_prompt_cache.clear()


@pytest.mark.parametrize("has_override", [False, True])
def test_weight_failure_preserves_all_live_component_refs_and_fails_request(tmp_path, has_override):
    instance = owner()
    if has_override:
        instance.load_override_te(save_encoder(tmp_path / "valid", 5))
    before = dict(instance.iris_3b_components)
    cfg = before["config"].text_encoder
    snapshots = list(instance._original_te)
    override = instance._override_te_path
    broken = write_config(tmp_path / "broken")
    with pytest.raises(ValidationError, match="could not be loaded"):
        apply_overrides(instance, plan_overrides(instance, None, broken))
    assert all(instance.iris_3b_components[key] is value for key, value in before.items())
    assert instance.iris_3b_components["config"].text_encoder is cfg
    assert instance._original_te == snapshots and instance._override_te_path == override


def test_direct_sampling_cannot_silently_ignore_an_unapplied_override(tmp_path):
    instance = owner()
    path = write_config(tmp_path / "pending")
    with pytest.raises(ValueError, match="applied before"):
        instance._generate_txt2img_iris_3b(request() | {"text_encoder_path": path})


def test_real_asgi_invalid_override_returns_400_without_starting_generation(tmp_path, monkeypatch):
    import asyncio
    import httpx
    from fastapi import FastAPI
    from api import routes
    from api.error_handlers import register_error_handlers
    from api import generation_status
    from database import get_gallery_db
    instance = owner()
    monkeypatch.setattr(routes, "pipeline_manager", instance)
    def forbidden(*args, **kwargs):
        raise AssertionError("generation opened before preflight")
    monkeypatch.setattr(generation_status, "start_generation", forbidden)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    register_error_handlers(app)
    app.dependency_overrides[get_gallery_db] = lambda: None
    path = write_config(tmp_path / "bad", {"model_type": "qwen3"})
    async def send():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/api/v1/generate/txt2img",
                data={"prompt": "fox", "text_encoder_path": path})
    response = asyncio.run(send())
    assert response.status_code == 400, response.text
    assert "Iris-3B" in response.text and "Qwen3-VL" in response.text
    assert instance._original_te == [] and instance._override_te_path is None


def test_catalog_exposes_local_qwen_candidate_and_schema_contract(tmp_path, monkeypatch):
    import yaml
    from api import generation_overrides
    from api.param_defaults import GENERATION_DEFAULTS
    monkeypatch.setattr(generation_overrides, "_get_or_scan", lambda *args: {})
    path = write_config(tmp_path / "encoder")
    candidate = generation_overrides.classify_te_candidate(path)
    assert candidate["path"] == path and candidate["te_type"] == "qwen3_vl"
    assert candidate["out_dim"] == 32
    from pathlib import Path
    schema = yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8"))
    description = schema["components"]["schemas"]["GenerationParams"]["properties"]["text_encoder_path"]["description"]
    assert "Iris-3B" in description and "Qwen3-VL" in description
    assert GENERATION_DEFAULTS["text_encoder_path"] is None
