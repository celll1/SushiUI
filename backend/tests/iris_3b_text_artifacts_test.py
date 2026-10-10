"""Actual local Qwen decoder gradients, strict bundles, generation and ConvRot export."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from iris_3b_encoder_override_test import save_encoder
from iris_3b_native_test import fixture_model
from iris_3b_full_trainer_test import cpu_threads
from core.models.common.single_file_format import read_state_dict
from core.models.iris_3b.loader import load_components, load_text_encoder, load_model, save_model
from core.models.iris_3b.runtime import training_loss, sample
from core.models.iris_3b.text_artifacts import (
    CONFIG_KEY, decoder_artifact, read_decoder_artifact, restore_component)


def fixture(tmp_path):
    model, cfg, _, _ = fixture_model()
    # Native zero AdaLN gates mask initial text gradients; model a trained checkpoint.
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 2 and not parameter.abs().any():
                torch.nn.init.normal_(parameter, std=.03)
    source = save_encoder(tmp_path / "text_encoder", 31)
    cfg.text_encoder = replace(cfg.text_encoder, pretrained=source, dtype="float32",
                               attn_implementation="eager")
    return model, cfg, load_text_encoder(cfg, tmp_path)


def update(model, cfg, encoder, optimizer):
    optimizer.zero_grad()
    encoded = encoder.encode_training(["red fox", "blue dog"])
    assert encoded.embeddings.requires_grad
    pixels = torch.linspace(-1, 1, 2 * 3 * 8 * 12).reshape(2, 3, 8, 12)
    loss = training_loss(model, cfg, pixels, encoded.embeddings, encoded.mask,
                        noise=torch.ones_like(pixels), timestep_idx=torch.tensor([250, 750])).loss
    loss.backward()
    gradients = [p.grad for p in encoder.decoder.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    optimizer.step()
    return loss.detach()


@pytest.mark.parametrize("sharded", [False, True])
def test_real_decoder_update_save_reload_generation_and_next_optimizer_step(tmp_path, sharded):
    model, cfg, encoder = fixture(tmp_path)
    baseline = encoder.encode(["red fox"])
    assert not baseline.embeddings.requires_grad
    encoder.decoder.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(encoder.decoder.parameters()), lr=1e-3)
    update(model, cfg, encoder, optimizer)
    assert not torch.equal(baseline.embeddings, encoder.encode(["red fox"]).embeddings)
    path = save_model(model, cfg, tmp_path / "bundle.safetensors",
                      text_decoder=decoder_artifact(encoder.decoder),
                      max_shard_bytes=100000 if sharded else None)
    loaded = load_components(path, dtype=torch.float32, text_encoder_base_path=tmp_path)
    restored, decoder = loaded["transformer"], loaded["text_encoder"]
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key]), key
    assert decoder._iris_decoder_checkpoint_identity
    assert not any(p.requires_grad for p in decoder.decoder.parameters())
    for key, value in encoder.decoder.state_dict().items():
        assert torch.equal(value, decoder.decoder.state_dict()[key]), key
    for current in (encoder, decoder):
        current.decoder.eval()
    condition, null = encoder.encode(["red fox"]), encoder.null()
    condition2, null2 = decoder.encode(["red fox"]), decoder.null()
    assert torch.equal(condition.embeddings, condition2.embeddings)
    assert torch.equal(null.embeddings, null2.embeddings)
    kwargs = dict(height=8, width=12, steps=2, cfg_scale=3., seed=42, device="cpu", sampler="euler")
    model.eval().requires_grad_(False)
    torch.testing.assert_close(sample(model, cfg, condition, null, **kwargs),
                               sample(restored, loaded["config"], condition2, null2, **kwargs),
                               rtol=0, atol=2e-7)
    model.train().requires_grad_(True)
    restored.train().requires_grad_(True)
    encoder.decoder.train().requires_grad_(True)
    decoder.decoder.train().requires_grad_(True)
    resumed = torch.optim.AdamW(list(restored.parameters()) + list(decoder.decoder.parameters()), lr=1e-3)
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    torch.testing.assert_close(update(model, cfg, encoder, optimizer),
                               update(restored, loaded["config"], decoder, resumed),
                               rtol=1e-6, atol=1e-7)
    for current, reloaded in ((model, restored), (encoder.decoder, decoder.decoder)):
        for key, value in current.state_dict().items():
            torch.testing.assert_close(value, reloaded.state_dict()[key], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decoder_export_precision_is_explicit(tmp_path, dtype):
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / "bundle.safetensors", dtype=dtype,
                      text_decoder=decoder_artifact(encoder.decoder))
    state, config = read_decoder_artifact(path)
    assert config["model_type"] == "qwen3_vl_text"
    assert all(tensor.dtype == dtype for tensor in state.values())
    loaded = load_components(path, dtype=torch.float32)
    for key, value in encoder.decoder.state_dict().items():
        assert torch.equal(value.to(dtype).float(), loaded["text_encoder"].decoder.state_dict()[key])


@pytest.mark.parametrize("sharded", [False, True])
def test_convrot_export_preserves_trained_decoder(tmp_path, sharded):
    from core.training.iris_full_export import export_iris_full_checkpoint
    model, cfg, encoder = fixture(tmp_path)
    encoder.decoder.requires_grad_(True)
    update(model, cfg, encoder, torch.optim.AdamW(encoder.decoder.parameters(), lr=1e-3))
    path = save_model(model, cfg, tmp_path / "step.safetensors",
                      text_decoder=decoder_artifact(encoder.decoder),
                      max_shard_bytes=100000 if sharded else None)
    published = export_iris_full_checkpoint(path, tmp_path)
    loaded = load_components(published / "iris_3b_int8_convrot.safetensors", dtype=torch.float32)
    assert any(value.dtype == torch.int8 for value in loaded["transformer"].state_dict().values())
    for key, value in encoder.decoder.state_dict().items():
        assert torch.equal(value, loaded["text_encoder"].decoder.state_dict()[key])


@pytest.mark.parametrize("defect", ["undeclared", "undeclared_no_config", "empty", "config_missing", "invalid_flag",
    "config_list", "config_arch", "unknown_component", "missing_key", "wrong_shape", "integer", "nan", "rope"])
def test_malformed_bundle_refusal_before_decoder_mutation(tmp_path, defect):
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / "bundle.safetensors",
                      text_decoder=decoder_artifact(encoder.decoder))
    tensors, metadata = read_state_dict(path)
    keys = [key for key in tensors if key.startswith("text_encoder.")]
    if defect == "undeclared": metadata["has_text_encoder"] = "false"
    elif defect == "undeclared_no_config":
        metadata["has_text_encoder"] = "false"; metadata.pop(CONFIG_KEY)
    elif defect == "empty": tensors = {k: v for k, v in tensors.items() if not k.startswith("text_encoder.")}
    elif defect == "config_missing": metadata.pop(CONFIG_KEY)
    elif defect == "invalid_flag": metadata["has_text_encoder"] = "yes"
    elif defect == "config_list": metadata[CONFIG_KEY] = "[]"
    elif defect == "config_arch": metadata[CONFIG_KEY] = json.dumps({"model_type": "qwen3"})
    elif defect == "unknown_component": tensors["vision_encoder.extra"] = torch.ones(1)
    elif defect == "missing_key": tensors.pop(keys[0])
    elif defect == "wrong_shape": tensors[keys[0]] = torch.ones(1)
    elif defect == "integer": tensors[keys[0]] = tensors[keys[0]].to(torch.int8)
    elif defect == "nan": tensors[keys[0]] = torch.full_like(tensors[keys[0]], float("nan"))
    elif defect == "rope":
        config = json.loads(metadata[CONFIG_KEY]); config["rope_parameters"]["rope_theta"] *= 2
        metadata[CONFIG_KEY] = json.dumps(config)
    save_file(tensors, path, metadata=metadata)
    before = {key: value.clone() for key, value in encoder.decoder.state_dict().items()}
    with pytest.raises(ValueError):
        if defect == "unknown_component": load_model(path, dtype=torch.float32)
        else: restore_component(encoder, read_decoder_artifact(path))
    assert all(torch.equal(value, encoder.decoder.state_dict()[key]) for key, value in before.items())


@pytest.mark.parametrize("defect", ["declaration", "weight_map", "outside"])
def test_shard_decoder_declarations_and_mapping_are_strict(tmp_path, defect):
    model, cfg, encoder = fixture(tmp_path)
    path = Path(save_model(model, cfg, tmp_path / "bundle.safetensors",
        text_decoder=decoder_artifact(encoder.decoder), max_shard_bytes=100000))
    index = json.loads(path.read_text(encoding="utf-8"))
    key = next(k for k in index["weight_map"] if k.startswith("text_encoder."))
    if defect == "declaration": index["metadata"][CONFIG_KEY] = "{}"
    elif defect == "weight_map": index["weight_map"].pop(key)
    else: index["weight_map"][key] = "../escape.safetensors"
    path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError): read_decoder_artifact(path)


def test_export_decoder_nonfinite_and_overflow_refused(tmp_path):
    model, cfg, encoder = fixture(tmp_path)
    state, config = decoder_artifact(encoder.decoder)
    key = next(iter(state))
    for value in (float("nan"), 1e10):
        changed = dict(state); changed[key] = torch.full_like(state[key], value)
        with pytest.raises(ValueError):
            save_model(model, cfg, tmp_path / "bad.safetensors", dtype=torch.float16,
                       text_decoder=(changed, config))
        assert not (tmp_path / "bad.safetensors").exists()


@pytest.mark.parametrize("key", ["has_text_encoder", CONFIG_KEY])
def test_extra_metadata_cannot_forge_decoder_declaration(tmp_path, key):
    model, cfg, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="cannot override"):
        save_model(model, cfg, tmp_path / "bad.safetensors", extra_metadata={key: "true"})


def test_decoder_identity_changes_with_bundled_weight_update(tmp_path):
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / "first.safetensors",
                      text_decoder=decoder_artifact(encoder.decoder))
    first = load_components(path, dtype=torch.float32)["text_encoder"]
    encoder.decoder.requires_grad_(True)
    update(model, cfg, encoder, torch.optim.AdamW(encoder.decoder.parameters(), lr=1e-3))
    path = save_model(model, cfg, tmp_path / "second.safetensors",
                      text_decoder=decoder_artifact(encoder.decoder))
    second = load_components(path, dtype=torch.float32)["text_encoder"]
    assert first._iris_decoder_checkpoint_identity != second._iris_decoder_checkpoint_identity


def test_real_full_trainer_consumes_bundle_and_separates_frozen_prompt_cache(tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.ops.iris_3b_ops import text_cache_identity
    model, cfg, encoder = fixture(tmp_path)
    initial = save_model(model, cfg, tmp_path / "initial.safetensors",
                         text_decoder=decoder_artifact(encoder.decoder))
    encoder.decoder.requires_grad_(True)
    update(model, cfg, encoder, torch.optim.AdamW(encoder.decoder.parameters(), lr=1e-3))
    updated = save_model(model, cfg, tmp_path / "updated.safetensors",
                         text_decoder=decoder_artifact(encoder.decoder))
    identities = []
    for path in (initial, updated):
        owner = FullParameterTrainer(model_path=path, output_dir=str(tmp_path / "run"),
            device="cpu", weight_dtype="fp32", training_dtype="fp32", mixed_precision=False,
            attention_backend="native", train_text_encoder=False)
        try:
            identities.append(owner.iris_text_cache_identity)
            assert identities[-1] != text_cache_identity(owner.iris_3b_encoder.cfg)
            assert not any(p.requires_grad for p in owner.text_encoder.parameters())
            if path == updated:
                for key, value in encoder.decoder.state_dict().items():
                    assert torch.equal(value, owner.text_encoder.state_dict()[key])
        finally:
            owner.cleanup()
    assert identities[0] != identities[1]


@pytest.mark.parametrize("defect", ["missing", "shape"])
def test_convrot_export_refuses_invalid_declared_decoder_geometry(tmp_path, defect):
    from core.training.iris_full_export import export_iris_full_checkpoint
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / "bundle.safetensors",
                      text_decoder=decoder_artifact(encoder.decoder))
    tensors, metadata = read_state_dict(path)
    key = next(key for key in tensors if key.startswith("text_encoder."))
    if defect == "missing": tensors.pop(key)
    else: tensors[key] = torch.ones(1)
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="declared decoder"):
        export_iris_full_checkpoint(path, tmp_path)
    assert not (tmp_path / "exports" / "int8_convrot").exists()
