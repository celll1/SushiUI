"""Dense decoder adapter updates, artifact identity and generation ownership."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors.torch import load_file, save_file
from core.adapters import AdapterIncompatible
from core.models.iris_3b.lora import generation_adapters, TEXT_ADAPTER_CONFIG, declared_branch_count, normalise_lora_state_dict
from core.models.iris_3b.runtime import training_loss
from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
from iris_3b_text_artifacts_test import fixture as text_fixture
from iris_3b_training_test import fixture as trainer_fixture
from iris_3b_full_trainer_test import cpu_threads


def trained_adapter(tmp_path, algorithm="lora", decompose=False, mixed=False, checkpointing=False):
    model, cfg, encoder = text_fixture(tmp_path)
    base_model, base_encoder = deepcopy(model), deepcopy(encoder)
    owner, _, _, _ = trainer_fixture()
    owner.transformer, owner.iris_3b_config = model, cfg
    owner.text_encoder, owner.iris_3b_encoder = encoder.decoder, encoder
    owner.is_iris_3b = True
    owner.train_unet = mixed
    owner.train_text_encoder = True
    owner.config = dict(train_adapter=False, text_encoder_lr=.0003)
    owner.text_encoder_lr = .0003
    owner.adapter_algorithm, owner.weight_decompose = algorithm, decompose
    owner.output_dtype, owner.lora_dropout = torch.float32, 0.
    owner.gradient_checkpointing = checkpointing
    adapter = Iris3BLoRAAdapter(owner, 4, 6, torch.float32)
    layers = {}
    if mixed:
        adapter.apply_lora_to_unet(layers)
    count = adapter.apply_lora_to_text_encoders(layers)
    assert count == 14
    groups = adapter.arch_param_groups(layers)
    te_group = next(group for group in groups if group["component"] == "text_encoder_1")
    assert te_group["lr"] == .0003
    optimizer = torch.optim.AdamW(groups)
    encoded = encoder.encode_training(["red fox", "blue dog"])
    loss = training_loss(model, cfg, torch.zeros(2, 3, 8, 12), encoded.embeddings, encoded.mask,
                         noise=torch.ones(2, 3, 8, 12), timestep_idx=torch.tensor([250, 750])).loss
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().any() for p in te_group["params"])
    optimizer.step()
    if not mixed:
        assert all(not parameter.requires_grad for parameter in model.parameters())
        assert all(torch.equal(value, model.state_dict()[key]) for key,value in base_model.state_dict().items())
    encoder.decoder.eval()
    model.eval()
    expected = encoder.encode(["red fox"])
    original = base_encoder.encode(["red fox"])
    assert not torch.equal(expected.embeddings, original.embeddings)
    path = tmp_path / "text-adapter.safetensors"
    adapter.save_checkpoint(layers, 1, 1, path)
    resumed = deepcopy(owner)
    resumed.transformer = deepcopy(base_model)
    resumed.iris_3b_encoder = deepcopy(base_encoder)
    resumed.text_encoder = resumed.iris_3b_encoder.decoder
    resumed.lora_rank, resumed.lora_alpha, resumed.log_prefix = 4, 6, "[Iris text adapter test]"
    resumed.adapter = Iris3BLoRAAdapter(resumed, 4, 6, torch.float32)
    resumed.lora_layers = {}
    if mixed:
        resumed.adapter.apply_lora_to_unet(resumed.lora_layers)
    resumed.adapter.apply_lora_to_text_encoders(resumed.lora_layers)
    from core.training.lora_trainer import LoRATrainer
    assert LoRATrainer.load_checkpoint(resumed, str(path)) == 1
    resumed.text_encoder.eval()
    torch.testing.assert_close(resumed.iris_3b_encoder.encode(["red fox"]).embeddings,
                               expected.embeddings, rtol=0, atol=0)
    return model, cfg, encoder, base_model, base_encoder, path, expected, original


@pytest.mark.parametrize("algorithm,decompose", [("lora", False), ("loha", False), ("lokr", False),
                                                ("lora", True), ("loha", True), ("lokr", True)])
def test_decoder_adapter_train_save_generate_and_restore(tmp_path, algorithm, decompose):
    _, _, _, model, encoder, path, expected, original = trained_adapter(tmp_path, algorithm, decompose)
    before = dict(encoder.decoder.named_modules())
    raw = load_file(path)
    assert declared_branch_count(raw) == 14
    assert declared_branch_count(raw, ("transformer",)) == 0
    assert len(normalise_lora_state_dict(raw)) == 14
    assert all(key.startswith("text_encoder.layers.") for key in normalise_lora_state_dict(raw))
    with generation_adapters(model, [{"path": str(path), "strength": 1.}],
                             decoder=encoder.decoder, resolve_path=lambda p: p) as session:
        assert session.has_text_adapters
        torch.testing.assert_close(encoder.encode(["red fox"]).embeddings, expected.embeddings, rtol=2e-5, atol=2e-6)
    assert all(dict(encoder.decoder.named_modules())[name] is module for name, module in before.items())
    torch.testing.assert_close(encoder.encode(["red fox"]).embeddings, original.embeddings, rtol=0, atol=0)


def test_decoder_adapter_checkpointing_retains_branch_gradients(tmp_path):
    trained_adapter(tmp_path, checkpointing=True)


def test_decoder_configuration_refusal_is_atomic(tmp_path):
    _, _, _, model, encoder, path, _, _ = trained_adapter(tmp_path)
    with pytest.raises(AdapterIncompatible, match="loaded Qwen"):
        with generation_adapters(model, [{"path": str(path)}], resolve_path=lambda p: p):
            pass
    from safetensors import safe_open
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata()
    config = json.loads(metadata[TEXT_ADAPTER_CONFIG])
    config["rope_theta"] = 1234
    metadata[TEXT_ADAPTER_CONFIG] = json.dumps(config)
    bad = tmp_path / "wrong.safetensors"
    save_file(load_file(path), bad, metadata=metadata)
    before = dict(encoder.decoder.named_modules())
    with pytest.raises(AdapterIncompatible, match="configuration does not match"):
        with generation_adapters(model, [{"path": str(path)}, {"path": str(bad)}],
                                 decoder=encoder.decoder, resolve_path=lambda p: p):
            pass
    assert all(dict(encoder.decoder.named_modules())[name] is module for name, module in before.items())


def test_decoder_step_range_and_component_selection(tmp_path):
    _, _, _, model, encoder, path, expected, original = trained_adapter(tmp_path, mixed=True)
    configs = [{"path": str(path), "step_range": [500, 1000]}]
    with generation_adapters(model, configs, decoder=encoder.decoder, resolve_path=lambda p: p) as session:
        session.set_step(0, 4)
        assert not any(session.text_adapter_state(0, 4))
        torch.testing.assert_close(encoder.encode(["red fox"]).embeddings, original.embeddings, rtol=0, atol=0)
        session.set_step(2, 4)
        assert all(session.text_adapter_state(2, 4))
        torch.testing.assert_close(encoder.encode(["red fox"]).embeddings, expected.embeddings, rtol=2e-5, atol=2e-6)
    with generation_adapters(model, [{"path": str(path), "apply_to_text_encoder": False}],
                             decoder=encoder.decoder, resolve_path=lambda p: p) as session:
        assert not session.has_text_adapters
        torch.testing.assert_close(encoder.encode(["red fox"]).embeddings, original.embeddings, rtol=0, atol=0)


@pytest.mark.parametrize("nag", [False, True])
def test_generation_pipeline_refreshes_only_text_activation_changes(tmp_path, nag):
    _, cfg, _, model, encoder, path, _, _ = trained_adapter(tmp_path)
    from core.pipeline_backends.iris_3b import Iris3BMixin
    from iris_3b_generation_test import request
    pipeline = Iris3BMixin()
    pipeline.device, pipeline.cancel_requested = "cpu", False
    pipeline.iris_3b_components = dict(transformer=model, config=cfg, text_encoder=encoder)
    calls = []
    native_encode = encoder.encode
    def encode(prompts):
        result = native_encode(prompts)
        calls.append((tuple(prompts), result.embeddings.clone()))
        return result
    encoder.encode = encode
    values = request() | dict(steps=4, negative_prompt="blue dog", nag_enable=nag,
        nag_negative_prompt="red dog", loras=[dict(path=str(path), step_range=[500, 1000])])
    image, seed, _ = pipeline._generate_txt2img_iris_3b(values)
    assert image.size == (8, 12)
    positive_calls = [row for row in calls if row[0] == ("red fox",)]
    assert len(positive_calls) == 2
    assert not torch.equal(positive_calls[0][1], positive_calls[1][1])
    for prompt in ["blue dog"] + (["red dog"] if nag else []):
        rows = [row[1] for row in calls if row[0] == (prompt,)]
        assert len(rows) == 2 and not torch.equal(rows[0], rows[1])
    assert not any("CompositeAdapter" in type(module).__name__ for module in encoder.decoder.modules())
    calls.clear()
    pipeline._generate_txt2img_iris_3b(request())
    base = next(row[1] for row in calls if row[0] == ("red fox",))
    torch.testing.assert_close(base, positive_calls[0][1], rtol=0, atol=0)


@pytest.mark.parametrize("mutation", ["missing_config", "foreign_config", "missing_branches", "changed_scope"])
def test_resume_text_identity_and_scope_are_validated_before_weights(tmp_path, mutation):
    _, _, _, _, encoder, path, _, _ = trained_adapter(tmp_path)
    from types import SimpleNamespace
    from safetensors import safe_open
    from core.models.iris_3b.lora import validate_text_adapter_resume
    raw = load_file(path)
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata()
    owner = SimpleNamespace(text_encoder=encoder.decoder,
                            lora_layers={name.split(".")[0]: None for name in raw})
    validate_text_adapter_resume(owner, metadata, raw)
    if mutation == "missing_config":
        metadata.pop(TEXT_ADAPTER_CONFIG)
    elif mutation == "foreign_config":
        config = json.loads(metadata[TEXT_ADAPTER_CONFIG])
        config["rope_theta"] = 1234
        metadata[TEXT_ADAPTER_CONFIG] = json.dumps(config)
    elif mutation == "missing_branches":
        raw.clear()
    else:
        owner.lora_layers.clear()
    before = {key: value.clone() for key, value in encoder.decoder.state_dict().items()}
    with pytest.raises(ValueError, match="Iris text adapter"):
        validate_text_adapter_resume(owner, metadata, raw)
    assert all(torch.equal(value, encoder.decoder.state_dict()[key]) for key, value in before.items())


@pytest.mark.parametrize("failure", ["cancel", "encoder_error"])
def test_pipeline_failure_restores_decoder_slots_and_offloads(tmp_path, failure):
    _, cfg, _, model, encoder, path, _, original = trained_adapter(tmp_path)
    from core.pipeline_backends.iris_3b import Iris3BMixin
    from core.models.iris_3b.runtime import IrisCancelled
    from iris_3b_generation_test import request
    pipeline = Iris3BMixin()
    pipeline.device, pipeline.cancel_requested = "cpu", False
    pipeline.iris_3b_components = dict(transformer=model, config=cfg, text_encoder=encoder)
    before = dict(encoder.decoder.named_modules())
    native_encode = encoder.encode
    calls = []
    def encode(prompts):
        calls.append(tuple(prompts))
        if failure == "encoder_error" and len(calls) > 2:
            raise RuntimeError("text refresh failed")
        return native_encode(prompts)
    encoder.encode = encode
    def callback(index, total):
        if failure == "cancel" and index == 1:
            pipeline.cancel_requested = True
    exception = IrisCancelled if failure == "cancel" else RuntimeError
    with pytest.raises(exception):
        pipeline._generate_txt2img_iris_3b(request() | dict(steps=4,
            loras=[dict(path=str(path), step_range=[500, 1000])]), step_callback=callback)
    encoder.encode = native_encode
    assert all(dict(encoder.decoder.named_modules())[name] is module for name, module in before.items())
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert all(parameter.device.type == "cpu" for parameter in encoder.decoder.parameters())
    torch.testing.assert_close(encoder.encode(["red fox"]).embeddings, original.embeddings, rtol=0, atol=0)
