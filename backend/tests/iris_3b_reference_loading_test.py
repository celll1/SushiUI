"""Real local source factory, immutable budgets and API/YAML contract."""
from pathlib import Path

import pytest
import torch
import yaml

from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_reference_encoder_test import references
from core.models.iris_3b.loader import save_model, load_reference_training_components
from core.models.iris_3b.text_artifacts import decoder_artifact
from core.models.iris_3b.runtime import training_loss


@pytest.mark.parametrize('decoder,sharded', [(False, False), (True, False), (True, True)])
def test_native_and_learned_decoder_factory_preserves_real_vision_conditioning(tmp_path, decoder, sharded):
    model, cfg, encoder = fixture(tmp_path)
    if decoder:
        with torch.no_grad():
            encoder.decoder.embed_tokens.weight.add_(.1)
    path = save_model(model, cfg, tmp_path / 'base.safetensors',
        text_decoder=decoder_artifact(encoder.decoder) if decoder else None,
        max_shard_bytes=100000 if sharded else None)
    components = load_reference_training_components(path, dtype=torch.float32, max_reference_tokens=8)
    loaded = components['text_encoder']
    assert loaded.max_reference_tokens == 8
    assert loaded.decoder is loaded.reference_model.language_model
    assert components['reference_recipe'] == encoder.conditioning_recipe()
    for source, target in ((encoder.decoder, loaded.decoder), (encoder.vision, loaded.vision)):
        for key, value in source.state_dict().items():
            assert torch.equal(value, target.state_dict()[key])
    expected = encoder.encode(['red fox'], [references()])
    actual = loaded.encode(['red fox'], [references()])
    torch.testing.assert_close(actual.embeddings, expected.embeddings, rtol=0, atol=0)
    assert torch.equal(actual.mask, expected.mask)
    loaded.vision.requires_grad_(True).train()
    live = loaded.encode_training(['red fox'], [references()])
    loss = training_loss(components['transformer'], components['config'], torch.zeros(1,3,8,12),
        live.embeddings, live.mask, noise=torch.ones(1,3,8,12), timestep_idx=torch.tensor([500])).loss
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().any() for p in loaded.vision.parameters())
    assert all(p.grad is None for p in loaded.decoder.parameters())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('budget', [None, 8])
def test_reference_bundle_factory_auto_or_equal_explicit_budget(tmp_path, budget):
    model, cfg, encoder = fixture(tmp_path)
    with torch.no_grad():
        encoder.vision.patch_embed.proj.weight.add_(.1)
    path = save_model(model, cfg, tmp_path / 'reference.safetensors', reference_encoder=encoder)
    loaded = load_reference_training_components(path, dtype=torch.float32, max_reference_tokens=budget)
    assert loaded['text_encoder'].max_reference_tokens == 8
    assert loaded['reference_recipe'] == encoder.conditioning_recipe()
    assert loaded['text_encoder']._iris_vision_checkpoint_identity
    for key, value in encoder.vision.state_dict().items():
        assert torch.equal(value, loaded['text_encoder'].vision.state_dict()[key])


@pytest.mark.parametrize('budget', [0, -1, True, 1.5, '8'])
def test_bad_budget_rejected_before_source_or_backbone_load(tmp_path, monkeypatch, budget):
    from core.models.iris_3b import loader
    monkeypatch.setattr(loader, 'inspect_package', lambda *a, **k: pytest.fail('must validate budget before inspection'))
    with pytest.raises(ValueError, match='iris_reference_max_tokens'):
        loader.load_reference_training_components('missing', max_reference_tokens=budget)


def test_mismatched_bundle_budget_refused_before_component_tensor_read(tmp_path, monkeypatch):
    from core.models.iris_3b import reference_artifacts, loader
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'reference.safetensors', reference_encoder=encoder)
    monkeypatch.setattr(reference_artifacts, 'read_reference_artifact', lambda *a, **k: pytest.fail('must reject before tensor read'))
    monkeypatch.setattr(loader, 'load_model', lambda *a, **k: pytest.fail('must reject before backbone load'))
    with pytest.raises(ValueError, match='immutable bundle recipe'):
        load_reference_training_components(path, max_reference_tokens=9)


def test_native_auto_budget_is_central_limit_within_real_local_context(tmp_path):
    from api.param_defaults import IRIS_REFERENCE_DEFAULTS
    from core.models.iris_3b.vendor.text.qwen3_vl import _PROMPT_PREFIX
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'base.safetensors')
    loaded = load_reference_training_components(path, dtype=torch.float32)
    available = encoder.decoder.config.max_position_embeddings - cfg.text_encoder.max_length - len(
        encoder.processor.tokenizer.encode(_PROMPT_PREFIX, add_special_tokens=False))
    assert loaded['text_encoder'].max_reference_tokens == min(IRIS_REFERENCE_DEFAULTS['max_reference_tokens'], available)
    assert loaded['reference_recipe']['max_reference_tokens'] == loaded['text_encoder'].max_reference_tokens


def test_over_context_budget_refused_before_backbone_or_qwen_weights(tmp_path, monkeypatch):
    from core.models.iris_3b import loader
    from transformers import Qwen3VLForConditionalGeneration
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'base.safetensors')
    monkeypatch.setattr(loader, 'load_model', lambda *a, **k: pytest.fail('must reject before RGB weights'))
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, 'from_pretrained', lambda *a, **k: pytest.fail('must reject before Qwen weights'))
    with pytest.raises(ValueError, match='context capacity'):
        load_reference_training_components(path, max_reference_tokens=encoder.decoder.config.max_position_embeddings)


@pytest.mark.parametrize('budget', [None, 8, 2048])
@pytest.mark.parametrize('method', ['full_finetune', 'lora', 'relora', 'controlnet'])
def test_api_default_openapi_yaml_edit_roundtrip_without_active_flags(tmp_path, budget, method):
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    model, cfg, _ = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'base.safetensors')
    request = TrainingRunCreateRequest(base_model_path=path, training_method=method,
        iris_reference_max_tokens=budget, total_steps=2)
    name = 'generate_' + method + '_config'
    generated = yaml.safe_load(getattr(TrainingConfigGenerator, name)(request.model_dump(),
        run_name='refs', base_model_path=path, output_dir=str(tmp_path / 'run')))
    process = generated['config']['process'][0]
    assert process['train']['iris_reference_max_tokens'] == budget
    restored = _extract_request_params_from_yaml(process, job=method)
    assert restored['iris_reference_max_tokens'] == budget
    assert TrainingRunCreateRequest(**dict(restored, training_method=method)).iris_reference_max_tokens == budget
    schema = yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    declared = schema['components']['schemas']['TrainingRunCreateRequest']['properties']['iris_reference_max_tokens']
    runtime = TrainingRunCreateRequest.model_json_schema()['properties']['iris_reference_max_tokens']
    assert declared['default'] == runtime['default'] == TRAINING_DEFAULTS['iris_reference_max_tokens'] is None
    assert declared['minimum'] == runtime['anyOf'][0]['minimum'] == 1
    assert declared['nullable'] and runtime['anyOf'][1]['type'] == 'null'


@pytest.mark.parametrize('budget', [True, '8', 8.5, 0, -1])
def test_public_budget_is_strict_even_without_active_reference_flags(budget):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(base_model_path='M:/model/iris-3b', training_method='full_finetune', iris_reference_max_tokens=budget)


def test_bundle_budget_inherits_beyond_arbitrary_api_caps(tmp_path):
    from api.routes import TrainingRunCreateRequest
    model, cfg, encoder = fixture(tmp_path)
    encoder.max_reference_tokens = 100000
    path = save_model(model, cfg, tmp_path / 'large_budget.safetensors', reference_encoder=encoder)
    assert TrainingRunCreateRequest(base_model_path=path, training_method='full_finetune',
        iris_reference_max_tokens=100000).iris_reference_max_tokens == 100000
    loaded = load_reference_training_components(path, dtype=torch.float32)
    assert loaded['text_encoder'].max_reference_tokens == 100000
    expected = encoder.encode(['red fox'], [references()])
    actual = loaded['text_encoder'].encode(['red fox'], [references()])
    torch.testing.assert_close(actual.embeddings, expected.embeddings, rtol=0, atol=0)
