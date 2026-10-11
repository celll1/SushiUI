"""Actual dense reference bundles, strict declarations and staged restoration."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open

from iris_3b_full_trainer_test import cpu_threads
from iris_3b_native_test import fixture_model
from iris_3b_reference_encoder_test import save_reference_package, references
from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
from core.models.iris_3b.reference_artifacts import (RECIPE_KEY, FLAG_KEY, PREFIX, reference_artifact,
    export_component, prepare_component, restore_components, read_recipe, read_reference_artifact)
from core.models.iris_3b.text_artifacts import decoder_artifact, read_decoder_artifact
from core.models.iris_3b.loader import save_model, load_components, load_reference_components
from core.models.iris_3b.runtime import sample, training_loss


def fixture(tmp_path):
    model, cfg, _, _ = fixture_model()
    cfg.text_encoder = save_reference_package(tmp_path / 'encoder')
    encoder = IrisReferenceTextEncoder(cfg.text_encoder, max_reference_tokens=8)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 2 and not parameter.abs().any():
                torch.nn.init.normal_(parameter, std=.03)
    model.requires_grad_(False).eval()
    return model, cfg, encoder


def optimizer(encoder):
    encoder.decoder.requires_grad_(True).train()
    encoder.vision.requires_grad_(True).train()
    return torch.optim.AdamW(list(encoder.decoder.parameters()) + list(encoder.vision.parameters()), lr=.001)


def update(model, cfg, encoder, owner):
    owner.zero_grad()
    condition = encoder.encode_training(['red fox'], [references()])
    loss = training_loss(model, cfg, torch.zeros(1, 3, 8, 12), condition.embeddings, condition.mask,
                         noise=torch.ones(1, 3, 8, 12), timestep_idx=torch.tensor([500])).loss
    loss.backward()
    for module in (encoder.decoder, encoder.vision):
        assert any(p.grad is not None and p.grad.abs().any() for p in module.parameters())
    owner.step()
    return loss.detach()


@pytest.mark.parametrize('sharded', [False, True])
def test_trained_bundle_conditioning_sampling_and_next_optimizer_step(tmp_path, sharded):
    model, cfg, encoder = fixture(tmp_path)
    owner = optimizer(encoder)
    update(model, cfg, encoder, owner)
    update(model, cfg, encoder, owner)
    state = deepcopy(owner.state_dict())
    path = save_model(model, cfg, tmp_path / 'reference.safetensors', reference_encoder=encoder,
                      max_shard_bytes=100000 if sharded else None)
    loaded = load_reference_components(path, dtype=torch.float32)
    restored = loaded['text_encoder']
    assert restored._iris_vision_checkpoint_identity
    assert restored._iris_decoder_checkpoint_identity
    assert loaded['reference_recipe'] == encoder.conditioning_recipe()
    for actual, expected in ((restored.vision, encoder.vision), (restored.decoder, encoder.decoder)):
        for key, value in expected.state_dict().items():
            assert torch.equal(actual.state_dict()[key], value), key
    encoder.decoder.eval();encoder.vision.eval()
    positive, null = encoder.encode(['red fox'], [references()]), encoder.null()
    actual = restored.encode(['red fox'], [references()])
    torch.testing.assert_close(actual.embeddings, positive.embeddings, rtol=0, atol=0)
    kwargs = dict(height=8, width=12, steps=2, cfg_scale=3., seed=42, device='cpu', sampler='euler')
    expected_pixels = sample(model, cfg, positive, null, **kwargs)
    actual_pixels = sample(loaded['transformer'], loaded['config'], actual, restored.null(), **kwargs)
    torch.testing.assert_close(actual_pixels, expected_pixels, rtol=0, atol=2e-7)
    resumed = optimizer(restored)
    resumed.load_state_dict(state)
    owner_encoder_groups = {id(p) for group in resumed.param_groups for p in group['params']}
    assert owner_encoder_groups == {id(p) for p in list(restored.decoder.parameters()) + list(restored.vision.parameters())}
    torch.testing.assert_close(update(model, cfg, encoder, owner),
                               update(loaded['transformer'], loaded['config'], restored, resumed),
                               rtol=1e-6, atol=1e-7)
    for actual_module, expected_module in ((restored.vision, encoder.vision), (restored.decoder, encoder.decoder)):
        for key, value in expected_module.state_dict().items():
            torch.testing.assert_close(actual_module.state_dict()[key], value, rtol=2e-5, atol=1e-6)
    assert not torch.cuda.is_initialized()


def snapshot(encoder):
    return [{key: value.clone() for key, value in module.state_dict().items()}
            for module in (encoder.vision, encoder.decoder)]


def unchanged(encoder, before):
    for module, expected in zip((encoder.vision, encoder.decoder), before):
        for key, value in expected.items():
            assert torch.equal(module.state_dict()[key], value), key


@pytest.mark.parametrize('bad', ['vision_shape', 'vision_nan', 'decoder_shape', 'decoder_nan', 'recipe'])
def test_validate_both_components_before_any_mutation(tmp_path, bad):
    _, cfg, source = fixture(tmp_path)
    target = IrisReferenceTextEncoder(cfg.text_encoder, max_reference_tokens=8)
    before = snapshot(target)
    vision = deepcopy(reference_artifact(source))
    decoder = deepcopy(decoder_artifact(source.decoder))
    if bad == 'recipe':
        vision[1]['image_processor']['image_mean'] = [.1, .2, .3]
    else:
        state = vision[0] if bad.startswith('vision') else decoder[0]
        key = next(iter(state))
        if bad.endswith('shape'):
            state[key] = torch.ones(1)
        else:
            state[key].view(-1)[0] = float('nan')
    with pytest.raises(ValueError):
        restore_components(target, vision, decoder)
    unchanged(target, before)
    assert not hasattr(target, '_iris_vision_checkpoint_identity')
    assert not hasattr(target, '_iris_decoder_checkpoint_identity')


@pytest.mark.parametrize('exception', [RuntimeError, KeyboardInterrupt])
def test_apply_failure_restores_both_weights_and_parameter_ownership(tmp_path, monkeypatch, exception):
    _, cfg, source = fixture(tmp_path)
    target = IrisReferenceTextEncoder(cfg.text_encoder, max_reference_tokens=8)
    before = snapshot(target)
    identities = [id(p) for module in (target.vision, target.decoder) for p in module.parameters()]
    with torch.no_grad():
        for parameter in source.reference_model.parameters():
            parameter.add_(.01)
    target._iris_vision_checkpoint_identity = 'previous-vision'
    target._iris_decoder_checkpoint_identity = 'previous-decoder'
    original = target.decoder.load_state_dict
    def failed(*args, **kwargs):
        original(*args, **kwargs)
        raise exception('injected after decoder copy')
    monkeypatch.setattr(target.decoder, 'load_state_dict', failed)
    with pytest.raises(exception, match='injected after decoder copy'):
        restore_components(target, reference_artifact(source), decoder_artifact(source.decoder))
    unchanged(target, before)
    assert identities == [id(p) for module in (target.vision, target.decoder) for p in module.parameters()]
    assert target._iris_vision_checkpoint_identity == 'previous-vision'
    assert target._iris_decoder_checkpoint_identity == 'previous-decoder'


@pytest.mark.parametrize('field,value', [('schema_version', True), ('order', 'reversed'),
    ('null_policy', 'keep-images'), ('max_reference_tokens', 0), ('image_token_id', True)])
def test_invalid_recipe_fields_refuse(tmp_path, field, value):
    _, _, encoder = fixture(tmp_path)
    recipe = encoder.conditioning_recipe();recipe[field] = value
    with pytest.raises(ValueError):
        read_recipe({RECIPE_KEY: json.dumps(recipe)})


@pytest.mark.parametrize('bad', ['unknown', 'duplicate', 'oversized', 'taps', 'std', 'out_dim'])
def test_recipe_shape_duplicates_and_bounds_refuse(tmp_path, bad):
    _, _, encoder = fixture(tmp_path)
    recipe = encoder.conditioning_recipe()
    if bad == 'unknown':recipe['unknown'] = 1
    if bad == 'taps':recipe['vision_config']['deepstack_visual_indexes'] = [{}]
    if bad == 'std':recipe['image_processor']['image_std'][0] = 0
    if bad == 'out_dim':recipe['vision_config']['out_hidden_size'] = 64
    raw = json.dumps(recipe)
    if bad == 'duplicate':raw = raw[:-1] + ', "schema_version": 1}'
    if bad == 'oversized':raw = ' ' * (1048576 + 1)
    with pytest.raises(ValueError):
        read_recipe({RECIPE_KEY: raw})


@pytest.mark.parametrize('bad', ['missing', 'extra', 'shape', 'dtype', 'nan', 'overflow'])
def test_vision_tensor_export_is_strict_and_does_not_publish(tmp_path, bad):
    _, _, encoder = fixture(tmp_path)
    state, recipe = deepcopy(reference_artifact(encoder))
    key = next(iter(state));dtype = None
    if bad == 'missing':state.pop(key)
    if bad == 'extra':state['extra'] = torch.ones(1)
    if bad == 'shape':state[key] = torch.ones(1)
    if bad == 'dtype':state[key] = state[key].to(torch.int8)
    if bad == 'nan':state[key].view(-1)[0] = float('nan')
    if bad == 'overflow':state[key].fill_(1e20);dtype = torch.float16
    with pytest.raises(ValueError):
        export_component((state, recipe), dtype)


def test_public_native_loader_refuses_reference_before_weight_loading_and_legacy_stays_native(tmp_path, monkeypatch):
    from core.models.iris_3b import loader
    model, cfg, encoder = fixture(tmp_path)
    reference = save_model(model, cfg, tmp_path / 'ref.safetensors', reference_encoder=encoder)
    native = save_model(model, cfg, tmp_path / 'native.safetensors')
    assert type(load_components(native, dtype=torch.float32)['text_encoder']).__name__ == 'IrisTextEncoder'
    with pytest.raises(ValueError, match='declared Vision bundle'):
        load_reference_components(native, dtype=torch.float32)
    def forbidden(*args, **kwargs):
        raise AssertionError('Reference bundle reached native weight loading')
    monkeypatch.setattr(loader, 'load_model', forbidden)
    with pytest.raises(ValueError, match='reference-capable loader'):
        load_components(reference, dtype=torch.float32)


@pytest.mark.parametrize('reserved', [RECIPE_KEY, FLAG_KEY])
def test_reference_metadata_cannot_be_injected_via_extra_fields(tmp_path, reserved):
    model, cfg, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match='override architecture declarations'):
        save_model(model, cfg, tmp_path / 'invalid.safetensors', extra_metadata={reserved: 'true'})
    assert not (tmp_path / 'invalid.safetensors').exists()


@pytest.mark.parametrize('bad', ['flag', 'recipe', 'decoder', 'orphan'])
def test_component_declarations_refuse_malformed_bundle(tmp_path, bad):
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'ref.safetensors', reference_encoder=encoder)
    state = load_file(str(path))
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        metadata = handle.metadata()
    if bad == 'flag':metadata[FLAG_KEY] = 'maybe'
    if bad == 'recipe':metadata.pop(RECIPE_KEY)
    if bad == 'decoder':metadata['has_text_encoder'] = 'false'
    if bad == 'orphan':metadata[FLAG_KEY] = 'false'
    save_file(state, str(path), metadata=metadata)
    with pytest.raises(ValueError):
        load_reference_components(path, dtype=torch.float32)


@pytest.mark.parametrize('bad', ['index_recipe', 'shard_flag', 'escape'])
def test_sharded_reference_declarations_and_membership_are_bound(tmp_path, bad):
    model, cfg, encoder = fixture(tmp_path)
    path = Path(save_model(model, cfg, tmp_path / 'ref.safetensors', reference_encoder=encoder, max_shard_bytes=100000))
    index = json.loads(path.read_text(encoding='utf-8'))
    if bad == 'index_recipe':
        recipe = json.loads(index['metadata'][RECIPE_KEY]);recipe['max_reference_tokens'] = 7
        index['metadata'][RECIPE_KEY] = json.dumps(recipe)
        path.write_text(json.dumps(index), encoding='utf-8')
    elif bad == 'escape':
        key = next(iter(index['weight_map']));index['weight_map'][key] = '../outside.safetensors'
        path.write_text(json.dumps(index), encoding='utf-8')
    else:
        shard = path.parent / next(iter(index['weight_map'].values()))
        state = load_file(str(shard))
        with safe_open(str(shard), framework='pt', device='cpu') as handle:
            metadata = handle.metadata()
        metadata[FLAG_KEY] = 'false'
        save_file(state, str(shard), metadata=metadata)
    with pytest.raises(ValueError):
        read_reference_artifact(path)


@pytest.mark.parametrize('hybrid', [False, True])
@pytest.mark.parametrize('sharded', [False, True])
def test_reference_bundle_preserves_loaded_unet_topology_and_rgb_sampling(tmp_path, hybrid, sharded):
    from iris_3b_rewiring_test import fixture as rewired_fixture
    from core.models.iris_3b.residual_unet import restore_topology, stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model, cfg, spec = rewired_fixture()
    cfg.text_encoder = save_reference_package(tmp_path / 'encoder')
    encoder = IrisReferenceTextEncoder(cfg.text_encoder, max_reference_tokens=8)
    if hybrid:
        spec = default_hybrid_spec(spec, stream_widths(cfg.model))
    restore_topology(model, spec)
    model.eval().requires_grad_(False)
    path = save_model(model, cfg, tmp_path / 'rewired-reference.safetensors', reference_encoder=encoder,
                      max_shard_bytes=200000 if sharded else None)
    loaded = load_reference_components(path, dtype=torch.float32)
    assert loaded['transformer']._residual_unet_spec == spec
    condition = encoder.encode(['red fox'], [references()])
    restored = loaded['text_encoder'].encode(['red fox'], [references()])
    kwargs = dict(height=16, width=16, steps=2, cfg_scale=3., seed=17, device='cpu', sampler='euler')
    torch.testing.assert_close(sample(model, cfg, condition, encoder.null(), **kwargs),
        sample(loaded['transformer'], loaded['config'], restored, loaded['text_encoder'].null(), **kwargs),
        rtol=0, atol=2e-7)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_export_dtype_roundtrip_is_explicit_for_both_dense_components(tmp_path, dtype):
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'converted.safetensors', reference_encoder=encoder, dtype=dtype)
    loaded = load_reference_components(path, dtype=torch.float32)['text_encoder']
    assert loaded.conditioning_recipe() == encoder.conditioning_recipe()
    for actual, expected in ((loaded.vision, encoder.vision), (loaded.decoder, encoder.decoder)):
        for key, value in expected.state_dict().items():
            assert torch.equal(actual.state_dict()[key], value.to(dtype).float()), key


def test_target_conversion_overflow_refuses_before_either_component_mutates(tmp_path):
    from dataclasses import replace
    _, cfg, source = fixture(tmp_path)
    target = IrisReferenceTextEncoder(replace(cfg.text_encoder, dtype='float16'), max_reference_tokens=8)
    before = snapshot(target)
    vision = deepcopy(reference_artifact(source))
    next(iter(vision[0].values())).fill_(1e20)
    with pytest.raises(ValueError, match='overflows target dtype'):
        restore_components(target, vision, decoder_artifact(source.decoder))
    unchanged(target, before)


@pytest.mark.parametrize('bad', ['decoder_width', 'decoder_depth', 'context'])
def test_reference_and_decoder_declarations_match_before_encoder_loading(tmp_path, monkeypatch, bad):
    from core.models.iris_3b import reference_encoder
    from core.models.iris_3b.text_artifacts import CONFIG_KEY
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'ref.safetensors', reference_encoder=encoder)
    state = load_file(str(path))
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        metadata = handle.metadata()
    text = json.loads(metadata[CONFIG_KEY])
    key = {'decoder_width': 'hidden_size', 'decoder_depth': 'num_hidden_layers', 'context': 'max_position_embeddings'}[bad]
    text[key] = 64 if bad == 'decoder_width' else 1
    metadata[CONFIG_KEY] = json.dumps(text)
    save_file(state, str(path), metadata=metadata)
    def forbidden(*args, **kwargs):
        raise AssertionError('Invalid reference declaration reached encoder loading')
    monkeypatch.setattr(reference_encoder, 'IrisReferenceTextEncoder', forbidden)
    with pytest.raises(ValueError, match='decoder/conditioning dimensions or context disagree'):
        load_reference_components(path, dtype=torch.float32)


def test_reference_model_cannot_silently_discard_or_rebind_vision_on_reexport(tmp_path):
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'reference.safetensors', reference_encoder=encoder)
    loaded = load_reference_components(path, dtype=torch.float32)
    output = tmp_path / 'reexport.safetensors'
    with pytest.raises(ValueError, match='Vision cannot be discarded'):
        save_model(loaded['transformer'], loaded['config'], output)
    assert not output.exists()
    loaded['text_encoder'].processor.image_processor.image_mean = [.1, .2, .3]
    with pytest.raises(ValueError, match='cannot change its conditioning recipe'):
        save_model(loaded['transformer'], loaded['config'], output, reference_encoder=loaded['text_encoder'])
    assert not output.exists()


def test_reference_encoder_owns_decoder_and_existing_output_survives_failed_export(tmp_path):
    model, cfg, encoder = fixture(tmp_path)
    output = save_model(model, cfg, tmp_path / 'valid.safetensors', reference_encoder=encoder)
    before = Path(output).read_bytes()
    with pytest.raises(ValueError, match='do not supply both'):
        save_model(model, cfg, output, reference_encoder=encoder, text_decoder=decoder_artifact(encoder.decoder))
    assert Path(output).read_bytes() == before
    with torch.no_grad():
        next(encoder.vision.parameters()).view(-1)[0] = float('nan')
    with pytest.raises(ValueError, match='Invalid Iris Vision tensor'):
        save_model(model, cfg, output, reference_encoder=encoder)
    assert Path(output).read_bytes() == before


def test_recipe_special_ids_must_fit_declared_decoder_vocabulary(tmp_path, monkeypatch):
    from core.models.iris_3b import reference_encoder
    model, cfg, encoder = fixture(tmp_path)
    path = save_model(model, cfg, tmp_path / 'ref.safetensors', reference_encoder=encoder)
    state = load_file(str(path))
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        metadata = handle.metadata()
    recipe = json.loads(metadata[RECIPE_KEY]);recipe['image_token_id'] = 999
    metadata[RECIPE_KEY] = json.dumps(recipe)
    save_file(state, str(path), metadata=metadata)
    def forbidden(*args, **kwargs):
        raise AssertionError('Invalid special IDs reached encoder loading')
    monkeypatch.setattr(reference_encoder, 'IrisReferenceTextEncoder', forbidden)
    with pytest.raises(ValueError, match='decoder/conditioning dimensions or context disagree'):
        load_reference_components(path, dtype=torch.float32)
