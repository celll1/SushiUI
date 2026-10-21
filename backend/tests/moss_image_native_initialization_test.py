"""Physical MOSS native/coarse calibration and transactional retirement."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
import torch
from safetensors.torch import save_file

from core.models.moss_image.model import MOSSImageTransformer, MOSSImageScheduler, load_transformer
from core.models.moss_image.residual_unet import native_config, restore_topology, model_topology_metadata
from core.rewiring.spec import build_spec, OPERATORS
from core.rewiring.native_initialization import protected_spec, calibrate_native_unet, coarse_execution
from core.rewiring.fitting import FitExample, InitializationCancelled
from moss_image_native_test import CONFIG


def candidate(tmp_path, *, nested=False, packed=False, zero=False, replay=True):
    torch.manual_seed(94)
    config = dict(CONFIG, num_layers=8 if nested else 4)
    if packed: config.update(dim=256, ffn_dim=256, num_heads=4)
    model = MOSSImageTransformer(**config).eval()
    if zero:
        with torch.no_grad():
            for parameter in model.final_linear_video.parameters(): parameter.zero_()
    if packed:
        from core.models.moss_image.conversion import convert_shard
        source, target = tmp_path/'source.safetensors', tmp_path/'packed.safetensors'
        save_file(model.state_dict(), str(source))
        convert_shard(source, target, config, expected_keys=model.state_dict(), provenance={'test': True})
        model = load_transformer(target, dtype=torch.float32)
    regions = [dict(id='outer', stream='main', parent=None, start_block=1, end_block=7 if nested else 3, down_factor=[2, 2], **OPERATORS)]
    if nested:
        regions.append(dict(id='inner', stream='main', parent='outer', start_block=2, end_block=6, down_factor=[2, 2], **OPERATORS))
    base = build_spec('moss_image', [dict(name='main', block_count=len(model.layers))], regions, native_config(model))
    spec = protected_spec(base) if replay else base
    rng = torch.Generator().manual_seed(111)
    examples = []
    for index in range(3):
        image = torch.randn(1, 8, 4, 4, generator=rng)
        text = torch.randn(1, 5, 16, generator=rng)
        mask = torch.tensor([[True, True, True, index != 1, index == 2]])
        examples.append(FitExample((image, torch.tensor([200.+index*300]), text, mask), {}))
    with torch.no_grad(): original = [predict(model, example.args, example.kwargs).clone() for example in examples]
    restore_topology(model, spec)
    return model, examples, original


def predict(model, args, kwargs):
    return model(*args, **kwargs).sample


def snapshot(model):
    return (deepcopy(model.state_dict()), [(p, p.requires_grad) for p in model.parameters()],
        [(module, module.training) for module in model.modules()], torch.get_rng_state().clone())


def restored(model, before):
    state, flags, modes, rng = before
    assert state.keys() == model.state_dict().keys()
    for name, tensor in state.items(): assert torch.equal(tensor, model.state_dict()[name]), name
    assert all(parameter.requires_grad == flag and parameter.grad is None for parameter, flag in flags)
    assert all(module.training == flag for module, flag in modes)
    assert torch.equal(rng, torch.get_rng_state())


def options(model, **kwargs):
    return dict(parameters=tuple(model.final_linear_video.parameters()), updates=2, learning_rate=.001,
        max_relative_rms=1e-12, accept_rollout=lambda _: False, **kwargs)


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('packed', [False, True])
def test_real_moss_protects_original_then_measures_true_coarse_and_rolls_back(tmp_path, nested, packed):
    model, examples, original = candidate(tmp_path, nested=nested, packed=packed)
    with torch.no_grad():
        for example, expected in zip(examples, original):
            torch.testing.assert_close(predict(model, example.args, example.kwargs), expected, rtol=1e-5, atol=1e-6)
        with coarse_execution(model):
            assert not torch.allclose(predict(model, examples[1].args, {}), original[1], atol=1e-6, rtol=1e-5)
    model.train(); model.layers[0].eval()
    before = snapshot(model); source_seen = []
    def prediction(network, args, kwargs):
        if network._residual_unet_spec is None:
            assert all(torch.equal(value, network.state_dict()[name]) for name, value in before[0].items())
            source_seen.append(1)
        return predict(network, args, kwargs)
    report = calibrate_native_unet(model, examples[:1], examples[1:], prediction, **options(model))
    assert len(source_seen) == 3
    assert not report['accepted'] and report['source_weights_restored'] and report['runtime_teacher']
    assert max(report['held_out_before']) > 1e-6
    restored(model, before)
    assert not torch.cuda.is_initialized()


def rollout(model, example, seed):
    from core.models.moss_image.runtime import sample_latents
    return sample_latents(model, MOSSImageScheduler(), example.args[2], example.args[3],
        negative=torch.zeros_like(example.args[2]), negative_mask=example.args[3],
        height=64, width=64, steps=2, cfg=1., generator=torch.Generator().manual_seed(seed),
        uncond_skip_layers=[], slg_layers=[], slg_scale=0., slg_start=0., slg_stop=1.,
        sampler='euler', schedule_type='uniform')


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('packed', [False, True])
def test_explicit_rollout_acceptance_retires_and_roundtrips_actual_moss(tmp_path, nested, packed):
    model, examples, _ = candidate(tmp_path, nested=nested, packed=packed, zero=True)
    cached = {seed: rollout(model, examples[2], seed).clone() for seed in (13, 41)}
    def accept(network):
        assert all(bool(gate.coarse_only) for gate in network.rewiring_preservation.regions.values())
        return all(torch.equal(rollout(network, examples[2], seed), expected) for seed, expected in cached.items())
    settings = options(model); settings['accept_rollout'] = accept
    report = calibrate_native_unet(model, examples[:1], examples[1:2], predict, **settings)
    assert report['accepted'] and not report['runtime_teacher'] and not report['source_weights_restored']
    assert all(bool(gate.coarse_only) and float(gate.gate.detach()) == 1. for gate in model.rewiring_preservation.regions.values())
    path = tmp_path/'retired.safetensors'
    save_file(model.state_dict(), str(path), metadata=dict(model_type='moss_image',
        moss_image_config=json.dumps(native_config(model)), **model_topology_metadata(model)))
    loaded = load_transformer(path, dtype=torch.float32)
    for seed, expected in cached.items(): assert torch.equal(rollout(loaded, examples[2], seed), expected)
    assert all(bool(gate.coarse_only) for gate in loaded.rewiring_preservation.regions.values())
    assert not hasattr(loaded, '_hybrid_teacher_owner') and not torch.cuda.is_initialized()


@pytest.mark.parametrize('when', ['fit', 'review', 'rollout', 'retirement'])
def test_late_cancel_restores_gates_weights_modes_rng(tmp_path, monkeypatch, when):
    model, examples, _ = candidate(tmp_path, nested=True, zero=True)
    model.train(); model.layers[1].eval(); before = snapshot(model)
    stopped = [False]
    def mark(stage):
        torch.rand(2)
        if when == stage: stopped[0] = True
    def accept(_): mark('rollout'); return True
    if when == 'retirement':
        import core.rewiring.preservation as preservation
        original = preservation.retire_teacher
        def retire(network): original(network); mark('retirement')
        monkeypatch.setattr(preservation, 'retire_teacher', retire)
    settings = options(model); settings.update(accept_rollout=accept,
        progress=lambda _: mark('fit'), review_candidate=lambda *a: mark('review'), cancelled=lambda: stopped[0])
    with pytest.raises(InitializationCancelled):
        calibrate_native_unet(model, examples[:1], examples[1:], predict, **settings)
    restored(model, before)


def test_failed_partial_retirement_is_not_reported_as_acceptance(tmp_path, monkeypatch):
    model, examples, _ = candidate(tmp_path, nested=True, zero=True); before = snapshot(model)
    import core.rewiring.preservation as preservation
    def fail(network):
        first = next(iter(network.rewiring_preservation.regions.values()))
        with torch.no_grad(): first.gate.fill_(1); first.coarse_only.fill_(True)
        raise RuntimeError('retirement failed')
    monkeypatch.setattr(preservation, 'retire_teacher', fail)
    settings = options(model); settings['accept_rollout'] = lambda _: True
    with pytest.raises(RuntimeError, match='retirement failed'):
        calibrate_native_unet(model, examples[:1], examples[1:], predict, **settings)
    restored(model, before)


@pytest.mark.parametrize('field', ['learning_rate', 'max_relative_rms'])
@pytest.mark.parametrize('value', [True, 0., -1., float('nan'), float('inf')])
def test_bad_calibration_bounds_refuse_before_mutation(tmp_path, field, value):
    model, examples, _ = candidate(tmp_path); before = snapshot(model)
    settings = options(model); settings[field] = value
    with pytest.raises(ValueError, match='finite and positive'):
        calibrate_native_unet(model, examples[:1], examples[1:], predict, **settings)
    restored(model, before)


def test_active_moss_training_conductor_refuses_native_calibration(tmp_path):
    model, examples, _ = candidate(tmp_path); before = snapshot(model)
    model._layer_offload_conductor = SimpleNamespace(_closed=False)
    with pytest.raises(ValueError, match='resident blocks'):
        calibrate_native_unet(model, examples[:1], examples[1:], predict, **options(model))
    restored(model, before)


def test_nonfinite_original_heldout_prediction_refuses_and_restores(tmp_path):
    model, examples, _ = candidate(tmp_path); before = snapshot(model)
    def prediction(network, args, kwargs):
        result = predict(network, args, kwargs)
        return result*float('nan') if network._residual_unet_spec is None and args is examples[2].args else result
    with pytest.raises(ValueError, match='Original native prediction is nonfinite'):
        calibrate_native_unet(model, examples[:1], examples[1:], prediction, **options(model))
    restored(model, before)


def test_empty_original_heldout_prediction_cannot_pass_acceptance(tmp_path):
    model, examples, _ = candidate(tmp_path); before = snapshot(model)
    def prediction(network, args, kwargs):
        value = predict(network, args, kwargs)
        return value[..., :0] if network._residual_unet_spec is None and args is examples[2].args else value
    with pytest.raises(ValueError, match='prediction is empty'):
        calibrate_native_unet(model, examples[:1], examples[1:], prediction, **options(model))
    restored(model, before)


def test_public_inspection_default_and_saved_nonpreserving_topology_are_separate(tmp_path):
    from moss_image_hybrid_initialization_test import fixture
    from core.rewiring.inspect import inspect_model
    from core.rewiring.hybrid_spec import legacy_topology
    from api.param_defaults import DIT_REWIRING_REGION_DEFAULTS
    from api.rewiring_routes import rewiring_schema
    parts, hybrid, _, _ = fixture(tmp_path)
    info = inspect_model(tmp_path/'base')
    expected = DIT_REWIRING_REGION_DEFAULTS['native_preserve_output']
    assert rewiring_schema()['region_defaults']['native_preserve_output'] == expected
    assert expected is None
    assert info['initial_spec'].get('preserve_output') is None
    assert info['hybrid_default_spec'].get('preserve_output') is None
    legacy = legacy_topology({key: value for key, value in hybrid.items() if key != 'preserve_output'})
    model = parts['transformer']; restore_topology(model, legacy)
    path = tmp_path/'saved-legacy.safetensors'
    save_file(model.state_dict(), str(path), metadata=dict(model_type='moss_image',
        moss_image_config=json.dumps(native_config(model)), **model_topology_metadata(model)))
    loaded = load_transformer(path, dtype=torch.float32)
    assert inspect_model(path)['topology'] == legacy
    assert loaded._residual_unet_spec == legacy and not hasattr(loaded, 'rewiring_preservation')


@pytest.mark.parametrize('replay',[False,True])
@pytest.mark.parametrize('accept',[False,True])
def test_generation_owned_acceptance_without_prediction_bound_supports_fast_and_replay(tmp_path,replay,accept):
    model,examples,_=candidate(tmp_path,replay=replay,zero=True)
    before=snapshot(model);original_spec=deepcopy(model._residual_unet_spec)
    cached=rollout(model,examples[2],25).clone();calls=[]
    def check(network):
        assert all(parameter.grad is None for parameter in network.parameters())
        calls.append(1)
        return accept and torch.equal(rollout(network,examples[2],25),cached)
    settings=options(model);settings.update(max_relative_rms=None,accept_rollout=check)
    report=calibrate_native_unet(model,examples[:1],examples[1:],predict,**settings)
    assert calls and report['accepted']==accept and report['runtime_teacher']==(replay and not accept)
    assert report['max_relative_rms'] is None and report['approximate_output'] and not report['topology_restored']
    assert model._residual_unet_spec==original_spec
    if not replay:assert not hasattr(model,'rewiring_preservation')
    if not accept:restored(model,before)


def test_rejected_fast_candidate_keeps_coarse_topology_without_injecting_a_teacher(tmp_path):
    model,examples,native=candidate(tmp_path,replay=False)
    before=snapshot(model);original_spec=deepcopy(model._residual_unet_spec)
    report=calibrate_native_unet(model,examples[:1],examples[1:],predict,**options(model))
    assert not report['accepted'] and not report['runtime_teacher'] and not report['topology_restored']
    restored(model,before)
    assert model._residual_unet_spec==original_spec and not hasattr(model,'rewiring_preservation')
    with torch.no_grad():assert not torch.allclose(predict(model,examples[1].args,{}),native[1],atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('replay',[False,True])
def test_differentiable_prediction_transform_is_used_without_changing_heldout_output_space(tmp_path,replay):
    model,examples,_=candidate(tmp_path,replay=replay);before=snapshot(model);calls=[]
    def transform(value):
        calls.append(tuple(value.shape))
        return torch.nn.functional.avg_pool2d(value,2)
    settings=options(model);settings.update(prediction_transform=transform,max_relative_rms=None)
    report=calibrate_native_unet(model,examples[:1],examples[1:],predict,**settings)
    assert len(calls)==2*settings['updates'] and report['held_out_before'] and report['held_out_after']
    assert not report['accepted'];restored(model,before)


@pytest.mark.parametrize('damage',['empty','shape','nan'])
def test_invalid_prediction_transform_restores_native_candidate(tmp_path,damage):
    model,examples,_=candidate(tmp_path,replay=False);before=snapshot(model);calls=[]
    def transform(value):
        calls.append(1)
        if damage=='empty':return value[..., :0]
        if damage=='shape':return value[..., :1 if len(calls)%2 else 2]
        return value*float('nan')
    settings=options(model);settings['prediction_transform']=transform
    with pytest.raises(ValueError,match='Transformed native prediction|loss is nonfinite'):
        calibrate_native_unet(model,examples[:1],examples[1:],predict,**settings)
    restored(model,before)


def test_official_depth_preset_uses_fast_coarse_without_allocating_weights():
    from core.models.moss_image.residual_unet import default_topology
    from api.param_defaults import DIT_REWIRING_PRESETS
    spec=default_topology(dict(CONFIG,num_layers=DIT_REWIRING_PRESETS['moss_image']['block_count']))
    assert spec['regions'] and not spec.get('preserve_output')
