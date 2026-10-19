"""Boundary details learn without changing initial predictions or parent means."""
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from core.rewiring.detail_gate import DetailGate
from core.rewiring.spec import validate_spec, preview_plan
from rewiring_preservation_ports_test import CASES, tensors


@pytest.mark.parametrize('factor', [(2, 2), (2, 1), (2, 3)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_gain_is_identity_then_conditioned_and_parent_mean_preserving(factor, dtype):
    torch.manual_seed(123)
    gate = DetailGate()
    fine = torch.randn(4, 8, 8, 12).to(dtype).requires_grad_()
    coarse = torch.randn(4, 8, 8 // factor[0], 12 // factor[1]).to(dtype).requires_grad_()
    correction = gate(fine, coarse, factor)
    assert torch.count_nonzero(correction) == 0
    (correction * torch.randn_like(correction)).mean().backward()
    assert gate.coefficients.grad is not None
    assert torch.isfinite(gate.coefficients.grad).all() and torch.all(gate.coefficients.grad != 0)
    with torch.no_grad():
        gate.coefficients.copy_(torch.tensor([-.5, .2, -.3, .4]))
    correction = gate(fine, coarse, factor)
    torch.testing.assert_close(F.avg_pool2d(correction, factor), torch.zeros_like(coarse).float(), atol=2e-7, rtol=0)
    changed = gate(fine, coarse + torch.randn_like(coarse), factor)
    assert not torch.equal(correction, changed)
    with torch.no_grad():
        gate.coefficients.copy_(torch.tensor([-10., 0., 0., 0.]))
    restored = fine.float() + gate(fine, coarse, factor)
    parent = F.avg_pool2d(fine.float(), factor)
    torch.testing.assert_close(restored, F.interpolate(parent, size=fine.shape[-2:], mode='nearest'), atol=3e-7, rtol=0)


@pytest.mark.parametrize('name,classname', CASES)
def test_native_ports_exact_initial_parity_and_live_backward(name, classname):
    case = getattr(import_module('backend.tests.dit_rewiring_' + name + '_test'), classname)()
    case.setUp()
    try:
        arch = case.spec['architecture']
        port = import_module('core.models.zimage_residual_unet' if arch == 'zimage' else f'core.models.{arch}.residual_unet')
        model = case.owner if name == 'sensenova' else case.wrapper if name == 'minimax_h3_layout' else case.model
        forward = (lambda: case.wrapper(**case.args)) if name == 'minimax_h3_layout' else case.forward
        port.restore_topology(model, case.spec)
        with torch.no_grad():
            expected = tensors(forward())
        spec = dict(case.spec, detail_skip='adaptive_parent_v1')
        port.restore_topology(model, spec)
        with torch.no_grad():
            actual = tensors(forward())
        assert actual and len(actual) == len(expected)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        root = case.model if name == 'sensenova' else getattr(model, 'transformer', model)
        if name == 'minit2i':
            root = case.model.model.net
        sum(value.float().square().mean() for value in tensors(forward())).backward()
        for gate in root.rewiring_detail_gates.regions.values():
            assert gate.coefficients.grad is not None and torch.isfinite(gate.coefficients.grad).all()
        assert preview_plan(spec, 16, 16)['detail_skip_parameters'] == len(spec['regions']) * 4
        from core.rewiring.preservation import validate_loaded
        with pytest.raises(ValueError, match='Detail-skip structural'):
            validate_loaded(root, ['rewiring_detail_gates.regions.outer.coefficients'])
        with torch.no_grad():
            next(root.rewiring_detail_gates.parameters()).fill_(float('nan'))
        with pytest.raises(ValueError, match='finite'):
            validate_loaded(root)
    finally:
        case.doCleanups()


@pytest.mark.parametrize('hybrid', [False, True])
def test_qwen_real_artifact_and_missing_weight_rejection(tmp_path, hybrid):
    from hybrid_qwen_test import model_and_spec, _forward
    from core.models.qwen_image_21.residual_unet import restore_topology, model_topology_metadata
    from core.models.qwen_image_21.artifact import load_transformer, artifact_metadata
    from core.models.common.single_file_format import save_single_file_state
    model, full, base = model_and_spec()
    legacy = full if hybrid else base
    restore_topology(model, legacy)
    x = torch.randn(1, 8, 12, 8)
    expected = _forward(model, x)
    restore_topology(model, dict(legacy, detail_skip='adaptive_parent_v1'))
    torch.testing.assert_close(_forward(model, x), expected, rtol=0, atol=0)
    _forward(model, x).square().mean().backward()
    with torch.no_grad():
        for gate in model.rewiring_detail_gates.regions.values():
            gate.coefficients.copy_(torch.tensor([-.5, .2, .1, .3]))
    metadata = dict(artifact_metadata('transformer', dict(model.config)), **model_topology_metadata(model))
    path = tmp_path / 'qwen.safetensors'
    save_single_file_state(model.state_dict(), metadata, str(path))
    loaded, _ = load_transformer(str(path), dict(model.config), torch.float32)
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name])
    torch.testing.assert_close(_forward(model, x), _forward(loaded, x), rtol=1e-5, atol=1e-6)
    state = dict(model.state_dict())
    del state['rewiring_detail_gates.regions.outer.coefficients']
    save_single_file_state(state, metadata, str(tmp_path / 'missing.safetensors'))
    with pytest.raises(ValueError, match='rewiring_detail_gates'):
        load_transformer(str(tmp_path / 'missing.safetensors'), dict(model.config), torch.float32)


@pytest.mark.parametrize('hybrid', [False, True])
def test_ming_layer_reference_prefix_and_gate_backward(hybrid):
    from ming_image_01_rewiring_test import config, spec_for
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.residual_unet import restore_topology
    from hybrid_ming_test import hybrid_for
    model = create_transformer(config('zero_masked'), device='cpu', dtype=torch.float32)
    args = ([torch.randn(16, 1, 16, 16)], torch.tensor([.4]), [torch.randn(5, 8)])
    kwargs = dict(cap_feats_2=[torch.randn(3, 24)], ref_x=[torch.randn(16, 2, 16, 16)])
    legacy = hybrid_for(model) if hybrid else spec_for(model)
    restore_topology(model, legacy)
    expected = model(*args, **kwargs).sample[0]
    restore_topology(model, dict(legacy, detail_skip='adaptive_parent_v1'))
    actual = model(*args, **kwargs).sample[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.rewiring_detail_gates.parameters())


@pytest.mark.parametrize('parent', [False, True])
def test_transition_retains_shared_weights_and_optimizer_moments(parent):
    from anima_token_lift_training_test import tiny, topology
    from anima_local_refiner_test import call
    from dit_structure_transition_test import config
    from core.models.anima.residual_unet import configure_training_topology
    from core.rewiring.transition import prepare_optimizer
    from core.training.base_trainer import BaseTrainer
    model = tiny()
    policy = 'preserve_nd' if parent else 'target_native'
    old = topology(model)
    configure_training_topology(model, config(policy, old), resuming=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for p in model.parameters():
        p.grad = torch.ones_like(p) * .02
    opt.step(); opt.zero_grad(set_to_none=True)
    saved = deepcopy(opt.state_dict())
    names = {id(p): 'transformer.' + n for n, p in model.named_parameters()}
    saved['_sushi_param_names'] = [[names[id(p)] for p in g['params']] for g in opt.param_groups]
    saved['_sushi_opt_class'] = 'AdamW'
    original = deepcopy(model.state_dict())
    x, clock, text = torch.randn(1, 4, 1, 8, 12), torch.tensor([.4]), torch.randn(1, 3, 12)
    expected = call(model, x, clock, text)
    requested = dict(model._residual_unet_spec, detail_skip='adaptive_parent_v1')
    configure_training_topology(model, config(policy, requested), resuming=True)
    torch.testing.assert_close(call(model, x, clock, text), expected, rtol=0, atol=0)
    for name, value in original.items():
        assert torch.equal(model.state_dict()[name], value)
    resumed = torch.optim.AdamW(model.parameters(), lr=1e-4)
    trainer = SimpleNamespace(transformer=model, device='cpu', log_prefix='[test]')
    trainer._build_ema_param_name_map = lambda: {id(p): 'transformer.' + n for n, p in model.named_parameters()}
    trainer._optimizer_state_entry_fits_param = BaseTrainer._optimizer_state_entry_fits_param
    states = prepare_optimizer(trainer, [resumed], [saved])
    current = [[trainer._build_ema_param_name_map()[id(p)] for p in g['params']] for g in resumed.param_groups]
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer, resumed, states[0], states[0]['_sushi_param_names'], current, 'test')
    by_name = {n: saved['state'][i] for ns, g in zip(saved['_sushi_param_names'], saved['param_groups']) for n, i in zip(ns, g['params'])}
    for name, p in model.named_parameters():
        if 'rewiring_detail_gates.' in name:
            assert not resumed.state[p]
        else:
            for key in ('exp_avg', 'exp_avg_sq', 'step'):
                assert torch.equal(resumed.state[p][key], by_name['transformer.' + name][key])
    model.zero_grad(set_to_none=True)
    call(model, x, clock, text).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.rewiring_detail_gates.parameters())
    resumed.step(); resumed.zero_grad(set_to_none=True)
    assert all(torch.count_nonzero(p) for p in model.rewiring_detail_gates.parameters())
    configure_training_topology(model, config('target_native'), resuming=True)
    assert not hasattr(model, 'rewiring_detail_gates')


def test_legacy_hash_and_api_default_and_training_ownership():
    from core.rewiring.spec import build_spec, OPERATORS, digest
    from api.param_defaults import DIT_REWIRING_REGION_DEFAULTS
    from api.rewiring_routes import rewiring_schema
    from core.rewiring.training import validate_training_features
    legacy = build_spec('anima', [dict(name='main', block_count=5)], [dict(id='r0', stream='main', parent=None,
        start_block=1, end_block=4, down_factor=[2, 2], **OPERATORS)], {})
    assert 'detail_skip' not in validate_spec(legacy) and digest(validate_spec(legacy)) == digest(legacy)
    assert rewiring_schema()['region_defaults'] == DIT_REWIRING_REGION_DEFAULTS
    spec = dict(legacy, detail_skip='adaptive_parent_v1')
    with pytest.raises(ValueError, match='full-parameter'):
        validate_training_features(dict(training_method='lora', dit_rewiring_spec=spec))
    with pytest.raises(ValueError, match='detail-skip'):
        validate_spec(dict(legacy, detail_skip='typo'))
    with pytest.raises(ValueError, match='supported native'):
        validate_spec(dict(spec, architecture='minimax_music3'))


@pytest.mark.parametrize('invalid', [float('nan'), float('inf')])
def test_state_loader_rejects_nonfinite_coefficients(invalid):
    from core.rewiring.detail_gate import DetailGates
    module = DetailGates(dict(regions=[dict(id='r0')]))
    state = {'regions.r0.coefficients': torch.tensor([invalid, 0., 0., 0.])}
    with pytest.raises(ValueError, match='finite'):
        module.load_state_dict(state, assign=True)


@pytest.mark.parametrize('groups', [1, 2])
def test_grouped_runtime_prefix_and_tiled_detail_match_full_canvas(groups):
    from core.rewiring.detail_gate import install
    from core.rewiring.runtime import run_rewired_stream
    from core.rewiring.spec import build_spec, OPERATORS
    spec = build_spec('anima', [dict(name='main', block_count=4)], [dict(id='r0', stream='main', parent=None,
        start_block=1, end_block=3, down_factor=[2, 2], **OPERATORS)], {}, detail_skip='adaptive_parent_v1')
    owner = torch.nn.Linear(8, 8)
    install(owner, spec)
    owner.rewiring_detail_gates.regions['r0'].coefficients.data.copy_(torch.tensor([-.4, .2, -.1, .3]))
    prefix = torch.randn(2, 3, 8)
    grid = torch.randn(2, groups, 8, 12, 8)

    def run(value):
        b, g, h, w, d = value.shape
        hidden = torch.cat([prefix, value.flatten(1, 3)], 1)
        return run_rewired_stream(hidden, spec, 'main', g*h, w, 3, None,
            lambda i, x, c: x, lambda c, x, h, w, p: c, grid_groups=g, owner=owner)

    full = run(grid)
    torch.testing.assert_close(full[:, :3], prefix, rtol=0, atol=0)
    actual = full[:, 3:].reshape(grid.shape)
    assert not torch.equal(actual, grid)
    before = grid.permute(0, 1, 4, 2, 3).flatten(0, 1)
    after = actual.permute(0, 1, 4, 2, 3).flatten(0, 1)
    torch.testing.assert_close(F.avg_pool2d(after, 2), F.avg_pool2d(before, 2), rtol=1e-6, atol=2e-7)
    for left in (0, 6):
        tile = run(grid[:, :, :, left:left+6])[:, 3:].reshape(2, groups, 8, 6, 8)
        torch.testing.assert_close(tile, actual[:, :, :, left:left+6], rtol=0, atol=0)
    full.square().mean().backward()
    assert torch.isfinite(owner.rewiring_detail_gates.regions['r0'].coefficients.grad).all()
