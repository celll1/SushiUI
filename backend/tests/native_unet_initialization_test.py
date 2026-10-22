"""Native independent grids require measured acceptance before coarse retirement."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from core.rewiring.fitting import FitExample, InitializationCancelled
from core.rewiring.native_initialization import protected_spec, calibrate_native_unet


def test_original_anima_nested_protection_and_failure_rollback():
    from backend.tests.dit_rewiring_anima_test import AnimaRuntimeContracts
    from core.models.anima.residual_unet import restore_topology
    case = AnimaRuntimeContracts(); case.setUp()
    try:
        model = case.model
        restore_topology(model, None)
        with torch.no_grad():
            expected = case.forward().detach()
        restore_topology(model, protected_spec(case.spec))
        with torch.no_grad():
            torch.testing.assert_close(case.forward(), expected, rtol=1e-5, atol=1e-6)
        parameters = tuple(model.final_layer.parameters())
        before = deepcopy(model.state_dict())
        fit = FitExample((case.image.detach(),), {})
        held_out = FitExample((case.image.detach()*1.1,), {})
        report = calibrate_native_unet(model, [fit], [held_out],
            lambda network, args, kwargs: case.forward(*args), parameters=parameters,
            updates=1, learning_rate=.001, max_relative_rms=1e-12, accept_rollout=lambda _: False)
        assert not report['accepted'] and report['source_weights_restored']
        for name, value in before.items():
            assert torch.equal(value, model.state_dict()[name]), name
        assert all(p.grad is None for p in model.parameters())
    finally:
        case.doCleanups()


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        from core.rewiring.spec import build_spec, OPERATORS
        from core.rewiring.preservation import OutputPreservation
        self.weight = nn.Parameter(torch.tensor(.5))
        self._residual_unet_spec = protected_spec(build_spec('anima', [dict(name='main', block_count=3)],
            [dict(id='r0', stream='main', parent=None, start_block=1, end_block=2,
                  down_factor=[2,2], **OPERATORS)], {}))
        self.rewiring_preservation = OutputPreservation(self._residual_unet_spec)

    def forward(self, x):
        if self._residual_unet_spec is None:
            return x
        gate = self.rewiring_preservation.regions['r0']
        coarse = x*self.weight
        return coarse if bool(gate.coarse_only) else gate(x, coarse)


@pytest.mark.parametrize('accept', [True, False])
def test_retirement_requires_prediction_and_rollout_acceptance(accept):
    model = Toy()
    receipt = calibrate_native_unet(model, [FitExample((torch.tensor([1.]),), {})],
        [FitExample((torch.tensor([2.]),), {})], lambda network,a,k: network(*a,**k),
        parameters=[model.weight], updates=150, learning_rate=.02,
        max_relative_rms=.02, accept_rollout=lambda _: accept)
    assert receipt['accepted'] == accept
    assert bool(model.rewiring_preservation.regions['r0'].coarse_only) == accept
    if not accept:
        assert float(model.weight) == .5
    torch.testing.assert_close(model(torch.tensor([3.])), torch.tensor([3.]), rtol=.02, atol=0)


def test_cancellation_restores_weights_flags_rng_and_teacher_path():
    model = Toy(); model.train()
    before = torch.get_rng_state().clone()
    with pytest.raises(InitializationCancelled):
        calibrate_native_unet(model, [FitExample((torch.ones(1),), {})],
            [FitExample((torch.ones(1)*2,), {})], lambda n,a,k: n(*a),
            parameters=[model.weight], updates=1, learning_rate=.1, max_relative_rms=.05,
            accept_rollout=lambda _: True, cancelled=lambda: True)
    assert model.training and model.weight.requires_grad and float(model.weight) == .5
    assert torch.equal(before, torch.get_rng_state())
    assert not bool(model.rewiring_preservation.regions['r0'].coarse_only)


def test_missing_rollout_acceptance_is_not_implicitly_successful():
    with pytest.raises(ValueError, match='generation acceptance'):
        calibrate_native_unet(Toy(), [], [], lambda *a: None, parameters=[], updates=1,
                              learning_rate=.1, max_relative_rms=.05, accept_rollout=None)


def test_fast_native_candidate_needs_no_runtime_teacher_or_exact_rms_bound():
    model = Toy()
    model._residual_unet_spec.pop('preserve_output')
    del model.rewiring_preservation
    model.forward = lambda x: x if model._residual_unet_spec is None else x*model.weight
    seen = []
    receipt = calibrate_native_unet(model, [FitExample((torch.ones(1),), {})],
        [FitExample((torch.ones(1)*2,), {})], lambda n,a,k:n(*a), parameters=[model.weight],
        updates=2, learning_rate=.001, max_relative_rms=None,
        prediction_transform=lambda x:x*.5, accept_rollout=lambda _:True,
        review_candidate=lambda network,report:seen.append((report,all(p.grad is None for p in network.parameters()))))
    assert receipt['accepted'] and receipt['approximate_output'] and seen
    assert not receipt['runtime_teacher'] and not receipt['source_weights_restored']
    assert seen[0][1]
    assert float(model.weight) > .5
    assert not hasattr(model, 'rewiring_preservation')


def test_default_native_presets_execute_only_coarse_path():
    from api.param_defaults import DIT_REWIRING_PRESETS, DIT_REWIRING_REGION_DEFAULTS
    assert DIT_REWIRING_REGION_DEFAULTS['native_preserve_output'] is None
    assert all('preserve_output' not in spec for spec in DIT_REWIRING_PRESETS.values())
class BiasViewToy(Toy):
    def forward(self, value):
        native = self.weight.expand_as(value)
        if self._residual_unet_spec is None: return native
        coarse = 2*native
        gate = self.rewiring_preservation.regions['r0']
        return coarse if bool(gate.coarse_only) else gate(native, coarse)


def test_native_target_cache_does_not_follow_mutated_parameter_storage():
    model = BiasViewToy()
    report = calibrate_native_unet(model, [FitExample((torch.tensor([1.]),), {})],
        [FitExample((torch.tensor([2.]),), {})], lambda network,a,k: network(*a),
        parameters=[model.weight], updates=150, learning_rate=.02, max_relative_rms=.02,
        accept_rollout=lambda network: torch.allclose(network(torch.tensor([3.])), torch.tensor([.5]), atol=.01, rtol=0))
    assert report['accepted']
    assert float(model.weight.detach()) == pytest.approx(.25, abs=.005)


def test_large_finite_heldout_predictions_have_finite_fp64_metrics():
    model = Toy()
    report = calibrate_native_unet(model, [FitExample((torch.ones(1),), {})],
        [FitExample((torch.tensor([1e20]),), {})], lambda network,a,k: network(*a),
        parameters=[model.weight], updates=1, learning_rate=.1, max_relative_rms=.99,
        optimizer_factory=lambda parameters, lr: torch.optim.SGD(parameters, lr=lr), accept_rollout=lambda _: False)
    assert report['held_out_before'] == pytest.approx([.5], abs=1e-6)
    assert report['held_out_after'] == pytest.approx([.4], abs=1e-6)
    assert not report['accepted'] and float(model.weight.detach()) == .5


def test_nonfinite_optimizer_update_is_refused_before_retirement():
    model = Toy()
    class Broken(torch.optim.SGD):
        def step(self, closure=None):
            with torch.no_grad(): self.param_groups[0]['params'][0].fill_(float('nan'))
    with pytest.raises(ValueError, match='Nonfinite fitted native weights'):
        calibrate_native_unet(model, [FitExample((torch.ones(1),), {})],
            [FitExample((torch.ones(1)*2,), {})], lambda network,a,k: network(*a),
            parameters=[model.weight], updates=1, learning_rate=.1, max_relative_rms=.99,
            optimizer_factory=lambda parameters, lr: Broken(parameters, lr=lr), accept_rollout=lambda _: True)
    assert float(model.weight.detach()) == .5
    assert not bool(model.rewiring_preservation.regions['r0'].coarse_only)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_numpy_numeric_scalars_retain_upstream_calibration_compatibility(dtype):
    import numpy as np
    scalar = getattr(np, dtype)
    model = Toy()
    report = calibrate_native_unet(model, [FitExample((torch.ones(1),), {})],
        [FitExample((torch.ones(1)*2,), {})], lambda network,a,k: network(*a),
        parameters=[model.weight], updates=1, learning_rate=scalar(.1),
        max_relative_rms=scalar(.99), accept_rollout=lambda _: False)
    assert not report['accepted'] and float(model.weight.detach()) == .5
