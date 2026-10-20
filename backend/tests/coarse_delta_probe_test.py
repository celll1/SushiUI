"""Protect the ablation's identity control and gate-conditioning isolation."""
import torch
from torch import nn
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from examples.anima_coarse_delta_probe import (
    DeltaIntervention, StreamedModel, blend_delta, check_cancel,
    require_stopped_training, tail_scheduler,
)


def test_identity_control_avoids_subtraction_rounding():
    low_in = torch.tensor([[1e8, -1e8], [7., 8.]])
    low_out = torch.tensor([[1., 2.], [10., 12.]])
    result = blend_delta(low_in, low_out, [1., 0.])
    assert torch.equal(result[0], low_out[0])
    assert torch.equal(result[1], low_in[1])


class AddOne(nn.Module):
    def forward(self, value):
        return value + 1


def test_fixed_gate_uses_reference_multiplier_on_each_arms_own_detail():
    from core.rewiring.detail_gate import DetailGate
    model = nn.Module()
    model.blocks = nn.ModuleList([AddOne() for _ in range(28)])
    model.rewiring_detail_gates = nn.Module()
    gate = DetailGate()
    gate.coefficients.data.copy_(torch.tensor([0., 0., 0., .2]))
    model.rewiring_detail_gates.regions = nn.ModuleDict({'middle': gate})
    spec = dict(detail_skip='adaptive_parent_v1', regions=[dict(id='middle', start_block=6, end_block=22)],
                skips=[], refiners=[])
    arms = [dict(alpha=1., fixed_gate=False), dict(alpha=0., fixed_gate=True)]
    control = DeltaIntervention(model, spec, arms)
    value = torch.tensor([[1., -1.], [3., 4.]]).reshape(2, 1, 1, 1, 2)
    with torch.no_grad():
        for block in model.blocks[6:22]:
            value = block(value)
        torch.testing.assert_close(value.flatten(), torch.tensor([17., 15., 3., 4.]))
        coarse = value[:, 0].movedim(-1, 1)
        saved = torch.tensor([1., -1., -1., 1.]).reshape(1,1,2,2).expand(2,2,2,2).clone()
        saved[1] *= 3
        expected = gate.correction(saved[1:2], coarse[:1], (2, 2))
        observed = gate(saved, coarse, (2, 2))
        torch.testing.assert_close(observed[1:2], expected)
        assert not torch.equal(observed[1:2], gate.correction(saved[1:2], coarse[1:2], (2, 2)))
    control.close()


def test_fractional_delta_does_not_change_other_samples():
    value = torch.full((4, 1, 1), 3.)
    result = blend_delta(value, value + 8, [1., .75, .5, 0.])
    assert torch.equal(result.flatten(), torch.tensor([11., 9., 7., 3.]))


def test_resume_retains_euler_clock_and_exact_final_state():
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    base = AnimaFlowMatchScheduler()
    base.set_timesteps(40, torch.device('cpu'), shift=2.3)
    value = torch.tensor([.2, -.7, .9])
    saved = None
    for step in range(40):
        clock = base.get_timestep(step, device='cpu', dtype=torch.bfloat16)
        value = base.step(value.sin() + clock, step, value)
        if step == 29:
            saved = value.clone()
    resumed = tail_scheduler(AnimaFlowMatchScheduler, 40, 30)
    resumed.set_timesteps(10, torch.device('cpu'), shift=2.3)
    assert torch.equal(resumed.sigmas, base.sigmas[30:])
    for step in range(10):
        clock = resumed.get_timestep(step, device='cpu', dtype=torch.bfloat16)
        saved = resumed.step(saved.sin() + clock, step, saved)
    assert torch.equal(value, saved)


def test_resident_blocks_still_enforce_production_headroom():
    streamed = object.__new__(StreamedModel)
    streamed.resident = True
    streamed.loaded = {1}
    streamed.min_gpu_free_gib = 10
    streamed.cancel_path = None
    streamed.psutil = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=20*2**30))
    callback = streamed.load(1)
    with patch.object(torch.cuda, 'mem_get_info', return_value=(9*2**30, 48*2**30)):
        with pytest.raises(RuntimeError, match='production'):
            callback(None, None)
    with patch.object(torch.cuda, 'mem_get_info', return_value=(20*2**30, 48*2**30)):
        callback(None, None)


@pytest.mark.parametrize('active', [{}, {'is_running': None}, {'is_running': True},
                                  {'is_running': False, 'run_id': 184}])
def test_gpu_preflight_refuses_active_or_unknown_training(active):
    with patch('examples.anima_coarse_delta_probe.api', return_value=active), \
         patch.object(torch.cuda, 'get_device_properties') as initialize:
        with pytest.raises(RuntimeError, match='stopped training'):
            require_stopped_training()
        initialize.assert_not_called()


def test_cancel_waits_for_cuda_completion_before_unwinding(tmp_path):
    request = tmp_path / 'CANCEL_REQUESTED'
    request.touch()
    with patch.object(torch.cuda, 'is_initialized', return_value=True), \
         patch.object(torch.cuda, 'synchronize') as synchronize:
        with pytest.raises(RuntimeError, match='synchronized boundary'):
            check_cancel(request)
        synchronize.assert_called_once_with()
