"""Check reported gate gains against the actual correction and known scales."""
from types import SimpleNamespace
import pytest
import torch

from examples.anima_detail_gate_growth import gain_delta, gain_summary


@pytest.mark.parametrize('gain', [.5, 1., 1.5])
def test_energy_weighting_reports_known_constant_gain(gain):
    module = SimpleNamespace(coefficients=torch.tensor([torch.atanh(torch.tensor(gain-1)), 0., 0., 0.]))
    saved = torch.randn(2, 8, 4, 6)
    coarse = torch.randn(2, 8, 2, 3)
    delta, detail = gain_delta(module, saved, coarse, (2, 2))
    row = gain_summary(delta, detail, (2, 2))
    assert row['detail_rms_multiplier'] == pytest.approx(gain, abs=1e-6)
    assert row['correction_to_detail_rms'] == pytest.approx(abs(1-gain), abs=1e-6)
    assert row['attenuated_fraction'] == (1 if gain < 1 else 0)
    assert row['amplified_fraction'] == (1 if gain > 1 else 0)


def test_diagnostic_matches_runtime_gate():
    from core.rewiring.detail_gate import DetailGate
    gate = DetailGate()
    gate.coefficients.data.copy_(torch.tensor([.0012, -.0002, .0011, -.0001]))
    saved, coarse = torch.randn(2, 8, 4, 6), torch.randn(2, 8, 2, 3)
    delta, detail = gain_delta(gate, saved, coarse, (2, 2))
    expected = torch.nn.functional.interpolate(delta, size=saved.shape[-2:], mode='nearest') * detail
    torch.testing.assert_close(gate(saved, coarse, (2, 2)), expected, atol=0, rtol=0)
