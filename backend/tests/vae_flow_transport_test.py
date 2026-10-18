"""Exact coordinate/velocity contracts; these tests do not accept codec quality."""
import unittest

import torch
from torch.nn import functional as F

from core.experiments.vae_flow_transport import CodecFlowTransport


class TransportTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        torch.set_num_threads(2)
        rotation = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))[0]
        self.model = CodecFlowTransport(rotation, width=8, depth=4).double()
        with torch.no_grad():
            self.model.log_gain.normal_(std=.2)
            self.model.bias.normal_(std=.2)
            for layer in self.model.couplings:
                layer.network[-1].weight.normal_(std=.03)
                layer.network[-1].bias.normal_(std=.03)
        self.x = torch.randn(3, 4, 6, 8, dtype=torch.float64)
        self.sigma = torch.tensor([0., .4, 1.], dtype=torch.float64)

    def test_roundtrip_at_endpoints_and_middle(self):
        actual = self.model.inverse(self.model(self.x, self.sigma), self.sigma)
        torch.testing.assert_close(actual, self.x, atol=1e-7, rtol=1e-7)

    def test_noise_endpoint_is_fixed_orthogonal_and_has_no_clock_drift(self):
        sigma = torch.ones_like(self.sigma)
        expected = F.conv2d(self.x, self.model.rotation[:, :, None, None])
        torch.testing.assert_close(self.model(self.x, sigma), expected)
        drift = self.model.velocity(self.x, torch.zeros_like(self.x), sigma)
        torch.testing.assert_close(drift, torch.zeros_like(drift))

    def test_velocity_matches_derivative_of_actual_transported_path(self):
        velocity = torch.randn_like(self.x)
        sigma = torch.full_like(self.sigma, .45)
        dt = 1e-5
        difference = (self.model(self.x+dt*velocity, sigma+dt)-
                      self.model(self.x-dt*velocity, sigma-dt))/(2*dt)
        actual = self.model.velocity(self.x, velocity, sigma)
        torch.testing.assert_close(actual, difference, atol=1e-8, rtol=1e-6)

    def test_inverse_tangent_and_cfg_commute(self):
        first, second = torch.randn_like(self.x), torch.randn_like(self.x)
        scale = 3.5
        v1 = self.model.velocity(self.x, first, self.sigma)
        v2 = self.model.velocity(self.x, second, self.sigma)
        guided = self.model.velocity(self.x, first+scale*(second-first), self.sigma)
        torch.testing.assert_close(guided, v1+scale*(v2-v1))
        actual = self.model.inverse_velocity(self.model(self.x, self.sigma), guided, self.sigma)
        torch.testing.assert_close(actual, first+scale*(second-first), atol=1e-6, rtol=1e-6)

    def test_external_state_euler_retains_source_euler_trajectory(self):
        source = self.x
        for a, b in ((1., .7), (.7, .2), (.2, 0.)):
            sigma, next_sigma = torch.full_like(self.sigma, a), torch.full_like(self.sigma, b)
            velocity = .3*source.tanh()+a
            target = self.model(source, sigma)
            actual = self.model.euler(target, self.model.velocity(source, velocity, sigma), sigma, next_sigma)
            source = source+(b-a)*velocity
            torch.testing.assert_close(actual, self.model(source, next_sigma), atol=1e-6, rtol=1e-6)

    def test_target_loss_backpropagates_through_inverse_and_tangent(self):
        sigma = torch.full_like(self.sigma, .3)
        value = self.x.detach().requires_grad_(True)
        source = self.model.inverse(value, sigma)
        prediction = self.model.velocity(source, -source.sin(), sigma)
        prediction.square().mean().backward()
        self.assertTrue(torch.isfinite(value.grad).all())
        self.assertGreater(float(value.grad.norm()), 0.)
        gradients = [p.grad for p in self.model.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        self.assertTrue(all(float(g.norm()) > 0 for g in gradients))


if __name__ == '__main__':
    unittest.main()
