"""Experimental invertible codec coordinates and their physical flow tangents."""
import torch
from torch import nn
from torch.nn import functional as F


class _Coupling(nn.Module):
    def __init__(self, channels, width, flip):
        super().__init__()
        self.flip = flip
        self.network = nn.Sequential(nn.Conv2d(channels//2, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, channels, 3, padding=1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, value, gate, *, inverse=False):
        left, right = value.chunk(2, 1)
        if self.flip:
            left, right = right, left
        shift, scale = self.network(left).chunk(2, 1)
        scale = .5*gate*scale.tanh()
        shift = gate*shift
        right = (right-shift)*(-scale).exp() if inverse else right*scale.exp()+shift
        return torch.cat((right, left) if self.flip else (left, right), 1)


class CodecFlowTransport(nn.Module):
    """F_sigma maps packed source states to target states; F_1 is orthogonal."""
    def __init__(self, rotation, *, width=128, depth=8):
        super().__init__()
        if (rotation.ndim != 2 or rotation.shape[0] != rotation.shape[1]
                or rotation.shape[0] % 2 or rotation.shape[0] < 2
                or any(type(n) is not int or n < 1 for n in (width, depth))):
            raise ValueError('Transport requires an even, equal codec payload and positive width/depth')
        rotation = rotation.detach().double().cpu()
        if not torch.allclose(rotation.T@rotation, torch.eye(len(rotation), dtype=torch.float64), atol=1e-5, rtol=1e-5):
            raise ValueError('Transport endpoint must preserve white Gaussian noise')
        self.width, self.depth = width, depth
        self.register_buffer('rotation', rotation.float())
        self.log_gain = nn.Parameter(torch.zeros(len(rotation)))
        self.bias = nn.Parameter(torch.zeros(len(rotation)))
        self.couplings = nn.ModuleList([_Coupling(len(rotation), width, bool(i % 2)) for i in range(depth)])

    def _gate(self, value, sigma):
        if value.ndim != 4 or value.shape[1] != len(self.rotation) or sigma.shape != (value.shape[0],):
            raise ValueError('Transport requires BCHW packed states and one physical sigma per item')
        return (1-sigma[:, None, None, None]).square()

    def forward(self, value, sigma):
        gate = self._gate(value, sigma)
        value = F.conv2d(value, self.rotation[:, :, None, None])
        for layer in self.couplings:
            value = layer(value, gate)
        return value*(gate*self.log_gain[None, :, None, None]).exp()+gate*self.bias[None, :, None, None]

    def inverse(self, value, sigma):
        gate = self._gate(value, sigma)
        value = (value-gate*self.bias[None, :, None, None])*(-gate*self.log_gain[None, :, None, None]).exp()
        for layer in reversed(self.couplings):
            value = layer(value, gate, inverse=True)
        return F.conv2d(value, self.rotation.T[:, :, None, None])

    def velocity(self, source_state, source_velocity, sigma):
        if source_state.shape != source_velocity.shape:
            raise ValueError('Transported velocity must match its current state')
        return torch.func.jvp(self.forward, (source_state, sigma),
            (source_velocity, torch.ones_like(sigma)))[1]

    def inverse_velocity(self, target_state, target_velocity, sigma):
        if target_state.shape != target_velocity.shape:
            raise ValueError('Inverse velocity must match its current external state')
        return torch.func.jvp(self.inverse, (target_state, sigma),
            (target_velocity, torch.ones_like(sigma)))[1]

    def euler(self, target_state, target_velocity, sigma, next_sigma):
        """Euler in these coordinates; the carried state remains target-native."""
        source = self.inverse(target_state, sigma)
        velocity = self.inverse_velocity(target_state, target_velocity, sigma)
        step = (next_sigma-sigma)[:, None, None, None]
        return self(source+step*velocity, next_sigma)

    @torch.no_grad()
    def initialize_statistics(self, source, target):
        if source.shape != target.shape:
            raise ValueError('Calibration requires matching packed codec payloads')
        rotated = F.conv2d(source.to(self.rotation), self.rotation[:, :, None, None])
        target = target.to(rotated)
        dims = (0, 2, 3)
        gain = target.std(dims).clamp_min(.01)/rotated.std(dims).clamp_min(.01)
        self.log_gain.copy_(gain.clamp(.1, 10).log())
        self.bias.copy_(target.mean(dims)-gain*rotated.mean(dims))

    def artifact(self):
        return dict(method='experimental_invertible_codec_flow_v1', width=self.width, depth=self.depth,
                    state_dict={k: v.detach().cpu().clone() for k, v in self.state_dict().items()})

    @classmethod
    def from_artifact(cls, artifact):
        if artifact.get('method') != 'experimental_invertible_codec_flow_v1':
            raise ValueError('Unsupported experimental codec flow artifact')
        state = artifact['state_dict']
        module = cls(state['rotation'], width=artifact['width'], depth=artifact['depth'])
        module.load_state_dict(state, strict=True)
        return module
