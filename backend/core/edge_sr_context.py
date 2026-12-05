"""Full-frame appearance conditioning for a deterministic perceptual SR prior."""
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "sushi-edge-sr-context-v2"


def overview(image):
    return np.asarray(image.resize((96, 96), Image.Resampling.LANCZOS).convert("RGB"))


class ContextSR(nn.Module):
    def __init__(self, faithful, prior, *, center_phases=True):
        super().__init__()
        self.faithful = faithful.requires_grad_(False)
        self.prior = prior.requires_grad_(False)
        self.center_phases = center_phases
        self.halo = 100  # Six triple dense blocks plus the RRDB input and two upsampling heads.
        self.scene = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.LeakyReLU(0.1),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(48, 48, 3, stride=2, padding=1), nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(192, 33),
        )
        self.local = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.LeakyReLU(0.1),
                                   nn.Conv2d(32, 32, 3, padding=1))
        self.detail = nn.Sequential(nn.LeakyReLU(0.1), nn.Conv2d(32, 32, 3, padding=1),
                                    nn.LeakyReLU(0.1), nn.Conv2d(32, 49, 3, padding=1))
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def encode_image(self, image, device):
        thumbnail = torch.from_numpy(overview(image).copy()).to(device).permute(2, 0, 1)[None]
        return self.scene(thumbnail.float() / 255 - 0.5)

    def forward(self, rgb, context, scale):
        faithful = self.faithful(rgb)
        if scale == 4:
            faithful = self.faithful(faithful)
        prior = self.prior(rgb).clamp(0, 1)
        if scale == 2:
            prior = F.avg_pool2d(prior, 2)
        features = self.detail(self.local(rgb - 0.5) + context[:, 1:, None, None])
        gate = torch.sigmoid(context[:, :1, None, None] + 2 * features[:, :1].tanh())
        gate = F.interpolate(gate, scale_factor=scale, mode="bilinear", align_corners=False)
        phases = features[:, 1:]
        if self.center_phases:
            phases = phases.tanh()
            smooth = F.avg_pool2d(F.pad(phases, (1, 1, 1, 1), mode="replicate"), 3, 1)
            # A spatially persistent phase offset paints a grid on smooth surfaces.
            smooth = smooth.unflatten(1, (3, 16))
            phases = phases - (smooth - smooth.mean(2, keepdim=True)).flatten(1, 2)
        residual = F.pixel_shuffle(phases, 4)
        if scale == 2:
            residual = F.avg_pool2d(residual, 2)
        span = F.max_pool2d(rgb, 3, 1, 1) + F.max_pool2d(-rgb, 3, 1, 1)
        support = F.interpolate((span * 16).clamp(0, 1), scale_factor=scale, mode="nearest")
        correction = gate * (prior - faithful) + 0.12 * (residual if self.center_phases else residual.tanh())
        # Restore most of the measured LR color while allowing learned subpixel structure.
        drift = F.avg_pool2d(correction * support, scale)
        correction = correction - 0.8 * F.interpolate(drift, scale_factor=scale, mode="bilinear", align_corners=False)
        return (faithful + support * correction).clamp(0, 1)


def build_context_model(faithful, rrdb_state):
    from spandrel import ModelLoader
    desc = ModelLoader().load_from_state_dict(rrdb_state)
    if (desc.architecture.id != "ESRGAN" or desc.scale != 4 or desc.input_channels != 3
            or desc.output_channels != 3 or len(desc.model.model[1].sub) != 7):
        raise ValueError("Context SR requires the native 4x six-block RRDB prior")
    return ContextSR(faithful, desc.model)
