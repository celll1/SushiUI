"""Serial Anima token-lift probe; preserve a target-native model at initialization."""
from contextlib import contextmanager

import torch
from torch import nn


def expand_grid(value):
    return value.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)


def select_head_phases(value, channels):
    if value.ndim != 5 or value.shape[-1] != 4*channels or any(n % 2 for n in value.shape[2:4]):
        raise ValueError("Token lift requires even image grids and native phase-major head rows")
    b, t, h, w, _ = value.shape
    phase = (torch.arange(h, device=value.device)[:, None] % 2)*2+torch.arange(w, device=value.device)[None, :] % 2
    index = phase[None, None, :, :, None, None].expand(b, t, h, w, 1, channels)
    result = value.reshape(b, t, h, w, 4, channels).gather(4, index).squeeze(4)
    return result.permute(0, 4, 1, 2, 3)


@contextmanager
def temporary_methods(module, replacements):
    missing = object()
    saved = {name: module.__dict__.get(name, missing) for name in replacements}
    try:
        for name, method in replacements.items():
            setattr(module, name, method)
        yield
    finally:
        for name, method in saved.items():
            if method is missing:
                delattr(module, name)
            else:
                setattr(module, name, method)


class AnimaTokenLiftProbe(nn.Module):
    """Four child tokens share the teacher initially; zero paths can learn distinct features."""

    def __init__(self, backbone):
        super().__init__()
        if (backbone.patch_spatial != 2 or backbone.patch_temporal != 1
                or backbone.pos_emb_cls != 'rope3d' or backbone.extra_per_block_abs_pos_emb
                or getattr(backbone, '_residual_unet_spec', None) is not None):
            raise ValueError("Token lift requires native Anima image patch 2 and separate image attention")
        pair = getattr(backbone, 'vae_latent_bridge', None)
        if pair is not None:
            from core.models.components.latent_adapter import uses_exposure_noise
            if uses_exposure_noise(pair.declaration):
                raise ValueError("Token lift refuses a legacy teacher requiring exposure noise")
        channels = backbone.in_channels if pair is None else pair.declaration['new_channels']
        self.backbone, self.external_channels = backbone, channels
        self.fine_input = nn.Linear(channels, backbone.model_channels, bias=False)
        nn.init.zeros_(self.fine_input.weight)
        self.phase = nn.Parameter(torch.zeros(4, backbone.model_channels))
        self.position_mix = nn.Parameter(torch.zeros(()))

    def _run_backbone(self, x, timesteps, context, **kwargs):
        return self.backbone(x, timesteps, context, **kwargs)

    def forward(self, x, timesteps, context, **kwargs):
        model = self.backbone
        if (x.ndim != 5 or x.shape[1] != self.external_channels or x.shape[2] != 1
                or any(n % 2 for n in x.shape[-2:])):
            raise ValueError("Token lift requires a single target image with even latent height/width")
        if getattr(model, '_token_lift_active', False):
            raise ValueError("Token-lift probes require serial, non-reentrant execution")
        for name in ('_fbcache', '_style_ctx', '_tread_config', '_blockskip_config', '_block_skip_config',
                     '_repa_tap_depth', '_block_offloader', '_residual_unet_spec'):
            if getattr(model, name, None) is not None:
                raise ValueError(f"Token-lift probe does not support {name}")
        for name in ('partition_box', 'return_refiner_inputs', 'partition_full_latents'):
            if kwargs.get(name) is not None and kwargs[name] is not False:
                raise ValueError("Token-lift probe requires full-canvas execution")
        if torch.is_grad_enabled() and getattr(model, 'local_refiner_training_mode', None) == 'refiner_only':
            raise ValueError("Token-lift learning requires a differentiable native backbone")
        prepare = model.prepare_embedded_sequence
        original_project = None
        refiner = getattr(model, 'latent_detail_refiner', None)
        if refiner is not None:
            original_project = refiner.project_context

        def lifted_prepare(value, fps=None, padding_mask=None):
            hidden, rotary, extra = prepare(value, fps=fps, padding_mask=padding_mask)
            if extra is not None:
                raise ValueError("Token lift does not support per-block absolute positions")
            b, t, h, w, d = hidden.shape
            fine = expand_grid(hidden)
            local = self.fine_input(x[:, :, 0].permute(0, 2, 3, 1))[:, None]
            phase = (torch.arange(2*h, device=x.device)[:, None] % 2)*2+torch.arange(2*w, device=x.device)[None, :] % 2
            fine = fine+(local+self.phase[phase][None, None]).to(fine)
            parent_rotary = rotary.reshape(t, h, w, *rotary.shape[1:])
            parent_rotary = parent_rotary.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(-1, *rotary.shape[1:])
            full_rotary = model.pos_embedder(fine, fps=fps)
            return fine, parent_rotary+self.position_mix*(full_rotary-parent_rotary), None

        def phase_output(value):
            return select_head_phases(value, model.out_channels)

        def coarse_refiner_context(hidden, grid):
            b, h, w, d = hidden.shape
            coarse = hidden.reshape(b, h//2, 2, w//2, 2, d).mean((2, 4))
            return original_project(coarse, grid)

        model._token_lift_active = True
        try:
            with temporary_methods(model, dict(prepare_embedded_sequence=lifted_prepare, unpatchify=phase_output)):
                if refiner is None:
                    return self._run_backbone(x, timesteps, context, **kwargs)
                with temporary_methods(refiner, dict(project_context=coarse_refiner_context)):
                    return self._run_backbone(x, timesteps, context, **kwargs)
        finally:
            delattr(model, '_token_lift_active')
