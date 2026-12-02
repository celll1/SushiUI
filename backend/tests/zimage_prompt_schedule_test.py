from types import SimpleNamespace

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from core.inference.flow_schedules import edit_timesteps, set_flow_timesteps
from core.pipeline_backends.zimage import ZImageMixin
from core.prompts.prompt_schedule import StepSchedule


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
def test_zimage_switches_ragged_contexts_and_negpip_rows(route):
    class Denoiser(torch.nn.Module):
        in_channels = 4

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.seen = []

        def forward(self, latents, timestep, captions, **kwargs):
            rows = self._negpip_request["weight_rows"]
            self.seen.append(([len(caption) for caption in captions],
                              [None if row is None else row[0].item() for row in rows]))
            return ([torch.zeros_like(x) for x in latents],)

    owner = ZImageMixin()
    owner.device = "cpu"
    owner.cancel_requested = False
    scheduler = FlowMatchEulerDiscreteScheduler()
    owner.zimage_components = {"vae": SimpleNamespace(spatial_scale_factor=8)}
    transformer = Denoiser()
    first = ([torch.zeros(2, 4)], [torch.zeros(3, 4)], True, [torch.zeros(1, 4)], None)
    last = ([torch.zeros(4, 4)], [torch.zeros(1, 4)], True, [torch.zeros(2, 4)],
            ([torch.full((4,), -1.)], [torch.ones(1)], [torch.full((2,), -2.)]))
    kwargs = {}
    if route != "txt2img":
        set_flow_timesteps(scheduler, 8, device="cpu")
        kwargs["timesteps_override"] = edit_timesteps(scheduler, 8, .5)
        kwargs["init_latents"] = torch.zeros(1, 4, 4, 4)
        if route == "inpaint":
            kwargs.update(mask_latent=torch.ones(1, 1, 4, 4),
                          original_latents=kwargs["init_latents"], init_noise=kwargs["init_latents"])
    owner._zimage_denoising_loop(
        transformer, scheduler, first[0], first[1], 32, 32, 4, 2., True,
        torch.Generator().manual_seed(1), None, None, nag_negative_embeds_list=first[3],
        nag_params={"nag_enable": True, "nag_scale": 2.},
        conditioning_schedule=StepSchedule((2, 4), (first, last)), **kwargs,
    )
    assert transformer.seen == [([3, 2, 1], [None, None, None])] * 2 + [([1, 4, 2], [1., -1., -2.])] * 2
    assert transformer._negpip_request is None
    assert transformer._nag_request is None
