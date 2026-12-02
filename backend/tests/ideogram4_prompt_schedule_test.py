import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from core.inference.nag_ideogram4 import Ideogram4NAGWrapper
from core.inference.negpip_ideogram4 import install_negpip
from core.models.ideogram4 import ideogram4_pipeline_ops as ops
from core.prompts.prompt_schedule import StepSchedule


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
def test_ideogram4_switches_packed_nag_conditioning_and_weights(route):
    class Ideogram4Attention(torch.nn.Module):
        processor = None

        def set_processor(self, processor):
            self.processor = processor

    class Denoiser(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.attention = Ideogram4Attention()
            self.seen = []

        def forward(self, hidden_states, segment_ids, **kwargs):
            weights = getattr(self.attention.processor, "token_weights", None)
            self.seen.append((segment_ids.tolist(), None if weights is None else weights[:, 0].tolist()))
            return (torch.zeros_like(hidden_states),)

    def conditioning(pos_length, nag_length, weights):
        def packed(length):
            pos, segments, indicator = ops._prepare_ids([length], 2, 2, 4, "cpu")
            return dict(llm_features=torch.zeros(1, 8, 4), position_ids=pos,
                        segment_ids=segments, indicator=indicator)

        cond = packed(pos_length)
        cond.update(max_text_tokens=4, nag_conditioning=packed(nag_length))
        for key in ("llm_features", "position_ids", "segment_ids", "indicator"):
            cond["neg_" + key] = cond[key][:, 4:]
        return cond, None, weights

    first = conditioning(2, 1, None)
    last = conditioning(3, 2, torch.tensor([[-1.], [-2.]]).expand(2, 8))
    model = Denoiser()
    wrapper = Ideogram4NAGWrapper(model, nag_scale=2.)
    handle = install_negpip(wrapper, None)
    kwargs = dict(transformer=wrapper, unconditional_transformer=Denoiser(), cond=first[0],
                  scheduler=FlowMatchEulerDiscreteScheduler(), guidance_scale=2.,
                  grid_h=2, grid_w=2, height=32, width=32, num_inference_steps=4,
                  conditioning_schedule=StepSchedule((2, 4), (first, last)),
                  negpip_processors=handle["procs"])
    latents = torch.zeros(1, 4, 4)
    try:
        if route == "txt2img":
            ops.denoise_loop(latents=latents, **kwargs)
        else:
            kwargs.update(init_latents=latents, denoising_strength=.5, num_inference_steps=8)
            if route == "img2img":
                ops.denoise_loop_img2img(**kwargs)
            else:
                ops.denoise_loop_inpaint(mask_latent=torch.ones(1, 4, 1), **kwargs)
    finally:
        handle["restore"]()
        wrapper.restore()
    before = [[-1, -1, 1, 1, 1, 1, 1, 1], [-1, -1, -1, 1, 1, 1, 1, 1]]
    after = [[-1, 1, 1, 1, 1, 1, 1, 1], [-1, -1, 1, 1, 1, 1, 1, 1]]
    assert model.seen == [(before, None)] * 2 + [(after, [-1., -2.])] * 2
