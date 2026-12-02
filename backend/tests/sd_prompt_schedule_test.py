from types import SimpleNamespace

import pytest
import torch
from diffusers import EulerDiscreteScheduler
from PIL import Image

from core.inference import custom_sampling as ops
from core.inference.sd_prompt_schedule import SDConditioning
from core.prompts.prompt_schedule import StepSchedule


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
@pytest.mark.parametrize("xl", [False, True])
def test_sd_sampler_switches_conditioning_nag_and_signed_rows(route, xl):
    class Denoiser(torch.nn.Module):
        config = SimpleNamespace(in_channels=4)
        attn_processors = {"attn2.processor": object()}

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.seen = []

        def set_attn_processor(self, processors):
            self.attn_processors = processors.copy()

        def forward(self, sample, step, encoder_hidden_states, **kwargs):
            proc = self.attn_processors["attn2.processor"]
            pooled = kwargs["added_cond_kwargs"]["text_embeds"].tolist() if xl else None
            weights = proc.token_weights
            self.seen.append((encoder_hidden_states.shape, pooled, None if weights is None else weights.tolist()))
            return SimpleNamespace(sample=torch.zeros_like(sample))

    class VAE(torch.nn.Module):
        dtype = torch.float32
        config = SimpleNamespace(latent_channels=4, scaling_factor=1.0)

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def encode(self, image):
            latent = image.new_zeros(1, 4, 4, 4)
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda *args: latent))

    def conditioning(length, pooled_value, signed=None):
        text = torch.ones(1, length, 2)
        pooled = torch.tensor([[pooled_value]])
        return SDConditioning(text, text, pooled, pooled, text[:, :1, :], pooled, signed)

    unet = Denoiser()
    original = unet.attn_processors["attn2.processor"]
    pipeline = SimpleNamespace(unet=unet, vae=VAE(), scheduler=EulerDiscreteScheduler(),
                               vae_scale_factor=8, text_encoder_2=object() if xl else None)
    first = conditioning(2, 2.)
    last = conditioning(3, 3., {
        "pos": torch.tensor([-1., 1., 1.]), "neg": torch.ones(3), "nag_neg": torch.tensor([-2.]),
    })
    options = dict(pipeline=pipeline, prompt_embeds=first.positive, negative_prompt_embeds=first.negative,
                   pooled_prompt_embeds=first.pooled, negative_pooled_prompt_embeds=first.negative_pooled,
                   width=32, height=32, guidance_scale=2., nag_enable=True, nag_negative_prompt_embeds=first.nag,
                   conditioning_schedule=StepSchedule((2, 4), (first, last)), loop_decode="none",
                   generator=torch.Generator().manual_seed(1), num_inference_steps=4)
    if route == "txt2img":
        fn = ops.custom_sampling_loop
    else:
        options.update(init_image=Image.new("RGB", (32, 32)), num_inference_steps=8, strength=.5)
        if route == "img2img":
            fn = ops.custom_img2img_sampling_loop
            options["init_latents_override"] = torch.zeros(1, 4, 4, 4)
        else:
            fn = ops.custom_inpaint_sampling_loop
            options["mask_image"] = Image.new("L", (32, 32), 255)
    fn(**options)
    assert unet.seen == [
        ((3, 2, 2), [[2.], [2.]] if xl else None, None),
    ] * 2 + [
        ((3, 3, 2), [[3.], [3.]] if xl else None, [[1., 1., 1.], [-1., 1., 1.], [-2., 1., 1.]]),
    ] * 2
    assert unet.attn_processors["attn2.processor"] is original
