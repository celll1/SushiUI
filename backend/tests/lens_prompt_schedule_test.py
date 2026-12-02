import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from core.inference import negpip_lens
from core.models.lens import lens_pipeline_ops as ops
from core.prompts.prompt_schedule import StepSchedule


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
def test_lens_sampler_switches_mask_nag_batch_and_weights(monkeypatch, route):
    class LensJointAttention(torch.nn.Module):
        pass

    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = LensJointAttention()
            self.seen = []

        def forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, **kwargs):
            weights = self.attention._negpip_weights
            self.seen.append((encoder_hidden_states[0].shape, encoder_hidden_states_mask.shape,
                              None if weights is None else weights[:, 0].tolist()))
            return torch.zeros_like(hidden_states)

    def conditioning(length, signed):
        features = [torch.zeros(2, length, 4)]
        mask = torch.ones(2, length, dtype=torch.bool)
        nag = dict(nag_features=[torch.zeros(1, length + 1, 4)],
                   nag_mask=torch.ones(1, length + 1, dtype=torch.bool), nag_scale=2.)
        return features, mask, nag, signed

    monkeypatch.setattr(negpip_lens, "build_lens_signed_weight_batch",
                        lambda texts, tokenizer, length, device, dtype, max_length:
                        torch.tensor([[-1.], [1.], [-2.]]).expand(-1, length))
    first = conditioning(2, None)
    last = conditioning(3, dict(prompt="a", negative_prompt="b", nag_negative_prompt="c", max_length=8))
    model = Denoiser()
    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    latents = torch.zeros(1, 4, 4)
    kwargs = dict(transformer=model, scheduler=scheduler, encoder_features=first[0],
                  encoder_mask=first[1], nag_params=first[2], guidance_scale=2.,
                  latent_h=2, latent_w=2, num_inference_steps=4,
                  conditioning_schedule=StepSchedule((2, 4), (first, last)))
    if route == "txt2img":
        ops.denoise_loop(latents=latents, **kwargs)
    else:
        kwargs.update(init_latents=latents, denoising_strength=.5, num_inference_steps=8)
        if route == "img2img":
            ops.denoise_loop_img2img(**kwargs)
        else:
            ops.denoise_loop_inpaint(mask_latent=torch.ones(1, 4, 1), **kwargs)
    assert model.seen == [((3, 3, 4), (3, 3), None)] * 2 + [
        ((3, 4, 4), (3, 4), [-1., 1., -2.]),
    ] * 2
    assert not model.attention._nag_enabled
    assert not model.attention._negpip_enabled
