from types import SimpleNamespace

import pytest
import torch

from core.models.minit2i import minit2i_pipeline_ops as ops
from core.prompts.prompt_schedule import StepSchedule


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
def test_minit2i_sampler_switches_cfg_mask_nag_and_weights(route):
    nag = SimpleNamespace(nag_neg_text=torch.zeros(1, 3, 2), nag_neg_mask=None)
    negpip = SimpleNamespace(pos_weights=None, neg_weights=None, nag_neg_weights=None)
    seen = []

    def model(x, t, text, mask):
        seen.append((text.shape, mask.sum(dim=1).tolist(), nag.nag_neg_text[0, 0, 0].item(),
                     negpip.pos_weights, negpip.neg_weights, negpip.nag_neg_weights))
        return torch.zeros_like(x)

    early = (torch.zeros(1, 3, 2), torch.tensor([[1, 0, 0]]), None, None,
             nag.nag_neg_text, torch.tensor([[1, 0, 0]]))
    late = (torch.ones(1, 3, 2), torch.tensor([[1, 1, 0]]), torch.ones(1, 3, 2),
            torch.tensor([[1, 0, 0]]), torch.ones(1, 3, 2), torch.tensor([[1, 1, 0]]))
    kwargs = dict(transformer=model, text=early[0], mask=early[1], num_inference_steps=4,
                  cfg_scale=2., cfg_interval=(0., 1.), device="cpu", dtype=torch.float32, seed=1,
                  conditioning_schedule=StepSchedule((2, 4), ((early, None), (late, (-1, 1, -2)))),
                  nag_wrapper=nag, negpip_wrapper=negpip)
    if route == "txt2img":
        ops.denoise_loop(height=8, width=8, **kwargs)
    else:
        kwargs.update(init_image=torch.zeros(1, 3, 8, 8), denoising_strength=.5, num_inference_steps=8)
        if route == "img2img":
            ops.denoise_loop_img2img(**kwargs)
        else:
            ops.denoise_loop_inpaint(mask_latent=torch.ones(1, 1, 8, 8), **kwargs)
    assert seen == [
        ((2, 3, 2), [1, 0], 0., None, None, None),
    ] * 2 + [
        ((2, 3, 2), [2, 1], 1., -1, 1, -2),
    ] * 2
