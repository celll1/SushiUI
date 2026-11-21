"""Anima inpaint soft edge: band map and late release of the band into the repainted region."""
import numpy as np
import torch
from PIL import Image

from core.models.anima import anima_pipeline_ops as ops
from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler


def test_map_is_one_inside_and_falls_to_zero_over_the_width():
    mask = np.zeros((64, 64), np.uint8)
    mask[:, :16] = 255
    cells = ops.soft_edge_map(Image.fromarray(mask), 16, 8, 8, "cpu")[0, 0, 0].numpy()
    assert np.allclose(cells[:, :2], 1)
    assert (np.diff(cells[0]) <= 1e-6).all()
    assert np.allclose(cells[:, 5:], 0)


def test_band_is_released_late_and_off_is_unchanged():
    class Denoiser:
        in_channels = 4
        patch_spatial = 2

        def modules(self):
            return ()

        def __call__(self, *, x, context, **kw):
            return torch.full_like(x, 3.0)

    cond = dict(prompt_embeds=torch.tensor(1.), t5_input_ids=None, t5_attn_mask=None, source_mask=None)
    init = torch.zeros(1, 4, 1, 4, 8)
    mask = torch.zeros(1, 1, 1, 4, 8)
    mask[..., :2] = 1
    band = torch.zeros(1, 1, 1, 4, 8)
    band[..., 2:4] = torch.tensor([.9, .5])

    def run(soft_edge):
        return ops.sample_inpaint(Denoiser(), AnimaFlowMatchScheduler(), init, mask, cond, None, num_inference_steps=12,
                                  denoising_strength=1., guidance_scale=None, generator=torch.Generator().manual_seed(1),
                                  device="cpu", dtype=torch.float32, spectrum_params={}, soft_edge=soft_edge)

    plain = run(None)
    torch.testing.assert_close(plain[..., 2:], init[..., 2:])
    soft = run({"map": band, "max_sigma": .6})
    assert (soft[..., 2:4] != 0).all()
    torch.testing.assert_close(soft[..., 4:], init[..., 4:])
    assert soft[..., 2].abs().mean() > soft[..., 3].abs().mean() > 0
    torch.testing.assert_close(run({"map": torch.zeros_like(band), "max_sigma": .6}), plain)
