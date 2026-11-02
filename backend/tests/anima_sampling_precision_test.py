"""Euler accumulation and CFG retain small updates with reduced-precision DiTs."""
import pytest
import torch

from core.models.anima import anima_pipeline_ops as ops
from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler


@pytest.mark.parametrize("route,strength", [("txt2img",1.), ("img2img",1.),
    ("img2img",.6), ("inpaint",1.), ("inpaint",.6)])
@pytest.mark.parametrize("guided", [False, True])
def test_low_precision_model_keeps_fp32_flow_state(monkeypatch, route, strength, guided):
    noise = torch.linspace(-1.4, 1.4, 96).reshape(1, 4, 1, 4, 6)
    monkeypatch.setattr(ops.torch, "randn", lambda *a, **kw: noise.to(kw["dtype"]).clone())
    cond = dict(prompt_embeds=torch.tensor(.0703125), t5_input_ids=None,
                t5_attn_mask=None, source_mask=None)
    uncond = dict(cond, prompt_embeds=torch.tensor(.030029296875))
    seen = []

    class Denoiser:
        def modules(self):
            return ()
        in_channels = 4
        patch_spatial = 2

        def __call__(self, *, x, timesteps, context, **kwargs):
            assert x.dtype == timesteps.dtype == torch.bfloat16
            seen.append(x)
            return torch.full_like(x, context.item())

    cfg = 3.5 if guided else 1.
    kwargs = dict(transformer=Denoiser(), scheduler=AnimaFlowMatchScheduler(),
        cond_embeds=cond, uncond_embeds=uncond if guided else None,
        num_inference_steps=40, guidance_scale=cfg, device="cpu", dtype=torch.bfloat16,
        generator=torch.Generator().manual_seed(31), spectrum_params={})
    clean = torch.linspace(.2, .8, 96).reshape_as(noise)
    if route == "txt2img":
        kwargs.update(height=32, width=48)
    else:
        kwargs.update(init_latents=clean, denoising_strength=strength)
    if route == "inpaint":
        mask = torch.ones(1, 1, 1, 4, 6)
        mask[..., :2] = 0
        kwargs["mask_latents"] = mask
    value = getattr(ops, "sample_" + route)(**kwargs)
    velocity = uncond["prompt_embeds"] + cfg * (cond["prompt_embeds"] - uncond["prompt_embeds"]) if guided else cond["prompt_embeds"]
    start = 0 if route == "txt2img" else int(40*(1-strength))
    sigma = kwargs["scheduler"].sigmas[start]
    expected = (1-sigma)*clean + sigma*noise - sigma*velocity
    if route == "inpaint":
        expected = mask * expected + (1 - mask) * clean
    assert seen and value.dtype == torch.float32
    torch.testing.assert_close(value, expected, rtol=0, atol=2e-6)


def test_cfg_subtraction_does_not_round_to_model_dtype():
    cond = torch.tensor([.0703125], dtype=torch.bfloat16)
    uncond = torch.tensor([.030029296875], dtype=torch.bfloat16)
    value, scale, _ = ops._apply_advanced_cfg(cond, uncond, 3.5, .5, 1., {})
    assert scale == 3.5 and value.dtype == torch.float32
    assert torch.equal(value, uncond.float() + 3.5 * (cond.float() - uncond.float()))
