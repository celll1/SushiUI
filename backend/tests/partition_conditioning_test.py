from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from core.inference.partition_conditioning import (
    CanvasGeometry, SpatialCondition, FlowGuide, apply_flow_guides, flow_trajectory_noise, normalize_reference_guides,
)
from core.inference.qwen_image_21_partition import Bounds


def test_spatial_conditions_use_canvas_coordinates_for_pixels_and_multiresolution_residuals():
    geometry = CanvasGeometry(12, 20)
    box = Bounds(2, 4, 10, 16)
    for scale in (1, 2, 8):
        source = torch.arange(12*20*scale*scale).reshape(1, 1, 12*scale, 20*scale)
        assert torch.equal(SpatialCondition(source, geometry).crop(box), source[...,2*scale:10*scale,4*scale:16*scale])
    small = torch.arange(6*10).reshape(1, 1, 6, 10)
    assert torch.equal(SpatialCondition(small, geometry).crop(box), small[...,1:5,2:8])
    with pytest.raises(ValueError, match="align"):
        SpatialCondition(small, geometry).crop(Bounds(1, 0, 12, 20))
    with pytest.raises(ValueError, match="outside"):
        SpatialCondition(small, geometry).crop(Bounds(0, 0, 14, 20))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_guide_updates_state_preview_and_tracked_noise_once_with_ordered_windows(dtype):
    x = torch.ones(1, 4, 1, 8, 12, dtype=dtype)
    first = FlowGuide(x*3, x*5, .5, .5, 1.)
    second = FlowGuide(x*7, x*9, 1., 1., 1.)
    untouched = apply_flow_guides(x, [first, second], progress=0., sigma=1., predicted_x0=x, alignment_noise=x)
    assert torch.equal(untouched[0], x)
    state, preview, noise = apply_flow_guides(x, [first, second], progress=.5, sigma=.5,
        predicted_x0=x, alignment_noise=x)
    assert torch.equal(state, x*2.5) and torch.equal(preview, x*2) and torch.equal(noise, x*3)
    state, preview, noise = apply_flow_guides(x, [first, second], progress=1., sigma=0.,
        predicted_x0=x, alignment_noise=x)
    assert torch.equal(state, x*7) and torch.equal(preview, x*7) and torch.equal(noise, x*9)
    assert state.dtype == dtype


def test_guide_validation_and_cancellation():
    image = Image.new("RGB", (8, 8))
    assert normalize_reference_guides([dict(image=image)], require_flag=False)
    for extra in (dict(strength=float("nan")), dict(strength=-1), dict(start_step=900, end_step=800), dict(image=None)):
        with pytest.raises(ValueError):
            normalize_reference_guides([dict(image=image, is_reference_guide=True)|extra])
    x = torch.zeros(1, 4, 1, 4, 4)
    def cancel():
        raise InterruptedError("cancelled")
    with pytest.raises(InterruptedError):
        apply_flow_guides(x, [FlowGuide(x, x, 1., 0., 1.)], progress=0., sigma=1., cancelled=cancel)


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_guide_keeps_scheduler_sigma_precision_with_float32_references(dtype):
    generator=torch.Generator().manual_seed(931)
    state=torch.randn(1,4,1,8,12,generator=generator).to(dtype)
    clean=torch.randn(state.shape,generator=generator)
    noise=torch.randn(state.shape,generator=generator)
    sigma=.371233
    expected=((1-.43)*state+.43*((1-sigma)*clean+sigma*noise)).to(dtype)
    actual=apply_flow_guides(state,[FlowGuide(clean,noise,.43,0.,1.)],progress=.5,sigma=sigma)[0]
    torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-7)


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_anima_public_samplers_apply_guide_after_assembled_prediction_and_preserve_known_pixels(route, dtype):
    from anima_local_refiner_test import tiny
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    model = tiny(dtype).eval()
    clean = torch.randn(1, 4, 1, 14, 22)
    guide = FlowGuide(clean, torch.randn_like(clean), 1., 1., 1.)
    cond = dict(prompt_embeds=torch.randn(1, 3, 12).to(dtype), t5_input_ids=None, t5_attn_mask=None, source_mask=None)
    options = dict(anima_partition=dict(mode="manual", halo_tokens=0,
        layout=dict(axis="x", ratio=.5, first=None, second=None)))
    records = []
    kwargs = dict(transformer=model, scheduler=AnimaFlowMatchScheduler(), cond_embeds=cond,
        uncond_embeds=dict(cond, prompt_embeds=torch.zeros_like(cond["prompt_embeds"])),
        num_inference_steps=3, guidance_scale=2., spectrum_params=options, reference_guides=[guide],
        generator=torch.Generator().manual_seed(17), device="cpu", dtype=dtype,
        step_callback=lambda i, n, value, *args: records.append(value.clone()))
    if route == "txt2img":
        kwargs.update(height=224, width=352)
    else:
        kwargs.update(init_latents=torch.zeros_like(clean), denoising_strength=.7)
    if route == "inpaint":
        mask = torch.ones(1, 1, 1, 14, 22)
        mask[..., :4] = 0
        kwargs["mask_latents"] = mask
    value = getattr(ops, "sample_"+route)(**kwargs)
    expected = clean if route != "inpaint" else clean*mask
    torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert records and torch.equal(records[-1], value)
    assert options["anima_partition_actual"]["regions"]


def test_anima_guide_encoding_uses_independent_generator_and_prepares_once(monkeypatch):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.reference_guide import prepare_guides
    calls = []
    def encode(vae, image, device, dtype, generator=None):
        calls.append(image.size)
        return torch.randn(1, 4, 1, 4, 6, generator=generator)
    monkeypatch.setattr(ops, "vae_encode_image", encode)
    entries = [dict(is_reference_guide=True, image=Image.new("RGB", (5, 7)))]
    before = torch.get_rng_state().clone()
    first = prepare_guides(None, entries, width=96, height=64, device="cpu", dtype=torch.float32, seed=17, cancelled=lambda:None)
    second = prepare_guides(None, entries, width=96, height=64, device="cpu", dtype=torch.float32, seed=17, cancelled=lambda:None)
    assert calls == [(96, 64), (96, 64)]
    assert torch.equal(first[0].clean, second[0].clean) and torch.equal(first[0].noise, second[0].noise)
    assert torch.equal(before, torch.get_rng_state())


def test_trajectory_noise_keeps_the_guide_noise_blend_at_the_trajectory_std():
    torch.manual_seed(0)
    clean, noise, reference, guide_noise = (torch.randn(1, 4, 32, 32) for _ in range(4))
    sigma = .9
    state = (1-sigma)*clean + sigma*noise
    guided, _, alignment = apply_flow_guides(state, [FlowGuide(reference, guide_noise, .4, 0., 1.)], progress=0.,
                                             sigma=sigma, alignment_noise=noise, trajectory_noise=noise)
    mixed = .6*noise + .4*guide_noise
    mixed = mixed * noise.std() / mixed.std()
    torch.testing.assert_close(guided, (1-sigma)*(.6*clean + .4*reference) + sigma*mixed)
    torch.testing.assert_close(alignment, mixed)
    legacy, _, _ = apply_flow_guides(state, [FlowGuide(reference, guide_noise, .4, 0., 1.)], progress=0., sigma=sigma)
    assert float(((legacy - (1-sigma)*(.6*clean + .4*reference))/sigma).std()) < .8 * float(noise.std())


def test_trajectory_noise_is_recovered_after_deterministic_and_stochastic_steps():
    torch.manual_seed(1)
    clean, noise, fresh = (torch.randn(1, 4, 8, 8) for _ in range(3))
    sigma, sigma_next = .9, .8
    previous = (1-sigma)*clean + sigma*noise
    velocity = noise - clean
    euler = previous + (sigma_next-sigma)*velocity
    torch.testing.assert_close(flow_trajectory_noise(euler, velocity, sigma_next), noise)
    stochastic = (1-sigma_next)*clean + sigma_next*fresh
    torch.testing.assert_close(flow_trajectory_noise(stochastic, velocity, sigma_next, previous=previous, sigma=sigma),
                               fresh)
