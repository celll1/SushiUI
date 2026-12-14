"""Euler accumulation and CFG retain small updates with reduced-precision DiTs."""
import pytest
import torch
from types import SimpleNamespace

from core.models.anima import anima_pipeline_ops as ops
from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
from core.prompts.prompt_schedule import StepSchedule


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
def test_sampler_switches_context_lengths_nag_and_signed_weights(route):
    nag, cond_driver = SimpleNamespace(), SimpleNamespace()
    seen = []

    class Denoiser:
        in_channels = 4
        patch_spatial = 2

        def modules(self):
            return ()

        def __call__(self, *, x, context, **kwargs):
            seen.append((context.numel(), getattr(cond_driver, "token_weights", None),
                         getattr(nag, "neg_weights", None)))
            return torch.zeros_like(x)

    def embeds(length):
        return dict(prompt_embeds=torch.ones(length), t5_input_ids=None,
                    t5_attn_mask=None, source_mask=None)

    before, after = embeds(2), embeds(3)
    steps = 4 if route == "txt2img" else 8
    denoiser = Denoiser()
    kwargs = dict(transformer=denoiser, scheduler=AnimaFlowMatchScheduler(),
                  cond_embeds=before, uncond_embeds=None, num_inference_steps=steps,
                  guidance_scale=1., device="cpu", dtype=torch.float32, spectrum_params={},
                  generator=torch.Generator().manual_seed(0),
                  conditioning_schedule=StepSchedule((2, 4), (
                      (before, None, before, (None, None, None), None),
                      (after, None, after, (-1, None, -2), None),
                  )),
                  nag_wrapper=nag, negpip_cond_wrapper=cond_driver)
    if route == "txt2img":
        kwargs.update(height=32, width=32)
    else:
        kwargs.update(init_latents=torch.zeros(1, 4, 1, 4, 4), denoising_strength=.5)
        if route == "inpaint":
            kwargs.update(mask_latents=torch.ones(1, 1, 1, 4, 4))
    getattr(ops, "sample_" + route)(**kwargs)
    assert seen == [(2, None, None)] * 2 + [(3, -1, -2)] * 2
    torch.testing.assert_close(nag.neg_embeds["prompt_embeds"], after["prompt_embeds"])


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
            assert x.dtype == torch.bfloat16 and timesteps.dtype == torch.float32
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


def test_anima_fp32_timesteps_sinusoidal_before_bf16_cast():
    from unittest.mock import patch

    with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
            patch.object(torch.cuda, "_lazy_init"), patch.object(torch._C, "_cuda_init"):
        from core.models.anima.anima_models import Anima

        torch.manual_seed(7)
        model = Anima(
            in_channels=4, out_channels=4, patch_spatial=2, patch_temporal=1,
            model_channels=32, num_blocks=1, num_heads=2, mlp_ratio=2.0,
            crossattn_emb_channels=16, use_adaln_lora=True, adaln_lora_dim=16,
            use_llm_adapter=False, concat_padding_mask=True,
        ).to(dtype=torch.bfloat16).eval()
        x = torch.randn(1, 4, 1, 4, 4, dtype=torch.bfloat16)
        context = torch.randn(1, 8, 16, dtype=torch.bfloat16)
        padding = torch.zeros(1, 1, 4, 4, dtype=torch.bfloat16)
        t_fp32 = torch.tensor([0.123456], dtype=torch.float32)
        t_bf16 = t_fp32.to(torch.bfloat16)

        captured = []
        handle = model.t_embedder[1].register_forward_pre_hook(
            lambda _mod, inp: captured.append(inp[0].detach().clone())
        )
        try:
            with torch.no_grad():
                out_fp32 = model(x, t_fp32, context=context, padding_mask=padding)
                expected_fp32 = model.t_embedder[0](t_fp32[:, None]).to(torch.bfloat16)
                expected_bf16 = model.t_embedder[0](t_bf16[:, None]).to(torch.bfloat16)
        finally:
            handle.remove()

        assert out_fp32.dtype == torch.bfloat16
        assert torch.isfinite(out_fp32).all()
        assert len(captured) == 1 and captured[0].dtype == torch.bfloat16
        assert torch.equal(captured[0], expected_fp32)
        assert not torch.equal(captured[0], expected_bf16)


def test_tokenize_for_anima_unbounded_preserves_over_512_and_pads_short():
    class DummyTokenizer:
        pad_token_id = 7
        padding_side = "right"

        def __call__(self, texts, *, return_tensors="pt", truncation=True,
                     padding=False, max_length=None):
            words = texts[0].split()
            ids = [10 + (i % 50) for i in range(len(words))]
            if truncation and max_length is not None:
                ids = ids[:max_length]
            mask = [1] * len(ids)
            if padding == "max_length" and max_length is not None and len(ids) < max_length:
                pad_n = max_length - len(ids)
                ids = ids + [self.pad_token_id] * pad_n
                mask = mask + [0] * pad_n
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([mask], dtype=torch.long),
            }

    tok = DummyTokenizer()
    for prompt in ("", "one two three"):
        old = ops.tokenize_for_anima(tok, tok, prompt, qwen3_max_length=512, t5_max_length=512)
        new = ops.tokenize_for_anima(tok, tok, prompt, qwen3_max_length=None, t5_max_length=None)
        for k in old:
            assert torch.equal(old[k], new[k]), k

    long_prompt = " ".join(f"tok{i}" for i in range(600))
    capped = ops.tokenize_for_anima(tok, tok, long_prompt, qwen3_max_length=512, t5_max_length=512)
    unbounded = ops.tokenize_for_anima(tok, tok, long_prompt, qwen3_max_length=None, t5_max_length=None)
    assert capped["qwen3_input_ids"].shape == (1, 512)
    assert capped["t5_input_ids"].shape == (1, 512)
    assert unbounded["qwen3_input_ids"].shape == (1, 600)
    assert unbounded["t5_input_ids"].shape == (1, 600)
    assert int(unbounded["qwen3_attn_mask"].sum()) == 600
    assert int(unbounded["t5_attn_mask"].sum()) == 600
