"""negative_attention_routing: core math, Anima / SD hooks, encoding and API contract."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import yaml

from api.image_parameter_scope import IMAGE_PARAMETER_ARCHITECTURES, prune_image_parameters
from api.param_defaults import GENERATION_DEFAULTS, OUTPAINT_DEFAULTS
from core.inference.negative_attention import DELTA_CAP, null_centered_subtract, routing_alpha, routing_enabled
from core.prompts.prompt_schedule import StepSchedule, build_prompt_schedule

ROOT = Path(__file__).resolve().parents[2]


def test_subtract_cancels_shared_component_and_caps_per_token():
    torch.manual_seed(0)
    z_pos, z_null = torch.randn(1, 6, 16), torch.randn(1, 6, 16)
    assert torch.equal(null_centered_subtract(z_pos, z_null, z_null, alpha=3.0), z_pos)

    small = z_null + 0.01 * torch.randn(1, 6, 16)
    torch.testing.assert_close(null_centered_subtract(z_pos, small, z_null, 0.5), z_pos - 0.5 * (small - z_null))

    large = z_null + 100 * torch.randn(1, 6, 16)
    delta = z_pos - null_centered_subtract(z_pos, large, z_null, 0.5)
    ratio = delta.norm(dim=-1) / z_pos.norm(dim=-1)
    torch.testing.assert_close(ratio, torch.full_like(ratio, DELTA_CAP))
    cosine = torch.nn.functional.cosine_similarity(delta, large - z_null, dim=-1)
    torch.testing.assert_close(cosine, torch.ones_like(cosine))


def test_subtract_norm_spans_every_head():
    torch.manual_seed(1)
    pos, neg, null = (torch.randn(2, 3, 5, 4) for _ in range(3))
    flat = lambda t: t.transpose(1, 2).reshape(2, 5, 12)
    out = null_centered_subtract(pos, 50 * neg, null, 1.0, feature_dims=(1, 3))
    torch.testing.assert_close(flat(out), null_centered_subtract(flat(pos), flat(50 * neg), flat(null), 1.0))


def test_routing_parameters_are_validated():
    assert routing_enabled({}) is False and routing_alpha({}) == 0.5
    assert routing_alpha({"negative_attention_scale": 2}) == 1.0
    for bad in (-0.1, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError):
            routing_alpha({"negative_attention_scale": bad})
    with pytest.raises(ValueError):
        routing_enabled({"negative_attention_routing": "yes"})


# ---------------------------------------------------------------- Anima

@pytest.fixture
def tiny_anima():
    with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
            patch.object(torch.cuda, "_lazy_init"), patch.object(torch._C, "_cuda_init"):
        from core.models.anima.anima_models import Anima
        torch.manual_seed(11)
        model = Anima(
            max_img_h=32, max_img_w=32, max_frames=8,
            in_channels=4, out_channels=4, patch_spatial=2, patch_temporal=1,
            model_channels=32, num_blocks=2, num_heads=2, mlp_ratio=1.0,
            crossattn_emb_channels=16, use_adaln_lora=True, adaln_lora_dim=8,
            use_llm_adapter=False, concat_padding_mask=True,
        ).eval()
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim >= 2:
                    p.normal_(0, 0.05)
        yield model


def _embeds(context):
    return {"prompt_embeds": context, "t5_input_ids": None, "t5_attn_mask": None, "source_mask": None}


def _inputs():
    torch.manual_seed(3)
    return torch.randn(1, 4, 1, 16, 32), torch.tensor([0.5]), torch.zeros(1, 1, 16, 32)


def test_anima_cross_attention_matches_formula_and_restores(tiny_anima):
    from core.inference.negative_attention_anima import AnimaNegativeAttentionWrapper
    from core.models.anima import anima_attention

    torch.manual_seed(5)
    pos, neg, null = torch.randn(1, 4, 16), 3 * torch.randn(1, 6, 16), torch.randn(1, 2, 16)
    wrapper = AnimaNegativeAttentionWrapper(tiny_anima, 0.5, {"embeds": _embeds(neg), "weights": None}, _embeds(null))
    ca = tiny_anima.blocks[0].cross_attn
    x = torch.randn(1, 7, 32)
    with torch.no_grad(), wrapper.armed():
        actual = ca(x, None, pos)
    with torch.no_grad():
        q, k, v = ca.compute_qkv(x, pos)
        z = [anima_attention.attention([q, *ca.project_context_kv(c)]) for c in (pos, neg, null)]
        expected = ca.output_proj(null_centered_subtract(*z, 0.5))
    torch.testing.assert_close(actual, expected)

    wrapper.restore()
    assert all("forward" not in b.cross_attn.__dict__ and not hasattr(b.cross_attn, "_negative_attention")
               and not hasattr(b.cross_attn, "_negpip_or_nag_patched") for b in tiny_anima.blocks)


def test_anima_wrapper_is_identity_when_negative_equals_null(tiny_anima):
    from core.inference.negative_attention_anima import AnimaNegativeAttentionWrapper
    from core.inference.negpip_anima import AnimaNegPipWrapper

    x, t, pad = _inputs()
    pos, null = torch.randn(1, 4, 16), torch.randn(1, 3, 16)
    negpip = AnimaNegPipWrapper(tiny_anima, torch.tensor([1.0, -1.0, 1.0, 1.0]))
    wrapper = AnimaNegativeAttentionWrapper(negpip, 0.7, {"embeds": _embeds(null), "weights": None}, _embeds(null))
    with torch.no_grad():
        routed = wrapper(x, t, pos, padding_mask=pad)
        plain = negpip(x, t, pos, padding_mask=pad)
        wrapper.set_conditioning({"embeds": _embeds(5 * torch.randn(1, 5, 16)), "weights": None}, _embeds(null))
        moved = wrapper(x, t, pos, padding_mask=pad)
    torch.testing.assert_close(routed, plain)
    assert not torch.allclose(moved, plain)
    assert all(b.cross_attn._negative_attention is None for b in tiny_anima.blocks)
    wrapper.restore()
    negpip.restore()
    assert all("forward" not in b.cross_attn.__dict__ for b in tiny_anima.blocks)


def test_anima_partition_arms_the_wrapper_chain(tiny_anima):
    from core.inference.nag_anima import AnimaNAGWrapper
    from core.inference.negative_attention_anima import AnimaNegativeAttentionWrapper
    from core.inference.negpip_anima import AnimaNegPipWrapper
    from core.models.anima.anima_pipeline_ops import _has_unarmable_wrapper
    from core.models.anima.partition_generation import _ArmedPartitionDriver, generation_model

    x, t, pad = _inputs()
    pos, null = torch.randn(1, 4, 16), torch.randn(1, 3, 16)
    negpip = AnimaNegPipWrapper(tiny_anima, torch.ones(4))
    wrapper = AnimaNegativeAttentionWrapper(negpip, 1.0, {"embeds": _embeds(4 * torch.randn(1, 5, 16)), "weights": None},
                                            _embeds(null))
    assert not _has_unarmable_wrapper(wrapper, None)
    options = dict(anima_partition=dict(mode="auto", max_target_tokens=32, halo_tokens=0))
    driver = generation_model(wrapper, options, wrapped=False)
    assert isinstance(driver, _ArmedPartitionDriver)
    with torch.no_grad():
        routed = driver(x, t, pos, padding_mask=pad)
        assert len(options["anima_partition_actual"]["regions"]) > 1
        wrapper.set_conditioning(None, None)
        plain = driver(x, t, pos, padding_mask=pad)
    assert torch.isfinite(routed).all() and not torch.allclose(routed, plain)
    assert all(b.cross_attn._negative_attention is None and b.cross_attn._negpip_weights is None
               for b in tiny_anima.blocks)
    wrapper.restore()
    negpip.restore()

    nag = AnimaNAGWrapper(tiny_anima, _embeds(null))
    assert _has_unarmable_wrapper(AnimaNegativeAttentionWrapper(nag, 1.0, None, None), None)
    nag.restore()


def test_anima_schedule_encodes_routed_negative_per_segment():
    from core.pipeline_backends.anima import AnimaMixin

    owner = AnimaMixin()
    calls = []

    def encode(*args, routed_negative=None, **kwargs):
        calls.append((args[4], routed_negative))
        return ({"p": args[3]}, {"n": args[4]}, None, None if routed_negative is None else {"r": routed_negative}), False

    owner._anima_encode_conditioning = encode
    params = {"prompt": "1girl", "negative_prompt": "[hat:glasses:0.5], worst quality",
              "negative_attention_routing": True, "negative_attention_scale": 1.5}
    schedule = AnimaMixin._anima_prompt_schedule(params, 10)
    assert schedule.at_step(0).negative == "hat, worst quality"
    args = (None, None, None, 5.0, params, "cpu", "cpu", torch.float32, "m", False, False, None)
    encoded, _ = owner._anima_encode_schedule(schedule, *args)
    assert calls == [("", "hat, worst quality"), ("", "glasses, worst quality")]
    assert encoded.at_step(9)[4] == {"embeds": {"r": "glasses, worst quality"}, "weights": None}

    calls.clear()
    owner._anima_encode_schedule(schedule, *args[:4], {**params, "negative_attention_scale": 0.0}, *args[5:])
    owner._anima_encode_schedule(schedule, *args[:4], {**params, "negative_attention_routing": False}, *args[5:])
    assert calls == [("", None), ("", None), ("hat, worst quality", None), ("glasses, worst quality", None)]

    # Scale 0 drops a signed negative: no NegPip rows, so the positive is not emphasized twice.
    signed = AnimaMixin._anima_prompt_schedule({"prompt": "(fox:1.3)", "negative_prompt": "(hat:-1)"}, 10)
    encoded, _ = owner._anima_encode_schedule(signed, *args[:4], {**params, "negative_attention_scale": 0.0}, *args[5:])
    assert encoded.values[0][3] == (None, None, None) and encoded.values[0][4] is None


def test_anima_drivers_put_routing_outermost(tiny_anima):
    from core.inference.negative_attention_anima import AnimaNegativeAttentionWrapper
    from core.pipeline_backends.anima import AnimaMixin

    null = _embeds(torch.randn(1, 2, 16))
    routed = {"embeds": _embeds(torch.randn(1, 3, 16)), "weights": None}
    value = (None, null, None, (torch.ones(4), None, None), routed)
    conditioning = StepSchedule((10,), (value,))
    cond_driver, negpip_cond, negpip_uncond, nag, routed_wrapper = AnimaMixin()._anima_conditioning_drivers(
        {"negative_attention_scale": 2.0}, tiny_anima, conditioning, value)
    assert isinstance(cond_driver, AnimaNegativeAttentionWrapper) and cond_driver is routed_wrapper
    assert routed_wrapper.transformer is negpip_cond and negpip_uncond is None and nag is None
    assert routed_wrapper.routing.alpha == 1.0 and routed_wrapper.routing.null is null
    routed_wrapper.restore()
    negpip_cond.restore()


# ---------------------------------------------------------------- SD1.5 / SDXL

def _sd_attention():
    from diffusers.models.attention_processor import Attention
    torch.manual_seed(7)
    return Attention(query_dim=16, cross_attention_dim=8, heads=2, dim_head=8).eval()


def _sd_reference(attn, hidden, positive, negative, null, alpha):
    def bhsd(t):
        return t.view(t.shape[0], -1, attn.heads, 8).transpose(1, 2)

    query = bhsd(attn.to_q(hidden))
    z = [torch.nn.functional.scaled_dot_product_attention(query, bhsd(attn.to_k(c)), bhsd(attn.to_v(c)))
         for c in (positive, negative, null)]
    out = null_centered_subtract(*z, alpha, feature_dims=(1, 3))
    return attn.to_out[0](out.transpose(1, 2).reshape(hidden.shape[0], -1, 16))


def test_sd_negpip_processor_routes_cond_rows_only():
    from core.inference.negative_attention_sd import SDNegativeAttention
    from core.inference.negpip_processor import NegPipAttnProcessor2_0

    attn = _sd_attention()
    processor = NegPipAttnProcessor2_0()
    attn.set_processor(processor)
    torch.manual_seed(8)
    hidden = torch.randn(2, 6, 16)
    uncond, positive = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    negative, null = 3 * torch.randn(1, 5, 8), torch.randn(1, 3, 8)
    with torch.no_grad():
        plain = attn(hidden, encoder_hidden_states=torch.cat((uncond, positive)))
        processor.negative_attention = SDNegativeAttention(0.5, negative, null)
        processor.positive_context = positive
        routed = attn(hidden, encoder_hidden_states=torch.cat((uncond, positive)))
        torch.testing.assert_close(routed[:1], plain[:1])
        torch.testing.assert_close(routed[1:], _sd_reference(attn, hidden[1:], positive, negative, null, 0.5))

        single = attn(hidden[1:], encoder_hidden_states=positive)
        torch.testing.assert_close(single, routed[1:])
        other = attn(hidden[1:], encoder_hidden_states=positive.clone())
        torch.testing.assert_close(other, plain[1:])


def test_sd_nag_processor_routes_cond_before_guidance():
    from core.inference.nag_processor import NAGAttnProcessor2_0
    from core.inference.negative_attention_sd import SDNegativeAttention

    attn = _sd_attention()
    processor = NAGAttnProcessor2_0(nag_scale=3.0, nag_tau=2.5, nag_alpha=0.5)
    attn.set_processor(processor)
    torch.manual_seed(9)
    hidden = torch.randn(2, 6, 16)
    contexts = torch.randn(3, 4, 8)
    null = torch.randn(1, 3, 8)
    with torch.no_grad():
        plain = attn(hidden, encoder_hidden_states=contexts)
        processor.negative_attention = SDNegativeAttention(0.5, null, null)
        torch.testing.assert_close(attn(hidden, encoder_hidden_states=contexts), plain)
        processor.negative_attention = SDNegativeAttention(0.5, 3 * torch.randn(1, 5, 8), null)
        routed = attn(hidden, encoder_hidden_states=contexts)
    torch.testing.assert_close(routed[:1], plain[:1])
    assert not torch.allclose(routed[1:], plain[1:])


def test_sd_conditioning_carries_routed_contexts():
    from core.inference.negative_attention_sd import build_state
    from core.inference.sd_prompt_schedule import SDConditioning

    text = torch.ones(1, 2, 2, dtype=torch.float64)
    value = SDConditioning(text, text, None, None, None, None, {"routed": torch.ones(3, dtype=torch.float64)},
                           3 * text, 2 * text)
    moved = value.to("cpu", torch.float32)
    assert moved.routed.dtype == moved.null.dtype == moved.weights["routed"].dtype == torch.float32
    state = build_state(0.25, moved)
    assert state.routing.alpha == 0.25 and torch.equal(state.routing.negative_weights, torch.ones(3))
    assert build_state(0.25, value._replace(routed=None)) is None
    assert SDConditioning(text, text, None, None, None, None, None).routed is None


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
def test_sd_loops_install_and_switch_routing_without_forcing_cfg(route):
    from diffusers import EulerDiscreteScheduler
    from PIL import Image
    from core.inference import custom_sampling as ops
    from core.inference.negpip_processor import NegPipAttnProcessor2_0
    from core.inference.sd_prompt_schedule import SDConditioning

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
            state = proc.negative_attention
            self.seen.append((type(proc), encoder_hidden_states.shape[0],
                              None if state is None else state.routing.negative.shape[1],
                              proc.positive_context is encoder_hidden_states))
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

    text = torch.ones(1, 2, 2)
    first = SDConditioning(text, text, None, None, None, None, None)
    last = first._replace(routed=torch.ones(1, 5, 2), null=torch.ones(1, 3, 2))
    unet = Denoiser()
    original = unet.attn_processors
    pipeline = SimpleNamespace(unet=unet, vae=VAE(), scheduler=EulerDiscreteScheduler(), vae_scale_factor=8,
                               text_encoder_2=None)
    options = dict(pipeline=pipeline, prompt_embeds=first.positive, negative_prompt_embeds=first.negative,
                   width=32, height=32, guidance_scale=1.0, conditioning_schedule=StepSchedule((2, 4), (first, last)),
                   negative_attention=None, negative_attention_alpha=0.5, loop_decode="none",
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
    assert unet.seen == [(NegPipAttnProcessor2_0, 1, None, True)] * 2 + [(NegPipAttnProcessor2_0, 1, 5, True)] * 2
    assert unet.attn_processors == original


def test_sd_encode_schedule_encodes_routed_and_null_on_their_own():
    from core.pipeline import DiffusionPipelineManager

    manager = DiffusionPipelineManager.__new__(DiffusionPipelineManager)
    calls = []

    def encode(positive, negative="", pipeline=None, skip_emphasis=False):
        calls.append((positive, negative))
        tensor = torch.full((1, 2 + len(positive), 2), float(len(positive)))
        return tensor, torch.zeros(1, 2, 2), None, None

    manager._encode_prompt_with_weights = encode
    manager._negpip_eligible = Mock(return_value=False)
    manager._stage_sd_text_encoders_for_conditioning = Mock(return_value=False)
    params = {"prompt": "1girl", "negative_prompt": "hat", "negative_attention_routing": True}
    schedule, _ = manager._sd_encode_schedule(params, SimpleNamespace(dtype=torch.float32), 10, "m", False, False)
    assert calls == [("1girl", ""), ("hat", ""), ("", "")]
    assert manager._stage_sd_text_encoders_for_conditioning.call_args.kwargs["allow_cache_bypass"] is False
    value = schedule.values[0]
    assert value.routed.shape[1] == 5 and value.null.shape[1] == 2

    calls.clear()
    manager._sd_encode_schedule({**params, "negative_attention_routing": False}, SimpleNamespace(dtype=torch.float32),
                                10, "m", False, False)
    assert calls == [("1girl", "hat")]


# ---------------------------------------------------------------- API contract

def test_contract_scope_openapi_and_capabilities():
    from api.arch_capabilities import check_arch_capabilities

    for defaults in (GENERATION_DEFAULTS, OUTPAINT_DEFAULTS):
        assert defaults["negative_attention_routing"] is False and defaults["negative_attention_scale"] == 1.0
    for key in ("negative_attention_routing", "negative_attention_scale"):
        assert IMAGE_PARAMETER_ARCHITECTURES[key] == ("anima", "sd15", "sdxl")

    for arch, kept in (("sdxl", True), ("anima", True), ("flux2", False)):
        params = {"negative_attention_routing": True, "negative_attention_scale": 1.2}
        prune_image_parameters(params, arch)
        assert ("negative_attention_routing" in params) is kept
    with patch("api.generation_status.add_warning"):
        warned = check_arch_capabilities({"negative_attention_routing": True}, "flux2")
    assert any("negative_attention_routing" in w["message"] for w in warned)

    routes = (ROOT / "backend/api/routes.py").read_text(encoding="utf-8")
    assert routes.count("negative_attention_routing: bool = Form(") == 4
    assert routes.count("negative_attention_scale: float = Form(") == 4
    assert routes.count('"negative_attention_routing": negative_attention_routing,') == 4
    assert routes.count('"negative_attention_scale": negative_attention_scale,') == 4

    openapi = yaml.safe_load((ROOT / "openapi.yaml").read_text(encoding="utf-8"))
    generation = openapi["components"]["schemas"]["GenerationParams"]["properties"]
    assert generation["negative_attention_routing"]["default"] is False
    assert generation["negative_attention_scale"]["default"] == 1.0
    gallery = openapi["components"]["schemas"]["GeneratedImage"]["properties"]
    assert {"negative_attention_routing", "negative_attention_scale"} <= set(gallery)
