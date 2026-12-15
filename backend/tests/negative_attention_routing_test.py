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


@pytest.fixture(autouse=True)
def _no_cuda(request, monkeypatch):
    if "cuda" in request.node.name or "fused" in request.node.name:
        return
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: None)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda *a, **k: None)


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


# ---------------------------------------------------------------- joint attention (LSE split)

def test_lse_split_equals_one_softmax_over_all_keys():
    from core.attention.lse import attention_with_lse, merge_attention

    torch.manual_seed(12)
    q, image_k, image_v = torch.randn(2, 9, 3, 8), torch.randn(2, 11, 3, 8), torch.randn(2, 11, 3, 8)
    text_k, text_v = torch.randn(2, 5, 3, 8), torch.randn(2, 5, 3, 8)
    valid = torch.tensor([[True, True, True, False, False], [True] * 5])

    def fused(keys, values, mask):
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2), attn_mask=mask[:, None, None, :])
        return out.transpose(1, 2)

    full_mask = torch.cat((valid, torch.ones(2, 11, dtype=torch.bool)), dim=1)
    expected = fused(torch.cat((text_k, image_k), 1), torch.cat((text_v, image_v), 1), full_mask)
    merged, _ = merge_attention([attention_with_lse(q, image_k, image_v), attention_with_lse(q, text_k, text_v, valid)])
    torch.testing.assert_close(merged, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(__import__("os").environ.get("SUSHI_NEGATIVE_ATTENTION_GPU") != "1",
                    reason="Explicit idle-GPU check (fused CUDA kernel)")
def test_fused_routed_combine_matches_reference_math():
    from core.attention.lse import attention_with_lse, merge_attention
    from core.inference.negative_attention_triton import routed_combine

    torch.manual_seed(13)
    q = torch.randn(2, 300, 4, 32, device="cuda", dtype=torch.bfloat16)
    image = attention_with_lse(q, torch.randn_like(q), torch.randn_like(q))
    parts = [attention_with_lse(q, torch.randn(2, n, 4, 32, device="cuda", dtype=torch.bfloat16) * s,
                                torch.randn(2, n, 4, 32, device="cuda", dtype=torch.bfloat16) * s)
             for n, s in ((7, 1.0), (5, 6.0), (3, 1.0))]
    for alpha in (0.25, 3.0):
        z = [merge_attention((image, part))[0] for part in parts]
        expected = null_centered_subtract(*z, alpha, feature_dims=(-2, -1))
        torch.testing.assert_close(routed_combine(image, *parts, alpha, DELTA_CAP).float(), expected,
                                   atol=2e-2, rtol=2e-2)


def _tiny_qwen():
    from core.models.qwen_image_21.vendor.transformer import QwenImage21Transformer2DModel
    torch.manual_seed(31)
    return QwenImage21Transformer2DModel(
        in_channels=8, out_channels=8, num_layers=2, attention_head_dim=16, num_attention_heads=2,
        context_in_dim=32, mlp_ratio=2, axes_dims_rope=(4, 6, 6)).eval()


def _qwen_kwargs(text, mask=None):
    hidden = torch.randn(1, 16, 8, generator=torch.Generator().manual_seed(5))
    image_mask = torch.cat([torch.zeros(1, text.shape[1], dtype=torch.bool), torch.ones(1, 4, dtype=torch.bool)], 1)
    return dict(hidden_states=hidden, timestep=torch.tensor([0.4]), encoder_hidden_states=text,
                encoder_hidden_states_mask=torch.ones(1, text.shape[1], dtype=torch.long) if mask is None else mask,
                img_shapes=[[(1, 4, 4)]], img_mask=image_mask, return_dict=False)


def _prefix_cache(model, text, mask=None, target_frame=None):
    from core.models.qwen_image_21.vendor.transformer import QwenImage21KVCache
    cache = QwenImage21KVCache(len(model.transformer_blocks))
    assert model(**_qwen_kwargs(text, mask), kv_cache=cache, kv_cache_mode="prefix",
                 prefix_target_frame=target_frame) is None
    return cache


def test_qwen_prefix_shift_reproduces_the_contexts_own_layout():
    model = _tiny_qwen()
    positive, negative = torch.randn(1, 3, 32), torch.randn(1, 8, 32)
    pos_kwargs = dict(_qwen_kwargs(positive), encoder_hidden_states_mask=None)
    frame = model.target_frame(pos_kwargs["img_shapes"], pos_kwargs["img_mask"])
    with torch.no_grad():
        own = model(**dict(_qwen_kwargs(negative), encoder_hidden_states_mask=None))[0][:, -16:]
        shifted = model(**pos_kwargs, kv_cache=_prefix_cache(model, negative, target_frame=frame),
                        kv_cache_mode="cached")[0]
        unshifted = model(**pos_kwargs, kv_cache=_prefix_cache(model, negative), kv_cache_mode="cached")[0]
    torch.testing.assert_close(shifted, own, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(unshifted, own, atol=1e-3)


def test_qwen_prefix_extraction_matches_full_prefill():
    from core.models.qwen_image_21.vendor.transformer import QwenImage21KVCache
    model = _tiny_qwen()
    text = torch.randn(1, 4, 32)
    mask = torch.tensor([[1, 1, 1, 0]])
    with torch.no_grad():
        full = QwenImage21KVCache(2)
        model(**_qwen_kwargs(text, mask), kv_cache=full, kv_cache_mode="extract")
        prefix = _prefix_cache(model, text, mask)
    assert prefix.key_valid.tolist() == [[True, True, True, False]]
    for a, b in zip(full.layer_caches, prefix.layer_caches):
        torch.testing.assert_close(b.k, a.k, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(b.v, a.v, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("cached", [False, True])
def test_qwen_routing_is_identity_when_negative_is_empty_and_moves_otherwise(cached):
    from core.inference.negative_attention_qwen_image_21 import QwenNegativeAttention, arm
    from core.models.qwen_image_21.vendor.transformer import QwenImage21KVCache

    model = _tiny_qwen()
    positive, empty = torch.randn(1, 3, 32), torch.randn(1, 2, 32)
    negative, negative_mask = 4 * torch.randn(1, 5, 32), torch.tensor([[1, 1, 1, 1, 0]])

    def run(state):
        cache = None
        if cached:
            cache = QwenImage21KVCache(2)
            model(**_qwen_kwargs(positive), kv_cache=cache, kv_cache_mode="extract")
        arm(model, state)
        try:
            return model(**_qwen_kwargs(positive), **(dict(kv_cache=cache, kv_cache_mode="cached") if cached else {}))[0]
        finally:
            arm(model, None)

    kwargs = _qwen_kwargs(positive)
    frame = model.target_frame(kwargs["img_shapes"], kwargs["img_mask"])
    with torch.no_grad():
        null_cache = _prefix_cache(model, empty, target_frame=frame)
        plain = run(None)
        identity = run(QwenNegativeAttention(1.0, _prefix_cache(model, empty, target_frame=frame), null_cache))
        moved = run(QwenNegativeAttention(
            1.0, _prefix_cache(model, negative, negative_mask, target_frame=frame), null_cache))
    torch.testing.assert_close(identity, plain, atol=2e-5, rtol=2e-5)
    assert not torch.allclose(moved, plain, atol=1e-3)
    assert all(block.attn._negative_attention is None for block in model.transformer_blocks)


def _qwen_harness(captured):
    from core.pipeline_backends.qwen_image_21 import QwenImage21Mixin

    class _Pipe:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(images=[object()])

    class _Session:
        def set_step(self, _step, _total):
            pass

    class _Harness(QwenImage21Mixin):
        cancel_requested = False
        qwen_image_21_components = {"transformer": SimpleNamespace()}
        _qwen21_lora_session_instance = _Session()

        def _qwen_image_21_pipe(self):
            return _Pipe()

        def _load_lora_qwen21(self, _configs):
            return 0

        def _unload_lora_qwen21(self):
            return 0

    return _Harness()


def test_qwen_backend_routes_negative_and_refuses_partition():
    from api.error_handlers import ValidationError

    base = {"prompt": "a cat", "negative_prompt": "hat", "steps": 2, "seed": 3,
            "negative_attention_routing": True, "negative_attention_scale": 1.5}
    for cfg, cfg_negative in ((1.0, None), (4.0, "")):
        captured = {}
        _qwen_harness(captured)._qwen_image_21_run({**base, "cfg_scale": cfg})
        assert captured["negative_attention"] == {"alpha": 0.75, "prompt": "hat"}
        assert captured["negative_prompt"] == cfg_negative and captured["true_cfg_scale"] == cfg

    captured = {}
    _qwen_harness(captured)._qwen_image_21_run({**base, "cfg_scale": 4.0, "negative_attention_routing": False})
    assert captured["negative_attention"] is None and captured["negative_prompt"] == "hat"

    with pytest.raises(ValidationError, match="full-frame"):
        _qwen_harness({})._qwen_image_21_run(
            {**base, "width": 1024, "height": 1024,
             "qwen_image_21_partition": {"version": 1, "mode": "auto", "max_target_tokens": 1024, "halo_tokens": 0}})


# ---------------------------------------------------------------- MOSS-Image

def _tiny_moss(layers=2):
    from core.models.moss_image.vendor.pipeline_moss_image import MOSSImageTransformer
    torch.manual_seed(127)
    return MOSSImageTransformer(dim=32, ffn_dim=64, freq_dim=8, latent_channels=8, num_heads=2,
                                num_layers=layers, rope_base=10000., text_dim=16).eval()


def _moss_request(negative, null, alpha):
    return dict(alpha=alpha, negative=negative, negative_mask=torch.ones(negative.shape[:2], dtype=torch.bool),
                null=null, null_mask=torch.ones(null.shape[:2], dtype=torch.bool))


def test_moss_rope_offset_moves_the_layout_on_f_only():
    model = _tiny_moss()
    plain = model.rope(2, 3, 4, "cpu")
    assert torch.equal(model.rope(2, 3, 4, "cpu", text_offset=0), plain)
    shifted = model.rope(2, 3, 4, "cpu", text_offset=-3)
    q = torch.randn(1, 6 + 4, 2, 16)
    from core.models.moss_image.vendor.pipeline_moss_image import _rotate
    scores = lambda rope: torch.einsum("bihd,bjhd->bhij", _rotate(q, rope), _rotate(q, rope))
    torch.testing.assert_close(scores(shifted), scores(plain), atol=1e-4, rtol=1e-4)


def test_moss_routing_identity_and_alignment():
    model = _tiny_moss()
    torch.manual_seed(5)
    image, time = torch.randn(1, 8, 2, 3), torch.tensor([600.])
    positive, negative, empty = torch.randn(1, 5, 16), torch.randn(1, 7, 16) * 3, torch.randn(1, 2, 16)
    with torch.no_grad():
        plain = model(image, time, positive).sample
        unscaled = model(image, time, positive, negative_attention=_moss_request(negative, empty, 0.0)).sample
        identity = model(image, time, positive, negative_attention=_moss_request(empty, empty, 1.0)).sample
        moved = model(image, time, positive, negative_attention=_moss_request(negative, empty, 1.0)).sample
    torch.testing.assert_close(unscaled, plain, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(identity, plain, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(moved, plain, atol=1e-4)

    one = _tiny_moss(layers=1)
    captured = []
    one.layers[0].register_forward_hook(lambda _module, _args, output: captured.append(output))
    with torch.no_grad():
        one(image, time, positive, negative_attention=_moss_request(negative, empty, 1.0))
        one(image, time, negative)
    routed, own = captured
    torch.testing.assert_close(routed[:, 6 + 5:6 + 5 + 7], own[:, 6:], atol=1e-5, rtol=1e-5)


def test_moss_routing_refuses_shared_attention_paths():
    model = _tiny_moss()
    image, positive = torch.randn(1, 8, 2, 3), torch.randn(1, 5, 16)
    request = _moss_request(torch.randn(1, 3, 16), torch.randn(1, 2, 16), 0.5)
    nag = dict(negative=torch.randn(1, 3, 16), mask=None, options=dict(scale=3., tau=2.5, alpha=.25))
    with torch.no_grad(), pytest.raises(ValueError, match="NAG"):
        model(image, torch.tensor([500.]), positive, nag=nag, negative_attention=request)


def test_moss_runtime_routes_positive_forwards_only():
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.vendor.pipeline_moss_image import MOSSImageScheduler

    model = _tiny_moss()
    positive, negative = torch.randn(1, 5, 16), torch.randn(1, 2, 16)
    request = _moss_request(torch.randn(1, 3, 16), negative, 0.5)
    seen = []
    original = model.forward

    def spy(*args, **kwargs):
        seen.append((args[2] is positive, kwargs.get("negative_attention") is not None))
        return original(*args, **kwargs)

    model.forward = spy
    sample_latents(model, MOSSImageScheduler(), positive, None, negative=negative, negative_mask=None,
                   height=32, width=48, steps=2, cfg=3., generator=torch.Generator().manual_seed(1),
                   uncond_skip_layers=[], slg_layers=[], slg_scale=0., slg_start=0., slg_stop=1.,
                   cancel_check=lambda: None, negative_attention=request)
    assert seen and all(routed == is_positive for is_positive, routed in seen)
    assert any(is_positive for is_positive, _ in seen) and not all(is_positive for is_positive, _ in seen)


def _tiny_iris(dual_depth=1, depth=2):
    from dataclasses import replace
    from core.models.iris_3b.vendor.models import IrisDiT
    from iris_3b_native_test import tiny_config
    cfg = tiny_config()
    cfg.model = replace(cfg.model, dual_depth=dual_depth, depth=depth, adaln_zero_init=False, num_kv_heads=2)
    torch.manual_seed(31)
    model = IrisDiT(cfg.model).eval()
    torch.nn.init.normal_(model.final_layer.linear.weight, std=.03)
    return model, cfg


def _iris_text(scale=1., valid=5):
    return torch.randn(1, 8, 2, 32) * scale, torch.tensor([[1] * valid + [0] * (8 - valid)])


def test_iris_routing_identity_and_alignment():
    from core.models.iris_3b.attention import attention_backend
    from core.models.iris_3b.negative_attention import RoutedText
    model, _ = _tiny_iris()
    torch.manual_seed(5)
    image, time = torch.randn(1, 3, 8, 12), torch.tensor([600.])
    positive, negative, empty = _iris_text(valid=7), _iris_text(3., valid=3), _iris_text(valid=1)

    def run(routed=None, text=positive, target=model):
        with torch.no_grad(), attention_backend(target, GENERATION_DEFAULTS["attention_type"]):
            if routed is None:
                return target(image, time, text[0], y_mask=text[1]).x
            with routed.armed(target):
                return target(image, time, text[0], y_mask=text[1]).x

    plain = run()
    torch.testing.assert_close(run(RoutedText(*negative, *empty, 0.)), plain, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(run(RoutedText(*empty, *empty, 1.)), plain, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(run(RoutedText(*negative, *empty, 1.)), plain, atol=1e-4)
    assert getattr(model, "_iris_negative_attention", None) is None

    for dual_depth in (0, 1):
        one, _ = _tiny_iris(dual_depth=dual_depth, depth=1)
        captured = []
        one.blocks[0].register_forward_hook(lambda _module, _args, output: captured.append(output[1]))
        run(RoutedText(*negative, *empty, 1.), target=one)
        run(text=negative, target=one)
        routed, own = captured
        torch.testing.assert_close(routed[:, 8:16], own, atol=1e-5, rtol=1e-5)


def test_iris_runtime_routes_positive_forwards_only():
    from core.models.iris_3b.attention import attention_backend
    from core.models.iris_3b.runtime import sample
    from core.models.iris_3b.vendor.text.base import TextEncoding
    model, cfg = _tiny_iris()
    positive, negative, empty = (TextEncoding(*_iris_text()) for _ in range(3))
    seen = []
    original = model.forward

    def spy(x, time, text, **kwargs):
        seen.append((x.shape[0], getattr(model, "_iris_negative_attention", None) is not None,
                     torch.equal(text, positive.embeddings)))
        return original(x, time, text, **kwargs)

    model.forward = spy
    request = dict(alpha=.5, negative=negative, null=empty)
    with attention_backend(model, GENERATION_DEFAULTS["attention_type"]):
        sample(model, cfg, positive, empty, height=8, width=12, steps=2, cfg_scale=3., seed=4,
               device="cpu", sampler="euler", negative_attention=request)
        with pytest.raises(ValueError, match="NAG"):
            sample(model, cfg, positive, empty, height=8, width=12, steps=2, cfg_scale=3., seed=4,
                   device="cpu", sampler="euler", negative_attention=request, nag_negative=negative,
                   guidance=dict(nag_enable=True, nag_scale=2.))
    assert seen and all(rows == 1 and routed == is_positive for rows, routed, is_positive in seen)
    assert {is_positive for _, _, is_positive in seen} == {True, False}


def test_iris_conditioning_moves_the_negative_out_of_cfg():
    from core.models.iris_3b.conditioning import encode_conditioning
    from core.models.iris_3b.guidance import resolve_guidance
    from core.models.iris_3b.nag import resolve_nag
    from core.models.iris_3b.vendor.text.base import TextEncoding
    from iris_3b_native_test import tiny_config

    class Encoder:
        calls = []

        def to(self, device):
            return self

        def encode(self, prompts):
            self.calls.append(prompts[0])
            return TextEncoding(torch.zeros(1, 8, 2, 32), torch.ones(1, 8))

        def null(self, prompt=""):
            self.calls.append(prompt)
            return TextEncoding(torch.zeros(1, 8, 2, 32), torch.ones(1, 8))

    params = dict(prompt="fox", negative_prompt="hat", cfg_scale=3.)
    guidance = resolve_guidance(params) | resolve_nag(params)
    off = encode_conditioning(Encoder(), tiny_config().text_encoder, params, guidance, "cpu", cache_enabled=False)
    assert Encoder.calls == ["fox", "hat"] and off[3:] == (None, None)
    Encoder.calls.clear()
    routed = encode_conditioning(Encoder(), tiny_config().text_encoder, params | dict(negative_attention_routing=True),
                                 guidance, "cpu", cache_enabled=False)
    assert Encoder.calls == ["fox", "", "hat"] and routed[4] is routed[1]


# ---------------------------------------------------------------- API contract

def test_contract_scope_openapi_and_capabilities():
    from api.arch_capabilities import check_arch_capabilities

    for defaults in (GENERATION_DEFAULTS, OUTPAINT_DEFAULTS):
        assert defaults["negative_attention_routing"] is False and defaults["negative_attention_scale"] == 1.0
    for key in ("negative_attention_routing", "negative_attention_scale"):
        assert IMAGE_PARAMETER_ARCHITECTURES[key] == (
            "iris_3b", "zimage", "flux2", "ideogram4", "lens", "minit2i", "anima", "krea2", "qwen_image_21",
            "ming_image_01", "sensenova", "moss_image", "sd15", "sdxl")

    for arch, kept in (("sdxl", True), ("anima", True), ("qwen_image_21", True), ("moss_image", True),
                       ("iris_3b", True), ("krea2", True), ("ideogram4", True), ("flux2", True), ("lens", True),
                       ("zimage", True), ("minit2i", True), ("sensenova", True), ("ming_image_01", True),
                       ("ltx2", False)):
        params = {"negative_attention_routing": True, "negative_attention_scale": 1.2}
        prune_image_parameters(params, arch)
        assert ("negative_attention_routing" in params) is kept
    with patch("api.generation_status.add_warning"):
        warned = check_arch_capabilities({"negative_attention_routing": True}, "ltx2")
        # Ming's CFG has no negative branch; its negative prompt is accepted only with routing on.
        routed = check_arch_capabilities({"negative_prompt": "hat", "negative_attention_routing": True}, "ming_image_01")
        plain = check_arch_capabilities({"negative_prompt": "hat"}, "ming_image_01")
    assert any("negative_attention_routing" in w["message"] for w in warned)
    assert not any("negative_prompt" in w["message"] for w in routed)
    assert any("negative_prompt" in w["message"] for w in plain)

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


# --------------------------------------------------------------- audit fixes

def test_anima_routed_kv_and_adapter_cache_invalidate_on_weight_change(tiny_anima):
    from core.inference.negative_attention_anima import AnimaNegativeAttentionWrapper

    torch.manual_seed(7)
    x, t, pad = _inputs()
    pos, neg, null = torch.randn(1, 4, 16), 3 * torch.randn(1, 6, 16), torch.randn(1, 2, 16)

    wrapper = AnimaNegativeAttentionWrapper(tiny_anima, 0.5, {"embeds": _embeds(neg), "weights": None}, _embeds(null))
    try:
        with torch.no_grad():
            before = wrapper(x, t, pos, padding_mask=pad)
            # Simulate a scheduled LoRA changing k_proj weight/scale mid-generation.
            tiny_anima.blocks[0].cross_attn.k_proj.weight.add_(0.25)
            after_proj = wrapper(x, t, pos, padding_mask=pad)
            fresh = AnimaNegativeAttentionWrapper(
                tiny_anima, 0.5, {"embeds": _embeds(neg), "weights": None}, _embeds(null),
            )
            try:
                expected = fresh(x, t, pos, padding_mask=pad)
            finally:
                fresh.restore()
            torch.testing.assert_close(after_proj, expected, atol=1e-6, rtol=1e-6)
            assert not torch.allclose(before, after_proj)

            # Simulate a scheduled LoRA changing llm_adapter weight/scale mid-generation.
            adapter = torch.nn.Linear(16, 16, bias=False).eval()
            torch.nn.init.eye_(adapter.weight)
            tiny_anima.llm_adapter = adapter
            calls = [0]
            orig_preprocess = tiny_anima._preprocess_text_embeds

            def _preprocess(src, target_ids, target_attention_mask=None, source_attention_mask=None):
                calls[0] += 1
                return adapter(src)

            tiny_anima._preprocess_text_embeds = _preprocess
            try:
                w2 = AnimaNegativeAttentionWrapper(
                    tiny_anima, 0.5, {"embeds": _embeds(neg), "weights": None}, _embeds(null),
                )
                try:
                    w2(x, t, pos, padding_mask=pad)
                    assert calls[0] == 3  # neg + null + pos
                    w2(x, t, pos, padding_mask=pad)
                    assert calls[0] == 4  # neg + null cached; only pos runs
                    adapter.weight.mul_(2.0)
                    w2(x, t, pos, padding_mask=pad)
                    assert calls[0] == 7  # neg + null invalidated and recomputed + pos
                finally:
                    w2.restore()
            finally:
                tiny_anima._preprocess_text_embeds = orig_preprocess
                delattr(tiny_anima, "llm_adapter")
    finally:
        wrapper.restore()


def test_sd_routed_kv_cache_invalidates_and_handles_batch_cfg_off_style_capture_and_nag_split():
    from diffusers.models.attention_processor import Attention
    from core.inference.attention_processors import set_style_context
    from core.inference.nag_processor import NAGAttnProcessor2_0
    from core.inference.negative_attention_sd import SDNegativeAttention, subtract_cond_rows
    from core.inference.negpip_processor import NegPipAttnProcessor2_0
    from core.inference.reference_style import StyleContext, StyleTransferConfig

    torch.manual_seed(13)
    attn = Attention(query_dim=16, cross_attention_dim=16, heads=2, dim_head=8).eval()
    pos = torch.randn(1, 5, 16)
    neg = torch.randn(1, 4, 16)
    null = torch.randn(1, 3, 16)
    state = SDNegativeAttention(0.5, neg, null)

    # 1) Cache invalidation when to_k/to_v changes (scheduled LoRA).
    q = torch.randn(1, 2, 6, 8)
    h = torch.randn(1, 2, 6, 8)
    attend = lambda qq, kk, vv: torch.nn.functional.scaled_dot_product_attention(qq, kk, vv)
    with torch.no_grad():
        out1 = state.subtract(attn, q, h, attend)
        attn.to_k.weight.add_(0.25)
        out2 = state.subtract(attn, q, h, attend)
        fresh = SDNegativeAttention(0.5, neg, null).subtract(attn, q, h, attend)
    torch.testing.assert_close(out2, fresh, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out1, out2)

    # 2) batch > 1 with CFG off (encoder_hidden_states is positive_context) routes ALL rows.
    pos_b2 = pos.repeat(2, 1, 1)
    q_b2 = torch.randn(2, 2, 6, 8)
    h_b2 = torch.randn(2, 2, 6, 8)
    with torch.no_grad():
        routed_b2 = subtract_cond_rows(state, attn, q_b2, h_b2.clone(), pos_b2, pos_b2, attend)
        expected_b2 = state.subtract(attn, q_b2, h_b2, attend)
    torch.testing.assert_close(routed_b2, expected_b2, atol=1e-6, rtol=1e-6)

    # 3) Style capture suppresses routing on both NegPip and NAG processors; NAG split pass routes cond only.
    x = torch.randn(1, 6, 16)
    negpip_proc = NegPipAttnProcessor2_0()
    negpip_proc.positive_context = pos
    negpip_proc.negative_attention = state
    nag_proc = NAGAttnProcessor2_0(nag_scale=3.0, nag_tau=2.5, nag_alpha=0.25)
    nag_proc.positive_context = pos
    nag_proc.negative_attention = state

    class _FakeUNet:
        def __init__(self, procs):
            self.attn_processors = procs

    fake_unet = _FakeUNet({"a.attn2": negpip_proc, "b.attn2": nag_proc})
    plain_proc = NegPipAttnProcessor2_0()

    with torch.no_grad():
        plain_out = plain_proc(attn, x, encoder_hidden_states=pos)
        routed_negpip = negpip_proc(attn, x, encoder_hidden_states=pos)
        routed_nag_split = nag_proc(attn, x, encoder_hidden_states=pos)
        uncond_nag_split = nag_proc(attn, x, encoder_hidden_states=null)
        plain_uncond = plain_proc(attn, x, encoder_hidden_states=null)
        torch.testing.assert_close(routed_nag_split, routed_negpip, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(uncond_nag_split, plain_uncond, atol=1e-6, rtol=1e-6)
        assert not torch.allclose(routed_negpip, plain_out)

        set_style_context(fake_unet, StyleContext(mode="capture", config=StyleTransferConfig()))
        torch.testing.assert_close(negpip_proc(attn, x, encoder_hidden_states=pos), plain_out, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(nag_proc(attn, x, encoder_hidden_states=pos), plain_out, atol=1e-6, rtol=1e-6)

        set_style_context(fake_unet, StyleContext(mode="inject", config=StyleTransferConfig()))
        torch.testing.assert_close(negpip_proc(attn, x, encoder_hidden_states=pos), routed_negpip, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(nag_proc(attn, x, encoder_hidden_states=pos), routed_negpip, atol=1e-6, rtol=1e-6)


def test_moss_and_iris_check_grad_mode_not_train_mode():
    from core.models.iris_3b.negative_attention import validate as iris_validate
    from core.models.moss_image.negative_attention import validate as moss_validate

    moss = _tiny_moss()
    iris, _ = _tiny_iris()
    req = _moss_request(torch.randn(1, 3, 16), torch.randn(1, 2, 16), 0.5)

    # Grad enabled on .eval() must fail; train() under no_grad() must succeed.
    with torch.enable_grad():
        with pytest.raises(ValueError, match="inference-only"):
            moss_validate(moss.eval(), req, nag=None, partition=None, batch=1)
        with pytest.raises(ValueError, match="inference-only"):
            iris_validate(iris.eval(), nag=False, style=False)
    with torch.no_grad():
        moss_validate(moss.train(), req, nag=None, partition=None, batch=1)
        iris_validate(iris.train(), nag=False, style=False)


def test_qwen_arm_refuses_non_segmented_processor():
    from core.inference.negative_attention_qwen_image_21 import QwenNegativeAttention, arm

    model = _tiny_qwen()
    saved = model.transformer_blocks[0].attn.processor
    model.transformer_blocks[0].attn.processor = object()
    try:
        with pytest.raises(ValueError, match="QwenImage21AttnProcessor"):
            arm(model, QwenNegativeAttention(0.5, None, None))
        arm(model, None)
    finally:
        model.transformer_blocks[0].attn.processor = saved


def test_lse_handles_all_false_key_valid_and_per_shape_fused_fallback():
    from core.attention.lse import attention_with_lse
    from core.inference import negative_attention as na

    q = torch.randn(2, 4, 2, 8)
    k = torch.randn(2, 3, 2, 8)
    v = torch.randn(2, 3, 2, 8)
    key_valid = torch.tensor([[False, False, False], [True, False, True]])
    out, lse = attention_with_lse(q, k, v, key_valid=key_valid)
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert torch.isneginf(lse[0]).all()
    assert torch.isfinite(out[1]).all() and torch.isfinite(lse[1]).all()

    img_k, img_v = torch.randn(2, 4, 2, 8), torch.randn(2, 4, 2, 8)
    routed = na.joint_routed_output(
        q, img_k, img_v, [(k, v, key_valid), (k, v, key_valid), (k, v, key_valid)],
        na.NegativeAttention(None, None, 0.5),
    )
    assert torch.isfinite(routed).all()
    assert isinstance(na._FUSED_FAILED_SHAPES, set)
