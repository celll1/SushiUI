"""Tests for Anima Negative-Prompt -> NegPip routing and strength scaling."""
from pathlib import Path
import pytest
import torch
import yaml

from api.image_parameter_scope import IMAGE_PARAMETER_ARCHITECTURES, prune_image_parameters
from api.param_defaults import GENERATION_DEFAULTS, OUTPAINT_DEFAULTS
from core.inference.negpip_anima import build_anima_negpip_weights, route_negative_via_negpip
from core.pipeline_backends.anima import AnimaMixin
from core.prompts.prompt_parser import parse_prompt_attention


def test_route_negative_via_negpip_scales_and_escapes():
    routed_pos, routed_neg = route_negative_via_negpip(
        "1girl, (smile:1.2)",
        "worst quality, (hat:1.5), [blurry], tag \\(paren\\)",
        scale=0.8,
    )
    assert routed_neg == ""
    parsed = parse_prompt_attention(routed_pos)
    weights = {text.strip(): weight for text, weight in parsed if text.strip()}
    assert weights["1girl,"] == pytest.approx(1.0)
    assert weights["smile"] == pytest.approx(1.2)
    assert weights["worst quality,"] == pytest.approx(-0.8)
    assert weights["hat"] == pytest.approx(-1.2)
    assert weights["blurry"] == pytest.approx(-0.8 / 1.1, rel=1e-4)
    assert any("paren" in text and weight == pytest.approx(-0.8) for text, weight in parsed)


def test_route_negative_via_negpip_edge_cases():
    assert route_negative_via_negpip("1girl", "", scale=1.0) == ("1girl", "")
    assert route_negative_via_negpip("1girl", "   ", scale=1.0) == ("1girl", "")
    assert route_negative_via_negpip("1girl", "hat", scale=0.0) == ("1girl", "")
    routed_pos, routed_neg = route_negative_via_negpip("", "hat", scale=1.25)
    assert routed_neg == ""
    assert not routed_pos.startswith(",")
    parsed = parse_prompt_attention(routed_pos)
    assert parsed == [("hat", pytest.approx(-1.25))]

    # Double negative inside negative_prompt becomes positive.
    routed_pos2, _ = route_negative_via_negpip("1girl", "(cat:-0.5)", scale=1.0)
    parsed2 = parse_prompt_attention(routed_pos2)
    assert any(t == "cat" and w == pytest.approx(0.5) for t, w in parsed2)

    with pytest.raises(ValueError):
        route_negative_via_negpip("1girl", "hat", scale=-0.1)
    with pytest.raises(ValueError):
        route_negative_via_negpip("1girl", "hat", scale=float("nan"))


def test_anima_prompt_schedule_routes_segments_and_keeps_nag():
    base_params = {
        "prompt": "1girl, witch",
        "negative_prompt": "[hat:glasses:0.5], worst quality",
        "nag_enable": True,
        "nag_scale": 5.0,
        "nag_negative_prompt": "",
        "anima_negpip_negative_routing": False,
        "anima_negpip_negative_scale": 0.75,
    }
    off_sched = AnimaMixin._anima_prompt_schedule(base_params, steps=10)
    assert len(off_sched.values) == 2
    assert off_sched.at_step(0).negative == "hat, worst quality"
    assert off_sched.at_step(6).negative == "glasses, worst quality"
    assert not off_sched.at_step(0).has_negative_weight

    on_sched = AnimaMixin._anima_prompt_schedule(
        {**base_params, "anima_negpip_negative_routing": True}, steps=10
    )
    assert len(on_sched.values) == 2
    t0, t6 = on_sched.at_step(0), on_sched.at_step(6)
    assert t0.negative == "" and t6.negative == ""
    assert t0.has_negative_weight and t6.has_negative_weight
    # NAG retains original negative prompt before NegPip routing.
    assert t0.nag_negative == "hat, worst quality"
    assert t6.nag_negative == "glasses, worst quality"
    p0 = dict(parse_prompt_attention(t0.positive))
    p6 = dict(parse_prompt_attention(t6.positive))
    assert any("hat" in k and v == pytest.approx(-0.75) for k, v in p0.items())
    assert any("glasses" in k and v == pytest.approx(-0.75) for k, v in p6.items())


def test_routed_negpip_t5_weight_alignment():
    from core.models.anima.anima_loader import load_t5_tokenizer
    from core.models.anima.anima_pipeline_ops import tokenize_for_anima

    t5tok = load_t5_tokenizer()
    routed_pos, routed_neg = route_negative_via_negpip(
        "1girl, witch", "hat, (worst quality:1.5)", scale=0.6
    )
    assert routed_neg == ""
    toks = tokenize_for_anima(t5tok, t5tok, routed_pos.replace("(hat, :-0.6)", "hat, ").replace("(worst quality:-0.9)", "worst quality"),
                              qwen3_max_length=None, t5_max_length=None)
    # Build weights against exact clean text length
    clean_text = "".join(t for t, _ in parse_prompt_attention(routed_pos) if t != "BREAK")
    t5_ids = t5tok([clean_text], return_tensors="pt", truncation=False, padding=False)["input_ids"]
    weights = build_anima_negpip_weights(routed_pos, t5_ids, t5tok, torch.device("cpu"), torch.float32)
    assert weights is not None
    assert weights.shape == (t5_ids.shape[1],)
    # Positive prefix stays 1.0, routed negative suffix has -0.6 and -0.9, trailing EOS stays 1.0
    assert weights[0].item() == pytest.approx(1.0)
    assert any(abs(v + 0.6) < 1e-4 for v in weights.tolist())
    assert any(abs(v + 0.9) < 1e-4 for v in weights.tolist())
    assert weights[-1].item() == pytest.approx(1.0)


def test_negpip_routing_contract_scope_openapi_and_metadata():
    root = Path(__file__).resolve().parents[2]
    assert GENERATION_DEFAULTS["anima_negpip_negative_routing"] is False
    assert GENERATION_DEFAULTS["anima_negpip_negative_scale"] == 1.0
    assert OUTPAINT_DEFAULTS["anima_negpip_negative_routing"] is False
    assert OUTPAINT_DEFAULTS["anima_negpip_negative_scale"] == 1.0

    for key in ("anima_negpip_negative_routing", "anima_negpip_negative_scale"):
        assert IMAGE_PARAMETER_ARCHITECTURES[key] == ("anima",)

    sdxl_params = {"anima_negpip_negative_routing": True, "anima_negpip_negative_scale": 1.2, "steps": 20}
    prune_image_parameters(sdxl_params, "sdxl")
    assert "anima_negpip_negative_routing" not in sdxl_params
    assert "anima_negpip_negative_scale" not in sdxl_params

    anima_params = {"anima_negpip_negative_routing": True, "anima_negpip_negative_scale": 1.2, "steps": 20}
    prune_image_parameters(anima_params, "anima")
    assert anima_params["anima_negpip_negative_routing"] is True
    assert anima_params["anima_negpip_negative_scale"] == 1.2

    routes = (root / "backend/api/routes.py").read_text(encoding="utf-8")
    assert routes.count("anima_negpip_negative_routing: bool = Form(") == 4
    assert routes.count("anima_negpip_negative_scale: float = Form(") == 4
    assert routes.count('"anima_negpip_negative_routing": anima_negpip_negative_routing,') == 4
    assert routes.count('"anima_negpip_negative_scale": anima_negpip_negative_scale,') == 4

    openapi = yaml.safe_load((root / "openapi.yaml").read_text(encoding="utf-8"))
    gen_props = openapi["components"]["schemas"]["GenerationParams"]["properties"]
    assert gen_props["anima_negpip_negative_routing"]["default"] is False
    assert gen_props["anima_negpip_negative_scale"]["default"] == 1.0
    gal_props = openapi["components"]["schemas"]["GeneratedImage"]["properties"]
    assert "anima_negpip_negative_routing" in gal_props
    assert "anima_negpip_negative_scale" in gal_props


def test_negpip_works_with_anima_partition_generation():
    from unittest.mock import patch

    with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
            patch.object(torch.cuda, "_lazy_init"), patch.object(torch._C, "_cuda_init"):
        from core.inference.negpip_anima import AnimaNegPipWrapper
        from core.models.anima.anima_models import Anima
        from core.models.anima.partition_generation import generation_model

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

        w_pos = torch.tensor([1.0, 1.0, 1.0, 1.0])
        w_neg = torch.tensor([1.0, 1.0, -1.5, -1.5])
        wrapper = AnimaNegPipWrapper(model, w_pos)
        options = dict(anima_partition=dict(mode="auto", max_target_tokens=32, halo_tokens=0))
        driver = generation_model(wrapper, options, wrapped=False)

        x = torch.randn(1, 4, 1, 16, 32)  # 8x16 = 128 tokens -> splits into tiles!
        t = torch.tensor([0.5])
        ctx = torch.randn(1, 4, 16)
        pad = torch.zeros(1, 1, 16, 32)

        with torch.no_grad():
            out_pos = driver(x, t, ctx, padding_mask=pad)
            assert len(options["anima_partition_actual"]["regions"]) > 1
            # Dynamic update (prompt schedule) works without rebuilding driver
            wrapper.token_weights = w_neg
            out_neg = driver(x, t, ctx, padding_mask=pad)

        assert torch.isfinite(out_pos).all() and torch.isfinite(out_neg).all()
        assert not torch.allclose(out_pos, out_neg)
        # Weights cleared after forward (no leakage to uncond pass)
        assert all(b.cross_attn._negpip_weights is None for b in model.blocks)
        wrapper.restore()

        # NAG / other wrappers remain refused
        with pytest.raises(ValueError, match="guidance wrappers"):
            generation_model(model, options, wrapped=True)

        # Preflight accepts NegPip routing + partition, but still rejects NAG + partition
        from api.error_handlers import ValidationError
        mixin = AnimaMixin()
        mixin.anima_components = {"transformer": model}
        preflight_params = {
            "prompt": "1girl",
            "negative_prompt": "worst quality, blurry",
            "steps": 20,
            "width": 128,
            "height": 256,
            "anima_partition": dict(mode="auto", max_target_tokens=32, halo_tokens=0),
            "anima_negpip_negative_routing": True,
            "anima_negpip_negative_scale": 1.0,
            "nag_enable": False,
        }
        mixin._anima_partition_preflight(preflight_params)
        with pytest.raises(ValidationError, match="guidance wrappers"):
            mixin._anima_partition_preflight({**preflight_params, "nag_enable": True, "nag_scale": 5.0})
