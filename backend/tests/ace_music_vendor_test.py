"""CPU contracts of the vendored ACE Music V1 Flash layers, protocol, noise and decoder."""

import pytest
import torch

from core.models.ace_music.vendor import protocol as p
from core.models.ace_music.vendor.qwen35 import (DecoderLayer, FULL, LINEAR, Rotary, TowerConfig,
                                                 chunk_gated_delta_rule, recurrent_gated_delta_rule)

TINY = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=24, num_attention_heads=2,
            num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
            vocab_size=97, full_attention_interval=4,
            rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25})


def tiny_config():
    return TowerConfig.from_dict(TINY)


@pytest.mark.parametrize("kind", [LINEAR, FULL])
def test_layer_matches_transformers_qwen35(kind):
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    torch.manual_seed(3)
    reference_config = Qwen3_5TextConfig(**TINY, attn_implementation="sdpa")
    index = reference_config.layer_types.index(kind)
    reference = qwen.Qwen3_5DecoderLayer(reference_config, index).eval()
    for parameter in reference.parameters():
        parameter.data.normal_(0, 0.1)
    layer = DecoderLayer(tiny_config(), kind).eval()
    layer.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 41, 64)
    rotary = qwen.Qwen3_5TextRotaryEmbedding(reference_config)
    ids = torch.arange(41)[None, None].expand(3, 2, -1)
    with torch.no_grad():
        expected = reference(x, position_embeddings=rotary(x, ids))
        actual = layer(x, *Rotary(tiny_config())(torch.arange(41), x.dtype), causal=True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_default_layer_types_match_transformers():
    from transformers import Qwen3_5TextConfig
    spec = {k: v for k, v in TINY.items()}
    assert tiny_config().layer_types == tuple(Qwen3_5TextConfig(**spec).layer_types)


def test_recurrent_rule_continues_chunked_state():
    torch.manual_seed(5)
    q, k, v = (torch.randn(1, 70, 2, 16) for _ in range(3))
    g, beta = -torch.rand(1, 70, 2), torch.rand(1, 70, 2)
    full, _ = chunk_gated_delta_rule(q, k, v, g, beta)
    head, state = chunk_gated_delta_rule(q[:, :60], k[:, :60], v[:, :60], g[:, :60], beta[:, :60],
                                         output_final_state=True)
    tail = []
    for index in range(60, 70):
        out, state = recurrent_gated_delta_rule(q[:, index:index + 1], k[:, index:index + 1], v[:, index:index + 1],
                                                g[:, index:index + 1], beta[:, index:index + 1], initial_state=state,
                                                output_final_state=True)
        tail.append(out)
    torch.testing.assert_close(torch.cat([head, *tail], 1), full, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_looped_lm_cache_matches_full_forward(depth):
    from core.models.ace_music.vendor.lm import LoopInjection, LoopedLM
    torch.manual_seed(depth)
    lm = LoopedLM(tiny_config(), depth=depth).eval()
    for parameter in lm.parameters():
        parameter.data.normal_(0, 0.08)
    lm.loop = LoopInjection.from_weights({"projection.weight": torch.randn(64, 64) * 0.1,
                                          "log_a": torch.randn(64), "dt_bias": torch.randn(64)},
                                         width=64, dtype=torch.float32, context=128, ortho_eps=1e-6)
    ids = torch.randint(0, 97, (1, 30))
    with torch.no_grad():
        full = lm(ids)
        cache = lm.new_cache(30)
        pieces = [lm(ids[:, :19], cache), lm(ids[:, 19:23], cache)]
        pieces += [lm(ids[:, index:index + 1], cache) for index in range(23, 30)]
    torch.testing.assert_close(torch.cat(pieces, 1), full, rtol=1e-4, atol=1e-5)


def test_static_decode_matches_eager_decode():
    from core.models.ace_music.vendor.lm import LoopInjection, LoopedLM
    from core.models.ace_music.vendor.qwen35 import GDNState
    torch.manual_seed(9)
    lm = LoopedLM(tiny_config(), depth=2).eval()
    for parameter in lm.parameters():
        parameter.data.normal_(0, 0.08)
    lm.loop = LoopInjection.from_weights({"projection.weight": torch.randn(64, 64) * 0.1,
                                          "log_a": torch.randn(64), "dt_bias": torch.randn(64)},
                                         width=64, dtype=torch.float32, context=128, ortho_eps=1e-6)
    ids = torch.randint(0, 97, (1, 26))
    with torch.no_grad():
        eager, static = lm.new_cache(40), lm.new_cache(40)
        lm(ids[:, :20], eager)
        lm(ids[:, :20], static)
        for slot in static.slots:
            if isinstance(slot, GDNState):
                slot.freeze()
        for index in range(20, 26):
            expected = lm(ids[:, index:index + 1], eager)
            actual = lm(ids[:, index:index + 1], static, position=torch.tensor([index]))
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_seeded_noise_reproduces_upstream_bits():
    from core.models.ace_music.vendor.sampling import seeded_noise
    assert seeded_noise(4, 42)[0, :4].tolist() == [0.8773823380470276, -0.29204654693603516,
                                                   0.4484143555164337, 0.06922763586044312]
    assert seeded_noise(4, 123456789)[3, -3:].tolist() == [0.10944461822509766, -0.49039822816848755,
                                                           -0.18855275213718414]
    assert torch.equal(seeded_noise(768, 9)[:256], seeded_noise(768, 9)[:256])


@pytest.mark.parametrize("frames,redo,expected", [
    (100, 16, [(0, 100, 0, 0)]),
    (257, 12, [(0, 256, 0, 0), (0, 257, 256, 12)]),
    (1000, 32, [(0, 256, 0, 0), (0, 768, 256, 32), (512, 1000, 256, 32)]),
])
def test_window_plan_matches_upstream_timeline(frames, redo, expected):
    assert [(w.start, w.end, w.overlap, w.redo) for w in p.stream_windows(frames, redo)] == expected


def test_chat_prompt_is_byte_stable():
    chat = p.chat_for("﻿Lo-fi beat ", "[Intro]\r\n[Outro]", False)
    assert chat == ("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:"
                    "<|im_end|>\n<|im_start|>user\n# Caption\nLo-fi beat\n\n# Lyric\n[Instrumental]\n\n\n"
                    "# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n")


def test_plan_and_score_helpers():
    plan = "<think>\nbpm: 120\ncaption: soft piano\nduration: 95\nkeyscale: C major\nlanguage: en\ntimesignature: 4\n</think>"
    assert p.given_plan_prefix(plan, {"bpm": "120"}) is None
    assert p.given_plan_prefix(plan, {"duration": "60"}) == "<think>\nbpm: 120\ncaption: soft piano\nduration: 60\n"
    assert "duration: 42.5\n" in p.replace_cot_duration(plan, 42.5)
    score = "X:1\nM:3/4\nQ:1/4=96\nK:Bbm\n\"Am\"A B c | d2 e | f3 |] extra A B"
    assert p.completed_abc_prefix(score).endswith("f3 |]")
    assert p.score_metas(score) == {"keyscale": "B♭ minor", "timesignature": "3", "bpm": 96}


def test_condition_text_marks_instrumental_lyrics():
    prompt, lyric = p.format_condition(p.Condition(caption="c", lyrics="[Intro]", duration_seconds=61.2))
    assert "- bpm: N/A\n" in prompt and "- duration: 62 seconds\n" in prompt
    assert lyric == "# Languages\nzxx\n\n# Lyric\n[Intro]<|endoftext|>\n"


def test_decoder_chunk_ownership_is_suffix_stable():
    from core.models.ace_music.vendor.decoder import AudioDecoder, SpecDecoder, unfold_bundle
    torch.manual_seed(2)
    model = SpecDecoder(C0=2).eval()
    bundle = {}
    for name, tensor in model.state_dict().items():
        value = torch.randn(tensor.shape) * 0.05
        module = model.get_submodule(name.rsplit(".", 1)[0])
        if name.endswith("weight") and isinstance(module, torch.nn.ConvTranspose2d):
            value = value.permute(1, 2, 3, 0)
        elif name.endswith("weight") and value.ndim == 4:
            value = value.permute(0, 2, 3, 1)
        elif name.endswith("weight") and value.ndim == 3:
            value = value[..., 0]
        bundle[name] = value.contiguous()
    model.load_state_dict(unfold_bundle(model, bundle), strict=True)
    decoder = AudioDecoder(model, chunk=16, overlap=4)
    latent = torch.randn(40, 128)
    with torch.no_grad():
        full = decoder.decode(latent)
        tail = decoder.decode(latent, start_sample=7 * 1920 + 11)
    assert full.shape == (40 * 1920, 2) and torch.isfinite(full).all()
    torch.testing.assert_close(tail, full[7 * 1920 + 11:])


def test_refiner_header_check():
    from core.models.ace_music.vendor.dit import refiner_check
    header = {}
    for index in range(18, 24):
        for name, dtype, shape in (("refiner_key", "BF16", [16, 2048]), ("refiner_value", "BF16", [16, 2048]),
                                   ("refiner_scale", "F32", [])):
            header[f"model.transformer.layers.{index}.{name}"] = {"dtype": dtype, "shape": shape}
    refiner_check(header)
    del header["model.transformer.layers.20.refiner_scale"]
    with pytest.raises(ValueError, match="Incomplete"):
        refiner_check(header)
