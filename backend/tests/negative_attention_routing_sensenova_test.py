"""negative_attention_routing on SenseNova U1.5: cached prefixes, routed image attention, sampling loop and refusals."""
import os
import re
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from api.param_defaults import GENERATION_DEFAULTS

PROMPT = "a red fox sitting in deep snow under a pale winter sky"
NEGATIVE = "blurry dark low quality"
HEIGHT, WIDTH, TOKENS = 64, 96, 6


@pytest.fixture(autouse=True)
def _no_cuda(request, monkeypatch):
    # Importing the attention conduit would otherwise create a CUDA context.
    if request.node.name.startswith("test_cuda_"):
        return
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: None)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda *a, **k: None)


class Tokenizer:
    """Word-level stand-in: special tokens kept whole, other words hashed into the tiny vocabulary."""

    _pattern = re.compile(r"<IMG_CONTEXT>|</?img>|<\|im_(?:start|end)\|>|\w+|[^\w\s]")

    def convert_tokens_to_ids(self, token):
        return {"<IMG_CONTEXT>": 31, "<img>": 30}.get(token, zlib.crc32(token.encode()) % 30)

    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.tensor([[self.convert_tokens_to_ids(w) for w in self._pattern.findall(text)]])}


def _model():
    from core.models.sensenova.vendor.configuration_neo_chat import NEOChatConfig
    from core.models.sensenova.vendor.modeling_neo_chat import NEOChatModel
    torch.manual_seed(11)
    config = NEOChatConfig(
        vision_config=dict(patch_size=16, hidden_size=16, llm_hidden_size=16, max_position_embeddings_vision=256),
        # 4 query heads over 2 K/V heads: grouped-query attention as in the 32/8 checkpoint.
        llm_config=dict(architectures=["Qwen3ForCausalLM"], vocab_size=32, hidden_size=16, intermediate_size=24,
                        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                        attention_dropout=0.0),
        template="neo1_0", fm_head_layers=2, use_pixel_head=True, concat_time_token_num=0, noise_scale=1.,
        noise_scale_mode="none", noise_scale_base_image_seq_len=1024, add_noise_scale_embedding=False,
        noise_scale_max_value=1., time_schedule="linear", time_shift_type="none", base_shift=0., max_shift=1.,
        base_image_seq_len=256, max_image_seq_len=4096, t_eps=0.05)
    model = NEOChatModel(config).float().eval()
    with torch.no_grad():
        # Default init leaves norms at 1 and some heads at 0; random weights keep every path non-vacuous.
        for parameter in model.parameters():
            if parameter.ndim > 1:
                parameter.normal_(0, 0.3)
            else:
                parameter.uniform_(0.5, 1.5)
    model.img_start_token_id = 30
    return model


@pytest.fixture(scope="module")
def model():
    return _model()


def _ops():
    from core.models.sensenova import sensenova_pipeline_ops
    return sensenova_pipeline_ops


def _encode(model, cfg_scale, routing=None, **kwargs):
    return _ops().encode_prompt(model, Tokenizer(), PROMPT, HEIGHT, WIDTH, cfg_scale,
                                negative_attention=routing, **kwargs)


def _sample(model, cfg_scale, routing=None, steps=2, **kwargs):
    prefix = _encode(model, cfg_scale, routing, **kwargs)
    return _ops().denoise_loop(model, prefix, cfg_scale=cfg_scale, timestep_shift=1.0, num_inference_steps=steps,
                               seed=5, cfg_norm="none")


def _predict(model, cache, indexes_image, seed=3):
    generator = torch.Generator().manual_seed(seed)
    embeds = torch.randn(1, TOKENS, 16, generator=generator)
    z = torch.randn(1, TOKENS, 3 * 32 * 32, generator=generator)
    with torch.no_grad():
        return model._t2i_predict_v(embeds, indexes_image, {"full_attention": None}, cache, torch.tensor(0.4), z,
                                    TOKENS, token_hw=(2, 3))


def _cache(layers):
    """A prefix cache holding BSHD per-layer ``(key, value)``, read by forward_gen's plain path."""
    entries = [SimpleNamespace(keys=k.transpose(1, 2), values=v.transpose(1, 2)) for k, v in layers]
    return SimpleNamespace(layers=entries, get_seq_length=lambda: entries[0].keys.shape[2])


def _at_frame(indexes_image, frame):
    shifted = indexes_image.clone()
    shifted[0] = frame
    return shifted


def _assert_context_matches_own_forward(model, layers, own_cache, own_indexes, target_frame):
    """A routed context, used as the prefix of an image at ``target_frame``, reproduces its own forward."""
    own = _predict(model, own_cache, own_indexes)
    assert int(own_indexes[0, 0]) != target_frame
    routed = _predict(model, _cache(layers), _at_frame(own_indexes, target_frame))
    torch.testing.assert_close(routed, own, atol=1e-4, rtol=1e-4)
    unshifted = [(own_cache.layers[i].keys.transpose(1, 2), own_cache.layers[i].values.transpose(1, 2))
                 for i in range(len(layers))]
    assert (_predict(model, _cache(unshifted), _at_frame(own_indexes, target_frame)) - own).abs().max() > 1e-3


@pytest.mark.parametrize("cfg_scale", [1.0, 3.0])
def test_alpha_zero_and_negative_equal_to_null_reproduce_plain(model, cfg_scale):
    from core.models.sensenova.vendor.modeling_qwen3 import Qwen3Attention
    plain = _sample(model, cfg_scale)
    for routing in ({"prompt": NEGATIVE, "alpha": 0.0}, {"prompt": "  ", "alpha": 2.0}):
        torch.testing.assert_close(_sample(model, cfg_scale, routing), plain, atol=1e-4, rtol=1e-4)
    routed = _sample(model, cfg_scale, {"prompt": NEGATIVE, "alpha": 1.0})
    assert (routed - plain).abs().max() > 1e-3
    assert not any("_negative_attention" in m.__dict__ for m in model.modules() if isinstance(m, Qwen3Attention))


def test_bf16_routed_sampling(model):
    import copy
    bf16 = copy.deepcopy(model).to(torch.bfloat16)

    def gap(a, b):
        return (a.float() - b.float()).abs().mean().item()

    plain = _sample(bf16, 3.0)
    rounding = gap(plain, _sample(model, 3.0))  # this random tiny net amplifies bf16 rounding
    zero = _sample(bf16, 3.0, {"prompt": NEGATIVE, "alpha": 0.0})
    routed = _sample(bf16, 3.0, {"prompt": NEGATIVE, "alpha": 1.0})
    assert routed.dtype == torch.bfloat16 and torch.isfinite(routed).all()
    assert gap(zero, plain) < 0.1 * rounding
    assert gap(routed, plain) > 3 * gap(zero, plain)


@pytest.mark.parametrize("cfg_scale", [1.0, 3.0])
def test_each_context_matches_its_own_forward(model, cfg_scale, monkeypatch):
    ops = _ops()
    encoded = []
    uncond_prefix = ops._uncond_prefix

    def record(transformer, tokenizer, text, *args, **kwargs):
        encoded.append(text)
        return uncond_prefix(transformer, tokenizer, text, *args, **kwargs)

    monkeypatch.setattr(ops, "_uncond_prefix", record)
    prefix = _encode(model, cfg_scale, {"prompt": NEGATIVE, "alpha": 1.0})
    monkeypatch.setattr(ops, "_uncond_prefix", uncond_prefix)
    # With CFG on, the CFG empty-prompt prefix is reused as the null context.
    assert encoded == ([NEGATIVE] if cfg_scale > 1 else [NEGATIVE, ""])
    state, target = prefix.negative_attention, int(prefix.cond_indexes_image[0, 0])
    try:
        if cfg_scale > 1:
            for (_, value), layer in zip(state.routing.null, prefix.uncond_past_key_values.layers):
                assert torch.equal(value, layer.values.transpose(1, 2))
        for text, layers in ((NEGATIVE, state.routing.negative), ("", state.routing.null)):
            own_cache, own_indexes = ops._uncond_prefix(model, Tokenizer(), text, 2, 3, reference=False)
            _assert_context_matches_own_forward(model, layers, own_cache, own_indexes, target)
    finally:
        ops.clear_prefix_caches(prefix)


def _reference_image():
    pixels = np.random.default_rng(4).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


@pytest.mark.parametrize("reference", [False, True])
def test_context_encoder_is_the_cfg_uncond_branch(model, reference):
    """``_uncond_prefix`` reproduces encode_prompt's own uncond branch for the same text."""
    ops = _ops()
    extra = dict(ref_images=[_reference_image()], img_cfg_scale=2.0) if reference else {}
    prefix = ops.encode_prompt(model, Tokenizer(), PROMPT, HEIGHT, WIDTH, 3.0, negative_prompt=f" {NEGATIVE} ", **extra)
    try:
        cache, indexes = ops._uncond_prefix(model, Tokenizer(), NEGATIVE, 2, 3, reference=reference)
        assert torch.equal(indexes, prefix.uncond_indexes_image)
        for own, branch in zip(cache.layers, prefix.uncond_past_key_values.layers):
            assert torch.equal(own.keys, branch.keys) and torch.equal(own.values, branch.values)
    finally:
        ops.clear_prefix_caches(prefix)


def test_reference_contexts_match_their_own_forward(model):
    ops = _ops()
    prefix = _encode(model, 3.0, {"prompt": NEGATIVE, "alpha": 1.0}, ref_images=[_reference_image()],
                     img_cfg_scale=2.0)
    try:
        assert prefix.img_cond_past_key_values is not None and prefix.uncond_past_key_values is not None
        state, target = prefix.negative_attention, int(prefix.cond_indexes_image[0, 0])
        for text, layers in ((NEGATIVE, state.routing.negative), ("", state.routing.null)):
            own_cache, own_indexes = ops._uncond_prefix(model, Tokenizer(), text, 2, 3, reference=True)
            _assert_context_matches_own_forward(model, layers, own_cache, own_indexes, target)
    finally:
        ops.clear_prefix_caches(prefix)


@pytest.mark.parametrize("cfg_scale", [1.0, 3.0])
def test_references_without_uncond_branch_use_the_img_cond_template(model, cfg_scale, monkeypatch):
    """At img_cfg_scale 1 the negative rides the img_cond branch, so the contexts do too."""
    ops = _ops()
    images = [_reference_image()]
    plain = ops.encode_prompt(model, Tokenizer(), PROMPT, HEIGHT, WIDTH, 3.0, negative_prompt=NEGATIVE,
                              ref_images=images, img_cfg_scale=1.0)
    try:
        assert plain.uncond_past_key_values is None and plain.img_cond_past_key_values is not None
        pixel_values, grid_hw = ops._embed_reference_images(model, images)
        cache, indexes = ops._img_cond_prefix(model, Tokenizer(), NEGATIVE, pixel_values, grid_hw, 2, 3)
        assert torch.equal(indexes, plain.img_cond_indexes_image)
        for own, branch in zip(cache.layers, plain.img_cond_past_key_values.layers):
            assert torch.equal(own.keys, branch.keys) and torch.equal(own.values, branch.values)
    finally:
        ops.clear_prefix_caches(plain)

    built, img_cond_prefix, uncond_prefix = [], ops._img_cond_prefix, ops._uncond_prefix

    def record(transformer, tokenizer, text, *args):
        built.append(text)
        return img_cond_prefix(transformer, tokenizer, text, *args)

    monkeypatch.setattr(ops, "_img_cond_prefix", record)
    monkeypatch.setattr(ops, "_uncond_prefix", lambda *a, **k: pytest.fail("uncond template used"))
    prefix = _encode(model, cfg_scale, {"prompt": NEGATIVE, "alpha": 1.0}, ref_images=images, img_cfg_scale=1.0)
    monkeypatch.setattr(ops, "_img_cond_prefix", img_cond_prefix)
    monkeypatch.setattr(ops, "_uncond_prefix", uncond_prefix)
    try:
        state, target = prefix.negative_attention, int(prefix.cond_indexes_image[0, 0])
        if cfg_scale > 1:
            assert built == [NEGATIVE]
            for (_, value), layer in zip(state.routing.null, prefix.img_cond_past_key_values.layers):
                assert torch.equal(value, layer.values.transpose(1, 2))
        else:
            assert built == [NEGATIVE, ""] and prefix.img_cond_past_key_values is None
        for text, layers in ((NEGATIVE, state.routing.negative), ("", state.routing.null)):
            own_cache, own_indexes = ops._img_cond_prefix(model, Tokenizer(), text, pixel_values, grid_hw, 2, 3)
            _assert_context_matches_own_forward(model, layers, own_cache, own_indexes, target)
    finally:
        ops.clear_prefix_caches(prefix)
    plain = _sample(model, 3.0, ref_images=images, img_cfg_scale=1.0)
    torch.testing.assert_close(_sample(model, 3.0, {"prompt": NEGATIVE, "alpha": 0.0}, ref_images=images,
                                       img_cfg_scale=1.0), plain, atol=1e-4, rtol=1e-4)


def _style(model, prefix):
    from core.pipeline_backends.sensenova import SenseNovaMixin
    backend = SenseNovaMixin()
    backend.sensenova_components = {"transformer": model}
    style = {"image": _reference_image(), "inject_all_cfg_branches": True, "start_step": 0, "end_step": 1000}
    return backend._sensenova_style_triple(style, model, "cpu", prefix, seed=9)


def test_sampling_routes_only_the_conditional_pass(model, monkeypatch):
    from core.models.sensenova import negative_attention
    from core.models.sensenova.vendor.modeling_qwen3 import Qwen3Attention
    ops = _ops()
    prefix = _encode(model, 3.0, {"prompt": NEGATIVE, "alpha": 1.0}, ref_images=[_reference_image()],
                     img_cfg_scale=2.0)
    branches = {id(prefix.cond_past_key_values): "cond", id(prefix.img_cond_past_key_values): "img_cond",
                id(prefix.uncond_past_key_values): "uncond"}
    style_cfg, style_x0, style_eps = _style(model, prefix)
    calls, routed_layers = [], []
    original = model._t2i_predict_v

    def record(*args, **kwargs):
        context = Qwen3Attention._style_ctx
        armed = [("_negative_attention" in layer.self_attn.__dict__) for layer in model.language_model.model.layers]
        assert len(set(armed)) == 1
        calls.append((branches[id(args[3])], None if context is None else context.mode, armed[0]))
        return original(*args, **kwargs)

    image_output = negative_attention.SenseNovaNegativeAttention.image_output

    def count(self, layer_idx, *args):
        routed_layers.append(layer_idx)
        return image_output(self, layer_idx, *args)

    monkeypatch.setattr(model, "_t2i_predict_v", record)
    monkeypatch.setattr(negative_attention.SenseNovaNegativeAttention, "image_output", count)
    ops.denoise_loop(model, prefix, cfg_scale=3.0, timestep_shift=1.0, num_inference_steps=2, seed=5,
                     cfg_norm="none", style_cfg=style_cfg, style_ref_x0=style_x0, style_eps_ref=style_eps)
    per_step = [("cond", "capture", False), ("cond", "inject", True),
                ("img_cond", "inject", False), ("uncond", "inject", False)]
    assert calls == per_step * 2
    assert routed_layers == [0, 1, 2] * 2
    assert prefix.negative_attention is None and prefix.consumed


def test_style_composes_alpha_zero(model):
    def run(routing):
        prefix = _encode(model, 3.0, routing)
        style_cfg, style_x0, style_eps = _style(model, prefix)
        return _ops().denoise_loop(model, prefix, cfg_scale=3.0, timestep_shift=1.0, num_inference_steps=2, seed=5,
                                   cfg_norm="none", style_cfg=style_cfg, style_ref_x0=style_x0,
                                   style_eps_ref=style_eps)
    plain = run(None)
    torch.testing.assert_close(run({"prompt": NEGATIVE, "alpha": 0.0}), plain, atol=1e-4, rtol=1e-4)
    assert (run({"prompt": NEGATIVE, "alpha": 1.0}) - plain).abs().max() > 1e-3


def test_runtime_refusals(model):
    from core.models.sensenova.negative_attention import _rerotate_frame, armed
    ops = _ops()
    with pytest.raises(ValueError, match="CFG negative must be the empty prompt"):
        _encode(model, 3.0, {"prompt": NEGATIVE, "alpha": 1.0}, negative_prompt="other")
    prefix = _encode(model, 3.0, {"prompt": NEGATIVE, "alpha": 1.0})
    state = prefix.negative_attention
    attention = model.language_model.model.layers[0].self_attn
    try:
        query, key = torch.randn(1, TOKENS, 4, 8), torch.randn(1, 20, 2, 8)
        with torch.enable_grad():
            with pytest.raises(ValueError, match="inference-only"):
                state.image_output(0, query, key, key, 14)
            with pytest.raises(ValueError, match="inference-only"):
                with armed(model, state):
                    pass
        with torch.no_grad():
            with pytest.raises(ValueError, match="cond branch only"):
                ops._predict_v_branch(model, prefix, None, None, None, None, 1.0, branch="uncond",
                                      negative_attention=state)
            model.language_model.model._residual_unet_spec = {"spoofed": True}
            try:
                with pytest.raises(ValueError, match="residual U-Net"):
                    with armed(model, state):
                        pass
            finally:
                del model.language_model.model._residual_unet_spec
            hidden = torch.randn(1, TOKENS, 16)
            indexes = _at_frame(prefix.cond_indexes_image, int(prefix.cond_indexes_image[0, 0]))
            with armed(model, state):
                with pytest.raises(RuntimeError, match="mask-free flash path"):
                    attention.forward_gen(hidden, indexes, torch.zeros(1, 1, TOKENS, TOKENS), None)
                with pytest.raises(RuntimeError, match="packed generation"):
                    attention.forward_gen(hidden, indexes, None, None, packed_gen=object())
            rotary = attention.rotary_emb
            scaling = rotary.attention_scaling
            rotary.attention_scaling = 2.0
            try:
                with pytest.raises(ValueError, match="default RoPE"):
                    _rerotate_frame(attention, key.transpose(1, 2), 3)
            finally:
                rotary.attention_scaling = scaling
    finally:
        ops.clear_prefix_caches(prefix)
    assert not any("_negative_attention" in layer.self_attn.__dict__ for layer in model.language_model.model.layers)


def _backend(model):
    from core.pipeline_backends.sensenova import SenseNovaMixin
    backend = SenseNovaMixin()
    backend.sensenova_components = {"transformer": model, "tokenizer": Tokenizer()}
    backend.device = "cpu"
    return backend


def test_backend_moves_the_negative_out_of_cfg(model):
    backend = _backend(model)
    base = {"prompt": PROMPT, "negative_prompt": NEGATIVE, "width": WIDTH, "height": HEIGHT, "seed": 1}
    plain = backend._sensenova_common_params(dict(base), WIDTH, HEIGHT)
    assert plain["negative_prompt"] == NEGATIVE and plain["negative_attention"] is None
    routed = backend._sensenova_common_params(dict(base, negative_attention_routing=True), WIDTH, HEIGHT)
    assert routed["negative_prompt"] is None
    assert routed["negative_attention"] == {
        "prompt": NEGATIVE, "alpha": 0.5 * GENERATION_DEFAULTS["negative_attention_scale"]}
    dropped = backend._sensenova_common_params(
        dict(base, negative_attention_routing=True, negative_attention_scale=0), WIDTH, HEIGHT)
    assert dropped["negative_prompt"] is None and dropped["negative_attention"] is None


def test_backend_preflight_refuses_residual_topology(model, monkeypatch):
    from api.error_handlers import ValidationError
    backend = _backend(model)
    monkeypatch.setattr(backend, "_unload_lora_sensenova", lambda: 0)
    monkeypatch.setattr(backend, "_sensenova_adapter_topology", lambda files: {"spoofed": True})
    params = {"prompt": PROMPT, "negative_prompt": NEGATIVE, "negative_attention_routing": True}
    cfg = backend._sensenova_common_params(dict(params), WIDTH, HEIGHT)
    with pytest.raises(ValidationError, match="plain decoder"):
        backend._sensenova_rewiring_preflight(params, cfg)
    monkeypatch.setattr(backend, "_sensenova_adapter_topology", lambda files: None)
    assert backend._sensenova_rewiring_preflight(params, cfg) == []
    monkeypatch.setattr(model.language_model.model.layers[0].self_attn.rotary_emb, "attention_scaling", 2.0)
    monkeypatch.setattr(backend, "_unload_lora_sensenova", lambda: pytest.fail("preflight continued"))
    with pytest.raises(ValidationError, match="default RoPE"):
        backend._sensenova_rewiring_preflight(params, cfg)


@pytest.mark.skipif(os.environ.get("SUSHI_NEGATIVE_ATTENTION_GPU") != "1", reason="CUDA routing check")
def test_cuda_routed_image_attention_matches_three_full_attentions():
    from core.inference.negative_attention import NegativeAttention
    from core.models.sensenova.negative_attention import SenseNovaNegativeAttention
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device="cuda", dtype=torch.bfloat16)

    query, image_k, image_v = randn(1, 1024, 32, 128), randn(1, 1024, 8, 128), randn(1, 1024, 8, 128)
    prefixes = [(randn(1, n, 8, 128), randn(1, n, 8, 128)) for n in (300, 90, 40)]
    state = SenseNovaNegativeAttention(0.5, [prefixes[1]], [prefixes[2]])
    with torch.no_grad():
        routed = state.image_output(0, query, torch.cat((prefixes[0][0], image_k), 1),
                                    torch.cat((prefixes[0][1], image_v), 1), 300)

        def full(k, v):
            k, v = (torch.cat((x, y), 1).repeat_interleave(4, 2).transpose(1, 2).float() for x, y in ((k, image_k), (v, image_v)))
            return torch.nn.functional.scaled_dot_product_attention(query.transpose(1, 2).float(), k, v).transpose(1, 2)

        z = [full(*prefix) for prefix in prefixes]
        expected = NegativeAttention(None, None, 0.5).subtract(*z, feature_dims=(-2, -1))
    torch.testing.assert_close(routed.float(), expected, atol=2e-2, rtol=2e-2)
