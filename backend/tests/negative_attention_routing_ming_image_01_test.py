"""Ming-Image 0.1 negative attention routing on tiny random transformers (CPU only)."""
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def forbidden_cuda(*args, **kwargs):
    raise AssertionError("Ming routing CPU test attempted CUDA initialization")


def _forbid_cuda(setattr_):
    setattr_(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    setattr_(torch.cuda, "_lazy_init", forbidden_cuda)
    setattr_(torch._C, "_cuda_init", forbidden_cuda)


# Forbid CUDA only while importing and inside this module's tests, never for other test files.
_saved = (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init)
_forbid_cuda(setattr)
try:
    from api.error_handlers import ValidationError
    from core.inference.negative_attention import null_centered_subtract
    from core.models.ming_image_01.attention import install_attention
    from core.models.ming_image_01.conditioning import MingConditioning
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.negative_attention import ATTRIBUTE, RoutedCaptions, conflicts
    from core.pipeline_backends.ming_image_01 import MingImage01Mixin
finally:
    torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init = _saved


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    _forbid_cuda(monkeypatch.setattr)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)

TIME = torch.tensor([.6])
PADDINGS = ("zero_masked", "learned")


def _tiny(padding, n_layers=2, query_chunk_tokens=0):
    torch.manual_seed(0)
    config = {"dim": 24, "n_layers": n_layers, "n_refiner_layers": 1, "n_heads": 3, "n_kv_heads": 3,
              "cap_feat_dim": 8, "in_channels": 16, "axes_dims": [4, 2, 2], "axes_lens": [128, 32, 32],
              "alignment_padding_mode": padding, "multi_frame_output": padding == "learned"}
    model = create_transformer(config, device="cpu", dtype=torch.float32).eval()
    with torch.no_grad():
        # Non-zero gates, modulation, biases and pad tokens keep the identities non-vacuous; large
        # Q/K norm gains make attention peaked enough for a wrong frame distance to show.
        for name, parameter in model.named_parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0, .1)
            elif "norm_q" in name or "norm_k" in name:
                parameter.normal_(2.5, .1)
            elif "norm" in name:
                parameter.normal_(1, .1)
            else:
                parameter.normal_(0, .05)
    install_attention(model, "native", query_chunk_tokens=query_chunk_tokens)
    return model


def _texts(long_positive=False):
    torch.manual_seed(3)
    # Padded caption lengths 32 / 64 / 96 (7, 44 and 74 real tokens): the contexts sit at
    # negative frame shifts; with long_positive the positive is the 96 and the shifts are positive.
    short, middle, long = (MingConditioning(torch.randn(1, 4, 8), torch.randn(1, count, 24) * scale)
                           for count, scale in ((3, 1.), (40, 2.), (70, 1.)))
    return (long, middle, short) if long_positive else (short, middle, long)


def _image(padding, padded):
    torch.manual_seed(4)
    frames = 2 if padding == "learned" else 1
    # 6x5 patches leave image pad tokens; 8x8 leave none.
    return torch.randn(16, frames, 12, 10) if padded else torch.randn(16, frames, 16, 16)


def _routed(negative, null, alpha, positive):
    return RoutedCaptions(negative, null, alpha, [positive.queries[0]])


def _run(model, image, text, routed=None):
    with torch.no_grad():
        if routed is None:
            return model([image], TIME, [text.queries[0]], cap_feats_2=[text.direct[0]], return_dict=False)[0][0]
        with routed.armed(model):
            return model([image], TIME, [text.queries[0]], cap_feats_2=[text.direct[0]], return_dict=False)[0][0]


def _clean(model):
    return getattr(model, ATTRIBUTE, None) is None and all(
        getattr(layer.attention, ATTRIBUTE, None) is None for layer in model.layers)


@pytest.mark.parametrize("chunk", [0, 7])
@pytest.mark.parametrize("long_positive", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("padding", PADDINGS)
def test_identities_and_effect(padding, padded, long_positive, chunk):
    model = _tiny(padding, query_chunk_tokens=chunk)
    positive, negative, null = _texts(long_positive)
    image = _image(padding, padded)
    plain = _run(model, image, positive)
    close = dict(atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(_run(model, image, positive, _routed(negative, null, 0., positive)), plain, **close)
    torch.testing.assert_close(_run(model, image, positive, _routed(null, null, 1., positive)), plain, **close)
    assert not torch.allclose(_run(model, image, positive, _routed(negative, null, 1., positive)), plain, atol=1e-3)
    assert _clean(model)


def _layer_output(model, image, text, routed=None):
    captured = []
    handle = model.layers[0].register_forward_hook(lambda _m, _a, output: captured.append(output))
    try:
        _run(model, image, text, routed)
    finally:
        handle.remove()
    return captured[0]


@pytest.mark.parametrize("long_positive", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("padding", PADDINGS)
def test_first_layer_caption_segments_match_their_own_forward(padding, padded, long_positive):
    model = _tiny(padding, n_layers=1)
    if padding == "learned" and padded:
        # Learned image pads are refined at caption-dependent distances; the shared image follows the positive.
        model.noise_refiner = torch.nn.ModuleList()
    positive, negative, null = _texts(long_positive)
    image = _image(padding, padded)
    routed = _routed(negative, null, 1., positive)
    packed = _layer_output(model, image, positive, routed)
    row = routed.rows[0]
    assert [end - start for start, end in row.texts] == ([96, 64, 32] if long_positive else [32, 64, 96])
    for (start, end), text in zip(row.texts, (positive, negative, null)):
        own = _layer_output(model, image, text)
        torch.testing.assert_close(packed[:, start:end], own[:, row.image_end:row.image_end + end - start],
                                   atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("chunk", [0, 7])
@pytest.mark.parametrize("long_positive", [False, True])
@pytest.mark.parametrize("padding", PADDINGS)
def test_image_queries_read_each_context_at_its_own_distance(padding, long_positive, chunk):
    model = _tiny(padding, n_layers=1, query_chunk_tokens=chunk)
    attention = model.layers[0].attention
    with torch.no_grad():
        attention.to_out[0].weight.copy_(torch.eye(24))
    positive, negative, null = _texts(long_positive)
    image = _image(padding, True)
    routed = _routed(negative, null, .7, positive)
    captured = []
    handle = attention.register_forward_hook(
        lambda _m, args, _kwargs, output: captured.append((args[0], output)), with_kwargs=True)
    try:
        _run(model, image, positive, routed)
    finally:
        handle.remove()
    hidden, routed_out = captured[0]
    row = routed.rows[0]
    real, end = row.real, row.image_end
    assert (real, end) == (image.shape[1] * 30, 32 * image.shape[1])
    z = []
    for (start, stop), keys in zip(row.texts, row.keys):
        length = stop - start
        frames = torch.arange(1, length + 1)
        ids = torch.cat([model.create_coordinate_grid((image.shape[1], 6, 5), start=(length + 1, 0, 0)).flatten(0, 2).long(),
                         torch.zeros(end - real, 3, dtype=torch.long),
                         torch.stack([frames, 0 * frames, 0 * frames], -1)])
        mask = None
        if padding == "zero_masked":
            mask = torch.cat([torch.ones(real), torch.zeros(end - real), torch.ones(keys),
                              torch.zeros(length - keys)]).bool()[None]
        with torch.no_grad():
            z.append(attention(torch.cat([hidden[:, :end], hidden[:, start:stop]], 1), attention_mask=mask,
                               freqs_cis=model.rope_embedder(ids)[None])[:, :end])
    # Zero-masked pad queries are never read, so only learned pads are compared.
    rows = end if padding == "learned" else real
    torch.testing.assert_close(routed_out[:, :rows], null_centered_subtract(*z, .7)[:, :rows], atol=1e-5, rtol=1e-5)


def _sampler(profile="generation_edit"):
    from ming_image_01_sampling_test import make_sampler
    sampler = make_sampler(profile)
    install_attention(sampler.components.transformer, "native")
    return sampler


def _sampling_args(**kwargs):
    return {"task": "text-to-image", "width": 32, "height": 32, "steps": 2, "cfg": 2.0, "seed": 53,
            "requested_layers": 1, "output_type": "latent", **kwargs}


def _batch(count=2):
    torch.manual_seed(5)
    # Positive, negative and an encoded-"" stand-in, each with its own caption length.
    return (MingConditioning(torch.randn(count, 4, 8), torch.randn(count, 3, 24)),
            MingConditioning(torch.randn(count, 4, 8), torch.randn(count, 40, 24)),
            MingConditioning(torch.randn(count, 4, 8), torch.randn(count, 30, 24)))


def test_sampling_routes_positive_forwards_only_and_splits_cfg_pairs():
    sampler = _sampler()
    model = sampler.components.transformer
    positive, negative, null = _batch()
    seen, states = [], []
    original = model.forward

    def spy(**kwargs):
        captions = kwargs["cap_feats"]
        states.append(getattr(model, ATTRIBUTE, None))
        seen.append((len(kwargs["x"]), getattr(model, ATTRIBUTE, None) is not None,
                     all(torch.equal(row, value) for row, value in zip(captions, positive.queries)),
                     all(torch.count_nonzero(row) == 0 for row in captions)))
        return original(**kwargs)

    model.forward = spy
    routing = dict(routed_negative=negative, routed_null=null, routing_alpha=.5)
    sampler.run(conditioning=positive, **_sampling_args(), **routing)
    # CFG pairs run as a routed positive forward and a plain zero-conditioning forward.
    assert seen == [(2, True, True, False), (2, False, False, True)] * 2
    # The routing's empty context is the encoded "", not CFG's zero conditioning.
    empty = states[0].captions[1]
    assert all(torch.equal(a, b) for a, b in zip(empty[0] + empty[1], [*null.queries, *null.direct]))
    seen.clear()
    sampler.run(conditioning=positive, **_sampling_args(cfg=1.0), **routing)
    assert seen == [(2, True, True, False)] * 2
    seen.clear()
    sampler.run(conditioning=positive, **_sampling_args())
    # Unrouted CFG keeps the batched [positive ; zero] forward.
    assert seen == [(4, False, True, False)] * 2
    assert _clean(model) and sampler.pipe.transformer.negative_attention is None


@pytest.mark.parametrize("profile", ["generation_edit", "layer_decompose"])
def test_sampling_zero_strength_matches_batched_cfg_and_strength_changes_it(profile):
    sampler = _sampler(profile)
    positive, negative, null = _batch()
    args = _sampling_args(task="layer-decompose", reference_pixels=torch.randn(2, 4, 32, 32)) \
        if profile == "layer_decompose" else _sampling_args()
    plain = sampler.run(conditioning=positive, **args)
    zero = sampler.run(conditioning=positive, **args, routed_negative=negative, routed_null=null, routing_alpha=0.)
    same = sampler.run(conditioning=positive, **args, routed_negative=null, routed_null=null, routing_alpha=1.)
    routed = sampler.run(conditioning=positive, **args, routed_negative=negative, routed_null=null, routing_alpha=1.)
    for left, middle, equal, right in zip(plain, zero, same, routed):
        for a, b, d, c in zip(left.values, middle.values, equal.values, right.values):
            torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(d, a, atol=1e-5, rtol=1e-5)
            assert not torch.allclose(c, a, atol=1e-4)


def _generator(profile="generation_edit"):
    from core.models.ming_image_01.generation import MingGenerator
    from ming_image_01_conditioning_test import make_conditioner
    from ming_image_01_prompting_test import processor
    components = _sampler(profile).components
    components.processor = processor()
    components.conditioner = make_conditioner().eval()
    components.conditioner.set_trainable(set())
    return MingGenerator(components)


def test_generator_encodes_the_negative_with_the_positive_references(monkeypatch):
    from core.models.ming_image_01 import generation
    generator = _generator()
    encoded, runs = [], []
    original_encode, original_run = generation.encode_inputs, generator.sampler.run

    def encode(conditioner, prepared, *, requires_grad):
        encoded.append((prepared.texts, prepared.model_inputs.get("pixel_values")))
        return original_encode(conditioner, prepared, requires_grad=requires_grad)

    def run(**kwargs):
        runs.append(kwargs)
        return original_run(**kwargs)

    monkeypatch.setattr(generation, "encode_inputs", encode)
    generator.sampler.run = run
    reference = Image.new("RGBA", (32, 32), (200, 30, 60, 160))
    arguments = dict(prompts=["word5"] * 2, references=[[reference], [reference]], task="image-edit", width=32,
                     height=32, resolution=512, steps=1, cfg=2., seed=7, requested_layers=1, output_type="latent")
    plain = generator.run(**arguments)
    zero = generator.run(**arguments, routed_negative_prompt="word7 word8 word9", routing_alpha=0.)
    # Positive, negative and "" share the template and the MLLM reference pixels.
    assert len(encoded) == 4 and [len(texts) for texts, _ in encoded] == [2] * 4
    assert encoded[2][0][0] == encoded[1][0][0].replace("word5", "word7 word8 word9")
    assert encoded[3][0][0] == encoded[1][0][0].replace("word5", "")
    assert torch.equal(encoded[2][1], encoded[1][1]) and torch.equal(encoded[3][1], encoded[1][1])
    assert runs[0]["routed_negative"] is None and runs[0]["routed_null"] is None and runs[1]["negative_prompt"] == ""
    positive, routed_negative, routed_null = (runs[1][key] for key in ("conditioning", "routed_negative", "routed_null"))
    assert routed_negative.queries.shape[0] == routed_null.queries.shape[0] == 2
    assert routed_negative.direct.shape[1] != positive.direct.shape[1] != routed_null.direct.shape[1]
    assert torch.count_nonzero(routed_null.direct) > 0 and torch.count_nonzero(routed_null.queries) > 0
    for left, right in zip(plain, zero):
        torch.testing.assert_close(right.values[0], left.values[0], atol=1e-5, rtol=1e-5)


def test_edit_negative_equal_to_empty_prompt_reproduces_plain_output():
    generator = _generator()
    reference = Image.new("RGBA", (32, 32), (200, 30, 60, 160))
    arguments = dict(prompts=["word5"], references=[[reference]], task="image-edit", width=32, height=32,
                     resolution=512, steps=2, cfg=2., seed=7, requested_layers=1, output_type="latent")
    plain = generator.run(**arguments)[0].values[0]
    empty = generator.run(**arguments, routed_negative_prompt="", routing_alpha=2.)[0].values[0]
    routed = generator.run(**arguments, routed_negative_prompt="word7 word8 word9", routing_alpha=2.)[0].values[0]
    torch.testing.assert_close(empty, plain, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(routed, plain, atol=1e-4)


def test_generator_refuses_before_encoding(monkeypatch):
    from core.models.ming_image_01 import generation
    generator = _generator()

    def forbidden(*_a, **_k):
        raise AssertionError("refusal reached routing encoding")

    monkeypatch.setattr(generation, "prepare_inputs", forbidden)
    arguments = dict(prompts=["word5"], references=[[]], task="text-to-image", width=32, height=32, resolution=512,
                     steps=1, cfg=2., seed=7, requested_layers=1, routed_negative_prompt="word7", routing_alpha=.5)
    for extra, message in ((dict(partition_plan=object()), "partitioned generation"),
                           (dict(routing_alpha=-1.), "strength")):
        with pytest.raises(ValueError, match=message):
            generator.run(**{**arguments, **extra})
    generator.components.transformer._residual_unet_spec = {"method": "synthetic"}
    try:
        with pytest.raises(ValueError, match="residual U-Net"):
            generator.run(**arguments)
    finally:
        del generator.components.transformer._residual_unet_spec


class _Owner(MingImage01Mixin):
    pass


def _owner(profile="generation_edit"):
    generator = _generator(profile)
    components = generator.components
    components.artifact.summary = lambda: {"components": {}}
    owner = _Owner()
    owner.device = "cpu"
    owner.cancel_requested = False
    owner._install_ming_image_01({"ming_native": components, "transformer": components.transformer,
                                  "vae": components.vae, "text_encoder": components.conditioner},
                                 model_id="tiny-Ming", source_type="local", source="tiny-Ming")
    return owner, components


def _params(**kwargs):
    return {"prompt": "word5", "width": 32, "height": 32, "steps": 2, "cfg_scale": 2., "seed": 7,
            "batch_size": 1, "mask_blur": 0, "negative_prompt": "word7 word8 word9", "negative_attention_routing": True,
            **kwargs}


def test_backend_routes_the_negative_and_keeps_cfg_on_zero_conditioning(monkeypatch):
    from core.models.ming_image_01 import generation
    owner, _ = _owner()
    calls = []
    original = generation.MingGenerator.run

    def run(self, **kwargs):
        calls.append({key: kwargs[key] for key in ("negative_prompt", "routed_negative_prompt", "routing_alpha")})
        return original(self, **kwargs)

    monkeypatch.setattr(generation.MingGenerator, "run", run)
    plain, *_ = owner._generate_txt2img_ming_image_01(_params(negative_prompt=""))
    dropped, *_ = owner._generate_txt2img_ming_image_01(_params(negative_attention_scale=0.))
    routed, *_ = owner._generate_txt2img_ming_image_01(_params(negative_attention_scale=4.))
    assert calls == [{"negative_prompt": "", "routed_negative_prompt": None, "routing_alpha": None}] * 2 + [
        {"negative_prompt": "", "routed_negative_prompt": "word7 word8 word9", "routing_alpha": 2.}]
    assert dropped.primary.tobytes() == plain.primary.tobytes()
    assert routed.primary.tobytes() != plain.primary.tobytes()
    assert not torch.cuda.is_initialized()


def test_preflight_refusals(monkeypatch):
    from core.models.ming_image_01.partition_generation import normalize_partition_config
    owner, components = _owner()

    def forbidden(*_a, **_k):
        raise AssertionError("refusal reached model residency")

    monkeypatch.setattr(components.conditioner, "to", forbidden)
    partition = normalize_partition_config({"mode": "manual", "halo_tokens": 0, "max_target_tokens": 32,
                                            "layout": {"axis": "x", "ratio": .5, "first": None, "second": None}})
    for extra, message in ((dict(negative_attention_routing=False), "negative prompts are unsupported"),
                           (dict(negative_attention_routing="yes"), "boolean"),
                           (dict(negative_attention_scale=-1.), "negative_attention_scale"),
                           (dict(width=64, height=64, ming_image_01_partition=partition), "partitioned generation")):
        with pytest.raises(ValidationError, match=message):
            owner._generate_txt2img_ming_image_01(_params(**extra))
    components.transformer._residual_unet_spec = {"method": "synthetic"}
    try:
        with pytest.raises(ValidationError, match="residual U-Net"):
            owner._generate_txt2img_ming_image_01(_params())
    finally:
        del components.transformer._residual_unet_spec
    assert conflicts(styles=[object()], partition_plan=object(), transformer=SimpleNamespace(_residual_unet_spec={})) == [
        "style transfer", "partitioned generation", "residual U-Net topology"]
    assert conflicts(styles=[], partition_plan=None, transformer=SimpleNamespace()) == []


def test_topology_from_adapters_is_refused(monkeypatch):
    from core.models.ming_image_01 import generation_adapters
    owner, components = _owner()

    @contextmanager
    def adapters(components, _configs, **_kwargs):
        components.transformer._residual_unet_spec = {"method": "synthetic"}
        try:
            yield SimpleNamespace(set_step=lambda *_a: None)
        finally:
            del components.transformer._residual_unet_spec

    monkeypatch.setattr(generation_adapters, "generation_adapters", adapters)
    with pytest.raises(ValidationError, match="residual U-Net"):
        owner._generate_txt2img_ming_image_01(_params())


def test_runtime_refusals():
    model = _tiny("zero_masked", n_layers=1)
    positive, negative, null = _texts()
    image = _image("zero_masked", False)
    routed = _routed(negative, null, 1., positive)
    with routed.armed(model), pytest.raises(ValueError, match="inference-only"):
        model([image], TIME, [positive.queries[0]], cap_feats_2=[positive.direct[0]])
    # Grad mode, not train mode, decides: a module left in train mode still routes.
    _run(model.train(), image, positive, routed)
    model.eval()
    with pytest.raises(ValueError, match="partitioned"), torch.no_grad():
        routed.validate(model, True)
    attention = model.layers[0].attention
    attention._ming_style_info = {}
    try:
        with pytest.raises(ValueError, match="style transfer"):
            _run(model, image, positive, routed)
    finally:
        del attention._ming_style_info
    from core.models.ming_image_01.vendor.diffusion.transformer import SingleStreamAttentionProcessor
    processor = attention.processor
    attention.set_processor(SingleStreamAttentionProcessor())
    try:
        with pytest.raises(ValueError, match="conduit"):
            _run(model, image, positive, routed)
    finally:
        attention.set_processor(processor)
    assert _clean(model)
    bridge = SimpleNamespace(transformer=model, _predict=None)
    with pytest.raises(ValueError, match="positive CFG rows"):
        routed.predict(bridge, [image, image], TIME.repeat(2), [null.queries[0], positive.queries[0]],
                       ref_hidden_states=None, encoder_hidden_states_2=None, return_dict=False)
    sampler = _sampler()
    conditioning, routed_negative, routed_null = _batch()
    routing = dict(routed_negative=routed_negative, routed_null=routed_null)
    for extra, message in ((dict(styles=[object()]), "style transfer"),
                           (dict(partition_plan=object()), "partitioned generation"),
                           (dict(routing_alpha=float("nan")), "strength")):
        with pytest.raises(ValueError, match=message):
            sampler.run(conditioning=conditioning, **_sampling_args(), **{"routing_alpha": .5, **routing, **extra})
    with pytest.raises(ValueError, match="empty context"):
        sampler.run(conditioning=conditioning, **_sampling_args(), routed_negative=routed_negative, routing_alpha=.5)
    assert not torch.cuda.is_initialized()
