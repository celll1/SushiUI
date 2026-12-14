"""Actual ordered Qwen conditioning and internal scheduled RGB preview wiring."""
from dataclasses import replace
import json
from pathlib import Path

from PIL import Image
from api.training_media import _params_from_xmp as sample_metadata
import pytest
import torch

from iris_3b_full_vision_training_test import reference_package, construct, cpu_threads
from core.models.iris_3b.conditioning import encode_conditioning
from core.models.iris_3b.guidance import resolve_guidance
from core.models.iris_3b.nag import resolve_nag
from core.training.arch.base_arch import SampleContext


def conditions(encoder, paths, **options):
    values = dict(prompt='red fox', negative_prompt='blue dog', cfg_scale=3.)
    guidance = resolve_guidance(options) | resolve_nag(options)
    return encode_conditioning(encoder, encoder.cfg, values, guidance, 'cpu',
        reference_image_paths=paths, **{key: value for key, value in options.items() if key == 'cancelled'})


def test_real_reference_conditioning_is_ordered_uncached_and_negative_text_only(reference_package, tmp_path, monkeypatch):
    from core.inference.prompt_embedding_cache import generation_prompt_cache
    root, data = reference_package
    owner = construct(root, tmp_path / 'conditions')
    encoder = owner.iris_3b_encoder
    paths = [item['reference_images'][0] for item in data.items]
    monkeypatch.setattr(generation_prompt_cache, 'get', lambda *a, **k: pytest.fail('references must bypass text cache'))
    monkeypatch.setattr(generation_prompt_cache, 'put', lambda *a, **k: pytest.fail('references must bypass text cache'))
    try:
        first, negative, nag, _, _ = conditions(encoder, paths, nag_enable=True, nag_negative_prompt='red dog')
        with Image.open(paths[0]) as red, Image.open(paths[1]) as blue:
            expected = encoder.encode(['red fox'], [[red, blue]])
        torch.testing.assert_close(first.embeddings, expected.embeddings, rtol=0, atol=0)
        assert torch.equal(first.mask, expected.mask)
        torch.testing.assert_close(negative.embeddings, encoder.null('blue dog').embeddings, rtol=0, atol=0)
        torch.testing.assert_close(nag.embeddings, encoder.null('red dog').embeddings, rtol=0, atol=0)
        reversed_conditions = conditions(encoder, paths[::-1])[0]
        assert not torch.equal(first.embeddings, reversed_conditions.embeddings)
        Image.new('RGB', (8,8), 'green').save(paths[0])
        replacement = conditions(encoder, paths)[0]
        assert not torch.equal(first.embeddings, replacement.embeddings)
        assert not first.embeddings.requires_grad
    finally: owner.cleanup()


@pytest.mark.parametrize('fault', ['budget', 'missing', 'cancel', 'sampler', 'qwen'])
def test_reference_preview_failure_restores_modes_rope_residency_and_parameters(reference_package, tmp_path, monkeypatch, fault):
    root, data = reference_package
    owner = construct(root, tmp_path / fault, decoder=True)
    encoder = owner.iris_3b_encoder
    paths = data.items[0]['reference_images']
    ctx = SampleContext(prompt='red fox', negative_prompt='blue dog', width=32, height=32,
        num_inference_steps=2, guidance_scale=3., seed=17, reference_image_paths=paths)
    modes = (owner.transformer.training, encoder.reference_model.training, encoder.decoder.training, encoder.vision.training)
    sentinel = torch.tensor([[9]])
    encoder.reference_model.rope_deltas = sentinel
    snapshot = [(p, p.detach().clone(), p.requires_grad) for module in
                (encoder.decoder, encoder.vision, owner.transformer) for p in module.parameters()]
    if fault == 'budget': ctx = replace(ctx, reference_image_paths=paths * 3)
    elif fault == 'missing': ctx = replace(ctx, reference_image_paths=[str(tmp_path/'missing.png')])
    elif fault in ('sampler', 'qwen'):
        def fail(*a, **k): raise RuntimeError('preview component failed')
        if fault == 'sampler':
            from core.training.ops import iris_3b_ops
            monkeypatch.setattr(iris_3b_ops, 'sample', fail)
        else: monkeypatch.setattr(encoder.reference_model, 'forward', fail)
    else:
        calls = []
        def stop():
            calls.append(1)
            if len(calls) == 4: raise RuntimeError('cancel during image conditioning')
        monkeypatch.setattr(owner, '_check_stop_requested', stop)
    try:
        with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
            owner.arch.sample(owner, ctx)
        assert modes == (owner.transformer.training, encoder.reference_model.training, encoder.decoder.training, encoder.vision.training)
        assert encoder.reference_model.rope_deltas is sentinel
        assert all(torch.equal(p, saved) and p.requires_grad == flag and p.grad is None for p, saved, flag in snapshot)
        assert all(p.device.type == 'cpu' for p, _, _ in snapshot)
    finally: owner.cleanup()


def test_internal_shared_preview_uses_actual_prefix_and_preserves_diagnostic_gt(reference_package, tmp_path, monkeypatch):
    from core.training.ops import iris_3b_ops
    root, data = reference_package
    owner = construct(root, tmp_path / 'preview')
    paths = [item['reference_images'][0] for item in data.items]
    expected = conditions(owner.iris_3b_encoder, paths)[0]
    calls = []
    original = iris_3b_ops.sample
    def sample(model, cfg, positive, negative, **kwargs):
        torch.testing.assert_close(positive.embeddings, expected.embeddings, rtol=0, atol=0)
        assert negative is not None
        result = original(model, cfg, positive, negative, **kwargs)
        assert torch.isfinite(result).all()
        calls.append(1)
        return result
    monkeypatch.setattr(iris_3b_ops, 'sample', sample)
    try:
        image = owner._dispatch_sample('red fox', width=32, height=32, num_inference_steps=2,
            guidance_scale=3., seed=17, negative_prompt='blue dog', reference_image_paths=paths,
            reference_image_path=str(tmp_path/'diagnostic_gt_only_missing.png'))
        assert image.mode == 'RGB' and image.size == (32,32) and calls == [1]
        assert image._iris_reference_recipe_sha256 == owner.iris_3b_encoder.conditioning_recipe_sha256()
        assert owner.transformer.training and owner.iris_3b_vision.training
        assert all(p.grad is None for p in owner.iris_3b_vision.parameters())
    finally: owner.cleanup()


@pytest.mark.parametrize('path_objects', [False, True])
def test_actual_scheduled_and_step_zero_prefix_previews_publish_ordered_metadata(reference_package, tmp_path, path_objects):
    root, data = reference_package
    owner = construct(root, tmp_path / 'scheduled')
    paths = [item['reference_images'][0] for item in data.items]
    try:
        owner.train([data], num_epochs=2, total_steps=2, batch_size=2,
            optimizer_type='adamw', save_every_n_steps=2, sample_every_n_steps=2,
            sample_prompts=[dict(positive='red fox', negative='blue dog',
                reference_image_paths=[Path(path) for path in paths] if path_objects else paths)],
            sample_width=32, sample_height=32, sample_steps=2, sample_guidance_scale=3., sample_seed=17,
            enable_bucketing=False, base_resolutions=[32], text_encoding_mode='cpu_prefetch',
            latent_encoding_mode='onthefly_gpu', use_reference_images=True, train_vision_encoder=True)
        outputs = list((owner.output_dir/'samples').glob('*.webp'))
        assert len(outputs) >= 2
        for path in outputs:
            with Image.open(path) as image:
                assert image.size == (32,32)
                assert json.loads(sample_metadata(image.info.get("xmp"))['reference_image_paths']) == paths
                assert sample_metadata(image.info.get("xmp"))['iris_reference_recipe_sha256'] == owner.iris_3b_encoder.conditioning_recipe_sha256()
        assert not torch.cuda.is_initialized()
    finally: owner.cleanup()


def test_sample_context_preserves_existing_positional_image_arguments():
    ctx = SampleContext('fox',32,32,2,3.,17,'euler','cat','diagnostic','condition')
    assert ctx.reference_image_path == 'diagnostic'
    assert ctx.condition_image_path == 'condition'
    assert ctx.reference_image_paths is None
