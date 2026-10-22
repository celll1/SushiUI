"""Real reference path batches, null ownership and shared-loop conditioning."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.runtime import IrisCancelled, training_loss
from core.models.iris_3b.training_references import load_rows
from core.models.iris_3b.text_encoder import IrisTextEncoder
from core.training.ops.iris_3b_ops import encode_prompts
from core.training.full_parameter_trainer import FullParameterTrainer
from core.models.iris_3b.loader import save_model, load_reference_components


def paths(tmp_path):
    result = []
    for index, color in enumerate(('red', 'blue')):
        path = tmp_path / f'ref_{index}.png'
        Image.new('RGBA', (8, 8), color).save(path)
        result.append(str(path))
    return result


def owner(encoder):
    return SimpleNamespace(iris_3b_encoder=encoder)


@pytest.mark.parametrize('decoder,vision', [(False, False), (True, False), (False, True), (True, True)])
def test_real_ordered_mixed_rows_match_encoder_and_retain_selected_gradients(tmp_path, decoder, vision):
    model, cfg, encoder = fixture(tmp_path)
    refs = paths(tmp_path)
    encoder.decoder.requires_grad_(decoder);encoder.vision.requires_grad_(vision)
    captions, rows = ['red fox', 'blue dog'], [refs, None]
    actual = encode_prompts(owner(encoder), captions, reference_image_paths=rows, requires_grad=True)
    with load_rows(encoder, captions, rows) as (prepared, images):
        expected = encoder.encode_training(prepared, images)
    states = torch.cat([value[0] for value in actual])
    mask = torch.stack([value[1] for value in actual])
    torch.testing.assert_close(states, expected.embeddings, rtol=0, atol=0)
    assert torch.equal(mask, expected.mask)
    assert states.requires_grad == (decoder or vision)
    if decoder or vision:
        loss = training_loss(model, cfg, torch.zeros(2, 3, 8, 12), states, mask,
            noise=torch.ones(2, 3, 8, 12), timestep_idx=torch.tensor([500, 500])).loss
        loss.backward()
        for module, trainable in ((encoder.decoder, decoder), (encoder.vision, vision)):
            assert any(p.grad is not None and p.grad.abs().any() for p in module.parameters()) == trainable
    assert not torch.cuda.is_initialized()


def test_null_drops_caption_and_references_without_opening_null_paths(tmp_path, monkeypatch):
    _, _, encoder = fixture(tmp_path)
    refs = paths(tmp_path)
    before = [Path(path).read_bytes() for path in refs]
    actual = encode_prompts(owner(encoder), ['red fox', 'blue dog'],
        reference_image_paths=[['missing-reference.png'], refs], cfg_null=[True, False])
    null = encoder.null()
    torch.testing.assert_close(actual[0][0], null.embeddings, rtol=0, atol=0)
    assert torch.equal(actual[0][1], null.mask[0])
    assert before == [Path(path).read_bytes() for path in refs]
    reversed_rows = encode_prompts(owner(encoder), ['blue dog'], reference_image_paths=[refs[::-1]])
    assert not torch.equal(actual[1][0], reversed_rows[0][0])


@pytest.mark.parametrize('rows,nulls', [(['x'], None), ([[False]], None), ([['']], None),
    ([[1]], None), ([None, None], None), ([None], [1]), ([None], []), ([None], False)])
def test_bad_rows_refused_before_image_io(tmp_path, monkeypatch, rows, nulls):
    _, _, encoder = fixture(tmp_path)
    monkeypatch.setattr(Image, 'open', lambda *a, **k: pytest.fail('validation must precede image IO'))
    with pytest.raises(ValueError):
        encode_prompts(owner(encoder), ['red fox'], reference_image_paths=rows, cfg_null=nulls)


def test_native_references_and_excess_rows_refused_before_io(tmp_path, monkeypatch):
    _, _, encoder = fixture(tmp_path)
    native = IrisTextEncoder(encoder.cfg, device='cpu')
    monkeypatch.setattr(Image, 'open', lambda *a, **k: pytest.fail('must reject before image IO'))
    for selected, rows in ((native, [['missing.png']]), (encoder, [['missing.png'] * 9])):
        with pytest.raises(ValueError):
            encode_prompts(owner(selected), ['red fox'], reference_image_paths=rows)
    actual = encode_prompts(owner(native), ['red fox'], reference_image_paths=[None])
    expected = native.encode(['red fox'])
    torch.testing.assert_close(actual[0][0], expected.embeddings, rtol=0, atol=0)


@pytest.mark.parametrize('failure', ['io', 'cancel', 'forward'])
def test_owned_images_closed_after_io_cancellation_and_forward_failure(tmp_path, monkeypatch, failure):
    _, _, encoder = fixture(tmp_path)
    refs = paths(tmp_path)
    converted = []
    convert = Image.Image.convert
    def recorded(image, *args, **kwargs):
        result = convert(image, *args, **kwargs)
        converted.append(result)
        return result
    monkeypatch.setattr(Image.Image, 'convert', recorded)
    calls = 0
    def cancelled():
        nonlocal calls
        calls += 1
        return failure == 'cancel' and calls == 2
    rows = [refs[:1] + (['missing.png'] if failure == 'io' else refs[1:])]
    if failure == 'forward':
        monkeypatch.setattr(encoder, 'encode', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('forward failure')))
    error = FileNotFoundError if failure == 'io' else IrisCancelled if failure == 'cancel' else RuntimeError
    with pytest.raises(error):
        encode_prompts(owner(encoder), ['red fox'], reference_image_paths=rows, cancelled=cancelled)
    assert converted
    for image in converted:
        with pytest.raises(ValueError):
            image.getpixel((0, 0))


@pytest.mark.parametrize('mode,mnt,null_rate,train_te', [('pre_encoded_cache', 1, 0., True),
    ('cpu_prefetch', 2, 0., True), ('swap_onthefly', 2, 1., True), ('onthefly_gpu', 1, 0., True),
    ('pre_encoded_cache', 1, 0., False), ('cpu_prefetch', 2, 0., False)])
def test_actual_shared_full_loop_live_references_mnt_null_and_complete_weight_save(tmp_path, monkeypatch, mode, mnt, null_rate, train_te):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache, 'get_cache_base_dir', lambda: str(tmp_path / 'cache'))
    model, cfg, encoder = fixture(tmp_path)
    model.requires_grad_(True)
    root = save_model(model, cfg, tmp_path / 'base.safetensors')
    trainer = FullParameterTrainer(model_path=root, output_dir=str(tmp_path / 'run'), device='cpu',
        weight_dtype='fp32', training_dtype='fp32', mixed_precision=False, attention_backend='native',
        train_unet=True, train_text_encoder=train_te,
        train_config=dict(seed=17, cfg_uncond_drop_rate=null_rate, cfg_uncond_drop_per_mnt=False, gradient_checkpointing=True))
    try:
        # Public construction remains gated; exercise the actual shared loop with the completed local encoder.
        trainer.iris_3b_encoder = encoder
        trainer.iris_3b_config.text_encoder = encoder.cfg
        trainer.text_encoder = encoder.decoder
        trainer.tokenizer = encoder.tokenizer
        encoder.decoder.requires_grad_(train_te).train(train_te);encoder.vision.requires_grad_(False).eval()
        before = deepcopy(encoder.decoder.state_dict())
        vision = deepcopy(encoder.vision.state_dict())
        refs = paths(tmp_path)
        items = []
        for index, caption in enumerate(('red fox', 'blue dog')):
            path = tmp_path / f'target_{index}.png'
            Image.new('RGB', (32, 32), (100 + 20 * index, 80, 60)).save(path)
            items.append(dict(image_path=str(path), caption=caption, width=32, height=32,
                              reference_images=refs if index == 0 else []))
        data = SimpleNamespace(unique_id='iris-refs', dataset_root=tmp_path, items=items,
                               reload_for_epoch=lambda **kwargs: None)
        observed = []
        encode = encoder.encode_training if train_te else encoder.encode
        def traced(prompts, reference_images=None, **kwargs):
            observed.append((tuple(prompts), [len(row) for row in reference_images] if reference_images else None))
            return encode(prompts, reference_images, **kwargs)
        monkeypatch.setattr(encoder, 'encode_training' if train_te else 'encode', traced)
        trainer.train([data], num_epochs=4, total_steps=2, batch_size=2,
            optimizer_type='adamw', multi_noise_timesteps=mnt, gradient_accumulation_steps=1,
            save_every_n_steps=2, sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode=mode, latent_encoding_mode='onthefly_gpu', use_reference_images=True)
        assert trainer._text_encoding_mode == 'onthefly_gpu'
        assert observed
        if null_rate:
            assert all(not row for _, row in observed)
        else:
            assert any(row == [2] for _, row in observed)
        assert any(not torch.equal(before[k], value) for k, value in encoder.decoder.state_dict().items()) == train_te
        assert all(torch.equal(vision[k], value) for k, value in encoder.vision.state_dict().items())
        checkpoint = tmp_path / 'run' / 'run_step_000002.safetensors'
        restored = load_reference_components(checkpoint, dtype=torch.float32)['text_encoder']
        for source, target in ((encoder.decoder, restored.decoder), (encoder.vision, restored.vision)):
            for key, value in source.state_dict().items():
                assert torch.equal(value, target.state_dict()[key])
        actual = trainer.encode_caption('red fox', reference_image_paths=refs, cfg_null=True)
        expected = encoder.null()
        torch.testing.assert_close(actual[0], expected.embeddings, rtol=0, atol=0)
        batched = trainer.encode_captions_batched(['red fox'], reference_image_paths=[refs], cfg_null=[True])
        torch.testing.assert_close(batched[0][0], expected.embeddings, rtol=0, atol=0)
    finally:
        trainer.cleanup()
    assert not torch.cuda.is_initialized()
