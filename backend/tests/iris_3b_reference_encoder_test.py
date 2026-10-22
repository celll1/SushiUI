"""Actual local processor/weights and native-template reference conditioning."""
from dataclasses import replace
from pathlib import Path

from PIL import Image
import pytest
import torch

from iris_3b_full_trainer_test import cpu_threads
from iris_3b_native_test import fixture_model
from iris_3b_vision_feasibility_test import multimodal_model
from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
from core.models.iris_3b.text_encoder import IrisTextEncoder
from core.models.iris_3b.runtime import IrisCancelled, training_loss


def save_reference_package(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (PreTrainedTokenizerFast, Qwen3VLForConditionalGeneration,
                              Qwen3VLProcessor, Qwen2VLImageProcessor, Qwen3VLVideoProcessor)
    vocab = {f'token_{i}': i for i in range(128)}
    names = {0: '[PAD]', 1: '[UNK]', 2: 'red', 3: 'fox', 4: 'blue', 5: 'dog', 6: '[EOS]',
             120: '<|image_pad|>', 121: '<|video_pad|>', 122: '<|vision_start|>',
             123: '<|vision_end|>', 124: '<|im_start|>', 125: '<|im_end|>'}
    for index, name in names.items():
        del vocab[f'token_{index}']
        vocab[name] = index
    tokenizer = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='[PAD]',
        unk_token='[UNK]', eos_token='[EOS]', additional_special_tokens=list(names.values())[6:])
    model = multimodal_model()
    parent = Qwen3VLForConditionalGeneration(model.config)
    parent.model.load_state_dict(model.state_dict())
    parent.save_pretrained(path)
    image_processor = Qwen2VLImageProcessor(patch_size=2, temporal_patch_size=2, merge_size=2,
                                         size=dict(shortest_edge=16, longest_edge=64))
    video_processor = Qwen3VLVideoProcessor(patch_size=2, temporal_patch_size=2, merge_size=2,
                                         size=dict(shortest_edge=16, longest_edge=64))
    processor = Qwen3VLProcessor(image_processor=image_processor, tokenizer=fast,
                                video_processor=video_processor)
    processor.save_pretrained(path)
    fast.save_pretrained(path)
    _, cfg, _, _ = fixture_model()
    return replace(cfg.text_encoder, pretrained=str(path), dtype='float32',
                   attn_implementation='eager', on_caption_overflow='silent')


@pytest.fixture
def cfg(tmp_path):
    return save_reference_package(tmp_path / 'encoder')


def references():
    return [Image.new('RGB', (8, 8), (240, 20, 30)),
            Image.new('RGBA', (8, 4), (10, 30, 230, 127))]


def direct_oracle(encoder, caption, images):
    prepared = encoder.processor.image_processor(images=[image.convert('RGB') for image in images],
                                                 return_tensors='pt')
    prefix = encoder._prefix_ids.tolist()
    counts = (prepared['image_grid_thw'].prod(dim=1) // 4).tolist()
    for count in counts:
        prefix += [122] + [120] * count + [123]
    caption_ids = encoder.tokenizer.encode(caption, add_special_tokens=False)[:encoder.caption_budget]
    real = caption_ids + encoder._suffix_ids.tolist()
    ids = torch.tensor([prefix + real + [encoder._pad_id] * (encoder.max_length - len(real))])
    mask = torch.tensor([[1] * (len(prefix) + len(real)) + [0] * (encoder.max_length - len(real))])
    types = (ids == 120).long()
    previous = encoder.reference_model.rope_deltas
    try:
        with torch.no_grad():
            output = encoder.reference_model(input_ids=ids, attention_mask=mask,
                pixel_values=prepared['pixel_values'], image_grid_thw=prepared['image_grid_thw'],
                mm_token_type_ids=types, use_cache=False, output_hidden_states=True, return_dict=True)
    finally:
        encoder.reference_model.rope_deltas = previous
    begin = len(prefix)
    selected = torch.stack([output.hidden_states[i][:, begin:begin+encoder.max_length]
                            for i in encoder.hidden_layers], dim=2)
    caption_mask = mask[:, begin:]
    return selected * caption_mask[:, :, None, None], caption_mask


def test_no_reference_is_exact_native_and_local_load_is_single(cfg, monkeypatch):
    from transformers import Qwen3VLForConditionalGeneration
    native = IrisTextEncoder(cfg)
    original = Qwen3VLForConditionalGeneration.from_pretrained
    calls = []
    def recorded(*args, **kwargs):
        assert kwargs['local_files_only'] is True
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, 'from_pretrained', recorded)
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    assert calls == [cfg.pretrained]
    assert encoder.decoder is encoder.reference_model.language_model
    assert not any(p.requires_grad for p in encoder.reference_model.parameters())
    prompts = ['red fox', 'blue dog']
    expected = native.encode(prompts)
    for rows in (None, [None, []]):
        actual = encoder.encode(prompts, rows)
        torch.testing.assert_close(actual.embeddings, expected.embeddings, rtol=0, atol=0)
        assert torch.equal(actual.mask, expected.mask)
    assert encoder.to('cpu') is encoder
    assert encoder.null().embeddings.shape == (1, 8, 2, 32)
    torch.testing.assert_close(encoder.null('blue dog').embeddings,
                               native.null('blue dog').embeddings, rtol=0, atol=0)


def test_real_rgb_processor_order_and_independent_qwen_oracle(cfg):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    images = references()
    marker = torch.tensor([[91]])
    encoder.reference_model.rope_deltas = marker
    actual = encoder.encode(['red fox'], [images])
    expected, mask = direct_oracle(encoder, 'red fox', images)
    torch.testing.assert_close(actual.embeddings, expected, rtol=0, atol=0)
    assert torch.equal(actual.mask, mask)
    assert not actual.embeddings.requires_grad
    changed = encoder.encode(['red fox'], [list(reversed(images))])
    assert not torch.equal(actual.embeddings[:, :2], changed.embeddings[:, :2])
    assert encoder.reference_model.rope_deltas is marker
    assert images[1].mode == 'RGBA'


def test_mixed_rows_preserve_text_and_mask_overflow(cfg):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    native = IrisTextEncoder(cfg)
    prompts = ['red fox ' * 9, 'blue dog']
    actual = encoder.encode(prompts, [[references()[0]], None])
    reference = encoder.encode([prompts[0]], [[references()[0]]])
    text = native.encode([prompts[1]])
    assert encoder.overflow_rows == 2
    torch.testing.assert_close(actual.embeddings[:1], reference.embeddings, rtol=0, atol=0)
    torch.testing.assert_close(actual.embeddings[1:], text.embeddings, rtol=0, atol=0)
    assert torch.equal(actual.mask[1:], text.mask)
    assert not actual.embeddings[1:, text.mask[0] == 0].any()


@pytest.mark.parametrize('train_vision', [False, True])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_actual_encoder_flow_gradients_and_checkpointing(cfg, train_vision, checkpointing):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    encoder.decoder.requires_grad_(True).train()
    encoder.vision.requires_grad_(train_vision).train()
    if checkpointing:
        encoder.decoder.gradient_checkpointing_enable()
        if train_vision:
            encoder.vision.gradient_checkpointing_enable()
    iris, flow_cfg, _, _ = fixture_model()
    with torch.no_grad():
        for parameter in iris.parameters():
            if parameter.ndim == 2 and not parameter.abs().any():
                torch.nn.init.normal_(parameter, std=.03)
    iris.requires_grad_(False).eval()
    condition = encoder.encode_training(['red fox', 'blue dog'], [[references()[0]], None])
    loss = training_loss(iris, flow_cfg, torch.zeros(2, 3, 8, 12),
        condition.embeddings, condition.mask, noise=torch.ones(2, 3, 8, 12),
        timestep_idx=torch.tensor([250, 750])).loss
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().any() for p in encoder.decoder.parameters())
    vision_grads = [p.grad for p in encoder.vision.parameters() if p.grad is not None]
    assert bool(vision_grads) == train_vision
    if train_vision:
        assert all(torch.isfinite(g).all() for g in vision_grads)
        assert any(g.abs().any() for g in vision_grads)
    assert all(p.grad is None for p in iris.parameters())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('rows', [[references()[0]], [[object()]], [], [None, None]])
def test_invalid_rows_refuse_before_qwen_forward(cfg, monkeypatch, rows):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    def forbidden(*args, **kwargs):
        raise AssertionError('Invalid rows reached Qwen')
    monkeypatch.setattr(encoder.decoder, 'forward', forbidden)
    monkeypatch.setattr(encoder.reference_model, 'forward', forbidden)
    with pytest.raises(ValueError, match='Iris reference'):
        encoder.encode(['red fox'], rows)


def test_late_invalid_budget_and_reserved_caption_do_not_run_partial_batch(cfg, monkeypatch):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=3)
    def forbidden(*args, **kwargs):
        raise AssertionError('Invalid reference plan reached Qwen')
    monkeypatch.setattr(encoder.decoder, 'forward', forbidden)
    monkeypatch.setattr(encoder.reference_model, 'forward', forbidden)
    with pytest.raises(ValueError, match='image-token budget'):
        encoder.encode(['red fox', 'blue dog'], [None, [references()[0]]])
    encoder.max_reference_tokens = 8
    with pytest.raises(ValueError, match='cannot contain vision placeholders'):
        encoder.encode(['red fox', '<|image_pad|>'], [None, [references()[0]]])


def test_cancelled_and_failed_requests_restore_rope_state(cfg, monkeypatch):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    marker = torch.tensor([[37]])
    encoder.reference_model.rope_deltas = marker
    with pytest.raises(IrisCancelled):
        encoder.encode(['red fox'], [[references()[0]]], cancelled=lambda: True)
    original = encoder.reference_model.forward
    def failed(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('injected after Vision')
    monkeypatch.setattr(encoder.reference_model, 'forward', failed)
    with pytest.raises(RuntimeError, match='injected after Vision'):
        encoder.encode(['red fox'], [[references()[0]]])
    assert encoder.reference_model.rope_deltas is marker


def test_last_hidden_state_mode(cfg):
    encoder = IrisReferenceTextEncoder(replace(cfg, hidden_layers=[]), max_reference_tokens=8)
    result = encoder.encode(['red fox'], [[references()[0]]])
    assert result.embeddings.shape == (1, 8, 32)
    assert not result.embeddings[:, result.mask[0] == 0].any()


def test_missing_processor_refuses_before_weight_loading(cfg, monkeypatch):
    from transformers import Qwen3VLForConditionalGeneration
    assets = list(Path(cfg.pretrained).glob('*preprocessor*json'))
    assets += list(Path(cfg.pretrained).glob('processor_config.json'))
    assert assets
    for path in assets:
        path.unlink()
    def forbidden(*args, **kwargs):
        raise AssertionError('Missing processor reached weight loading')
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, 'from_pretrained', forbidden)
    with pytest.raises((OSError, ValueError)):
        IrisReferenceTextEncoder(cfg, max_reference_tokens=8)


def test_recipe_binds_preprocessor_order_null_and_budget(cfg):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    second = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    recipe = encoder.conditioning_recipe()
    assert recipe['null_policy'] == 'text_only_negative_or_empty'
    assert recipe['order'] == 'per_row_prefix'
    assert recipe['image_token_id'] == 120
    assert recipe['vision_config']['deepstack_visual_indexes'] == [0]
    assert encoder.conditioning_recipe_sha256() == second.conditioning_recipe_sha256()
    before = encoder.conditioning_recipe_sha256()
    encoder.processor.image_processor.image_mean = [0.1, 0.2, 0.3]
    assert encoder.conditioning_recipe_sha256() != before
    encoder.processor.image_processor.image_mean = second.processor.image_processor.image_mean
    encoder.reference_model.config.vision_config.dtype = torch.bfloat16
    assert encoder.conditioning_recipe_sha256() == before
    encoder.max_reference_tokens = 7
    assert encoder.conditioning_recipe_sha256() != before


def test_budget_refuses_before_image_preprocessing(cfg, monkeypatch):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=3)
    def forbidden(*args, **kwargs):
        raise AssertionError('Oversized image plan reached preprocessing')
    monkeypatch.setattr(encoder, '_prepare_reference', forbidden)
    with pytest.raises(ValueError, match='image-token budget'):
        encoder.encode(['red fox'], [[references()[0]]])


def test_cancel_after_vision_restores_rope_and_next_request(cfg, monkeypatch):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    marker = torch.tensor([[71]])
    encoder.reference_model.rope_deltas = marker
    baseline = encoder.encode(['red fox'], [[references()[0]]])
    state = {'cancelled': False, 'forwards': 0}
    original = encoder.reference_model.forward
    def finished(*args, **kwargs):
        result = original(*args, **kwargs)
        state['forwards'] += 1
        state['cancelled'] = True
        return result
    monkeypatch.setattr(encoder.reference_model, 'forward', finished)
    with pytest.raises(IrisCancelled):
        encoder.encode(['red fox', 'blue dog'], [[references()[0]], None],
                       cancelled=lambda: state['cancelled'])
    assert state['forwards'] == 1
    assert encoder.reference_model.rope_deltas is marker
    monkeypatch.setattr(encoder.reference_model, 'forward', original)
    actual = encoder.encode(['red fox'], [[references()[0]]])
    torch.testing.assert_close(actual.embeddings, baseline.embeddings, rtol=0, atol=0)


@pytest.mark.parametrize('setting,value', [('patch_size', 4), ('merge_size', 1),
                                           ('temporal_patch_size', 1)])
def test_processor_geometry_must_match_vision(cfg, monkeypatch, setting, value):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(cfg.pretrained, local_files_only=True)
    setattr(processor.image_processor, setting, value)
    monkeypatch.setattr(AutoProcessor, 'from_pretrained', lambda *a, **k: processor)
    with pytest.raises(ValueError, match=f'processor {setting} disagrees'):
        IrisReferenceTextEncoder(cfg, max_reference_tokens=8)


def test_context_budget_refuses_before_forward(cfg, monkeypatch):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    encoder.decoder.config.max_position_embeddings = encoder._prefix_len + encoder.max_length
    def forbidden(*args, **kwargs):
        raise AssertionError('Oversized context reached Qwen')
    monkeypatch.setattr(encoder.reference_model, 'forward', forbidden)
    with pytest.raises(ValueError, match='context budget'):
        encoder.encode(['red fox'], [[references()[0]]])


@pytest.mark.parametrize('quantized', [False, True])
def test_reference_header_preflight_before_weight_loading(cfg, monkeypatch, quantized):
    import json
    from transformers import Qwen3VLForConditionalGeneration
    path = Path(cfg.pretrained) / 'config.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    if quantized:
        data['quantization_config'] = {'bits': 8}
    else:
        data['text_config']['hidden_size'] = 64
    path.write_text(json.dumps(data), encoding='utf-8')
    def forbidden(*args, **kwargs):
        raise AssertionError('Invalid reference header reached weight loading')
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, 'from_pretrained', forbidden)
    with pytest.raises(ValueError, match='requires dense weights|hidden width'):
        IrisReferenceTextEncoder(cfg, max_reference_tokens=8)


def test_processor_tokenizer_mismatch_refused(cfg, monkeypatch):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(cfg.pretrained, local_files_only=True)
    processor.tokenizer.add_tokens(['processor-only-token'])
    monkeypatch.setattr(AutoProcessor, 'from_pretrained', lambda *a, **k: processor)
    with pytest.raises(ValueError, match='processor/tokenizer identity disagrees'):
        IrisReferenceTextEncoder(cfg, max_reference_tokens=8)


def test_token_budget_cannot_exceed_model_context(cfg):
    with pytest.raises(ValueError, match='token budget exceeds Qwen context capacity'):
        IrisReferenceTextEncoder(cfg, max_reference_tokens=1000000)


def test_cancel_during_row_preflight_before_processor_or_forward(cfg, monkeypatch):
    encoder = IrisReferenceTextEncoder(cfg, max_reference_tokens=8)
    calls = {'checks': 0}
    def cancelled():
        calls['checks'] += 1
        return calls['checks'] == 3
    def forbidden(*args, **kwargs):
        raise AssertionError('Cancelled row preflight reached processor/forward')
    monkeypatch.setattr(encoder, '_prepare_reference', forbidden)
    monkeypatch.setattr(encoder.reference_model, 'forward', forbidden)
    with pytest.raises(IrisCancelled):
        encoder.encode(['red fox', 'blue dog'], [[references()[0]], [references()[0]]],
                       cancelled=cancelled)
    assert calls['checks'] == 3
