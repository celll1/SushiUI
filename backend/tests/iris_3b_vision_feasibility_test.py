"""Experimental Qwen image-prefix evidence; no public Iris reference-training claim."""
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_native_test import fixture_model
from core.models.iris_3b.runtime import training_loss


def multimodal_model():
    from transformers import Qwen3VLConfig, Qwen3VLModel
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=8,
            rope_scaling=dict(rope_type='default', mrope_section=[1, 1, 2])),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
            out_hidden_size=32, num_position_embeddings=16, deepstack_visual_indexes=[0],
            patch_size=2, temporal_patch_size=2, spatial_merge_size=2),
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123)
    cfg._attn_implementation = 'eager'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        return Qwen3VLModel(cfg).eval()


def image_inputs():
    ids = torch.tensor([[122, 120, 120, 120, 120, 123, 2, 3, 6, 0, 0, 0, 0, 0]])
    mask = torch.tensor([[1] * 9 + [0] * 5])
    types = torch.tensor([[0, 1, 1, 1, 1] + [0] * 9])
    pixels = torch.linspace(-1, 1, 16 * 24).reshape(16, 24)
    return dict(input_ids=ids, attention_mask=mask, mm_token_type_ids=types,
                pixel_values=pixels, image_grid_thw=torch.tensor([[1, 4, 4]]),
                use_cache=False, output_hidden_states=True, return_dict=True)


def caption_states(output):
    return torch.stack([output.hidden_states[i][:, 6:14] for i in (1, 2)], dim=2)


def test_full_qwen_text_only_matches_retained_language_stack():
    model = multimodal_model()
    ids = torch.tensor([[2, 3, 6, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 0, 0]])
    with torch.no_grad():
        full = model(input_ids=ids, attention_mask=mask, use_cache=False,
                     output_hidden_states=True, return_dict=True)
        text = model.language_model(input_ids=ids, attention_mask=mask, use_cache=False,
                     output_hidden_states=True, return_dict=True)
    for actual, expected in zip(full.hidden_states, text.hidden_states):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('train_vision', [False, True])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_image_prefix_changes_caption_and_receives_iris_flow_gradients(train_vision, checkpointing):
    model = multimodal_model()
    inputs = image_inputs()
    calls = []
    hook = model.language_model.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs['deepstack_visual_embeds']),
        with_kwargs=True)
    try:
        with torch.no_grad():
            first = caption_states(model(**inputs))
            changed = caption_states(model(**dict(inputs, pixel_values=-inputs['pixel_values'])))
        assert first.shape == (1, 8, 2, 32)
        assert not torch.equal(first[:, :3], changed[:, :3])
        assert calls and all(len(value) == 1 for value in calls)
        model.train()
        model.visual.requires_grad_(train_vision)
        if checkpointing:
            model.language_model.gradient_checkpointing_enable()
            if train_vision:
                model.visual.gradient_checkpointing_enable()
        iris, cfg, _, _ = fixture_model()
        with torch.no_grad():
            for parameter in iris.parameters():
                if parameter.ndim == 2 and not parameter.abs().any():
                    torch.nn.init.normal_(parameter, std=.03)
        iris.requires_grad_(False).eval()
        states = caption_states(model(**inputs))
        mask = inputs['attention_mask'][:, 6:14]
        states = states * mask[:, :, None, None]
        loss = training_loss(iris, cfg, torch.zeros(1, 3, 8, 12), states, mask,
            noise=torch.ones(1, 3, 8, 12), timestep_idx=torch.tensor([500])).loss
        assert torch.isfinite(loss)
        loss.backward()
        for component in (model.language_model,):
            gradients = [p.grad for p in component.parameters() if p.grad is not None]
            assert gradients and all(torch.isfinite(g).all() for g in gradients)
            assert any(g.abs().any() for g in gradients)
        vision_gradients = [p.grad for p in model.visual.parameters() if p.grad is not None]
        if train_vision:
            assert vision_gradients and all(torch.isfinite(g).all() for g in vision_gradients)
            assert any(g.abs().any() for g in vision_gradients)
        else:
            assert not vision_gradients
        assert all(p.grad is None for p in iris.parameters())
        assert not torch.cuda.is_initialized()
    finally:
        hook.remove()
