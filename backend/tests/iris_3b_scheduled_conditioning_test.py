"""Step-boundary text refresh and unchanged native sampler parity."""
from types import SimpleNamespace
import pytest
import torch
from core.models.iris_3b.runtime import sample, IrisCancelled
from core.models.iris_3b.vendor.text.base import TextEncoding
from iris_3b_native_test import fixture_model


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
@pytest.mark.parametrize("scale", [1., 3.])
def test_constant_provider_preserves_native_sampling(sampler, scale):
    model, cfg, positive, negative = fixture_model()
    args = dict(height=8, width=12, steps=3, cfg_scale=scale, seed=42,
                device="cpu", sampler=sampler)
    expected = sample(model, cfg, positive, negative, **args)
    events = []
    def provider(index, total):
        assert events[-1] == ("activation", index, total)
        events.append(("encoding", index, total))
        return positive, negative, None
    actual = sample(model, cfg, positive, negative, **args,
        before_step=lambda i, n: events.append(("activation", i, n)),
        conditioning_provider=provider)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert events == [event for i in range(3) for event in
                     [("activation", i, 3), ("encoding", i, 3)]]


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
@pytest.mark.parametrize("scale", [1., 3.])
def test_scheduled_embeddings_and_masks_reach_every_prediction(sampler, scale):
    _, cfg, positive, negative = fixture_model()
    active = [-1]
    records = []
    class Oracle(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.marker = torch.nn.Parameter(torch.zeros(()))
        def __call__(self, x, time, text, y_mask, **kwargs):
            records.append((active[0], text.clone(), y_mask.clone()))
            values = text.flatten(1).mean(1).reshape(-1, 1, 1, 1) / 100
            return SimpleNamespace(x=values.expand_as(x))
    packs = []
    for index in range(3):
        mask = positive.mask.clone()
        mask[:, index] = 0
        null_mask = negative.mask.clone()
        null_mask[:, index + 3] = 0
        packs.append((TextEncoding(torch.full_like(positive.embeddings, index + 1), mask),
                      TextEncoding(torch.full_like(negative.embeddings, -index - 1), null_mask), None))
    def provider(index, total):
        assert active[0] == index and total == 3
        return packs[index]
    args = dict(height=8, width=12, steps=3, cfg_scale=scale, seed=42,
                device="cpu", sampler=sampler)
    actual = sample(Oracle(), cfg, positive, negative, **args,
                   before_step=lambda i, n: active.__setitem__(0, i),
                   conditioning_provider=provider)
    assert set(row[0] for row in records) == {0, 1, 2}
    for index, text, mask in records:
        pos, neg, _ = packs[index]
        if text.shape[0] == positive.embeddings.shape[0]:
            torch.testing.assert_close(text, pos.embeddings, rtol=0, atol=0)
            assert torch.equal(mask, pos.mask)
        else:
            torch.testing.assert_close(text, torch.cat([neg.embeddings.expand_as(pos.embeddings), pos.embeddings]), rtol=0, atol=0)
            assert torch.equal(mask, torch.cat([neg.mask.expand_as(pos.mask), pos.mask]))
    records.clear()
    baseline = sample(Oracle(), cfg, *packs[0][:2], **args)
    assert not torch.equal(actual, baseline)


def test_cancelled_sampling_does_not_encode_again():
    model, cfg, positive, negative = fixture_model()
    calls = []
    with pytest.raises(IrisCancelled):
        sample(model, cfg, positive, negative, height=8, width=12, steps=3,
               cfg_scale=3., seed=42, device="cpu", sampler="euler",
               cancelled=lambda: True,
               conditioning_provider=lambda *args: calls.append(args))
    assert calls == []


def test_scheduled_batch_change_is_rejected_before_prediction():
    model, cfg, positive, negative = fixture_model()
    invalid = TextEncoding(positive.embeddings[:1], positive.mask[:1])
    with pytest.raises(ValueError, match="preserve batch size"):
        sample(model, cfg, positive, negative, height=8, width=12, steps=3,
               cfg_scale=3., seed=42, device="cpu", sampler="euler",
               conditioning_provider=lambda *args: (invalid, negative, None))


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
def test_constant_provider_preserves_native_nag(sampler):
    model, cfg, positive, negative = fixture_model()
    args = dict(height=8, width=12, steps=3, cfg_scale=3., seed=42,
                device="cpu", sampler=sampler, guidance=dict(nag_enable=True),
                nag_negative=negative)
    expected = sample(model, cfg, positive, negative, **args)
    actual = sample(model, cfg, positive, negative, **args,
                    conditioning_provider=lambda *args: (positive, negative, negative))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_callback_cancellation_precedes_text_refresh():
    model, cfg, positive, negative = fixture_model()
    cancelled = [False]
    calls = []
    with pytest.raises(IrisCancelled):
        sample(model, cfg, positive, negative, height=8, width=12, steps=3,
               cfg_scale=3., seed=42, device="cpu", sampler="euler",
               before_step=lambda *args: cancelled.__setitem__(0, True),
               cancelled=lambda: cancelled[0],
               conditioning_provider=lambda *args: calls.append(args))
    assert calls == []


def test_img2img_provider_uses_actual_denoising_step_count():
    model, cfg, positive, negative = fixture_model()
    calls = []
    def provider(index, total):
        calls.append((index, total))
        return positive, negative, None
    sample(model, cfg, positive, negative, height=8, width=12, steps=4,
           cfg_scale=3., seed=42, device="cpu", sampler="heun", strength=.5,
           source=torch.zeros(2, 3, 8, 12), fix_steps=False,
           conditioning_provider=provider)
    assert calls == [(0, 2), (1, 2)]
