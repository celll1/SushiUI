"""CPU contracts of the ACE Music DiT reference guide: the blended clean-sample prediction, its span, its rows and
the request plumbing."""

import asyncio

import numpy as np
import pytest
import torch

from ace_music_ending_test import _aud2aud, ace_route  # noqa: F401  (fixture)
from ace_music_edge_silence_test import _Recorder
from core.models.ace_music import edit, render


def _pass(model, guide=None, keep_rows=5, frames=40):
    keep = torch.zeros(frames, dtype=torch.bool)
    keep[:keep_rows] = True
    return render.denoise_keep(model, torch.zeros(10, 128), list(range(frames)), None, None,
                               reference=torch.full((frames, 128), 3.0), keep=keep, seed=1, sampler="midpoint",
                               forwards=8, shift=1.0, full_context=False, blend=0, guide=guide)


def _guide(weight, span, frames=40, rows=range(0, 30)):
    mask = torch.zeros(frames, dtype=torch.bool)
    mask[list(rows)] = True
    return render.Guide(torch.full((frames, 128), 5.0), mask, weight, span)


def test_a_guide_over_the_whole_flow_lands_on_the_blended_prediction():
    out = _pass(_Recorder(), _guide(0.4, 1.0))
    assert torch.equal(out[:5], torch.full((5, 128), 3.0))
    torch.testing.assert_close(out[5:30], torch.full((25, 128), 1 + 0.4 * (5 - 1)), atol=1e-4, rtol=0)
    torch.testing.assert_close(out[30:], torch.ones(10, 128), atol=1e-4, rtol=0)


class _Outputs(_Recorder):
    """Keeps each returned velocity next to a copy taken before the guide could change it."""

    def __init__(self):
        super().__init__()
        self.outputs = []

    def forward(self, state, t, window):
        out = (state - 1.0) / t
        self.outputs.append((float(t), out.clone(), out))
        return out


def test_an_early_guide_acts_only_inside_its_span():
    model = _Outputs()
    out = _pass(model, _guide(0.4, 0.3))
    # The model's own prediction decides the end once the guide lets go.
    torch.testing.assert_close(out[5:], torch.ones(35, 128), atol=1e-4, rtol=0)
    for t, raw, returned in model.outputs:
        assert torch.equal(raw[:5], returned[:5]) and torch.equal(raw[30:40], returned[30:40])
        assert torch.equal(raw[5:30], returned[5:30]) == (t <= 0.7), t
    assert any(t <= 0.7 for t, _, _ in model.outputs) and any(t > 0.7 for t, _, _ in model.outputs)
    assert torch.equal(_pass(_Recorder(), _guide(0.0, 1.0)), _pass(_Recorder()))


def test_a_guide_spec_reads_the_same_frames_or_a_passage():
    latents = np.arange(100, dtype=np.float32)[:, None].repeat(128, 1)
    own = edit.guide_spec(latents, None, 0.5, 0.3)
    guide = own.over(120, 90, 120)
    assert guide.rows.nonzero().flatten().tolist() == list(range(90, 100)) and guide.latents[95, 0] == 95
    passage = edit.guide_spec(latents, 0.4, 0.5, 0.3).over(120, 90, 120)
    assert passage.rows.nonzero().flatten().tolist() == list(range(90, 120)) and passage.latents[90, 0] == 10
    short = edit.guide_spec(latents, 0.4, 0.5, 0.3, seconds=0.2).over(120, 90, 120)
    assert short.rows.nonzero().flatten().tolist() == list(range(90, 95))
    assert edit.guide_spec(latents, None, 0.0, 0.3) is None
    with pytest.raises(ValueError, match="needs a guide strength"):
        edit.guide_spec(latents, 0.4, 0.0, 0.3)
    with pytest.raises(ValueError, match="needs a guide strength"):
        edit.guide_spec(latents, None, 0.0, 0.3, seconds=2.0)
    with pytest.raises(ValueError, match="length must be positive"):
        edit.guide_spec(latents, None, 0.5, 0.3, seconds=float("inf"))
    with pytest.raises(ValueError, match="span"):
        edit.guide_spec(latents, None, 0.5, 0.0)
    with pytest.raises(ValueError, match="inside its song"):
        edit.guide_spec(latents, 4.0, 0.5, 0.3)
    with pytest.raises(ValueError, match="give a guide passage start"):
        edit._guide_over(own, 150, 100, 150)
    edit._check_guide(own, 99)
    with pytest.raises(ValueError, match="give a guide passage start"):
        edit._check_guide(own, 100)
    with pytest.raises(ValueError, match="never reaches it"):
        edit.rerender_range(None, None, None, 0.0, 1.0, 0, "cpu", None, None, strength=0.7, guide=own)


@pytest.mark.parametrize("mode, rows", [("whole", (0, 2000)), ("windowed", (744, 1556))])
def test_a_range_render_sees_the_whole_song_or_256_frames_around_it(monkeypatch, mode, rows):
    from types import SimpleNamespace
    seen = {}

    def denoise_padded(model, silence, tokens, prompt, lyric, *, reference, keep, **kwargs):
        seen.update(frames=len(tokens), keep=keep.clone())
        return reference.clone()

    monkeypatch.setattr(edit, "_encode", lambda *a: (None, None))
    monkeypatch.setattr(edit.render, "denoise_padded", denoise_padded)
    monkeypatch.setattr(edit, "_decode", lambda components, latent, start, end, *a, **k: (
        np.zeros(((min(len(latent), end + 64) - max(0, start - 64)) * edit.SPF, 2), np.float32), max(0, start - 64)))
    config = {"sampler": "midpoint", "steps": 16, "forwards_per_window": 32, "shift": 1.0, "render_mode": "windowed",
              "redo": 16, "loop_depth": 2, "decoder_half": False}
    artifacts = SimpleNamespace(metadata={"effective_config": config}, latents=np.zeros((2000, 128), np.float32))
    components = {"dit": SimpleNamespace(model=torch.nn.Module(), silence_latents=torch.zeros(1, 10, 128))}
    _, _, info, _, windows = edit._render_range(components, artifacts, np.zeros((2000 * edit.SPF, 2), np.float32),
                                                list(range(2000)), 1000, 1300, None, 1, "cpu", lambda: False,
                                                lambda *a: None, render_mode=mode)
    assert info["dit_frames"] == list(rows) and seen["frames"] == rows[1] - rows[0] and info["render_mode"] == mode
    assert (~seen["keep"]).nonzero().flatten().tolist() == list(range(1000 - rows[0], 1300 - rows[0]))


def test_the_route_resolves_a_guide_song_and_keeps_its_path_out_of_the_record(ace_route):  # noqa: F811
    from api.error_handlers import GenerationError, NotFoundError, ValidationError
    from database.models import GeneratedImage
    song = ace_route.session.query(GeneratedImage).first()
    with pytest.raises(GenerationError):
        asyncio.run(_aud2aud(ace_route, ace_music_guide_strength=0.4, ace_music_guide_image_id=song.id))
    captured = ace_route.manager.captured
    assert captured["ace_music_guide_image_id"] == song.id and captured["_ace_music_guide_path"].endswith("song.flac")
    with pytest.raises(NotFoundError):
        asyncio.run(_aud2aud(ace_route, ace_music_guide_strength=0.4, ace_music_guide_image_id=song.id + 1))
    with pytest.raises(ValidationError, match="need ace_music_guide_strength"):
        asyncio.run(_aud2aud(ace_route, ace_music_guide_image_id=song.id))
