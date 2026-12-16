"""CPU contracts of ACE Music edge silence: fixed silent rows before/after the music in the DiT and the decoder."""

from types import SimpleNamespace

import pytest
import torch

from core.models.ace_music import edit, render
from core.models.ace_music.vendor.sampling import seeded_noise

SPF = 1920


class _Recorder(torch.nn.Module):
    """Predicts x0 = 1 everywhere and records each window's codes and noisy inputs."""

    def __init__(self):
        super().__init__()
        self.codes, self.inputs = [], []

    def prepare_window(self, source, mask, codes, prompt, lyric):
        self.codes.append(codes.clone())
        return None

    def forward(self, state, t, window):
        self.inputs.append((float(t), state.clone()))
        return (state - 1.0) / t


def _window(model, frames=40, **kwargs):
    silence = torch.full((10, 128), -0.5)
    tokens = list(range(100, 100 + frames))
    args = dict(seed=3, reference=None, redo=0, sampler="midpoint", forwards=4, shift=1.0, full_context=False)
    return render.denoise_window(model, silence, tokens, None, None, **(args | kwargs)), silence, tokens


def test_edges_lock_silent_rows_with_edge_tokens_and_no_blend():
    model = _Recorder()
    out, silence, tokens = _window(model, head=3, tail=2)
    assert out.shape == (40, 128) and torch.allclose(out, torch.ones(40, 128), atol=1e-4)
    codes = model.codes[0][:45].tolist()
    assert codes[:3] == [100] * 3 and codes[3:43] == tokens and codes[43:45] == [139] * 2
    t, state = model.inputs[0]
    edge_noise = seeded_noise(5, 3 + render.EDGE_NOISE_SEED_OFFSET)
    torch.testing.assert_close(state[:3], (1 - t) * silence[:3] + t * edge_noise[:3])
    torch.testing.assert_close(state[43:45], (1 - t) * silence[:2] + t * edge_noise[3:])


def test_music_rows_keep_their_noise_and_no_edges_is_the_release_pass():
    plain, with_edges = _Recorder(), _Recorder()
    _window(plain)
    _window(with_edges, head=3, tail=2)
    torch.testing.assert_close(with_edges.inputs[0][1][3:43], plain.inputs[0][1][:40])
    calls = []
    original = render.denoise
    render.denoise = lambda *a, **k: calls.append(k) or torch.zeros(40, 128)
    try:
        _window(_Recorder())
    finally:
        render.denoise = original
    assert len(calls) == 1 and calls[0]["redo"] == 0


def test_a_continuation_window_keeps_its_prefix_lock_and_redo_blend():
    model = _Recorder()
    reference = torch.full((10, 128), 5.0)
    out, _, _ = _window(model, reference=reference, redo=4, tail=2)
    assert torch.equal(out[:6], reference[:6])
    weights = torch.linspace(0, 1, 4)[:, None]
    torch.testing.assert_close(out[6:10], torch.lerp(reference[6:], torch.ones(4, 128), weights), atol=1e-4,
                               rtol=0)
    assert torch.allclose(out[10:], torch.ones(30, 128), atol=1e-4)


def test_long_windows_switch_to_a_whole_pass():
    model = _Recorder()
    out, _, _ = _window(model, frames=767, tail=3)
    assert out.shape == (767, 128) and len(model.codes[0]) == 770
    odd = _Recorder()
    out, _, _ = _window(odd, frames=768, head=5)
    assert out.shape == (768, 128) and len(odd.codes[0]) == 774 and torch.allclose(out, torch.ones(768, 128), atol=1e-4)


def test_an_odd_whole_pass_keeps_rows():
    model = _Recorder()
    keep = torch.zeros(801, dtype=torch.bool)
    keep[:300] = True
    out = render.denoise_keep(model, torch.zeros(10, 128), list(range(801)), None, None,
                              reference=torch.full((801, 128), 3.0), keep=keep, seed=1, sampler="midpoint", forwards=4,
                              shift=1.0, full_context=True, blend=0)
    assert torch.equal(out[:300], torch.full((300, 128), 3.0)) and torch.allclose(out[300:], torch.ones(501, 128),
                                                                                   atol=1e-4)


def test_decoder_context_is_trimmed():
    latent = torch.arange(6, dtype=torch.float32)[:, None].repeat(1, 128)
    decode = lambda rows: rows[:, :1].repeat_interleave(SPF, dim=0).repeat(1, 2)
    silence = torch.full((10, 128), -1.0)
    plain = decode(latent)
    for head, tail in ((0, 0), (2, 0), (0, 3), (2, 3)):
        assert torch.equal(render.decode_with_edges(decode, latent, silence, head, tail, SPF), plain)


def test_edits_decode_with_edges_only_at_the_song_edges(monkeypatch):
    seen = []
    monkeypatch.setattr(render, "decode_with_edges",
                        lambda decode, rows, silence, head, tail, spf: seen.append((len(rows), head, tail))
                        or torch.zeros(len(rows) * SPF, 2))
    components = {"decoder": torch.nn.Module(), "dit": SimpleNamespace(silence_latents=torch.zeros(1, 10, 128))}
    latent = torch.zeros(400, 128)
    for start, end in ((0, 10), (100, 200), (300, 400), (0, 400)):
        edit._decode(components, latent, start, end, False, "cpu", lambda: None, (5, 4))
    assert seen == [(74, 5, 0), (228, 0, 0), (164, 0, 4), (400, 5, 4)]


@pytest.mark.parametrize("sampler, forwards", [("midpoint", 16), ("euler", 16), ("ab3", 16)])
def test_flow_from_starts_at_the_noised_reference(sampler, forwards):
    """With the straight-path velocity of the reference, a flow started at ``start`` lands on the reference, and it
    calls the network only on the schedule's nodes after ``start``."""
    reference, noise = torch.randn(6, 4), torch.randn(6, 4)
    calls = []

    def predict(x0, eps, t):
        calls.append(t)
        return noise - reference

    start = 0.4
    out = render.flow_from(sampler, predict, (1 - start) * reference + start * noise, forwards, 3.0, start)
    assert torch.allclose(out, reference, atol=1e-5)
    assert max(calls) == pytest.approx(start) and len(calls) == render.flow_calls(sampler, forwards, 3.0, start)
    assert len(calls) < forwards


@pytest.mark.parametrize("sampler", ["midpoint", "euler", "ab3"])
@pytest.mark.parametrize("start", [0.6, 0.8, 0.3])
def test_flow_from_stays_stable_when_start_sits_on_a_schedule_node(sampler, start):
    """At shift 1 the release schedule has float32 nodes a hair below 0.6 and 0.8; a near-empty first step made the
    AB3 weights explode a 1e-3 prediction error into the hundreds."""
    generator = torch.Generator().manual_seed(0)
    reference, noise = torch.randn(6, 4, generator=generator), torch.randn(6, 4, generator=generator)

    def predict(x0, eps, t):
        return noise - reference + 1e-3 * torch.randn(6, 4, generator=generator)

    forwards = {"midpoint": 32, "euler": 50, "ab3": 16}[sampler]
    out = render.flow_from(sampler, predict, (1 - start) * reference + start * noise, forwards, 1.0, start)
    assert float((out - reference).abs().max()) < 0.01


def test_edge_frames_and_validation():
    assert [render.edge_frames(s) for s in (0, None, 0.01, 0.04, 0.2, 2.0)] == [0, 0, 1, 1, 5, 50]
    from api.error_handlers import ValidationError
    from api.generation_utils import validate_ace_music_request
    from api.param_defaults import audio_defaults_for_arch
    defaults = audio_defaults_for_arch("ace_music")
    assert defaults["ace_music_head_silence_sec"] == 0.2 and defaults["ace_music_tail_silence_sec"] == 0.0
    params = dict(defaults, prompt="calm piano", lyrics="", seed=1)
    validate_ace_music_request(dict(params, ace_music_head_silence_sec=0.2, ace_music_tail_silence_sec=2.0),
                               {"ace_music_head_silence_sec": 0.2}, defaults)
    for bad in (-0.1, 2.5, float("nan"), True):
        with pytest.raises(ValidationError):
            validate_ace_music_request(dict(params, ace_music_tail_silence_sec=bad),
                                       {"ace_music_tail_silence_sec": bad}, defaults)


def test_settings_carry_the_song_edges():
    config = {key: 1 for key in ("sampler", "steps", "forwards_per_window", "shift", "render_mode", "redo",
                                 "loop_depth", "decoder_half")}
    song = SimpleNamespace(metadata={"effective_config": dict(config, head_silence_frames=5, tail_silence_frames=3)})
    assert edit._settings(song)["edges"] == (5, 3)
    assert edit._settings(SimpleNamespace(metadata={"effective_config": config}))["edges"] == (0, 0)
