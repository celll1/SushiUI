"""CPU contracts of the ACE Music intro (outpaint extend_backward): candidate search, assembly, splice, API."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ace_music_ending_test import _outpaint, ace_route  # noqa: F401  (fixture)
from ace_music_vendor_test import tiny_config
from core.models.ace_music import edit
from core.models.ace_music.vendor import protocol as p

SPF = p.SAMPLES_PER_FRAME
STOP = 248046
FIRST = 248077


class Tokenizer:
    """Encodes any text to a unique id list and decodes it back."""
    eos_token_id = 248044

    def __init__(self):
        self.texts = {}

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": STOP}.get(token)

    def encode(self, text, add_special_tokens=False):
        ids = [7] * 30 + [len(self.texts)]
        self.texts[tuple(ids)] = text
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return self.texts[tuple(ids)]


def _song(frames=100, plan="<think>\nbpm: 90\nduration: 4\n</think>", seed=0, lyrics="", end_fade=0.0):
    rng = np.random.default_rng(seed)
    tokenizer = Tokenizer()
    chat = p.chat_for("warm pop", lyrics, False)
    prefix = tokenizer.encode(f"{chat}{plan}\n\n")
    tokens = rng.integers(0, 32768, frames)
    config = {"sampler": "midpoint", "steps": 16, "forwards_per_window": 32, "shift": 1.0, "render_mode": "windowed",
              "redo": 16, "loop_depth": 2, "decoder_half": False, "listening_master": False, "output_gain": None,
              "dit_language": "zxx", "fade_in_sec": 0.005, "end_fade_sec": end_fade,
              "ending": "faded_at_budget" if end_fade else "model", "sampling": {"music": {}},
              "options": {"duration": 4.0, "max_duration": None, "caption": "warm pop"}}
    artifacts = SimpleNamespace(
        metadata={"chat": chat, "plan": plan, "metadata": {"bpm": 90, "duration": 4}, "abc": None,
                  "condition": p.Condition(caption="c", lyrics=lyrics, duration_seconds=4.0).to_dict(),
                  "effective_config": config, "plan_attempts": 1},
        abc_prompt_ids=np.zeros(0, np.int64), abc_ids=np.zeros(0, np.int64),
        music_prefix_ids=np.asarray(prefix, np.int64),
        music_ids=np.asarray([FIRST + int(t) for t in tokens] + [STOP], np.int64),
        music_tokens=tokens.astype(np.int32), latents=rng.standard_normal((frames, 128)).astype(np.float32))
    audio = (rng.standard_normal((frames * SPF, 2)) * 0.1).astype(np.float32)
    return tokenizer, artifacts, audio


def _components(tokenizer):
    lm = torch.nn.Module()
    lm.set_depth = lambda depth: None
    return {"lm": lm, "lm_tokenizer": tokenizer, "model_identity": {"release": "ace-music-v1-flash"},
            "dit": SimpleNamespace(model=torch.nn.Module(), silence_latents=torch.zeros(1, 10, 128))}


def _stub_models(monkeypatch, scores, peak=None):
    """Fake LM stages (intro ids by seed; a score by seed, falling off around the intro length ``peak``), DiT
    (fills regenerated rows) and decoder."""
    calls = {"sample": [], "score": [], "denoise": []}

    class Runner:
        first, last = FIRST, FIRST + 32767

        def __init__(self, lm, tokenizer, *, device):
            pass

        def sample(self, stage, prefix, ids, *, seed, limit, min_new, **kwargs):
            calls["sample"].append(dict(seed=seed, limit=limit, min_new=min_new, prefix=list(prefix)))
            return SimpleNamespace(ids=[FIRST + seed % 1000] * limit, reason="length", tokens=limit)

    def score_lengths(runner, prefix, intro, lengths, targets, check):
        calls["score"].append(dict(prefix=list(prefix), lengths=list(lengths), targets=list(targets)))
        base = scores[(intro[0] - FIRST) % len(scores)]
        return [base - (0 if peak is None else abs(length - peak) / 100) for length in lengths]

    def denoise_keep(model, silence, tokens, prompt, lyric, *, reference, keep, **kwargs):
        calls["denoise"].append(dict(tokens=list(tokens), keep=keep.clone(), **kwargs))
        out = reference.clone()
        out[~keep] = 7.0
        return out

    def decode(components, latent, start, end, half, device, check, edges=(0, 0)):
        left, right = max(0, start - edit.DECODE_MARGIN), min(len(latent), end + edit.DECODE_MARGIN)
        return np.full(((right - left) * SPF, 2), 0.3, dtype=np.float32), left

    def encode(components, condition, language, device):
        calls.setdefault("conditions", []).append(condition)
        return None, None

    monkeypatch.setattr(edit, "StageRunner", Runner)
    monkeypatch.setattr(edit, "_score_lengths", score_lengths)
    monkeypatch.setattr(edit, "_encode", encode)
    monkeypatch.setattr(edit.render, "denoise_keep", denoise_keep)
    monkeypatch.setattr(edit, "_decode", decode)
    return calls


def _prepend(monkeypatch, scores=(-3.0, -1.0, -2.0, -4.0), seconds=2.0, candidates=4, transition=2.0, score_sec=1.0,
             lyrics="", intro_tag=True, peak=None, silent_frames=0):
    tokenizer, artifacts, audio = _song(lyrics=lyrics)
    audio[:silent_frames * SPF] *= 1e-4
    calls = _stub_models(monkeypatch, scores, peak)
    result = edit.extend_backward(_components(tokenizer), artifacts, audio, seconds, 0, "cpu", lambda: False,
                                  lambda *a: None, candidates=candidates, score_sec=score_sec,
                                  transition_sec=transition, intro_tag=intro_tag)
    return tokenizer, artifacts, audio, calls, result


def test_candidates_are_whole_intros_with_distinct_seeds_and_the_best_score_wins(monkeypatch):
    _, artifacts, _, calls, result = _prepend(monkeypatch)
    # No time signature in the plan: half of a 2 s bar, 24 frames either side of the requested 50 (at least 2 s).
    assert [c["seed"] for c in calls["sample"]] == [0, 1, 2, 3]
    assert all(c["limit"] == c["min_new"] == 74 for c in calls["sample"])
    assert all(c["lengths"] == list(range(50, 75, 2)) and len(c["targets"]) == 25 for c in calls["score"])
    assert calls["score"][0]["targets"] == artifacts.music_ids[:25].tolist()
    info = result.effective_config["edit"]
    assert info["chosen"] == 1 and [c["mean_logprob"] for c in info["candidates"]] == [-3.0, -1.0, -2.0, -4.0]
    assert [c["seed"] for c in info["candidates"]] == [0, 1, 2, 3]
    assert info["intro_frames"] == info["requested_intro_frames"] == 50 and info["meter_tolerance_frames"] == 24
    assert info["lead_in_frames"] == 0 and info["kept_from_sec"] == 2.0 and info["score_sec"] == 1.0


def test_the_best_scoring_length_sets_the_intro(monkeypatch):
    _, artifacts, audio, _, result = _prepend(monkeypatch, seconds=3.0, peak=84)
    info = result.effective_config["edit"]
    assert info["requested_intro_frames"] == 74 and info["intro_frames"] == 84
    assert [c["intro_frames"] for c in info["candidates"]] == [84] * 4
    assert info["chosen_scores"][0] == [50, pytest.approx(-1.34)] and max(s for _, s in info["chosen_scores"]) == -1.0
    assert result.song.music_ids == [FIRST + 1] * 84 + artifacts.music_ids.tolist()
    out = result.waveform.T.numpy()
    assert out.shape == (84 * SPF + len(audio), 2) and np.array_equal(out[(84 + 50) * SPF:], audio[50 * SPF:])


def test_the_intro_replaces_the_original_lead_in(monkeypatch):
    _, artifacts, audio, calls, result = _prepend(monkeypatch, silent_frames=7)
    info = result.effective_config["edit"]
    assert info["lead_in_frames"] == 6 and info["intro_frames"] == 50 and info["kept_from_sec"] == 2.24
    assert calls["score"][0]["lengths"][0] == 56 and calls["score"][0]["targets"] == artifacts.music_ids[6:31].tolist()
    assert result.song.music_ids == [FIRST + 1] * 56 + artifacts.music_ids[6:].tolist()
    assert result.song.music_tokens == [1] * 56 + artifacts.music_tokens[6:].tolist()
    assert torch.equal(result.latents[106:], torch.from_numpy(artifacts.latents[56:]))
    out = result.waveform.T.numpy()
    assert out.shape == (50 * SPF + len(audio), 2) and np.array_equal(out[106 * SPF:], audio[56 * SPF:])


def test_lead_in_and_meter_tolerance():
    level = np.full((100 * SPF, 2), 0.1, np.float32)
    assert edit.lead_in(level, 100) == 0
    for quiet, expected in ((1, 0), (3, 2), (15, 14), (40, 24)):
        audio = level.copy()
        audio[:quiet * SPF] *= 0.05
        assert edit.lead_in(audio, 100) == expected
    tolerance = edit.meter_tolerance
    assert tolerance({"bpm": 120, "timesignature": "4"}) == 24 and tolerance({"bpm": 60, "timesignature": "4/4"}) == 50
    assert tolerance({"bpm": 240, "timesignature": "3"}) == 12 and tolerance({"bpm": 20, "timesignature": "4"}) == 74
    assert tolerance({"bpm": 90}) == tolerance({"bpm": 0, "timesignature": "4"}) == tolerance({}) == 24
    assert tolerance({"bpm": "N/A", "timesignature": "4"}) == tolerance({"bpm": -90, "timesignature": "4"}) == 24


def test_ids_tokens_latents_and_plan_are_assembled(monkeypatch):
    tokenizer, artifacts, _, calls, result = _prepend(monkeypatch)
    song = result.song
    assert song.music_ids == [FIRST + 1] * 50 + artifacts.music_ids.tolist() and song.music_ids[-1] == STOP
    assert song.music_tokens == [1] * 50 + artifacts.music_tokens.tolist()
    assert "duration: 6" in song.plan and song.condition.duration_seconds == 6.0
    assert "duration: 6" in tokenizer.decode(song.music_prefix_ids)
    assert calls["sample"][0]["prefix"] == song.music_prefix_ids
    latent = result.latents
    assert latent.shape == (150, 128) and torch.all(latent[:100] == 7.0)
    assert torch.equal(latent[100:], torch.from_numpy(artifacts.latents[50:]))
    keep = calls["denoise"][0]["keep"]
    assert keep.shape == (150,) and not keep[:100].any() and keep[100:].all()


def test_the_original_from_the_transition_on_is_kept_exactly(monkeypatch):
    _, _, audio, _, result = _prepend(monkeypatch)
    out = result.waveform.T.numpy()
    intro, join = 50 * SPF, 50 * SPF
    assert out.shape == (intro + len(audio), 2)
    assert np.array_equal(out[intro + join:], audio[join:])
    assert out[0, 0] == 0 and np.allclose(out[1000:intro + join - edit.SPLICE_CROSSFADE], 0.3)
    assert result.effective_config["fade_in_sec"] == 0.005


def test_prepend_refusals(monkeypatch):
    tokenizer, artifacts, audio = _song()
    _stub_models(monkeypatch, (0.0,))
    run = lambda **k: edit.extend_backward(_components(tokenizer), artifacts, audio, k.pop("seconds", 2.0), 0, "cpu",
                                           lambda: False, lambda *a: None, **{"candidates": 2, "score_sec": 1.0,
                                                                               "transition_sec": 2.0,
                                                                               "intro_tag": True, **k})
    with pytest.raises(ValueError, match="at least 2"):
        run(seconds=1.5)
    with pytest.raises(ValueError, match="600"):
        run(seconds=597.0)
    with pytest.raises(ValueError, match="transition"):
        run(transition_sec=4.0)


def _tiny_runner():
    from core.models.ace_music.vendor.lm import LoopInjection, LoopedLM
    from core.models.ace_music.vendor.stages import StageRunner
    torch.manual_seed(3)
    lm = LoopedLM(tiny_config(), depth=2).eval()
    for parameter in lm.parameters():
        parameter.data.normal_(0, 0.08)
    lm.loop = LoopInjection.from_weights({"projection.weight": torch.randn(64, 64) * 0.1,
                                          "log_a": torch.randn(64), "dt_bias": torch.randn(64)},
                                         width=64, dtype=torch.float32, context=128, ortho_eps=1e-6)
    runner = StageRunner.__new__(StageRunner)
    runner.lm, runner.device, runner.first, runner.last = lm, torch.device("cpu"), 10, 60
    runner.stops, runner.text_limit, runner._masks = frozenset({90}), 70, {}
    return runner, lm


def test_length_scores_equal_fresh_scoring():
    runner, _ = _tiny_runner()
    prefix, intro = torch.randint(0, 97, (15,)).tolist(), torch.randint(10, 61, (40,)).tolist()
    targets, lengths = torch.randint(10, 61, (9,)).tolist(), [12, 14, 20, 34, 40]
    scores = edit._score_lengths(runner, prefix, intro, lengths, targets, lambda: None, chunk=4)
    fresh = [sum(runner.score("music", prefix + intro[:length], targets)) / len(targets) for length in lengths]
    assert scores == pytest.approx(fresh, rel=1e-4, abs=1e-5)


def test_scoring_equals_a_brute_force_log_probability():
    runner, lm = _tiny_runner()
    prefix, targets = torch.randint(0, 97, (20,)).tolist(), torch.randint(10, 61, (9,)).tolist()
    scores = runner.score("music", prefix, targets, chunk=4)
    with torch.no_grad():
        logits = lm.logits(lm(torch.tensor([prefix + targets])))[0, len(prefix) - 1:-1].float()
    brute = torch.log_softmax(logits.masked_fill(runner.mask("music"), float("-inf")), -1)
    expected = brute.gather(1, torch.tensor(targets)[:, None])[:, 0]
    torch.testing.assert_close(torch.tensor(scores), expected, rtol=1e-4, atol=1e-5)


def test_sidecar_round_trip_and_a_forward_extend_of_the_prepended_song(monkeypatch, tmp_path):
    from core.models.ace_music.artifacts import load_ace_music_sidecar, write_ace_music_sidecar
    tokenizer, _, _, _, result = _prepend(monkeypatch)
    song_path = tmp_path / "song.flac"
    song_path.write_bytes(b"flac")
    write_ace_music_sidecar(song_path, result)
    loaded = load_ace_music_sidecar(song_path)
    assert loaded.music_ids.tolist() == result.song.music_ids and loaded.latents.shape == (150, 128)
    assert loaded.metadata["effective_config"]["edit"]["mode"] == "extend_backward"
    seen = {}
    monkeypatch.setattr(edit, "_continue", lambda components, artifacts, audio, **kwargs: seen.update(kwargs))
    audio = result.waveform.T.numpy()
    edit.extend_forward(_components(tokenizer), loaded, audio, 10.0, 5, "cpu", lambda: False, lambda *a: None,
                        extend_from=6.0, end_allowance=10.0, end_fade=2.0)
    assert seen["keep_frames"] == 150 and seen["kept_ids"] == result.song.music_ids[:150]
    assert "duration: 16" in tokenizer.decode(seen["prefix_ids"]) and seen["condition"].duration_seconds == 16.0


def test_prepend_validation():
    from api.error_handlers import ValidationError
    from api.generation_utils import validate_ace_music_prepend
    from api.param_defaults import outpaint_audio_defaults_for_arch
    defaults = outpaint_audio_defaults_for_arch("ace_music")
    validate_ace_music_prepend(dict(defaults, placement="extend_backward", extend_duration_sec=2.0))
    validate_ace_music_prepend(dict(defaults, placement="extend_forward", extend_duration_sec=1.0))
    for bad in (dict(ace_music_prepend_candidates=0), dict(ace_music_prepend_candidates=9),
                dict(ace_music_prepend_candidates=2.5), dict(ace_music_prepend_score_sec=0.4),
                dict(ace_music_prepend_score_sec=21), dict(ace_music_prepend_transition_sec=10.5),
                dict(ace_music_prepend_transition_sec=None), dict(extend_duration_sec=1.5)):
        with pytest.raises(ValidationError):
            validate_ace_music_prepend(dict(defaults, placement="extend_backward", extend_duration_sec=2.0) | bad)


def test_placements_and_the_mixin_refusal():
    from api.arch_capabilities import audio_outpaint_placements
    from api.error_handlers import ValidationError
    from core.pipeline_backends.ace_music import AceMusicMixin
    assert audio_outpaint_placements("ace_music") == ("extend_forward", "extend_backward")
    assert audio_outpaint_placements("minimax_music3") == ("extend_forward",)
    with pytest.raises(ValidationError, match="prepends an intro"):
        AceMusicMixin()._generate_audoutpaint_ace_music({"placement": "bridge", "extend_duration_sec": 5.0}, "x")


def test_outpaint_route_resolves_the_prepend_fields(ace_route):  # noqa: F811
    from api.error_handlers import GenerationError, ValidationError
    with pytest.raises(GenerationError):
        asyncio.run(_outpaint(ace_route, placement="extend_backward", extend_duration_sec=8.0))
    captured = ace_route.manager.captured
    assert captured["placement"] == "extend_backward"
    assert (captured["ace_music_prepend_candidates"], captured["ace_music_prepend_score_sec"],
            captured["ace_music_prepend_transition_sec"]) == (4, 4.0, 2.0)
    assert ace_route.emitted == []
    for bad in (dict(ace_music_prepend_candidates=9), dict(extend_duration_sec=1.0)):
        with pytest.raises(ValidationError):
            asyncio.run(_outpaint(ace_route, placement="extend_backward", **{"extend_duration_sec": 8.0, **bad}))


def test_openapi_and_param_defaults_agree_on_the_prepend_fields():
    import yaml
    from api.param_defaults import outpaint_audio_defaults_for_arch
    spec = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    schema = spec["components"]["schemas"]["OutpaintAudioRequest"]["properties"]
    defaults = outpaint_audio_defaults_for_arch("ace_music")
    assert "extend_backward" in schema["placement"]["enum"]
    for key in ("ace_music_prepend_candidates", "ace_music_prepend_score_sec", "ace_music_prepend_transition_sec"):
        assert schema[key]["example"] == defaults[key] and f"resolves to {defaults[key]}" in schema[key]["description"]
    assert schema["ace_music_prepend_intro_tag"]["example"] is defaults["ace_music_prepend_intro_tag"] is True
    assert "null resolves to true" in schema["ace_music_prepend_intro_tag"]["description"]
    overlay = spec["paths"]["/schema/generation-defaults"]["get"]["responses"]["200"]["content"]["application/json"]
    assert "ace_music_prepend_candidates: 4" in yaml.safe_dump(overlay)
    assert "ace_music_prepend_intro_tag: true" in yaml.safe_dump(overlay)


class _TargetModel(torch.nn.Module):
    """Predicts x0 = 1 everywhere: velocity (x - 1) / t."""

    def prepare_window(self, *args):
        return None

    def forward(self, state, t, window):
        return (state - 1.0) / t


@pytest.mark.parametrize("transition, redo", [(0.5, 32), (0.5, 12), (2.0, 16)])
def test_intro_rows_are_not_blended_toward_the_empty_reference(monkeypatch, transition, redo):
    """The real ``denoise_keep``: only original rows may serve as the blend reference before the lock."""
    monkeypatch.setattr(edit, "_encode", lambda *a: (None, None))
    components = {"dit": SimpleNamespace(model=_TargetModel(), silence_latents=torch.zeros(1, 10, 128))}
    settings = {"sampler": "midpoint", "forwards_per_window": 4, "shift": 1.0, "redo": redo, "dit_language": "zxx",
                "edges": (0, 0)}
    intro, frames = 50, 100
    tokens = list(range(intro + frames))
    w = edit._frames(transition, even=True)
    latent, _, _ = edit._render_intro(components, settings, np.ones((frames, 128), np.float32), tokens, intro, w,
                                      None, 0, "cpu", lambda: None, lambda *a: None)
    assert torch.allclose(latent[:intro + w], torch.ones(intro + w, 128), atol=1e-4)
    assert torch.equal(latent[intro + w:], torch.ones(frames - w, 128))


def test_a_recorded_end_fade_reaching_into_the_re_rendered_span_is_reapplied(monkeypatch):
    _stub_models(monkeypatch, (0.0,))
    settings = {"decoder_half": False, "listening_master": False, "output_gain": None, "end_fade": 3 * p.SAMPLE_RATE,
                "edges": (0, 0)}
    audio = np.full((100 * SPF, 2), 0.5, dtype=np.float32)
    total = 150 * SPF
    edit.edge_fades(audio, 0, len(audio), 0, settings["end_fade"])
    out, _ = edit._splice_intro({}, settings, torch.zeros(150, 128), audio, 50, 50, "cpu", lambda: None)
    fade = np.full((total, 2), 0.3, dtype=np.float32)
    edit.edge_fades(fade, 0, total, 0, settings["end_fade"])
    first, cut = total - settings["end_fade"], 100 * SPF
    assert np.allclose(out[first:cut - edit.SPLICE_CROSSFADE], fade[first:cut - edit.SPLICE_CROSSFADE])
    assert np.array_equal(out[cut:], audio[50 * SPF:])
    before = out[cut - edit.SPLICE_CROSSFADE - 1, 0] / 0.3
    assert abs(before - out[cut, 0] / 0.5) < 0.01, "the re-rendered and kept parts sit on the same fade curve"


def test_intro_tag_is_applied_to_lyric_songs_only(monkeypatch):
    lyrics = "[Verse]\nNeon on the water"
    tokenizer, _, _, calls, result = _prepend(monkeypatch, lyrics=lyrics)
    song = result.song
    assert result.effective_config["edit"]["intro_tag"] == "added"
    assert song.condition.lyrics == "[Intro]\n\n" + lyrics and "# Lyric\n[Intro]\n\n[Verse]" in song.chat
    prefix_text = tokenizer.decode(song.music_prefix_ids)
    assert prefix_text.startswith(song.chat) and "duration: 6" in prefix_text
    assert calls["sample"][0]["prefix"] == song.music_prefix_ids
    assert calls["score"][0]["prefix"][:len(song.music_prefix_ids)] == song.music_prefix_ids
    assert calls["conditions"][0].lyrics == song.condition.lyrics
    for lyric_text, requested, state in (("", True, "instrumental"), (lyrics, False, "not_requested"),
                                         ("[Intro - Piano]\n[Verse]\nla la", True, "already_tagged")):
        _, _, _, _, result = _prepend(monkeypatch, lyrics=lyric_text, intro_tag=requested)
        assert result.effective_config["edit"]["intro_tag"] == state
        assert result.song.condition.lyrics == lyric_text


def test_intro_tag_needs_the_release_chat():
    tokenizer, artifacts, _ = _song(lyrics="[Verse]\nla la")
    song = edit._song(artifacts)
    assert edit.intro_lyrics(artifacts, song, True)[1] == "added"
    artifacts.metadata["effective_config"]["options"]["caption"] = "another caption"
    assert edit.intro_lyrics(artifacts, song, True) == (None, "chat_mismatch")
