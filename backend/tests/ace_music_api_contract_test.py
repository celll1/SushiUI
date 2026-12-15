"""CPU contracts of the ACE Music V1 Flash request validation, option mapping, sidecar and detection."""

import json

import numpy as np
import pytest
import torch

from api.param_defaults import audio_defaults_for_arch


def resolved(**overrides):
    params = dict(audio_defaults_for_arch("ace_music"), prompt="Warm lo-fi beat", lyrics="", seed=-1)
    params.update(overrides)
    return params


def test_validation_accepts_defaults_and_refuses_foreign_controls():
    from api.error_handlers import ValidationError
    from api.generation_utils import validate_ace_music_request
    defaults = audio_defaults_for_arch("ace_music")
    validate_ace_music_request(resolved(), {"prompt": "x"}, defaults)
    validate_ace_music_request(resolved(), {"loras": [{"path": "a", "strength": 1.0}]}, defaults)
    for supplied, overrides in (({"negative_prompt": "noise"}, {}),
                                ({"yue2_cot": "off"}, {}), ({"wat": 1}, {}),
                                ({}, {"ace_music_language": "xx"}), ({}, {"ace_music_score": "no header"}),
                                ({}, {"top_k": 0}), ({}, {"prompt": " "}),
                                ({}, {"ace_music_keyscale": "C major\nbpm: 5"}), ({}, {"ace_music_timesignature": "[["}),
                                ({"use_torch_compile": True}, {})):
        with pytest.raises(ValidationError):
            validate_ace_music_request(resolved(**overrides), supplied, defaults)
    validate_ace_music_request(resolved(ace_music_keyscale="B♭ minor", ace_music_timesignature="3"),
                               {"block_swap_ring_size": defaults["block_swap_ring_size"]}, defaults)


def test_lyrics_need_a_language_without_the_identifier():
    import importlib.util
    from api.error_handlers import ValidationError
    from api.generation_utils import validate_ace_music_request
    defaults = audio_defaults_for_arch("ace_music")
    validate_ace_music_request(resolved(lyrics="[Intro]\n[Outro]"), {}, defaults)
    validate_ace_music_request(resolved(lyrics="[Verse]\nhello", ace_music_language="en"), {}, defaults)
    if importlib.util.find_spec("py3langid") is None:
        with pytest.raises(ValidationError, match="ace_music_language"):
            validate_ace_music_request(resolved(lyrics="[Verse]\nhello"), {}, defaults)


def test_forced_plan_loop_is_bounded():
    from core.models.ace_music.vendor import protocol as p
    from core.models.ace_music.vendor.stages import StageResult, StageRunner
    runner = StageRunner.__new__(StageRunner)
    runner.warnings = []
    calls = []

    def sample(stage, prefix, ids, **kwargs):
        calls.append(stage)
        return StageResult(list(ids) + [0], "stop", 1, 0.0, 0.0)

    runner.sample = sample
    runner.encode = lambda text: [1]
    runner.decode = lambda ids: "<think>\nbpm: 90\nkeyscale: D minor\n</think>"
    options = dict(caption="c", lyrics="", abc=False, seed=1, duration=30.0, max_duration=None, bpm=None,
                   keyscale="C major", timesignature=None, sampling=p.validate_sampling({}))
    with pytest.raises(ValueError, match="5 attempts"):
        runner.run(options)
    assert 5 <= len(calls) <= 5 * 4


def test_options_map_duration_mode_and_given_score():
    from core.models.ace_music.pipeline import resolve_options
    fixed = resolve_options(resolved(audio_duration=42.0), seed=5)
    assert fixed["duration"] == 42.0 and fixed["max_duration"] is None and fixed["abc"] is False
    auto = resolve_options(resolved(audio_duration=120.0, ace_music_auto_duration=True), seed=5)
    assert auto["duration"] is None and auto["max_duration"] == 120.0
    score = "X:1\nM:3/4\nQ:1/4=90\nK:Gm\nG2 A2 B2|c6|"
    covered = resolve_options(resolved(ace_music_score=score, ace_music_bpm=100), seed=5)
    assert covered["abc"] is True and covered["score"].endswith("c6|")
    assert (covered["bpm"], covered["keyscale"], covered["timesignature"]) == (100.0, "G minor", "3")
    assert covered["sampling"]["music"] == {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2,
                                            "window": 50}


def test_sidecar_round_trip_and_tamper_detection(tmp_path):
    from core.models.ace_music.artifacts import load_ace_music_sidecar, write_ace_music_sidecar
    from core.models.ace_music.pipeline import AceMusicTxt2AudResult
    from core.models.ace_music.vendor import protocol as p
    from core.models.ace_music.vendor.stages import SongPlan
    audio = tmp_path / "song.flac"
    audio.write_bytes(b"flac")
    song = SongPlan(chat="c", plan="<think>\nbpm: 90\n</think>", metadata={"bpm": 90},
                    condition=p.Condition(caption="c", lyrics="", duration_seconds=1.0), abc="X:1\nK:C\nC|",
                    abc_prompt_ids=[1], abc_ids=[2, 3], music_prefix_ids=[4], music_ids=[248077, 248078, 248046],
                    music_tokens=[0, 1], attempts=1)
    result = AceMusicTxt2AudResult(torch.zeros(2, 3840), 48000, 7, song, torch.randn(2, 128), [(0, 2, 0, 0)],
                                   {"sampler": "midpoint"}, {}, {"release": "ace-music-v1-flash"})
    write_ace_music_sidecar(audio, result)
    loaded = load_ace_music_sidecar(audio)
    assert loaded.music_tokens.tolist() == [0, 1] and loaded.latents.shape == (2, 128)
    assert loaded.metadata["plan"] == song.plan and (tmp_path / "song.abc").read_text(encoding="utf-8") == song.abc
    with np.load(tmp_path / "song.acemusic.npz") as stored:
        arrays = dict(stored)
    arrays["music_tokens"] = np.asarray([0, 2], dtype=np.int32)
    np.savez_compressed(tmp_path / "song.acemusic.npz", **arrays)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_ace_music_sidecar(audio)


def test_release_root_detection(tmp_path):
    from core.models.ace_music.loader import is_ace_music_root, preflight_ace_music
    (tmp_path / "config.json").write_text(json.dumps({"model": "ace-music-v1-flash"}), encoding="utf-8")
    assert is_ace_music_root(tmp_path) and not is_ace_music_root(tmp_path / "config.json")
    with pytest.raises(ValueError, match="Incomplete"):
        preflight_ace_music(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model": "other"}), encoding="utf-8")
    assert not is_ace_music_root(tmp_path)
