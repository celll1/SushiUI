"""CPU contracts of ``ace_music_edit_score``: the scored music prefix, pipeline refusals and API plumbing."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ace_music_ending_test import _aud2aud, _outpaint, ace_route  # noqa: F401  (fixture)
from core.models.ace_music import edit
from core.models.ace_music.vendor import protocol as p
from core.models.ace_music.vendor.stages import SongPlan

PLAN = "<think>\nbpm: 90\nduration: 30\n</think>"
SCORE = "X:1\nM:4/4\nL:1/8\nK:C\nCDEF GABc|"


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def _song(abc=None):
    tok = Tokenizer()
    chat = p.chat_for("warm pop", "", abc is not None)
    head = chat + PLAN + "\n<abc>\n"
    prefix = tok.encode(head + abc + "</abc>\n\n" if abc else chat + PLAN + "\n\n")
    return SongPlan(chat=chat, plan=PLAN, metadata={}, condition=None, abc=abc,
                    abc_prompt_ids=tok.encode(head) if abc else [], abc_ids=tok.encode(abc + "</abc>") if abc else [],
                    music_prefix_ids=prefix, music_ids=[1, 2], music_tokens=[1, 2], attempts=1)


def test_lyrics_replace_the_chat_in_the_music_prefix_and_the_condition():
    tok, lyrics = Tokenizer(), "[Verse]\nla la\n\n[Outro - Final Hit]"
    chat = p.chat_for("warm pop", lyrics, False)
    song = SongPlan(chat=chat, plan=PLAN, metadata={}, condition=p.Condition("warm pop", lyrics, 30.0), abc=None,
                    abc_prompt_ids=[], abc_ids=[], music_prefix_ids=tok.encode(chat + PLAN + "\n\n"),
                    music_ids=[1, 2], music_tokens=[1, 2], attempts=1)
    artifacts = SimpleNamespace(metadata={"effective_config": {"options": {"caption": "warm pop"}}})
    new_lyrics = lyrics.replace("Final Hit", "Long Guitar Solo")
    edited = edit.with_lyrics(tok, artifacts, song, new_lyrics)
    assert edited.chat == p.chat_for("warm pop", new_lyrics, False) and edited.condition.lyrics == new_lyrics
    assert tok.decode(edited.music_prefix_ids) == edited.chat + PLAN + "\n\n" and edited.music_ids == [1, 2]
    with pytest.raises(ValueError, match="cannot be replaced"):
        edit.with_lyrics(tok, SimpleNamespace(metadata={"effective_config": {"options": {"caption": "other"}}}),
                         song, new_lyrics)


@pytest.mark.parametrize("stored, state", [(None, "added"), ("X:1\nK:G\nGABc|\n", "replaced")])
def test_scored_prefix_has_the_txt2aud_score_layout(stored, state):
    tok, song = Tokenizer(), _song(stored)
    plan = PLAN.replace("duration: 30", "duration: 60")
    scored, prefix_ids, result = edit.scored_prefix(tok, song, plan, "  " + SCORE + "de\n")
    chat = p.chat_for("warm pop", "", True)
    assert result == state and scored.chat == chat and "use_abc: false" not in scored.chat
    assert scored.plan == plan and scored.abc == SCORE + "\n" and prefix_ids == scored.music_prefix_ids
    assert tok.decode(scored.abc_prompt_ids) == chat + plan + "\n<abc>\n"
    assert tok.decode(scored.abc_ids) == SCORE + "\n</abc>"
    assert tok.decode(prefix_ids) == chat + plan + "\n<abc>\n" + SCORE + "\n</abc>" + "\n\n"
    assert prefix_ids == scored.abc_prompt_ids + scored.abc_ids + tok.encode("\n\n")
    assert scored.music_ids == song.music_ids


def test_scored_prefix_refusals():
    tok, song = Tokenizer(), _song()
    for score in ("CDEF GABc|", "X:1\nK:C\n", "X:1\nK:C\nCDEF"):
        with pytest.raises(ValueError, match="complete bar"):
            edit.scored_prefix(tok, song, PLAN, score)
    with pytest.raises(ValueError, match="does not start"):
        edit.scored_prefix(tok, song.__class__(**{**song.__dict__, "music_prefix_ids": [65]}), PLAN, SCORE)
    unknown = song.__class__(**{**song.__dict__, "chat": "chat", "music_prefix_ids": tok.encode("chat" + PLAN)})
    with pytest.raises(ValueError, match="whether it uses a score"):
        edit.scored_prefix(tok, unknown, PLAN, SCORE)


def test_guided_runner_pulls_toward_the_reference_of_the_next_frame(monkeypatch):
    from core.models.ace_music.vendor.stages import StageRunner
    monkeypatch.setattr(StageRunner, "pick", lambda self, logits, *a, **k: int(torch.argmax(logits)))
    runner = edit.GuidedRunner.__new__(edit.GuidedRunner)
    runner.reference, runner.strength = {3: 7}, 2.5
    logits = torch.zeros(10)
    logits[1] = 2.0
    assert runner.pick(logits, "music", {}, [0, 0, 0], None) == 7
    assert runner.pick(logits, "music", {}, [0, 0], None) == 1 and logits[7] == 0
    runner.strength = 1.5
    assert runner.pick(logits, "music", {}, [0, 0, 0], None) == 1


def test_reference_ids_follow_the_written_frames_or_a_passage():
    song = SongPlan(chat="c", plan="p", metadata={}, condition=None, abc=None, abc_prompt_ids=[], abc_ids=[],
                    music_prefix_ids=[1], music_ids=[1000 + i for i in range(100)] + [7], music_tokens=list(range(100)),
                    attempts=1)
    assert edit.reference_ids(song, 90, 20, None) == {f: 1000 + f for f in range(90, 100)}
    assert edit.reference_ids(song, 120, 10, 0.4) == {120 + i: 1010 + i for i in range(10)}
    assert edit.reference_ids(song, 50, 30, 3.6) == {50 + i: 1090 + i for i in range(10)}
    with pytest.raises(ValueError, match="inside the song"):
        edit.reference_ids(song, 50, 10, 4.0)
    assert edit._reference(song, 90, 20, None, 0.0) == {f: 1000 + f for f in range(90, 100)}
    assert edit._reference(song, 90, 20, None, 8.0, 0.2) == {f: 1000 + f for f in range(90, 95)}
    with pytest.raises(ValueError, match="need a reference strength"):
        edit._reference(song, 50, 10, 0.4, 0.0)
    with pytest.raises(ValueError, match="need a reference strength"):
        edit._reference(song, 50, 10, None, 0.0, 2.0)
    with pytest.raises(ValueError, match="give a reference passage start"):
        edit._reference(song, 100, 20, None, 8.0)
    assert edit._reference_agreement([0] * 120, {}, 1000) is None


@pytest.mark.parametrize("start, end, frames", [(2.0, 4.0, 200), (6.0, 8.04, 201), (0.0, 1.0, 200)])
def test_rearrange_splices_new_tokens_into_the_range(monkeypatch, start, end, frames):
    from core.models.ace_music.vendor.stages import StageResult
    stop, seen = 99_999, {}
    song = SongPlan(chat="c", plan="p", metadata={}, condition="cond", abc=None, abc_prompt_ids=[], abc_ids=[],
                    music_prefix_ids=[1], music_ids=[1000 + i for i in range(frames)] + [stop],
                    music_tokens=list(range(frames)), attempts=1)
    monkeypatch.setattr(edit, "_song", lambda artifacts: song)
    monkeypatch.setattr(edit, "_music_sampling", lambda artifacts: {})

    def sample(*args, kept_ids, limit, min_new, reference, **kwargs):
        seen.update(kept=len(kept_ids), limit=limit, min_new=min_new, reference=sorted(reference))
        runner = type("Runner", (), {"first": 5000, "last": 9000})()
        return StageResult(list(kept_ids) + [5000 + i for i in range(min_new)], "length", min_new, 0.0, 0.0), runner, {}

    monkeypatch.setattr(edit, "_sample_music", sample)
    monkeypatch.setattr(edit, "_render_range", lambda c, a, audio, tokens, fs, fe, *rest, **kwargs: (
        seen.update(tokens=tokens, range=(fs, fe)) or (None, None, {"frames": [fs, fe]}, {}, [])))
    monkeypatch.setattr(edit, "_result", lambda artifacts, new_song, *rest: new_song)
    new = edit.rearrange({"lm_tokenizer": None}, None, None, start, end, 3, "cpu", lambda: False, lambda *a: None,
                         reference_strength=2.0)
    fs, fe = seen["range"]
    assert fs % 2 == 0 and fs <= start * 25 and fe >= min(frames, end * 25) and (fe % 2 == 0 or fe == frames)
    assert (seen["kept"], seen["limit"], seen["min_new"], seen["reference"]) == (fs, fe, fe - fs, list(range(fs, fe)))
    assert new.music_tokens == list(range(fs)) + list(range(fe - fs)) + list(range(fe, frames)) == seen["tokens"]
    assert new.music_ids == song.music_ids[:fs] + [5000 + i for i in range(fe - fs)] + song.music_ids[fe:]
    assert new.music_ids[-1] == stop and len(new.music_ids) == frames + 1 and new.music_prefix_ids == [1]


def _mixin(monkeypatch):
    from core.pipeline_backends.ace_music import AceMusicMixin
    seen = {}
    mixin = AceMusicMixin()
    artifacts = SimpleNamespace(latents=np.zeros((500, 128), np.float32))
    mixin._ace_music_edit = lambda params, ref, cb, run: run("c", artifacts, "audio", 1, "cpu", None, None)
    for name in ("retake", "extend_forward", "rearrange", "rerender_range"):
        monkeypatch.setattr(edit, name, lambda *a, _name=name, **k: seen.update({_name: k}) or
                            type("R", (), {"effective_config": {"edit": {"join_source": "song_end"}}})())
    return mixin, seen


def test_pipeline_passes_the_edit_fields_and_refuses_the_ones_a_mode_ignores(monkeypatch):
    from api.error_handlers import ValidationError
    mixin, seen = _mixin(monkeypatch)
    repaint = dict(mode="repaint", repaint_start=1.0, repaint_end=2.0, ace_music_end_allowance_sec=10.0,
                   ace_music_end_fade_sec=2.0, ace_music_edit_score=f" {SCORE} ", ace_music_reference_strength=3.0,
                   ace_music_reference_start_sec=0.5, ace_music_reference_seconds=2.0,
                   ace_music_rerender_strength=1.0, ace_music_edit_lyrics=" [Outro] ")
    mixin._generate_aud2aud_ace_music(dict(repaint, ace_music_repaint_mode="retake"), "song.flac")
    mixin._generate_aud2aud_ace_music(dict(repaint, ace_music_repaint_mode="rearrange"), "song.flac")
    rerender = dict(repaint, ace_music_repaint_mode="rerender", ace_music_edit_score="",
                    ace_music_reference_strength=0.0, ace_music_reference_start_sec=None,
                    ace_music_reference_seconds=None, ace_music_rerender_strength=0.4, ace_music_edit_lyrics="")
    mixin._generate_aud2aud_ace_music(rerender, "song.flac")
    extend = dict(placement="extend_forward", extend_duration_sec=5.0, ace_music_extend_from_sec=None,
                  ace_music_end_allowance_sec=10.0, ace_music_end_fade_sec=2.0, ace_music_edit_score=SCORE,
                  ace_music_reference_strength=4.0, ace_music_reference_start_sec=1.5)
    mixin._generate_audoutpaint_ace_music(extend, "song.flac")
    for name, strength, start, seconds in (("retake", 3.0, 0.5, 2.0), ("rearrange", 3.0, 0.5, 2.0),
                                           ("extend_forward", 4.0, 1.5, None)):
        assert (seen[name]["score"], seen[name]["reference_strength"], seen[name]["reference_start"],
                seen[name]["reference_seconds"]) == (SCORE, strength, start, seconds)
        assert seen[name]["guide"] is None and seen[name]["lyrics"] == ("[Outro]" if name != "extend_forward" else "")
    with pytest.raises(ValidationError, match="retake and rearrange"):
        mixin._generate_aud2aud_ace_music(dict(rerender, ace_music_reference_seconds=1.0), "song.flac")
    with pytest.raises(ValidationError, match="retake and rearrange"):
        mixin._generate_aud2aud_ace_music(dict(rerender, ace_music_edit_lyrics="[Outro]"), "song.flac")
    assert seen["rerender_range"]["strength"] == 0.4
    guided = dict(ace_music_guide_strength=0.4, ace_music_guide_span=0.3, ace_music_guide_start_sec=2.0)
    mixin._generate_aud2aud_ace_music(dict(rerender, **guided), "song.flac")
    mixin._generate_audoutpaint_ace_music(dict(extend, **guided), "song.flac")
    for name in ("rerender_range", "extend_forward"):
        spec = seen[name]["guide"]
        assert (spec.weight, spec.span, spec.start, spec.other_song, spec.latents.shape) == (0.4, 0.3, 50, False,
                                                                                              (500, 128))
    with pytest.raises(ValueError, match="needs a guide strength above 0"):
        mixin._generate_aud2aud_ace_music(dict(rerender, ace_music_guide_start_sec=2.0), "song.flac")
    with pytest.raises(ValidationError, match="apply to retake, rearrange and extend forward"):
        mixin._generate_audoutpaint_ace_music(dict(extend, placement="extend_backward", ace_music_edit_score="",
                                                   ace_music_reference_strength=0.0,
                                                   ace_music_reference_start_sec=None, **guided), "song.flac")
    with pytest.raises(ValidationError, match="retake and rearrange"):
        mixin._generate_aud2aud_ace_music(dict(repaint, ace_music_repaint_mode="rerender"), "song.flac")
    with pytest.raises(ValidationError, match="retake and rearrange"):
        mixin._generate_aud2aud_ace_music(dict(rerender, ace_music_reference_start_sec=1.0), "song.flac")
    with pytest.raises(ValidationError, match="applies to rerender"):
        mixin._generate_aud2aud_ace_music(dict(repaint, ace_music_repaint_mode="retake",
                                               ace_music_rerender_strength=0.5), "song.flac")
    with pytest.raises(ValidationError, match="apply to retake, rearrange and extend forward"):
        mixin._generate_audoutpaint_ace_music(dict(extend, placement="extend_backward"), "song.flac")


@pytest.mark.parametrize("call", [_aud2aud, _outpaint])
def test_routes_resolve_and_pass_the_score(ace_route, call):  # noqa: F811
    from api.error_handlers import GenerationError, ValidationError
    from api.generation_utils import validate_ace_music_ending
    with pytest.raises(GenerationError):
        asyncio.run(call(ace_route))
    assert ace_route.manager.captured["ace_music_edit_score"] == ""
    with pytest.raises(GenerationError):
        asyncio.run(call(ace_route, ace_music_edit_score=SCORE))
    assert ace_route.manager.captured["ace_music_edit_score"] == SCORE and ace_route.emitted == []
    with pytest.raises(ValidationError, match="must be a string"):
        validate_ace_music_ending(dict(ace_music_end_allowance_sec=10.0, ace_music_end_fade_sec=2.0,
                                       ace_music_edit_score=5))


def test_openapi_and_param_defaults_agree_on_the_edit_score():
    import yaml
    from api.param_defaults import aud2aud_defaults_for_arch, outpaint_audio_defaults_for_arch
    spec = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    schemas = spec["components"]["schemas"]
    assert aud2aud_defaults_for_arch("ace_music")["ace_music_edit_score"] == ""
    assert outpaint_audio_defaults_for_arch("ace_music")["ace_music_edit_score"] == ""
    for name in ("Aud2AudRequest", "OutpaintAudioRequest"):
        prop = schemas[name]["properties"]["ace_music_edit_score"]
        assert prop["nullable"] is True and p.completed_abc_prefix(prop["example"] + "\n")
    overlay = spec["paths"]["/schema/generation-defaults"]["get"]["responses"]["200"]["content"]["application/json"]
    assert "ace_music_edit_score: ''" in yaml.safe_dump(overlay)
