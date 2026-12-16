"""CPU contracts of ``ace_music_edit_score``: the scored music prefix, pipeline refusals and API plumbing."""

import asyncio
from pathlib import Path

import pytest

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


def _mixin(monkeypatch):
    from core.pipeline_backends.ace_music import AceMusicMixin
    seen = {}
    mixin = AceMusicMixin()
    mixin._ace_music_edit = lambda params, ref, cb, run: run("c", "a", "audio", 1, "cpu", None, None)
    for name in ("retake", "extend_forward"):
        monkeypatch.setattr(edit, name, lambda *a, _name=name, **k: seen.update({_name: k["score"]}) or
                            type("R", (), {"effective_config": {"edit": {"join_source": "song_end"}}})())
    return mixin, seen


def test_pipeline_passes_the_score_and_refuses_rerender_and_intro(monkeypatch):
    from api.error_handlers import ValidationError
    mixin, seen = _mixin(monkeypatch)
    repaint = dict(mode="repaint", repaint_start=1.0, repaint_end=2.0, ace_music_end_allowance_sec=10.0,
                   ace_music_end_fade_sec=2.0, ace_music_edit_score=f" {SCORE} ")
    mixin._generate_aud2aud_ace_music(dict(repaint, ace_music_repaint_mode="retake"), "song.flac")
    extend = dict(placement="extend_forward", extend_duration_sec=5.0, ace_music_extend_from_sec=None,
                  ace_music_end_allowance_sec=10.0, ace_music_end_fade_sec=2.0, ace_music_edit_score=SCORE)
    mixin._generate_audoutpaint_ace_music(extend, "song.flac")
    assert seen == {"retake": SCORE, "extend_forward": SCORE}
    with pytest.raises(ValidationError, match="retake and extend forward"):
        mixin._generate_aud2aud_ace_music(dict(repaint, ace_music_repaint_mode="rerender"), "song.flac")
    with pytest.raises(ValidationError, match="retake and extend forward"):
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
