"""Edit regions per audio edit and their placement through a lineage (utils.audio_edit_history)."""

from datetime import datetime
from types import SimpleNamespace

import pytest

from utils.audio_edit_history import carry, edit_history, edit_step


def _record(id, generation_type, duration, params=None, source=None, digest=None):
    return SimpleNamespace(id=id, generation_type=generation_type, image_hash=digest or f"h{id}",
                           source_image_hash=source, created_at=datetime(2026, 12, 16),
                           parameters=dict(params or {}, duration=duration))


def _ace(edit, redo=16):
    return {"ace_music_effective_config": {"edit": edit, "redo": redo}}


def _history(*records):
    by_hash = {r.image_hash: r for r in records}
    return edit_history(records[-1], lambda digest, before: by_hash.get(digest) if digest in by_hash
                        and by_hash[digest].id < before else None)


def test_ace_music_steps():
    step = edit_step("repaint", _ace({"mode": "rerender", "frames": [500, 750]}), 60.0, 60.0)
    assert step.regions == ((20.0, 30.0, "rerendered"),) and step.kept == ((0.0, 60.0, 0.0),)
    step = edit_step("repaint", _ace({"mode": "retake", "frames": [750, 1483]}), 59.32, 60.0)
    assert step.regions == ((30.0, 59.32, "regenerated"),) and step.kept == ((0.0, 30.0, 0.0),)
    step = edit_step("outpaint_aud", _ace({"mode": "extend_backward", "intro_frames": 188, "lead_in_frames": 14,
                                           "transition_sec": 2.0}), 68.0, 60.48)
    assert step.regions == ((0.0, 8.08, "regenerated"), (8.08, 10.08, "rerendered"))
    assert step.kept == (pytest.approx((0.56, 60.48, 8.08)),)
    legacy = edit_step("outpaint_aud", _ace({"mode": "extend_backward", "intro_frames": 200, "transition_sec": 2.0}),
                       68.0, 60.0)
    assert legacy.regions[0] == (0.0, 8.0, "regenerated") and legacy.kept == ((0.0, 60.0, 8.0),)


def test_ace_music_inputs():
    rerender = edit_step("repaint", _ace({"mode": "rerender", "frames": [500, 750], "dit_frames": [244, 1006]}),
                         60.0, 60.0)
    assert rerender.inputs == ((9.76, 20.0, "held", None), (30.0, 40.24, "held", None),
                               (20.0, 20.64, "blend", "to_new"), (29.36, 30.0, "blend", "to_old"))
    start = edit_step("repaint", _ace({"mode": "rerender", "frames": [0, 100], "dit_frames": [0, 356]}), 60.0, 60.0)
    assert [item[2:] for item in start.inputs] == [("held", None), ("blend", "to_old")]
    retake = edit_step("repaint", _ace({"mode": "retake", "frames": [750, 1483], "crossfade_samples": 4800}),
                       59.32, 60.0)
    assert retake.inputs == ((0.0, 30.0, "read", None), (19.76, 30.0, "held", None),
                             (pytest.approx(29.9), 30.0, "blend", "to_new"))
    mixed = edit_step("repaint", _ace({"mode": "retake", "frames": [750, 1483], "crossfade_samples": 491520}),
                      59.32, 60.0)
    assert mixed.inputs[2] == (30.0, pytest.approx(40.24), "blend", "to_new")
    intro = edit_step("outpaint_aud", _ace({"mode": "extend_backward", "intro_frames": 292, "lead_in_frames": 2,
                                            "transition_sec": 2.0, "score_sec": 4.0}), 71.68, 59.96)
    assert intro.inputs == ((13.12, 13.76, "blend", "to_old"), (13.76, 24.0, "held", None),
                            (11.76, 15.76, "scored", None))


def test_other_architectures_and_unknown_records():
    repaint = edit_step("aud2aud", {"mode": "repaint", "repaint_start": 5.01, "repaint_end": 9.0,
                                    "repaint_effective_start_sec": 5.0, "repaint_effective_end_sec": 9.0}, 30.0, 30.0)
    assert repaint.regions == ((5.0, 9.0, "regenerated"),) and repaint.exact
    assert repaint.inputs == ((0.0, 5.0, "held", None), (9.0, 30.0, "held", None))
    requested = edit_step("aud2aud", {"mode": "repaint", "repaint_start": 25.0, "repaint_end": 40.0}, 30.0, 30.0)
    assert requested.regions == ((25.0, 30.0, "regenerated"),) and not requested.exact
    cover = edit_step("aud2aud", {"mode": "cover", "cover_strength": 0.6}, 30.0, 30.0)
    assert cover.regions == ((0.0, 30.0, "regenerated"),) and cover.kept == ()
    saved = {"total_duration": 60.0, "input_offset_sec": 10.0, "input_trim_start_sec": 2.0, "input_trim_end_sec": 3.0}
    outpaint = edit_step("outpaint_aud", saved, 60.0, 30.0)
    assert outpaint.regions == ((0.0, 10.0, "regenerated"), (35.0, 60.0, "regenerated")) and not outpaint.exact
    assert outpaint.kept == ((2.0, 27.0, 10.0),) and outpaint.inputs == ((10.0, 35.0, "held", None),)
    effective = edit_step("outpaint_aud", dict(saved, outpaint_effective_offset_sec=10.04,
                                               outpaint_effective_duration_sec=24.96), 60.0, 30.0)
    assert effective.exact and effective.kept == ((2.0, pytest.approx(26.96), 10.04),)
    assert edit_step("outpaint_aud", saved, 60.0, None).kept is None
    whole = edit_step("outpaint_aud", {"total_duration": 60.0, "input_offset_sec": 0.0, "input_trim_start_sec": 0.0,
                                       "input_trim_end_sec": 0.0}, 60.0, 30.0)
    assert whole.regions == ((30.0, 60.0, "regenerated"),) and whole.kept == ((0.0, 30.0, 0.0),)
    regenerate = edit_step("aud2aud", {"mode": "repaint", "music3_repaint_mode": "regenerate",
                                       "repaint_start": 12.0, "repaint_end": 30.0}, 31.0, 30.0)
    assert regenerate.regions == ((12.0, 31.0, "regenerated"),) and not regenerate.exact
    assert regenerate.inputs == ((0.0, 12.0, "read", None),)
    extend = edit_step("outpaint_aud", {"placement": "extend_forward", "extend_duration_sec": 20.0}, 50.0, 30.0)
    assert extend.regions == ((30.0, 50.0, "regenerated"),) and extend.kept == ((0.0, 30.0, 0.0),)
    assert extend.inputs == ((0.0, 30.0, "read", None),)
    assert edit_step("outpaint_aud", {"placement": "extend_forward"}, 50.0, None).kept is None
    unknown = edit_step("aud2aud", {"cover_strength": 0.6}, 12.0, 12.0)
    assert unknown.regions == () and unknown.kept is None and not unknown.exact
    assert edit_step("txt2aud", {}, 12.0, None) is None


def test_carry_drops_and_shifts_spans():
    assert carry([(10.0, 30.0, "r")], ((0.0, 20.0, 0.0),)) == [(10.0, 20.0, "r")]
    assert carry([(10.0, 30.0, "r")], ((15.0, 60.0, 8.0),)) == [(8.0, 23.0, "r")]
    assert carry([(0.0, 5.0, "r")], ((5.0, 60.0, 0.0),)) == []


def test_a_lineage_places_ancestor_edits_on_the_current_song():
    song = _record(1, "txt2aud", 60.0)
    intro = _record(2, "outpaint_aud", 68.0, _ace({"mode": "extend_backward", "intro_frames": 200,
                                                     "lead_in_frames": 2, "transition_sec": 2.0}), source="h1")
    rerender = _record(3, "repaint", 68.0, _ace({"mode": "rerender", "frames": [1000, 1250]}), source="h2")
    retake = _record(4, "repaint", 50.0, _ace({"mode": "retake", "frames": [1100, 1250]}), source="h3")
    history = _history(song, intro, rerender, retake)
    assert history["complete"] and history["origin"] == {"image_id": 1, "generation_type": "txt2aud"}
    edits = {e["image_id"]: e for e in history["edits"]}
    assert [e["image_id"] for e in history["edits"]] == [4, 3, 2]
    assert edits[4]["regions"] == [{"start": 44.0, "end": 50.0, "role": "regenerated"}]
    assert edits[3]["regions"] == [{"start": 40.0, "end": 44.0, "role": "rerendered"}]
    assert edits[2]["regions"] == [{"start": 0.0, "end": 8.08, "role": "regenerated"},
                                   {"start": 8.08, "end": 10.08, "role": "rerendered"}]
    held = [i for i in edits[2]["inputs"] if i["kind"] == "held"]
    assert held == [{"start": 10.08, "end": 20.32, "kind": "held", "direction": None}]
    retake_inputs = {i["kind"]: (i["start"], i["end"]) for i in edits[4]["inputs"]}
    assert retake_inputs["read"] == (0.0, 44.0) and retake_inputs["held"] == (33.76, 44.0)


def test_unknown_mappings_missing_parents_and_cycles():
    song = _record(1, "txt2aud", 30.0)
    old = _record(2, "aud2aud", 30.0, {"cover_strength": 0.6}, source="h1")
    edit = _record(3, "aud2aud", 30.0, {"mode": "repaint", "repaint_start": 1.0, "repaint_end": 2.0}, source="h2")
    newest = _record(4, "repaint", 30.0, _ace({"mode": "rerender", "frames": [0, 25]}), source="h3")
    history = _history(song, old, edit, newest)
    assert [e["placed"] for e in history["edits"]] == [True, True, True]
    child = _record(5, "aud2aud", 30.0, {"mode": "repaint", "repaint_start": 3.0, "repaint_end": 4.0}, source="h2")
    above_unknown = _record(6, "aud2aud", 30.0, {"cover_strength": 0.2}, source="h5")
    history = _history(song, old, edit, child, above_unknown)
    assert [e["image_id"] for e in history["edits"]] == [6, 5, 2]
    assert [e["placed"] for e in history["edits"]] == [True, False, False]
    orphan = _record(7, "repaint", 30.0, _ace({"mode": "rerender", "frames": [0, 25]}), source="missing")
    assert not _history(orphan)["complete"] and _history(orphan)["origin"] is None
    loop = _record(8, "repaint", 30.0, _ace({"mode": "rerender", "frames": [0, 25]}), source="h8", digest="h8")
    assert len(edit_history(loop, lambda digest, before: loop)["edits"]) == 1


def test_recorded_spans_and_the_depth_limit():
    from utils.audio_edit_history import MAX_LINEAGE_DEPTH
    song = _record(1, "txt2aud", 60.0)
    regenerate = _record(2, "aud2aud", 60.0, {"mode": "repaint", "music3_repaint_mode": "regenerate",
                                               "repaint_start": 30.0, "repaint_end": 60.0}, source="h1")
    retake = _record(3, "repaint", 60.0, _ace({"mode": "retake", "frames": [500, 1500]}), source="h2")
    entry = _history(song, regenerate, retake)["edits"][1]
    assert entry["regions"] == [] and entry["recorded"] and entry["placed"] and not entry["exact"]
    chain = [song] + [_record(i + 2, "repaint", 60.0, _ace({"mode": "rerender", "frames": [0, 25]}),
                              source=f"h{i + 1}") for i in range(MAX_LINEAGE_DEPTH)]
    history = _history(*chain)
    assert len(history["edits"]) == MAX_LINEAGE_DEPTH and history["complete"]
    assert history["origin"] == {"image_id": 1, "generation_type": "txt2aud"}
