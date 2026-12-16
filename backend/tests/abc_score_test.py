"""ABC score timeline (utils.abc_score): bars, sections, keys, chord symbols, note onsets."""

import pytest

from utils import abc_score

TWO_VOICES = """X:1
T:
M:4/4
L:1/16
Q:1/4=120
V: Vocal clef=treble name="Vocal Melody"
V: Ins clef=treble name="Ins Melody"
K:A
% intro
V: Vocal
"A"z16|
V: Ins
a4e4c'4e4|
% verse
V: Vocal
"A"b6a2a4z2e2|"E/G#"b8a8|
V: Ins
Z2|
% chorus
V: Vocal
K:B
"E"b4b4c'4d'4|"F#"e'16|
V: Ins
K:B
Z2|
"""


def test_two_voice_timeline():
    score = abc_score.parse(TWO_VOICES)
    assert score["tempo_bpm"] == 120 and score["bars"] == 5 and score["duration"] == pytest.approx(10.0)
    assert [(s["name"], s["time"]) for s in score["sections"]] == [("intro", 0.0), ("verse", 2.0), ("chorus", 6.0)]
    assert score["keys"] == [{"time": 0.0, "bar": 0, "key": "A major"}, {"time": 6.0, "bar": 3, "key": "B major"}]
    assert [(c["time"], c["symbol"]) for c in score["chords"]] == [(0.0, "A"), (2.0, "A"), (4.0, "E/G#"),
                                                                 (6.0, "E"), (8.0, "F#")]
    assert score["chords"][-1]["end"] == pytest.approx(10.0)
    assert len(score["notes"]) == 4 + 4 + 2 + 4 + 1 and score["warnings"] == []


def test_pickup_tuplets_groups_inline_fields_and_repeats():
    text = """X:1
M:3/4
L:1/8
Q:1/4=60
K:Dm
"Dm"A2|:"Gm"(3BcB d2 [DFA]2|[K:E]"E7"e6:|"Asus4"[Q:1/4=120]A6|
"""
    score = abc_score.parse(text)
    assert score["keys"][0]["key"] == "D minor" and score["keys"][1] == {"time": 4.0, "bar": 2, "key": "E major"}
    assert [c["time"] for c in score["chords"]] == pytest.approx([0.0, 1.0, 4.0, 7.0])
    assert score["duration"] == pytest.approx(1.0 + 3.0 + 3.0 + 1.5)
    assert len(score["notes"]) == 1 + 5 + 1 + 1
    assert score["warnings"] == ["Repeat signs are not expanded"]


def test_names_and_chords():
    assert abc_score.key_name("F#m") == "F# minor" and abc_score.key_name("Bb") == "A# major"
    assert abc_score.key_name("Ddor") == "D minor" and abc_score.key_name("Gmix") == "G major"
    assert abc_score.key_name("A clef=bass") == "A major" and abc_score.key_name("none") is None
    assert abc_score.chord_tones("F#m7") == {"root": 6, "triad": "F#m", "tones": [1, 4, 6, 9]}
    assert abc_score.chord_tones("E/G#")["tones"] == [4, 8, 11]
    assert abc_score.chord_tones("Bdim")["triad"] == "Bm" and abc_score.chord_tones("Csus4")["triad"] is None
    assert abc_score.chord_tones("Dmaj7")["tones"] == [1, 2, 6, 9] and abc_score.chord_tones("N.C.") is None
    with pytest.raises(ValueError):
        abc_score.parse("X:1\nM:4/4\nabc|")
