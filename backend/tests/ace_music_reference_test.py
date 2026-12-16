"""Reference phrases for ACE Music edits: bar editing (utils.abc_edit), single-line pitch tracking
(utils.pitch_track) and writing a phrase into a song's score (utils.ace_music_reference)."""
from fractions import Fraction

import numpy as np
import pytest

from utils import abc_edit, abc_score, ace_music_reference as ref, pitch_track

TARGET = """X:1
M:4/4
L:1/16
Q:1/4=120
V: Vocal
V: Ins
K:D
% verse
V: Vocal
"D"d4f4a4f4|"G"g4b4d'4b4|"A"a8e8|"D"d16|
V: Ins
Z4|
% chorus
V: Vocal
"G"b4a4g4f4|"A"e4f4g4a4|"Bm"f8d8|"A"e16|
V: Ins
Z4|
"""
SOURCE = """X:1
M:4/4
L:1/8
Q:1/4=100
V: Vocal
V: Ins
K:Fm
% head
V: Vocal
"Fm7"z8|"Bb7"z8|
V: Ins
c2=B2c2e2|f4=e4|
"""


def test_split_and_render_keep_the_timeline():
    score = abc_edit.split(TARGET)
    assert score.bars == 8 and list(score.voices) == ["Vocal", "Ins"] and score.voices["Ins"] == ["Z"] * 8
    assert score.sections == {0: "verse", 4: "chorus"}
    a, b = abc_score.parse(TARGET), abc_score.parse(abc_edit.render(score))
    assert all(a[k] == b[k] for k in ("bars", "bar_starts", "duration", "keys", "chords", "notes"))


def test_transpose_reduce_and_notes_to_bars():
    assert abc_edit.signature("Gb") == {letter: -1 for letter in "BEADGC"} and abc_edit.signature("Fm")["D"] == -1
    assert abc_edit.transpose(['"Fm7"c2=B2c2e2'], 6, "Fm", "D") == ['"Bm7"f2=f2^f2a2']
    bars = abc_edit.split(TARGET).voices["Vocal"][:2]
    assert abc_edit.reduce(bars, "melody", "D", Fraction(1), Fraction(1, 16)) == ["d4f4a4f4", "g4b4d'4b4"]
    assert abc_edit.reduce(['"A"a8e8'], "skeleton", "D", Fraction(1), Fraction(1, 16)) == ["a4a4e4e4"]
    assert abc_edit.reduce(['"A"a8e8'], "chords", "D", Fraction(1), Fraction(1, 16)) == ['"A"z8z8']
    notes = [(Fraction(0), Fraction(12), 74), (Fraction(12), Fraction(8), 76)]
    assert abc_edit.notes_to_bars(notes, "D", Fraction(1), Fraction(1, 16)) == ["d12e4-", "e4z12"]


def test_rescale_and_transpose_touch_only_notes():
    assert abc_edit.rescale(['"F#m"!f!c2[K:Fm][CEG]2 z'], Fraction(1, 8), Fraction(1, 16)) == ['"F#m"!f!c4[K:Fm][CEG]4 z2']
    assert abc_edit.rescale(["c2[L:1/16]c2"], Fraction(1, 8), Fraction(1, 16)) == ["c4c2"]
    assert abc_edit.transpose(['"^Bridge""N.C."c2"G/B"'], 2, "C", "D") == ['"^Bridge""N.C."d2"A/C#"']
    # A key change inside the phrase moves with it and changes how the following notes read.
    moved = abc_edit.transpose(["c2[K:A]c2"], 2, "C", "D")
    assert moved == ["d2[K:B]d2"] and [e[3] for e in abc_edit.events(moved[0], "D")] == [74, 75]
    assert abc_edit.transpose(["[K:Am]c2"], 0, "C", "C") == ["[K:C]c2"]
    assert abc_edit.signature("Ddor") == {} and abc_edit.shifted_key("Ddor", 2) == "Edor"
    assert ref.key_shift("Ddor", "C") == 0 and ref.key_shift("Em", "C") == 5
    score = abc_edit.split("X:1\nK:C\nV: A\nCDEF|\nw: la la la la\nGABc|\n")
    assert score.voices["A"] == ["CDEF", "GABc"] and score.lyric_lines == 1


def _sung(melody, rate=48000):
    parts = []
    for midi, seconds in melody:
        t = np.arange(int(seconds * rate)) / rate
        f = 440 * 2 ** ((midi - 69) / 12)
        phase = 2 * np.pi * f * (t - 0.02 * np.cos(2 * np.pi * 5 * t) / (2 * np.pi * 5))
        envelope = np.minimum(1, t / 0.01) * np.minimum(1, (seconds - t) / 0.02)
        parts.append(0.3 * envelope * sum(0.5 ** k * np.sin((k + 1) * phase) for k in range(4)))
    return np.concatenate([np.zeros(rate // 4)] + parts + [np.zeros(rate // 4)]).astype(np.float32)


MELODY = [(67, .5), (71, .5), (74, .5), (72, .25), (71, .25), (69, 1.), (67, .5), (66, .5), (67, 1.)]


def test_pitch_track_finds_each_note_of_a_sung_line():
    found = pitch_track.notes(_sung(MELODY), 48000)
    assert [n[2] for n in found] == [m for m, _ in MELODY]
    onsets = np.cumsum([0.25] + [s for _, s in MELODY[:-1]])
    assert np.max(np.abs(np.array([n[0] for n in found]) - onsets)) < 0.04
    assert pitch_track.notes(np.zeros(48000, np.float32), 48000) == []
    hiss = np.random.default_rng(0).normal(0, 1e-4, 48000).astype(np.float32)
    assert pitch_track.notes(hiss, 48000) == []


def test_a_score_phrase_replaces_bars_in_the_target_key_and_register():
    result = ref.build(TARGET, None, 4.1, mode="replace", level="melody", source_text=SOURCE, source_start_sec=0,
                       source_end_sec=4.8)
    assert (result["bar"], result["reference_bars"], result["edit_start_sec"], result["edit_end_sec"]) == (2, 2, 4.0, 8.0)
    assert result["transposition_semitones"] == 6 and result["source"]["key"] == "Fm"
    score = abc_edit.split(result["score"])
    assert score.bars == 8 and score.sections[2] == "reference" and score.sections[4] == "chorus"
    assert score.voices["Ins"][2:4] == ["f4=f4^f4a4", "b8^a8"]
    assert score.voices["Vocal"][4:] == abc_edit.split(TARGET).voices["Vocal"][4:]
    with pytest.raises(ValueError, match="metre"):
        ref.build(TARGET, None, 4.0, mode="replace", level="melody", source_text=SOURCE.replace("M:4/4", "M:3/4"))
    with pytest.raises(ValueError, match="Unreadable key"):
        ref.build(TARGET, None, 4.0, mode="replace", level="melody", source_text=SOURCE.replace("K:Fm", "K:none"))
    kept = ref.build(TARGET, None, 4.0, mode="replace", level="melody", transpose=False,
                     source_text=SOURCE.replace("K:Fm", "K:none"))
    assert kept["source"]["key"] == "none" and kept["transposition_semitones"] == 0


def test_replace_keeps_the_timeline_and_restores_what_the_phrase_changed():
    target = TARGET.replace("% chorus\nV: Vocal\n", "% chorus\nV: Vocal\nQ:1/4=140\n")
    source = SOURCE.replace("f4=e4|", "[K:Bbm]f4=e4|")
    result = ref.build(target, None, 4.1, mode="replace", level="melody", source_text=source)
    assert abc_score.parse(result["score"])["bar_starts"] == abc_score.parse(target)["bar_starts"]
    score = abc_edit.split(result["score"])
    assert score.voices["Ins"][3].startswith("[K:Em]") and score.voices["Ins"][4] == "[K:D]Z"
    assert score.voices["Vocal"][4].startswith("[Q:1/4=140]") and "[K:" not in score.voices["Vocal"][4]
    with pytest.raises(ValueError, match="metre or tempo"):
        ref.build(target, None, 6.0, mode="replace", level="melody", source_text=source)


@pytest.mark.parametrize("mode, at_sec, bar", [("insert", 16.0, 8), ("replace", 12.0, 6)])
def test_a_target_voice_that_ends_early_gets_the_phrase_at_the_same_bar(mode, at_sec, bar):
    short = TARGET[:TARGET.rindex("V: Ins")]
    result = ref.build(short, None, at_sec, mode=mode, level="melody", source_text=SOURCE)
    voices = abc_edit.split(result["score"]).voices
    assert result["bar"] == bar and voices["Ins"][:bar] == ["Z"] * bar
    assert voices["Ins"][bar:bar + 2] == ["f4=f4^f4a4", "b8^a8"]
    assert abc_edit.reduce(["C2[K:A]c2", "c4"], "skeleton", "C", Fraction(1, 4), Fraction(1, 16)) == ["C4[K:A]", "c4"]


def test_voices_of_different_lengths_are_padded():
    uneven = SOURCE.replace('"Fm7"z8|"Bb7"z8|', '"Fm7"z8|')
    result = ref.build(TARGET, None, 0.0, mode="replace", level="melody", source_text=uneven, source_end_sec=4.0)
    assert result["reference_bars"] == 2
    assert abc_edit.split(result["score"]).voices["Vocal"][:2] == ["z16", "z16"]
    assert abc_score.parse(result["score"])["bar_starts"] == abc_score.parse(TARGET)["bar_starts"]


def test_recorded_notes_are_inserted_on_the_target_grid():
    notes = pitch_track.notes(_sung(MELODY), 48000)
    result = ref.build(TARGET, None, 16.0, mode="insert", level="melody", notes=notes, notes_bpm=120)
    assert result["bar"] == 8 and result["reference_bars"] == 3 and result["edit_end_sec"] is None
    assert result["source"]["key"] == "G" and result["transposition_semitones"] == -5 and result["melody_voice"] == "Vocal"
    line = abc_edit.split(result["score"]).voices["Vocal"][8:]
    assert line == ["d4f4a4g2f2", "e8d4c4", "d8z8"]
    skeleton = ref.build(TARGET, None, 16.0, mode="insert", level="skeleton", notes=notes, notes_bpm=120)
    assert abc_edit.split(skeleton["score"]).voices["Vocal"][8:] == ["d4f4a4g4", "e4e4d4c4", "d4d4z4z4"]
    with pytest.raises(ValueError, match="no chords"):
        ref.build(TARGET, None, 16.0, mode="insert", level="chords", notes=notes)
    bass = TARGET.replace("Z4|\n% chorus", "D,16|A,,16|D,16|A,,16|\n% chorus")
    replaced = ref.build(bass, None, 2.0, mode="replace", level="melody", notes=notes, notes_bpm=120)
    assert abc_edit.split(replaced["score"]).voices["Ins"][1:4] == ["A,,16", "D,16", "A,,16"]
