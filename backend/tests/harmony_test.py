"""Keys and chords over time (utils.harmony) on synthetic audio, chord naming and spelling, and the API."""
import asyncio
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi import UploadFile

from utils import harmony as h

SR = h.SR


def _tone(midi, seconds, amp):
    t = np.arange(int(seconds * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    env = np.minimum(1, t / 0.01) * np.exp(-t * 0.6)
    return amp * env * sum((0.6 ** k) * np.sin(2 * np.pi * f * (k + 1) * t) for k in range(6))


def _progression(chords, seconds=2.0):
    """Each chord: (bass pitch class, upper MIDI notes) for ``seconds``, over a click every 0.5 s."""
    audio = np.concatenate([_tone(36 + bass, seconds, 0.35) + sum(_tone(m, seconds, 0.15) for m in upper)
                            for bass, upper in chords])
    rng = np.random.default_rng(0)
    for start in np.arange(0, len(audio) / SR, 0.5):
        i = int(start * SR)
        n = min(len(audio) - i, 400)
        audio[i:i + n] += 0.3 * rng.normal(0, 1, n) * np.exp(-np.arange(n) / 60)
    return audio.astype(np.float32)


PROGRESSION = [
    ("C", 0, [60, 64, 67]), ("Am7", 9, [69, 72, 64, 67]), ("Dm7", 2, [62, 65, 69, 72]), ("G7", 7, [59, 62, 65, 67]),
    ("Cmaj7/E", 4, [60, 64, 67, 71]), ("F/G", 7, [65, 69, 72]), ("Bm7(♭5)", 11, [59, 62, 65, 69]),
    ("E7", 4, [56, 59, 62, 64]), ("Am", 9, [57, 60, 64]), ("Caug", 0, [60, 64, 68]), ("Bdim7", 11, [59, 62, 65, 68]),
    ("Gsus4", 7, [60, 62, 67]), ("Eaug/D", 2, [64, 68, 72]), ("G7(9,13)", 7, [59, 64, 65, 69]),
    ("Cmaj7(9)", 0, [62, 64, 67, 71]), ("C", 0, [60, 64, 67]),
]


@pytest.fixture(scope="module")
def analysed():
    return h.analyze(_progression([(bass, upper) for _, bass, upper in PROGRESSION]))


def test_a_synthetic_progression_names_every_chord(analysed):
    assert abs(analysed["tempo_bpm"] - 120) < 2 and analysed["tuning_semitones"] == 0
    for index, (expected, _, _) in enumerate(PROGRESSION):
        middle = 2.0 * index + 1.0
        chord = next(c for c in analysed["chords"] if c["start"] <= middle < c["end"])
        assert chord["label"] == expected, (middle, chord["label"], expected)
    blackadder = next(c for c in analysed["chords"] if c["label"] == "Eaug/D")
    assert blackadder["special"] == "blackadder" and blackadder["reading"] == "D7(9,♯11) no3"
    slash = next(c for c in analysed["chords"] if c["label"] == "F/G")
    assert slash["bass_role"] == "outside" and slash["reading"] == "G7sus4(9)"
    inversion = next(c for c in analysed["chords"] if c["label"] == "Cmaj7/E")
    assert (inversion["base_chord"], inversion["bass_role"], inversion["inversion"]) == ("Cmaj7", "3rd", 1)
    rootless = next(c for c in analysed["chords"] if c["label"] == "G7(9,13)")
    assert [t["degree"] for t in rootless["tensions"]] == ["9", "13"] and all(t["available"] for t in rootless["tensions"])
    assert analysed["keys"][0]["key"] == "C major" and analysed["keys"][0]["scale"][:3] == ["C", "D", "E"]
    # A chord every 2 s at 120 BPM: bars of 4 beats on the chord changes.
    assert analysed["beats_per_bar"] == 4
    assert all(abs(t / 2.0 - round(t / 2.0)) < 0.05 for t in analysed["downbeats"]) and len(analysed["downbeats"]) >= 14


def _classified(tonic, mode, tonic_name, chords, field=None):
    """``chords``: (root, quality) or (root, quality, bass)."""
    from utils import harmony_function as hf
    names = {"C": 0, "D♭": 1, "C♯": 1, "D": 2, "E": 4, "F": 5, "F♯": 6, "G": 7, "A♭": 8, "A": 9, "B♭": 10, "B": 11}
    seq = [hf.Chord(names[c[0]], c[1], h.QUALITY[c[1]].intervals, h.QUALITY[c[1]].suffix, c[0],
                    names[c[2]] if len(c) > 2 else None) for c in chords]
    found = hf.classify_sequence(seq, [(tonic, mode, tonic_name)] * len(seq))
    return [f.get(field) for f in found] if field else [(f["degree"], f["category"], f["label"]) for f in found]


def test_functions_name_borrowed_and_applied_chords():
    # Ⅳmaj7 Ⅲ7 Ⅵm7 Ⅴm7 Ⅰ7: the Ⅴm7 before Ⅰ7 is the related Ⅱ of Ⅴ7/Ⅳ.
    assert _classified(0, "major", "C", [("F", "maj7"), ("E", "dom7"), ("A", "min7"), ("G", "min7"), ("C", "dom7"),
                                         ("F", "maj7")])[1:5] == [
        ("Ⅲ7", "secondary_dominant", "Ⅴ7/Ⅵm"), ("Ⅵm7", "diatonic", "Ⅵm7"), ("Ⅴm7", "related_two", "Ⅱm7/Ⅳ"),
        ("Ⅰ7", "secondary_dominant", "Ⅴ7/Ⅳ")]
    major = _classified(0, "major", "C", [("D", "dom7"), ("G", "dom7"), ("F", "min"), ("A♭", "dom7"), ("G", "dom7"),
                                          ("D♭", "maj"), ("G", "dom7"), ("C♯", "dim7"), ("D", "min")])
    assert major[0] == ("Ⅱ7", "secondary_dominant", "Ⅴ7/Ⅴ")
    assert major[2] == ("Ⅳm", "modal_mixture", "Ⅳm")
    assert major[3] == ("♭Ⅵ7", "tritone_substitute", "subⅤ7/Ⅴ")
    assert major[5] == ("♭Ⅱ", "neapolitan", "N")
    assert major[7] == ("♯Ⅰdim7", "secondary_leading_tone", "Ⅶ°7/Ⅱm")
    # Ⅰ in a minor key: Ⅴ/Ⅳm when it moves to Ⅳm, a borrowed (Picardy) tonic at the end.
    minor = _classified(9, "minor", "A", [("A", "maj"), ("D", "min"), ("E", "dom7"), ("A", "maj")])
    assert minor[0][1:] == ("secondary_dominant", "Ⅴ/Ⅳm") and minor[3][1] == "modal_mixture"
    # A minor key's Ⅴ is major: B7 -> E is Ⅴ7/Ⅴ.
    assert _classified(9, "minor", "A", [("B", "dom7"), ("E", "dom7")])[0][2] == "Ⅴ7/Ⅴ"
    # ♭Ⅱ back to the tonic (rock's i ♭Ⅱ i) is the Phrygian ♭Ⅱ; toward the dominant, through a cadential 6/4 too, it
    # is the Neapolitan.
    phrygian = [("E", "min"), ("F", "maj"), ("E", "min")]
    assert _classified(4, "minor", "E", phrygian)[1][1] == "modal_mixture"
    assert _classified(4, "minor", "E", phrygian, "source")[1] == "parallel Phrygian"
    cadence = [("A", "min"), ("B♭", "maj", "D"), ("A", "min", "E"), ("E", "dom7"), ("A", "min")]
    assert _classified(9, "minor", "A", cadence)[1] == ("♭Ⅱ", "neapolitan", "N")


def test_borrowed_chords_name_the_closest_mode():
    # Ⅰm ♭Ⅱ ♭Ⅲ ♭Ⅱ in a minor key: the ♭Ⅱ moves on to ♭Ⅲ, not to the dominant, so it is Phrygian, not Neapolitan.
    phrygian = _classified(9, "minor", "A", [("A", "min"), ("B♭", "maj"), ("C", "maj"), ("B♭", "maj"), ("A", "min")])
    assert phrygian[1] == ("♭Ⅱ", "modal_mixture", "♭Ⅱ") and phrygian[3][1] == "modal_mixture"
    assert _classified(9, "minor", "A", [("A", "min"), ("B♭", "maj"), ("C", "maj")], "source")[1] == "parallel Phrygian"
    # Ⅰm Ⅱm ♭Ⅲ Ⅱm: the Ⅱm (♮6) is Dorian colour in a minor key.
    assert _classified(9, "minor", "A", [("A", "min"), ("B", "min"), ("C", "maj"), ("B", "min")], "source")[1] == \
        "parallel Dorian"
    assert _classified(0, "major", "C", [("C", "maj"), ("B♭", "maj"), ("F", "maj"), ("C", "maj")], "source")[1] == \
        "parallel Mixolydian"
    assert _classified(0, "major", "C", [("C", "maj"), ("D", "maj"), ("F", "maj")], "source")[1] == "parallel Lydian"
    assert _classified(0, "major", "C", [("F", "min"), ("C", "maj")], "source")[0] == "parallel minor"
    assert _classified(0, "major", "C", [("F", "min"), ("C", "maj")], "moll_dur")[0] is True


def test_modes_read_their_own_degrees():
    # In a mode its characteristic chord is diatonic; a major or minor key's chord is borrowed.
    assert _classified(4, "phrygian", "E", [("E", "min"), ("F", "maj"), ("E", "min")])[1] == ("♭Ⅱ", "diatonic", "♭Ⅱ")
    assert _classified(4, "phrygian", "E", [("B", "maj"), ("E", "min")], "source")[0] == "parallel minor"
    assert _classified(9, "dorian", "A", [("D", "maj")])[0][:2] == ("Ⅳ", "diatonic")
    assert _classified(7, "mixolydian", "G", [("F", "maj")])[0][:2] == ("♭Ⅶ", "diatonic")
    assert _classified(5, "lydian", "F", [("G", "maj")])[0][:2] == ("Ⅱ", "diatonic")
    # A segment reads as a mode when its characteristic tone outweighs the tone it replaces.
    e_minor = 12 + 4
    chroma = np.zeros((4, 12))
    chroma[:, [4, 7, 11, 9, 0]] = 1.0
    chroma[:, 5], chroma[:, 6] = 0.8, 0.2  # F over F♯: ♭2 over 2
    assert h.segment_mode(chroma, e_minor) == "phrygian"
    chroma[:, 5], chroma[:, 6] = 0.2, 0.8
    assert h.segment_mode(chroma, e_minor) == "minor"
    phrygian = h.modal_key(e_minor, "phrygian")
    assert h.key_name(phrygian) == "E Phrygian" and h.is_minor(phrygian)
    assert [h.note_name(*h.scale_spelling(phrygian)[pc]) for pc in h.key_scale(phrygian)[2]] == [
        "E", "F", "G", "A", "B", "C", "D"]


def test_a_pivot_chord_gets_both_keys():
    d_major, a_major, c_minor, a_minor = 2, 9, 12, 12 + 9

    def run(chords, keys):
        runs, read, out, beat = [], [], [], 0
        for (root, quality, bass, beats), key in zip(chords, keys):
            c = h._with_bass(root, h.QUALITY[quality], bass)
            runs.append([len(runs), beat, beat + beats])
            read.append((c, key, ()))
            out.append({"label": h._label(c, [], key, None)["label"]})
            beat += beats
        per_beat = np.concatenate([[key] * beats for (_, _, _, beats), key in zip(chords, keys)])
        h._pivots(out, read, runs, per_beat)
        return out

    common = run([(2, "maj", 2, 4), (11, "min7", 11, 4), (4, "maj", 4, 4), (9, "maj", 9, 4)],
                 [d_major, d_major, a_major, a_major])
    assert (common[1]["pivot"]["from"]["functional_label"], common[1]["pivot"]["to"]["functional_label"]) == (
        "Ⅵm7", "Ⅱm7")
    # Am (both keys) F (C only) D7 (G only): F after Am means Am was not the turning point.
    c_major, g_major = 0, 7
    broken = run([(9, "min", 9, 4), (5, "maj", 5, 4), (2, "dom7", 2, 4), (7, "maj", 7, 4)],
                 [c_major, c_major, g_major, g_major])
    assert all("pivot" not in chord for chord in broken)
    # A diminished 7th is the leading-tone chord of both keys, spelled for each: B°7 in C minor, G♯°7 (over the same
    # B) in A minor.
    enharmonic = run([(0, "min", 0, 4), (11, "dim7", 11, 4), (9, "min", 9, 8)], [c_minor, c_minor, a_minor])
    sides = enharmonic[1]["pivot"]
    assert (sides["from"]["label"], sides["to"]["label"]) == ("Bdim7", "G♯dim7/B")
    assert (sides["from"]["degree"], sides["to"]["degree"]) == ("Ⅶdim7", "Ⅶdim7")


def test_readings_name_a_pitch_set_on_a_root():
    assert h.reading([0, 2, 6, 10], "D", 0) == "D7(9,♯11) no3"
    assert h.reading([0, 2, 6, 9], "C", 0) == "C6(9,♯11) no3"
    assert h.reading([0, 3, 6, 10, 5], "B", 0) == "Bm7(♭5,11)"
    assert h.reading([0, 4, 6, 10], "C", 0) == "C7(♭5)"
    assert h.reading([0, 4, 7, 9, 2], "C", 0) == "C6(9)"
    assert h.reading([0, 5, 10], "D", 0) == "D7sus4"


def test_roots_are_spelled_from_the_key_and_the_next_chord():
    c_major, e_flat_major, a_minor = 0, 3, 12 + 9
    g_major, d_minor = 7, 12 + 2
    assert h.note_name(*h.spell_root(8, c_major)) == "A♭"  # borrowed bVI
    assert h.note_name(*h.spell_root(8, e_flat_major)) == "A♭"
    assert h.note_name(*h.spell_root(8, a_minor)) == "G♯"  # raised VII
    assert h.note_name(*h.spell_root(10, g_major)) == "B♭"  # bIII in a sharp key
    assert h.note_name(*h.spell_root(3, g_major)) == "E♭"  # bVI
    assert h.note_name(*h.spell_root(1, d_minor)) == "C♯"  # leading tone of a flat-side minor key
    assert h.note_name(*h.spell_root(6, c_major)) == "F♯"  # #IV
    em_over_g = h.Candidate(4, h.QUALITY["min"], 7, "3rd")
    assert h.describe(em_over_g, np.eye(12)[[4, 7, 11]].sum(0), c_major, None)["label"] == "Em/G"
    a7 = h.Candidate(9, h.QUALITY["dom7"], 9, "root")
    assert h.roman(9, h.QUALITY["dom7"], c_major, 2) == "V7/ii" and h.roman(9, a7.quality, a_minor, 2) == "V7/iv"
    assert h.tension_name(3, h.QUALITY["sus4"]) == "♭3" and h.tension_name(3, h.QUALITY["dom7"]) == "♯9"
    dim7 = h.Candidate(1, h.QUALITY["dim7"], 1, "root")
    assert h._label(dim7, [], c_major, next_root=2)["label"] == "C♯dim7"  # leading tone to Dm
    dominant = h.Candidate(1, h.QUALITY["dom7"], 1, "root")
    assert h._label(dominant, [], 12 + 8, next_root=6)["label"] == "C♯7"  # V7 of F♯ in G♯ minor
    assert h._label(dominant, [], 12 + 5, next_root=6)["label"] == "D♭7"  # V7 of G♭ (bII) in F minor


@pytest.mark.parametrize("root, quality, key, next_root, expected", [
    (7, "dom7", 0, 0, ["9", "13"]),  # V7 in C major: Mixolydian
    (4, "dom7", 21, 9, ["♭9", "♭13"]),  # V7 in A minor: harmonic minor's fifth mode
    (2, "min7", 0, 7, ["9", "11", "13"]),  # ii7: Dorian
    (5, "maj7", 0, 7, ["9", "♯11", "13"]),  # IVmaj7: Lydian
    (0, "maj7", 0, 5, ["9", "13"]),  # Imaj7: Ionian, 11 avoided
])
def test_available_tensions_follow_the_chord_scale(root, quality, key, next_root, expected):
    q = h.QUALITY[quality]
    scale, _ = h.chord_scale(root, q, key, next_root)
    assert [h.tension_name(i, q) for i in h.available_tensions(q, scale)] == expected


def test_the_api_analyses_an_upload_once_and_serves_it_by_digest(tmp_path, monkeypatch):
    from api import media_analysis_routes as routes
    from api.error_handlers import NotFoundError, ValidationError
    monkeypatch.setattr(routes.settings, "cache_dir", str(tmp_path))
    audio = _progression([(0, [60, 64, 67]), (7, [59, 62, 67])], seconds=2.0)
    buffer = io.BytesIO()
    sf.write(buffer, audio, SR, format="WAV")
    data = buffer.getvalue()
    calls = []
    real = h.analyze
    monkeypatch.setattr(h, "analyze", lambda mono: calls.append(len(mono)) or real(mono))
    first = asyncio.run(routes.analyze_audio_harmony(UploadFile(file=io.BytesIO(data), filename="clip.wav")))
    again = asyncio.run(routes.analyze_audio_harmony(UploadFile(file=io.BytesIO(data), filename="clip.wav")))
    import hashlib
    digest = hashlib.sha256(data).hexdigest()
    cached = asyncio.run(routes.get_cached_audio_harmony(digest))
    assert first == again == cached and len(calls) == 1 and [c["label"] for c in first["chords"]][:2] == ["C", "G"]
    assert not [p for p in (tmp_path / "media_analysis" / digest).iterdir() if p.name.startswith("upload")]
    with pytest.raises(NotFoundError):
        asyncio.run(routes.get_cached_audio_harmony("0" * 64))
    with pytest.raises(ValidationError):
        asyncio.run(routes.get_cached_audio_harmony("not-a-digest"))
    with pytest.raises(ValidationError):
        asyncio.run(routes.analyze_audio_harmony(UploadFile(file=io.BytesIO(b""), filename="empty.wav")))
    for name in ("garbage.wav", "x.a:b", "x.w*v"):
        with pytest.raises(ValidationError):
            asyncio.run(routes.analyze_audio_harmony(UploadFile(file=io.BytesIO(bytes(range(256)) * 20), filename=name)))
    uploads = tmp_path / "media_analysis" / "uploads"
    assert not list(uploads.iterdir()) and not routes._pins
    assert sorted(p.name for p in (tmp_path / "media_analysis").iterdir()) == sorted([digest, "uploads"])


@pytest.mark.parametrize("seconds", [1 / SR, 0.05, 1.0, 1.9])
def test_short_clips_and_silence_analyse_without_errors(seconds):
    t = np.arange(max(1, int(seconds * SR))) / SR
    result = h.analyze((0.3 * np.sin(2 * np.pi * 261.63 * t)).astype(np.float32))
    assert result["chords"] and result["duration"] == round(len(t) / SR, 3)
    silent = h.analyze(np.zeros(SR * 3, np.float32))
    assert silent["tuning_semitones"] is None and silent["beats"] == [] and silent["tempo_bpm"] is None
    assert [c["label"] for c in silent["chords"]] == ["N"]


def test_tuning_is_reported_without_a_bias():
    t = np.arange(SR * 3) / SR
    for cents, expected in ((0, 0.0), (20, 0.2), (-20, -0.2)):
        tone = sum(0.2 * np.sin(2 * np.pi * 440 * 2 ** ((k + cents / 100) / 12) * t) for k in (0, 4, 7))
        assert h.analyze(tone.astype(np.float32))["tuning_semitones"] == expected
