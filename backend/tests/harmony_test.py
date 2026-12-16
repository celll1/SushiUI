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
