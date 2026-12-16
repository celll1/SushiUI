"""Song report (utils.audio_report) on synthetic music: keys, chords, a modulation, seams, noise, start and end."""

import numpy as np
import soundfile as sf

from utils import audio_report as ar

RATE = 48000
CHORDS = {"C": (48, 60, 64, 67), "F": (41, 53, 57, 60), "G": (43, 55, 59, 62), "Am": (45, 57, 60, 64),
          "Dm": (38, 50, 53, 57), "E": (40, 52, 56, 59)}


def _tone(notes, seconds, transpose=0):
    t = np.arange(int(seconds * RATE)) / RATE
    out = np.zeros_like(t)
    for midi in notes:
        f = 440.0 * 2 ** ((midi + transpose - 69) / 12)
        for h in range(1, 6):
            out += 0.6 ** (h - 1) * np.sin(2 * np.pi * h * f * t)
    envelope = np.minimum(1, np.minimum(t, seconds - t) / 0.02)
    return (0.05 * out * envelope).astype(np.float32)


def _progression(names, seconds=2.0, transpose=0, repeats=2):
    return np.concatenate([_tone(CHORDS[n], seconds, transpose) for _ in range(repeats) for n in names])


def _write(tmp_path, mono, name="song.flac"):
    path = tmp_path / name
    sf.write(path, np.stack([mono, mono], axis=1), RATE)
    return str(path)


def _history(*edges):
    return {"edits": [{"image_id": 7, "operation": "retake", "depth": 0, "exact": True,
                       "regions": [{"start": start, "end": end, "role": "regenerated"} for start, end in edges]}]}


def test_keys_chords_and_a_modulation(tmp_path):
    major = ar.build_report(_write(tmp_path, _progression(["C", "F", "G", "C"])), {"edits": []})[0]
    assert major["key"]["global"]["key"] == "C major"
    names = [c["chord"] for c in major["chords"] if c["chord"] != "N"]
    assert names[:4] == ["C", "F", "G", "C"]
    minor = ar.build_report(_write(tmp_path, _progression(["Am", "Dm", "E", "Am"]), "minor.flac"), {"edits": []})[0]
    assert minor["key"]["global"]["key"] == "A minor"
    modulating = np.concatenate((_progression(["C", "F", "G", "C"]), _progression(["C", "F", "G", "C"], transpose=2)))
    segments = ar.build_report(_write(tmp_path, modulating, "mod.flac"), _history((16.0, 32.0)))[0]["key"]["segments"]
    assert segments[0]["key"] == "C major" and segments[-1]["key"] == "D major"


def test_seam_measurements(tmp_path):
    music = _progression(["C", "F", "G", "C"])
    music[int(8.0 * RATE):int(8.4 * RATE)] = 0
    report = ar.build_report(_write(tmp_path, music), _history((4.0, 8.0)))[0]
    seams = {round(s["time"]): s for s in report["seams"]}
    assert seams[8]["dip_db"] < -20 and seams[4]["dip_db"] > -6
    assert seams[8]["edge"] == "end" and seams[4]["edge"] == "start" and seams[8]["image_id"] == 7
    assert seams[4]["key_before"] == seams[4]["key_after"] == "C major" and seams[4]["chroma_similarity"] > 0.9
    assert seams[4]["key_relation"] == "same" and not seams[4]["near_song_edge"]
    assert report["spectral_baseline_db"] is not None and seams[4]["spectral_change"] is not None


def test_noise_and_start_end(tmp_path):
    music = _progression(["C", "F", "G", "C"])
    rng = np.random.default_rng(0)
    music[5 * RATE:8 * RATE] += rng.normal(0, 0.2, 3 * RATE).astype(np.float32)
    silent = np.zeros(RATE // 2, np.float32)
    report = ar.build_report(_write(tmp_path, np.concatenate((silent, music, silent, silent))), {"edits": []})[0]
    assert report["noise"] and report["noise"][0]["start"] <= 6 and report["noise"][-1]["end"] >= 8
    assert not any(item["at_song_end"] for item in report["noise"]) and report["sustained_noise_sec"] >= 3
    start_end = report["start_end"]
    assert 0.4 <= start_end["leading_silence_sec"] <= 0.56 and start_end["first_5ms_peak_dbfs"] < -100
    assert start_end["ends_in_silence"]


def test_key_names_and_png(tmp_path):
    assert ar.parse_key("B♭ minor") == (10, "minor") and ar.parse_key("C# major") == (1, "major")
    assert ar.parse_key("Eb major") == (3, "major") and ar.parse_key("bad") is None and ar.parse_key(None) is None
    relation = ar.key_relation
    assert relation("C major", "G major") == relation("G major", "C major") == "fifth"
    assert relation("C major", "A minor") == relation("A minor", "C major") == "relative"
    assert relation("C major", "C minor") == "parallel" and relation("C major", "D major") == "other"
    assert relation("C major", "C major") == "same" and relation(None, "C major") is None
    history = _history((4.0, 8.0))
    report, features = ar.build_report(_write(tmp_path, _progression(["C", "F", "G", "C"])), history)
    assert ar.render_png(report, features, history, "test").startswith(b"\x89PNG")


def test_bright_notes_are_not_noise(tmp_path, monkeypatch):
    t = np.arange(30 * RATE) / RATE

    def tones(midis, partials, amp):
        out = np.zeros_like(t)
        for midi in midis:
            f = 440.0 * 2 ** ((midi - 69) / 12)
            for h in range(1, partials + 1):
                if h * f < 11000:
                    out += amp / h * np.sin(2 * np.pi * h * f * t)
        return out

    music = tones((48, 52, 55, 60), 6, 0.05)
    music[20 * RATE:26 * RATE] += tones(range(84, 106), 11, 0.01)[20 * RATE:26 * RATE]
    features = ar.features(ar.load_mono(_write(tmp_path, music.astype(np.float32))))
    assert ar.noise_ranges(features) == []
    monkeypatch.setattr(ar, "NOISE_HF_FLATNESS_MIN", 0.0)
    assert [(item["start"], item["end"]) for item in ar.noise_ranges(features)] == [(20, 26)]


def test_noise_times_stay_on_the_clock_late_in_a_song(tmp_path):
    music = np.tile(_progression(["C", "F", "G", "C"]), 7)[:100 * RATE]
    rng = np.random.default_rng(1)
    music[80 * RATE:90 * RATE] += rng.normal(0, 0.2, 10 * RATE).astype(np.float32)
    noise = ar.build_report(_write(tmp_path, music), {"edits": []})[0]["noise"]
    assert len(noise) == 1 and 79 <= noise[0]["start"] <= 80 and 90 <= noise[0]["end"] <= 91


def test_onset_density_counts_soft_notes_between_accents():
    sr = ar.SR
    rng = np.random.default_rng(2)
    t = np.arange(20 * sr) / sr
    for rate in (2, 12):
        music = 0.05 * np.sin(2 * np.pi * 220 * t)
        for k in range(int(19 * rate)):
            start, amp = int(k * sr / rate), 0.3 if k % 4 == 0 else 0.08
            pluck = amp * np.sin(2 * np.pi * (330 + 110 * (k % 4)) * t[:sr]) * np.exp(-t[:sr] * 25)
            pluck[:60] += rng.normal(0, amp * 0.6, 60)
            music[start:start + sr] += pluck[:len(music) - start]
        onsets = ar.onset_times(music.astype(np.float32))
        assert len(onsets) == int(19 * rate)
        assert ar.onset_density(onsets, 20.0)[0] == rate


SCORE = """X:1
M:4/4
L:1/4
Q:1/4=120
K:C
% A
"C"c4|"F"c4|"G"B4|"C"c4|"C"c4|"F"c4|"G"B4|"C"c4|
% B
K:D
"D"d4|"G"d4|"A"c4|"D"d4|"D"d4|"G"d4|"A"c4|"D"d4|
"""


def test_score_sections_keys_and_alignment(tmp_path):
    silence = np.zeros(RATE // 2, np.float32)
    music = np.concatenate((silence, _progression(["C", "F", "G", "C"]), _progression(["C", "F", "G", "C"], transpose=2)))
    report, features = ar.build_report(_write(tmp_path, music), {"edits": []}, SCORE)
    assert ar.render_png(report, features, {"edits": []}, "score").startswith(b"\x89PNG")
    score = report["score"]
    assert abs(score["alignment"]["offset_sec"] - 0.5) <= 0.1 and abs(score["alignment"]["tempo_scale"] - 1) <= 0.01
    assert score["alignment"]["chord_fit"] > score["alignment"]["chord_fit_transposed_mean"] + 0.2
    assert [(s["name"], s["score_key"], s["detected_key"]) for s in score["sections"]] == [
        ("A", "C major", "C major"), ("B", "D major", "D major")]
    assert all(s["chord_match"] >= 0.75 for s in score["sections"])
    assert [(k["score_key"], k["detected_key"], k["score_key_rank"]) for k in score["keys"]] == [
        ("C major", "C major", 1), ("D major", "D major", 1)]
    assert abs(score["keys"][1]["start"] - 16.5) <= 0.2
    assert ar.build_report(_write(tmp_path, music, "plain.flac"), {"edits": []})[0]["score"] is None
    assert "error" in ar.build_report(_write(tmp_path, music, "bad.flac"), {"edits": []}, "X:1\nabc|")[0]["score"]


def test_texture_follows_the_register():
    t = np.arange(4 * ar.SR) / ar.SR
    low = ar.texture(ar.features((0.3 * np.sin(2 * np.pi * 82 * t)).astype(np.float32)), 0.5, 3.5)
    high = ar.texture(ar.features((0.3 * np.sin(2 * np.pi * 1320 * t)).astype(np.float32)), 0.5, 3.5)
    assert low["low_share"] > 0.9 and high["low_share"] < 0.1
    assert 60 < low["centroid_hz"] < 120 and 1000 < high["centroid_hz"] < 1700


def test_edge_cases(tmp_path):
    import pytest
    stereo = np.zeros((2 * RATE, 2), np.float32)
    stereo[0, 0] = 1.0
    stereo[RATE // 2:, :] = _tone(CHORDS["C"], 1.5)[:, None]
    path = tmp_path / "click.flac"
    sf.write(path, stereo, RATE)
    report = ar.build_report(str(path), _history((0.2, 1.9)))[0]
    assert report["start_end"]["first_5ms_peak_dbfs"] > -0.5
    assert all("level_before_db" in seam and "spectral_change" in seam for seam in report["seams"])
    silent = ar.build_report(_write(tmp_path, np.zeros(3 * RATE, np.float32), "silent.flac"), {"edits": []})[0]
    assert silent["key"]["global"]["key"] is None and silent["noise"] == []
    with pytest.raises(ValueError):
        ar.build_report(_write(tmp_path, np.zeros(RATE // 100, np.float32), "short.flac"), {"edits": []})
