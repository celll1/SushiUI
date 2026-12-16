"""A song report for checking generated music without listening: key and chord estimates over time, measurements
around every edit seam, noise, how the song starts and ends, and a composite PNG of it all with the edits overlaid.

Key and chords come from a chromagram (12 pitch classes from a 24 kHz STFT over the six octaves C2-B7, each class
weighted equally, log-compressed, with 30 % of each class's level removed from the class a fifth above it, where its
3rd harmonic lands): keys by
correlation with the Albrecht-Shanahan profiles over 8 s windows, chords by cosine similarity with major and minor
triads over 1 s windows. Both are estimates; a chord estimate names the triad that best matches all sounding pitches.

Onsets are peaks of log-band spectral flux every 10.7 ms; their rate per 4 s window is the song's note density.
Given the ABC score a song was written from, its chord symbols are aligned to the audio (an offset and a tempo
scale), and each section and key region of the score is measured on the audio (see ``score_report``).
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from utils import abc_score

SR = 24000
N_FFT = 8192
HOP = 2048
FRAME_SEC = HOP / SR
LEVEL_FRAME = 960  # 40 ms
BANDS = 64
BAND_LOW_HZ, BAND_HIGH_HZ = 40.0, 11500.0
HF_LOW_HZ = 8000.0
# Whole octaves C2-B7, from half a semitone below C2 to half a semitone above B7.
CHROMA_LOW_HZ = 440.0 * 2 ** ((36 - 69) / 12 - 1 / 24)
CHROMA_HIGH_HZ = 440.0 * 2 ** ((107 - 69) / 12 + 1 / 24)
KEY_WINDOW_SEC, KEY_HOP_SEC = 8.0, 2.0
CHORD_WINDOW_SEC, CHORD_HOP_SEC = 1.0, 0.5
SEAM_SIDE_SEC, SEAM_GUARD_SEC, SEAM_KEY_SEC = 3.0, 0.15, 8.0
BASELINE_STEP_SEC = 5.0
NOISE_HF_DB, NOISE_FLATNESS_RATIO = 12.0, 2.0
# Flatness of 4-11.5 kHz: 0.45-0.52 in the noisy calibration ranges, 0.02-0.03 in bright solo piano.
NOISE_FLAT_LOW_HZ, NOISE_HF_FLATNESS_MIN = 4000.0, 0.2
SUSTAINED_NOISE_SEC = 3
# A song's fading tail raises both measures for a few seconds (1-6 s in the clean calibration songs).
SUSTAINED_TAIL_NOISE_SEC = 10
MIN_SECONDS = 0.5
PITCHES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLATS = {"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10, "Cb": 11, "Fb": 4, "E#": 5, "B#": 0}
# Albrecht & Shanahan (2013), pitch-class distributions of a corpus of major and minor pieces.
MAJOR_PROFILE = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
MINOR_PROFILE = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])
HARMONIC_LEAK = 0.3
ONSET_FFT, ONSET_HOP, ONSET_BANDS, ONSET_LOW_HZ = 1024, 256, 48, 60.0
ONSET_MEAN_FRAMES, ONSET_DELTA, ONSET_FLOOR, ONSET_MIN_GAP_SEC = 11, 0.05, 0.1, 0.03
ONSET_SCALE_PERCENTILE = 99.5
DENSITY_WINDOW_SEC = 4.0
LOW_SHARE_HZ = 250.0
SCORE_OFFSET_MIN_SEC, SCORE_OFFSET_MAX_SEC, SCORE_SCALE_SPAN, SCORE_LOCAL_SHIFT_SEC = -2.0, 30.0, 0.06, 1.5


@dataclass
class Features:
    duration: float
    levels: np.ndarray  # dB per 40 ms frame
    chroma: np.ndarray  # [frames, 12], log-compressed magnitude per pitch class
    bands: np.ndarray  # [frames, BANDS], band power in dB
    hf_share: np.ndarray  # dB per frame
    flatness: np.ndarray  # per frame
    flux: np.ndarray  # spectral flux per frame
    hf_flatness: np.ndarray  # per frame, 4-11.5 kHz


def read_audio(path: str) -> tuple:
    """``(mono at 24 kHz, peak dBFS of the first 5 ms over all channels at the file's own rate)``."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError("The audio file is empty")
    head_peak = float(20 * np.log10(np.abs(audio[:max(1, int(0.005 * rate))]).max() + 1e-12))
    mono = audio.mean(axis=1)
    if rate != SR:
        g = math.gcd(int(rate), SR)
        mono = resample_poly(mono, SR // g, int(rate) // g).astype(np.float32)
    return mono, head_peak


def load_mono(path: str) -> np.ndarray:
    return read_audio(path)[0]


def _db(power, floor=1e-12):
    return 10 * np.log10(np.maximum(power, floor))


def _matrices():
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    chroma = np.zeros((12, len(freqs)), np.float32)
    valid = np.flatnonzero((freqs >= CHROMA_LOW_HZ) & (freqs <= CHROMA_HIGH_HZ))
    midi = 69 + 12 * np.log2(freqs[valid] / 440.0)
    nearest = np.round(midi)
    chroma[nearest.astype(int) % 12, valid] = np.clip(1 - 2 * np.abs(midi - nearest), 0, 1)
    chroma /= chroma.sum(axis=1, keepdims=True)
    edges = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, BANDS + 1)
    band_of = np.searchsorted(edges, freqs, side="right") - 1
    bands = np.zeros((BANDS, len(freqs)), np.float32)
    inside = (band_of >= 0) & (band_of < BANDS)
    bands[band_of[inside], np.flatnonzero(inside)] = 1
    return freqs, chroma, bands


def features(mono: np.ndarray) -> Features:
    freqs, chroma_map, band_map = _matrices()
    window = np.hanning(N_FFT).astype(np.float32)
    padded = np.concatenate((np.zeros(N_FFT // 2, np.float32), mono, np.zeros(N_FFT // 2, np.float32)))
    count = max(1, 1 + (len(padded) - N_FFT) // HOP)
    hf = (freqs >= HF_LOW_HZ) & (freqs <= BAND_HIGH_HZ)
    total = (freqs >= BAND_LOW_HZ) & (freqs <= BAND_HIGH_HZ)
    flat_bins = (freqs >= 200) & (freqs <= BAND_HIGH_HZ)
    hf_flat_bins = (freqs >= NOISE_FLAT_LOW_HZ) & (freqs <= BAND_HIGH_HZ)
    chroma, bands, hf_share, flatness, hf_flatness = [], [], [], [], []
    for first in range(0, count, 256):
        index = np.arange(first, min(count, first + 256))[:, None] * HOP + np.arange(N_FFT)[None]
        index = np.minimum(index, len(padded) - 1)
        spectrum = np.abs(np.fft.rfft(padded[index] * window, axis=1)).astype(np.float32)
        power = spectrum ** 2
        chroma.append(spectrum @ chroma_map.T)
        bands.append(_db(power @ band_map.T))
        energy = power[:, total].sum(1)
        hf_share.append(np.where(energy > 1e-10, _db(power[:, hf].sum(1)) - _db(energy), np.nan))
        for bins, out in ((flat_bins, flatness), (hf_flat_bins, hf_flatness)):
            logs = np.log(np.maximum(power[:, bins], 1e-12))
            out.append(np.exp(logs.mean(1)) / np.maximum(power[:, bins].mean(1), 1e-12))
    bands = np.concatenate(bands)
    flux = np.concatenate(([0.0], np.maximum(np.diff(bands, axis=0), 0).sum(1)))
    frames = len(mono) // LEVEL_FRAME
    levels = (_db(np.square(mono[:frames * LEVEL_FRAME].astype(np.float64)).reshape(frames, -1).mean(1))
              if frames else np.zeros(0))
    chroma = np.concatenate(chroma)
    chroma = np.log1p(chroma / (np.median(chroma) + 1e-9))
    return Features(len(mono) / SR, levels, chroma, bands, np.concatenate(hf_share), np.concatenate(flatness), flux,
                    np.concatenate(hf_flatness))


def pitch_classes(chroma_sum: np.ndarray) -> np.ndarray:
    """A chroma sum with the 3rd-harmonic leak (a fifth above each class) partly removed."""
    return np.maximum(chroma_sum - HARMONIC_LEAK * np.roll(chroma_sum, 7), 0)


def pitch_class(name: str) -> Optional[int]:
    """Pitch class of a note name such as "B♭", "Bb", "C#" or "c"; None when it is not one."""
    text = name.strip().replace("♭", "b").replace("♯", "#")
    if not text:
        return None
    head = text[0].upper() + text[1:]
    if head in PITCHES:
        return PITCHES.index(head)
    return _FLATS.get(head)


def parse_key(text) -> Optional[tuple]:
    """``(pitch class, "major" | "minor")`` from a key such as "G major" or "B♭ minor"; None otherwise."""
    parts = str(text or "").split()
    if len(parts) != 2 or parts[1].lower() not in ("major", "minor"):
        return None
    root = pitch_class(parts[0])
    return None if root is None else (root, parts[1].lower())


def key_scores(chroma_sum: np.ndarray) -> np.ndarray:
    """Correlation of a pitch-class distribution with the 24 key profiles: [0:12] major, [12:24] minor."""
    profile = chroma_sum - chroma_sum.mean()
    if not np.any(profile):
        return np.zeros(24)
    scores = []
    for template in (MAJOR_PROFILE, MINOR_PROFILE):
        for root in range(12):
            rotated = np.roll(template, root)
            scores.append(np.corrcoef(rotated, chroma_sum)[0, 1])
    return np.nan_to_num(np.array(scores))


def key_name(index: int) -> str:
    return f"{PITCHES[index % 12]} {'major' if index < 12 else 'minor'}"


def estimate_key(chroma_sum: np.ndarray) -> dict:
    scores = key_scores(pitch_classes(chroma_sum))
    if not np.any(scores):
        return {"key": None, "correlation": None, "margin": None, "runner_up": None}
    order = np.argsort(scores)[::-1]
    return {"key": key_name(int(order[0])), "correlation": round(float(scores[order[0]]), 3),
            "margin": round(float(scores[order[0]] - scores[order[1]]), 3), "runner_up": key_name(int(order[1]))}


def key_relation(first: Optional[str], second: Optional[str]) -> Optional[str]:
    """How two keys relate: same, fifth (dominant/subdominant, same mode), relative, parallel or other."""
    a, b = parse_key(first), parse_key(second)
    if a is None or b is None:
        return None
    if a == b:
        return "same"
    if a[1] == b[1] and (b[0] - a[0]) % 12 in (5, 7):
        return "fifth"
    if a[1] != b[1]:
        major, minor = (a, b) if a[1] == "major" else (b, a)
        if minor[0] == (major[0] + 9) % 12:
            return "relative"
        if minor[0] == major[0]:
            return "parallel"
    return "other"


def _frames(seconds: float) -> int:
    return int(round(seconds / FRAME_SEC))


def _span(start: float, end: float, total: int) -> slice:
    return slice(max(0, _frames(start)), min(total, max(_frames(end), _frames(start) + 1)))


def key_timeline(f: Features) -> list:
    """Key of the 8 s window centred on each 2 s step, merged into segments of the same key. Around a key change
    the window mixes both keys, so a segment of a third key can appear there."""
    total, segments = len(f.chroma), []
    t = 0.0
    while t < f.duration:
        centre = t + KEY_HOP_SEC / 2
        window = f.chroma[_span(centre - KEY_WINDOW_SEC / 2, centre + KEY_WINDOW_SEC / 2, total)].sum(0)
        found = estimate_key(window)
        start, end = t, min(f.duration, t + KEY_HOP_SEC)
        if segments and segments[-1]["key"] == found["key"]:
            segments[-1]["end"] = round(end, 2)
            segments[-1]["_scores"].append(found["correlation"])
        else:
            segments.append({"start": round(start, 2), "end": round(end, 2), "key": found["key"],
                             "_scores": [found["correlation"]]})
        t += KEY_HOP_SEC
    for segment in segments:
        scores = [score for score in segment.pop("_scores") if score is not None]
        segment["correlation"] = round(float(np.mean(scores)), 3) if scores else None
    return segments


def _triads() -> tuple:
    names, templates = [], []
    for quality, third in (("", 4), ("m", 3)):
        for root in range(12):
            template = np.zeros(12)
            template[[root, (root + third) % 12, (root + 7) % 12]] = 1
            names.append(PITCHES[root] + quality)
            templates.append(template / np.linalg.norm(template))
    return names, np.array(templates)


def chord_timeline(f: Features, min_score: float = 0.55) -> list:
    """Best-matching triad per 1 s window every 0.5 s ("N" when quiet or nothing matches), merged."""
    names, templates = _triads()
    total = len(f.chroma)
    loud = np.median(f.levels) - 30 if len(f.levels) else -120
    chords, t = [], 0.0
    while t < f.duration:
        window = pitch_classes(f.chroma[_span(t, t + CHORD_WINDOW_SEC, total)].sum(0))
        level = f.levels[int(t / 0.04):int((t + CHORD_WINDOW_SEC) / 0.04)]
        norm = np.linalg.norm(window)
        scores = templates @ (window / norm) if norm > 0 else np.zeros(len(names))
        best = int(np.argmax(scores))
        quiet = not len(level) or float(np.median(level)) < loud
        name, score = ("N", 0.0) if quiet or scores[best] < min_score else (names[best], float(scores[best]))
        end = min(f.duration, t + CHORD_HOP_SEC)
        if chords and chords[-1]["chord"] == name:
            chords[-1]["end"] = round(end, 2)
        else:
            chords.append({"start": round(t, 2), "end": round(end, 2), "chord": name, "score": round(score, 3)})
        t += CHORD_HOP_SEC
    return chords


def _side(f: Features, start: float, end: float) -> Optional[dict]:
    start, end = max(0.0, start), min(f.duration, end)
    if end - start < 0.5:
        return None
    total = len(f.bands)
    span = _span(start, end, total)
    level = f.levels[int(start / 0.04):int(end / 0.04)]
    onsets = _onset_count(f.flux[span])
    return {"level_db": float(_db(np.mean(10 ** (level / 10)))) if len(level) else None,
            "bands": f.bands[span].mean(0), "hf_share_db": _nanmedian(f.hf_share[span]),
            "onset_rate": onsets / (end - start)}


def _nanmedian(values: np.ndarray) -> Optional[float]:
    """Median over sounding frames (a silent frame has no high-band share); None when none sounds."""
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else None


def _onset_count(flux: np.ndarray) -> int:
    if len(flux) < 3:
        return 0
    threshold = np.median(flux) + 2 * np.median(np.abs(flux - np.median(flux))) + 1e-9
    peaks = (flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:]) & (flux[1:-1] > threshold)
    return int(peaks.sum())


def _band_distance(a: dict, b: dict) -> float:
    return float(np.mean(np.abs(a["bands"] - b["bands"])))


def spectral_baseline(f: Features) -> Optional[float]:
    """Median band-spectrum distance between the 3 s before and after points every 5 s: a song's own change rate."""
    distances = []
    t = SEAM_SIDE_SEC + SEAM_GUARD_SEC
    while t < f.duration - SEAM_SIDE_SEC - SEAM_GUARD_SEC:
        a = _side(f, t - SEAM_SIDE_SEC, t - SEAM_GUARD_SEC)
        b = _side(f, t + SEAM_GUARD_SEC, t + SEAM_SIDE_SEC)
        if a and b:
            distances.append(_band_distance(a, b))
        t += BASELINE_STEP_SEC
    return float(np.median(distances)) if distances else None


def seam_report(f: Features, time: float, baseline: Optional[float]) -> dict:
    before = _side(f, time - SEAM_SIDE_SEC, time - SEAM_GUARD_SEC)
    after = _side(f, time + SEAM_GUARD_SEC, time + SEAM_SIDE_SEC)
    local = f.levels[max(0, int((time - 0.5) / 0.04)):int((time + 0.5) / 0.04)]
    around = f.levels[max(0, int((time - SEAM_SIDE_SEC) / 0.04)):int((time + SEAM_SIDE_SEC) / 0.04)]
    total = len(f.chroma)
    chroma_before = f.chroma[_span(time - SEAM_KEY_SEC, time - SEAM_GUARD_SEC, total)].sum(0)
    chroma_after = f.chroma[_span(time + SEAM_GUARD_SEC, time + SEAM_KEY_SEC, total)].sum(0)
    norms = np.linalg.norm(chroma_before) * np.linalg.norm(chroma_after)
    out = {"time": round(time, 3), "level_before_db": None, "level_after_db": None, "level_step_db": None,
           "spectral_change": None, "hf_share_before_db": None, "hf_share_after_db": None,
           "onset_rate_before": None, "onset_rate_after": None,
           "dip_db": round(float(local.min() - np.median(around)), 2) if len(local) and len(around) else None,
           "chroma_similarity": round(float(chroma_before @ chroma_after / norms), 3) if norms > 0 else None,
           "key_before": estimate_key(chroma_before)["key"] if time > 1 else None,
           "key_after": estimate_key(chroma_after)["key"] if time < f.duration - 1 else None,
           "near_song_edge": time < SEAM_SIDE_SEC or time > f.duration - SEAM_SIDE_SEC}
    out["key_relation"] = key_relation(out["key_before"], out["key_after"])
    if before and after:
        distance = _band_distance(before, after)
        out.update(level_before_db=round(before["level_db"], 2), level_after_db=round(after["level_db"], 2),
                   level_step_db=round(after["level_db"] - before["level_db"], 2),
                   spectral_change=round(distance / baseline, 2) if baseline else None,
                   hf_share_before_db=None if before["hf_share_db"] is None else round(before["hf_share_db"], 1),
                   hf_share_after_db=None if after["hf_share_db"] is None else round(after["hf_share_db"], 1),
                   onset_rate_before=round(before["onset_rate"], 2), onset_rate_after=round(after["onset_rate"], 2))
    return out


def noise_ranges(f: Features) -> list:
    """Seconds whose high-band share and spectral flatness both stand far above the song's own median while the
    4-11.5 kHz band itself is flat (not the partials of bright notes), as ranges with their length and whether
    nothing audible follows them (a fading tail also raises both)."""
    seconds = int(f.duration)
    if seconds < 3:
        return []
    second_of = (np.arange(len(f.hf_share)) * FRAME_SEC).astype(int)
    hf = np.array([_nanmedian(f.hf_share[second_of == i]) for i in range(seconds)], dtype=float)
    flat, hf_flat = (np.array([np.median(values[second_of == i]) if np.any(second_of == i) else 0.0
                               for i in range(seconds)]) for values in (f.flatness, f.hf_flatness))
    level = np.array([np.median(f.levels[i * 25:(i + 1) * 25]) if len(f.levels[i * 25:(i + 1) * 25]) else -120.0
                      for i in range(seconds)])
    audible = level > np.median(level) - 40
    song_hf = float(np.nanmedian(hf)) if np.isfinite(hf).any() else 0.0
    with np.errstate(invalid="ignore"):
        flagged = ((hf > song_hf + NOISE_HF_DB) & (flat > NOISE_FLATNESS_RATIO * np.median(flat))
                   & (hf_flat >= NOISE_HF_FLATNESS_MIN) & audible)
    last_audible = int(np.flatnonzero(audible)[-1]) if np.any(audible) else seconds - 1
    ranges = []
    for i in (int(i) for i in np.flatnonzero(flagged)):
        if ranges and ranges[-1]["end"] == i:
            ranges[-1]["end"] = i + 1
            ranges[-1]["_hf"].append(hf[i])
        else:
            ranges.append({"start": i, "end": i + 1, "_hf": [hf[i]]})
    for item in ranges:
        item["hf_share_db"] = round(float(np.mean(item.pop("_hf"))), 1)
        item["hf_share_song_median_db"] = round(song_hf, 1)
        item["seconds"] = item["end"] - item["start"]
        item["at_song_end"] = bool(item["end"] > last_audible)
    return ranges


def sustained_noise_seconds(ranges: list) -> int:
    """Seconds in noise ranges of at least 3 s, or at least 10 s for a range that reaches the song's end."""
    return sum(item["seconds"] for item in ranges
               if item["seconds"] >= (SUSTAINED_TAIL_NOISE_SEC if item["at_song_end"] else SUSTAINED_NOISE_SEC))


def start_end(mono: np.ndarray, f: Features, first_peak: Optional[float] = None) -> dict:
    median = float(np.median(f.levels)) if len(f.levels) else -120.0
    tail_samples = mono[-int(0.1 * SR):].astype(np.float64)
    sounding = np.flatnonzero(f.levels > median - 30)
    onset = np.flatnonzero(f.levels > median - 12)
    tail = f.levels[-75:]
    slope = float(np.polyfit(np.arange(len(tail)) * 0.04, tail, 1)[0]) if len(tail) > 2 else None
    return {"first_5ms_peak_dbfs": round(first_peak, 1) if first_peak is not None else None,
            "leading_silence_sec": round(float(sounding[0] * 0.04), 2) if len(sounding) else None,
            "first_loud_sec": round(float(onset[0] * 0.04), 2) if len(onset) else None,
            "last_100ms_level_db": round(float(_db(np.mean(np.square(tail_samples)))), 1) if len(tail_samples) else None,
            "last_3s_slope_db_per_sec": round(slope, 1) if slope is not None else None,
            "ends_in_silence": bool(len(f.levels) and np.max(f.levels[-12:]) < median - 40),
            "song_median_level_db": round(median, 1)}


def seam_points(history: dict, duration: float) -> list:
    """Interior boundaries of every placed edit's spans, newest edit first, one point per 50 ms."""
    points = []
    for entry in history.get("edits", []):
        for region in entry.get("regions", []):
            for edge, time in (("start", region["start"]), ("end", region["end"])):
                if 0.05 < time < duration - 0.05 and not any(abs(time - p["time"]) < 0.05 for p in points):
                    points.append({"time": time, "image_id": entry["image_id"], "operation": entry["operation"],
                                   "edge": edge, "role": region["role"], "depth": entry["depth"],
                                   "exact": entry["exact"]})
    return points


def onset_times(mono: np.ndarray) -> np.ndarray:
    """Onset times (s): peaks of log-band spectral flux every ONSET_HOP samples that stand above the local mean,
    at least ONSET_MIN_GAP_SEC apart."""
    window = np.hanning(ONSET_FFT).astype(np.float32)
    padded = np.concatenate((np.zeros(ONSET_FFT // 2, np.float32), mono, np.zeros(ONSET_FFT // 2, np.float32)))
    count = max(1, 1 + (len(padded) - ONSET_FFT) // ONSET_HOP)
    freqs = np.fft.rfftfreq(ONSET_FFT, 1 / SR)
    edges = np.geomspace(ONSET_LOW_HZ, BAND_HIGH_HZ, ONSET_BANDS + 1)
    band_of = np.searchsorted(edges, freqs, side="right") - 1
    inside = (band_of >= 0) & (band_of < ONSET_BANDS)
    band_map = np.zeros((ONSET_BANDS, len(freqs)), np.float32)
    band_map[band_of[inside], np.flatnonzero(inside)] = 1
    bands = []
    for first in range(0, count, 2048):
        index = np.arange(first, min(count, first + 2048))[:, None] * ONSET_HOP + np.arange(ONSET_FFT)[None]
        spectrum = np.abs(np.fft.rfft(padded[np.minimum(index, len(padded) - 1)] * window, axis=1))
        bands.append(np.log1p(100 * (spectrum @ band_map.T)))
    bands = np.concatenate(bands)
    flux = np.concatenate(([0.0], np.maximum(np.diff(bands, axis=0), 0).sum(1)))
    scale = float(np.percentile(flux, ONSET_SCALE_PERCENTILE))
    if scale <= 0:
        return np.zeros(0)
    flux = flux / scale
    local = np.convolve(flux, np.ones(2 * ONSET_MEAN_FRAMES + 1) / (2 * ONSET_MEAN_FRAMES + 1), mode="same")
    gap = max(1, round(ONSET_MIN_GAP_SEC * SR / ONSET_HOP))
    peaks, last = [], -gap
    for n in np.flatnonzero((flux > local + ONSET_DELTA) & (flux > ONSET_FLOOR)):
        lo, hi = max(0, n - 3), min(len(flux), n + 4)
        if flux[n] == flux[lo:hi].max() and n - last >= gap:
            peaks.append(n)
            last = n
    return np.array(peaks) * ONSET_HOP / SR


def onset_density(onsets: np.ndarray, duration: float, window: float = DENSITY_WINDOW_SEC) -> list:
    """Onsets per second in consecutive ``window``-second windows (the last one may be shorter)."""
    out, start = [], 0.0
    while start < duration - 1e-6:
        end = min(duration, start + window)
        out.append(round(float(np.count_nonzero((onsets >= start) & (onsets < end)) / max(end - start, 1e-6)), 2))
        start = end
    return out


def _chord_arrays(score: dict) -> tuple:
    usable = [(c, abc_score.chord_tones(c["symbol"])) for c in score["chords"]]
    usable = [(c, tones) for c, tones in usable if tones and c["end"] > c["time"]]
    starts = np.array([c["time"] for c, _ in usable])
    ends = np.array([c["end"] for c, _ in usable])
    templates = np.zeros((len(usable), 12))
    for i, (_, tones) in enumerate(usable):
        templates[i, tones["tones"]] = 1
    templates /= np.maximum(np.linalg.norm(templates, axis=1, keepdims=True), 1e-9)
    triads = [tones["triad"] for _, tones in usable]
    return starts, ends, templates, triads


def _span_pitch_classes(cumulative: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple:
    """Pitch-class vectors of audio spans (s) and which spans lie inside the audio."""
    total = len(cumulative) - 1
    first = np.clip(np.round(starts / FRAME_SEC).astype(int), 0, total)
    last = np.clip(np.round(ends / FRAME_SEC).astype(int), 0, total)
    inside = (last > first) & (starts >= -FRAME_SEC)
    last = np.maximum(last, first + 1).clip(max=total)
    sums = cumulative[last] - cumulative[first]
    return np.maximum(sums - HARMONIC_LEAK * np.roll(sums, 7, axis=1), 0), inside


def _chord_fit(cumulative, starts, ends, templates, offset, scale, weights) -> tuple:
    """(duration-weighted mean cosine between chord tones and the audio, per-chord cosines, inside mask)."""
    pcs, inside = _span_pitch_classes(cumulative, offset + scale * starts, offset + scale * ends)
    norms = np.linalg.norm(pcs, axis=1)
    cosines = np.where(norms > 0, (pcs * templates).sum(1) / np.maximum(norms, 1e-9), 0) * inside
    return float((cosines * weights).sum() / max(weights.sum(), 1e-9)), cosines, inside


def score_alignment(f: Features, score: dict) -> Optional[dict]:
    """The offset and tempo scale mapping score seconds onto the audio that best fit its chord symbols."""
    starts, ends, templates, _ = _chord_arrays(score)
    if not len(starts):
        return None
    cumulative = np.concatenate((np.zeros((1, 12)), np.cumsum(f.chroma, axis=0)))
    weights = ends - starts
    best = (-1.0, 0.0, 1.0)
    for offset in np.arange(SCORE_OFFSET_MIN_SEC, min(SCORE_OFFSET_MAX_SEC, f.duration / 2) + 1e-9, 0.25):
        for scale in np.arange(1 - SCORE_SCALE_SPAN, 1 + SCORE_SCALE_SPAN + 1e-9, 0.01):
            fit = _chord_fit(cumulative, starts, ends, templates, offset, scale, weights)[0]
            if fit > best[0]:
                best = (fit, offset, scale)
    _, coarse_offset, coarse_scale = best
    for offset in np.arange(coarse_offset - 0.25, coarse_offset + 0.25 + 1e-9, 0.02):
        for scale in np.arange(coarse_scale - 0.01, coarse_scale + 0.01 + 1e-9, 0.0025):
            fit = _chord_fit(cumulative, starts, ends, templates, offset, scale, weights)[0]
            if fit > best[0]:
                best = (fit, offset, scale)
    transposed = [_chord_fit(cumulative, starts, ends, np.roll(templates, k, axis=1), best[1], best[2], weights)[0]
                  for k in range(1, 12)]
    return {"offset_sec": round(float(best[1]), 3), "tempo_scale": round(float(best[2]), 4),
            "chord_fit": round(best[0], 3), "chord_fit_transposed_mean": round(float(np.mean(transposed)), 3)}


def texture(f: Features, start: float, end: float) -> dict:
    """Spectral centroid (power-weighted geometric mean of the 64 band centres) and the share of power below
    LOW_SHARE_HZ over ``[start, end)``: a bass solo or a bass-only passage moves both down."""
    span = _span(max(0.0, start), min(f.duration, end), len(f.bands))
    power = 10 ** (f.bands[span] / 10)
    if not power.size or power.sum() <= 0:
        return {"centroid_hz": None, "low_share": None}
    edges = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, BANDS + 1)
    centres = np.sqrt(edges[:-1] * edges[1:])
    total = power.sum(1)
    centroid = np.exp((power @ np.log(centres)) / total)
    low = power[:, centres < LOW_SHARE_HZ].sum(1) / total
    return {"centroid_hz": round(float(np.mean(centroid))), "low_share": round(float(np.mean(low)), 2)}


def _best_triads(pcs: np.ndarray) -> list:
    names, templates = _triads()
    norms = np.linalg.norm(pcs, axis=1, keepdims=True)
    scores = (pcs / np.maximum(norms, 1e-9)) @ templates.T
    return [names[int(i)] if n > 0 else None for i, n in zip(scores.argmax(1), norms[:, 0])]


def score_report(f: Features, score: dict, onsets: np.ndarray) -> dict:
    """The score's sections and key regions measured on the audio after aligning the score's chords to it.

    Per section: the chord fit (mean cosine between written chord tones and the sounding pitch classes) and chord
    match (share of written major/minor chords whose best-matching sounding triad is the same) at the local shift
    (within SCORE_LOCAL_SHIFT_SEC) that fits it best, the written notes and the detected onsets per second, the
    estimated key and the ``texture``. Per key region: the written key, the estimated key, and the written key's
    rank among 24.
    """
    alignment = score_alignment(f, score)
    offset, scale = (alignment["offset_sec"], alignment["tempo_scale"]) if alignment else (0.0, 1.0)
    starts, ends, templates, triads = _chord_arrays(score)
    cumulative = np.concatenate((np.zeros((1, 12)), np.cumsum(f.chroma, axis=0)))
    notes = np.array(score["notes"])
    total = len(f.chroma)

    def key_of(score_start, score_end, shift=0.0, trim=0.0):
        a, b = offset + scale * score_start + shift + trim, offset + scale * score_end + shift - trim
        if b - a < 1.0:
            a, b = a - trim, b + trim
        found = estimate_key(f.chroma[_span(max(0.0, a), min(f.duration, b), total)].sum(0))
        return found, a, b

    def key_at(time):
        current = None
        for item in score["keys"]:
            if item["time"] <= time + 1e-6:
                current = item["key"]
        return current

    marks = score["sections"] or [{"name": "score", "time": 0.0}]
    if marks[0]["time"] > 0.05:
        marks = [{"name": "(before first section)", "time": 0.0}] + marks
    sections = []
    for index, mark in enumerate(marks):
        s_start = mark["time"]
        s_end = marks[index + 1]["time"] if index + 1 < len(marks) else score["duration"]
        if s_end - s_start < 1e-3:
            continue
        chosen = (0.0, -1.0, None, None)
        selected = (starts >= s_start - 1e-6) & (starts < s_end - 1e-6)
        if selected.any():
            weights = (ends - starts)[selected]
            for shift in np.arange(-SCORE_LOCAL_SHIFT_SEC, SCORE_LOCAL_SHIFT_SEC + 1e-9, 0.04):
                fit, cosines, inside = _chord_fit(cumulative, starts[selected], ends[selected], templates[selected],
                                                  offset + shift, scale, weights)
                if fit > chosen[1]:
                    chosen = (float(shift), fit, cosines, inside)
        shift = chosen[0]
        a, b = offset + scale * s_start + shift, offset + scale * s_end + shift
        entry = {"name": mark["name"], "start": round(a, 2), "end": round(b, 2),
                 "score_start": round(s_start, 2), "score_key": key_at(s_start),
                 "chords": int(selected.sum()), "chord_fit": None, "chord_match": None,
                 "shift_sec": round(shift, 2) if selected.any() else None,
                 "score_notes_per_sec": round(float(np.count_nonzero((notes >= s_start) & (notes < s_end))) /
                                              max((s_end - s_start) * scale, 1e-6), 2),
                 "onsets_per_sec": round(float(np.count_nonzero((onsets >= a) & (onsets < b))) / max(b - a, 1e-6), 2)
                 if b > a else None}
        if selected.any():
            pcs, inside = _span_pitch_classes(cumulative, offset + shift + scale * starts[selected],
                                              offset + shift + scale * ends[selected])
            heard = _best_triads(pcs)
            written = [triads[i] for i in np.flatnonzero(selected)]
            weights = (ends - starts)[selected]
            counted = np.array([w is not None and bool(ok) for w, ok in zip(written, inside)])
            if counted.any():
                same = np.array([w == h for w, h in zip(written, heard)])
                entry["chord_match"] = round(float((weights * same * counted).sum() / (weights * counted).sum()), 3)
            entry["chord_fit"] = round(chosen[1], 3)
        found = key_of(s_start, s_end, shift)[0]
        entry.update(detected_key=found["key"], key_relation=key_relation(entry["score_key"], found["key"]),
                     **texture(f, a, b))
        sections.append(entry)
    regions = []
    for index, item in enumerate(score["keys"]):
        s_end = score["keys"][index + 1]["time"] if index + 1 < len(score["keys"]) else score["duration"]
        if s_end - item["time"] < 1e-3:
            continue
        found, a, b = key_of(item["time"], s_end, trim=1.0)
        window = f.chroma[_span(max(0.0, a), min(f.duration, b), total)].sum(0)
        scores = key_scores(pitch_classes(window))
        written = parse_key(item["key"])
        rank = None
        if written is not None and np.any(scores):
            index_of = written[0] + (0 if written[1] == "major" else 12)
            rank = int(1 + np.count_nonzero(scores > scores[index_of]))
        regions.append({"start": round(offset + scale * item["time"], 2), "end": round(offset + scale * s_end, 2),
                        "bar": item["bar"], "score_key": item["key"], "detected_key": found["key"],
                        "runner_up": found["runner_up"], "margin": found["margin"], "score_key_rank": rank,
                        "key_relation": key_relation(item["key"], found["key"])})
    return {"tempo_bpm": score["tempo_bpm"], "meter": score["meter"], "bars": score["bars"],
            "duration": score["duration"], "alignment": alignment, "sections": sections, "keys": regions,
            "warnings": score["warnings"]}


def build_report(path: str, history: dict, score_text: Optional[str] = None) -> tuple:
    """``(report dict, Features)`` for the audio at ``path`` with the edit ``history`` of its gallery item and,
    when given, the ABC score it was written from."""
    mono, first_peak = read_audio(path)
    if len(mono) < MIN_SECONDS * SR:
        raise ValueError(f"The audio is shorter than {MIN_SECONDS:g} s")
    f = features(mono)
    baseline = spectral_baseline(f)
    seams = []
    for point in seam_points(history, f.duration):
        seams.append({**point, **seam_report(f, point["time"], baseline)})
    noise = noise_ranges(f)
    onsets = onset_times(mono)
    report = {
        "duration": round(f.duration, 3),
        "key": {"global": estimate_key(f.chroma.sum(0)), "segments": key_timeline(f)},
        "chords": chord_timeline(f),
        "seams": seams,
        "noise": noise,
        "sustained_noise_sec": sustained_noise_seconds(noise),
        "start_end": start_end(mono, f, first_peak),
        "spectral_baseline_db": round(baseline, 2) if baseline else None,
        "onsets": {"total": int(len(onsets)), "window_sec": DENSITY_WINDOW_SEC,
                   "per_sec": onset_density(onsets, f.duration)},
        "score": None,
    }
    if score_text and score_text.strip():
        try:
            parsed = abc_score.parse(score_text)
        except ValueError as exc:
            report["score"] = {"error": str(exc)}
        else:
            if parsed["chords"] or parsed["sections"]:
                report["score"] = score_report(f, parsed, onsets)
    return report, f


ROLE_RGB = {"regenerated": (245 / 255, 158 / 255, 11 / 255), "rerendered": (34 / 255, 211 / 255, 238 / 255)}


def _overlay_edits(ax, history: dict, top: float) -> None:
    for entry in history.get("edits", []):
        alpha = 0.3 if entry["depth"] == 0 else 0.12
        for region in entry.get("regions", []):
            ax.axvspan(region["start"], region["end"], color=ROLE_RGB.get(region["role"], (1, 1, 1)), alpha=alpha,
                       lw=0)
        if entry["depth"] != 0:
            continue
        for item in entry.get("inputs", []):
            if item["kind"] == "held":
                ax.axvspan(item["start"], item["end"], facecolor="none", edgecolor=(0.9, 0.9, 0.92, 0.5),
                           hatch="//", lw=0)
            elif item["kind"] == "read":
                ax.plot([item["start"], item["end"]], [top, top], color=(0.96, 0.45, 0.71), lw=3, solid_capstyle="butt")
            elif item["kind"] == "scored":
                ax.axvspan(item["start"], item["end"], facecolor="none", edgecolor=(0.9, 0.9, 0.92, 0.8),
                           linestyle="--", lw=1)
            else:
                steps = 12
                width = (item["end"] - item["start"]) / steps
                for i in range(steps):
                    level = (i + 0.5) / steps
                    level = level if item.get("direction") != "to_old" else 1 - level
                    ax.axvspan(item["start"] + i * width, item["start"] + (i + 1) * width, color=(1, 1, 1),
                               alpha=0.35 * level, lw=0)


def render_png(report: dict, f: Features, history: dict, title: str) -> bytes:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    seams = report["seams"][:6]
    zoom_rows = math.ceil(len(seams) / 2)
    score = report.get("score") if report.get("score") and "sections" in report["score"] else None
    fig = Figure(figsize=(18, 11 + 2.6 * zoom_rows), dpi=100, facecolor="#111827")
    canvas = FigureCanvasAgg(fig)
    grid = fig.add_gridspec(7 + zoom_rows, 2, height_ratios=[1.1, 2.0, 1.4, 0.5, 0.8, 0.9, 0.9] + [2.0] * zoom_rows,
                            hspace=0.55, wspace=0.12)
    duration = f.duration
    level_t = np.arange(len(f.levels)) * 0.04
    frame_t = np.arange(len(f.bands)) * FRAME_SEC

    def style(ax, label):
        ax.set_facecolor("#0b1220")
        ax.tick_params(colors="#9ca3af", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#374151")
        ax.set_ylabel(label, color="#d1d5db", fontsize=9)
        ax.set_xlim(0, duration)

    ax = fig.add_subplot(grid[0, :])
    style(ax, "level dB")
    floor = max(-80.0, float(np.percentile(f.levels, 2)) - 5) if len(f.levels) else -80
    ax.fill_between(level_t, floor, f.levels, color="#9ca3af", lw=0)
    ax.set_ylim(floor, max(0.0, float(f.levels.max()) + 3) if len(f.levels) else 0)
    _overlay_edits(ax, history, ax.get_ylim()[1] - 1)
    for seam in report["seams"]:
        ax.axvline(seam["time"], color="white", lw=0.8, ls=":")
    ax.set_title(title, color="#f3f4f6", fontsize=12, loc="left")

    ax = fig.add_subplot(grid[1, :])
    style(ax, "band (40 Hz-11.5 kHz)")
    ax.imshow(f.bands.T, origin="lower", aspect="auto", extent=(0, frame_t[-1] if len(frame_t) else 1, 0, BANDS),
              cmap="magma", vmin=float(np.percentile(f.bands, 5)), vmax=float(np.percentile(f.bands, 99.5)))
    edges = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, BANDS + 1)
    ticks = [100, 300, 1000, 3000, 10000]
    ax.set_yticks([float(np.interp(math.log(t), np.log(edges), np.arange(BANDS + 1))) for t in ticks])
    ax.set_yticklabels([f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks])
    for seam in report["seams"]:
        ax.axvline(seam["time"], color="white", lw=0.8, ls=":")

    ax = fig.add_subplot(grid[2, :])
    style(ax, "chroma")
    norm = f.chroma / np.maximum(f.chroma.max(axis=1, keepdims=True), 1e-9)
    ax.imshow(norm.T, origin="lower", aspect="auto", extent=(0, frame_t[-1] if len(frame_t) else 1, -0.5, 11.5),
              cmap="viridis")
    ax.set_yticks(range(12))
    ax.set_yticklabels(PITCHES, fontsize=7)
    for chord in report["chords"]:
        if chord["chord"] != "N" and chord["end"] - chord["start"] >= 1.0:
            ax.text((chord["start"] + chord["end"]) / 2, 11.9, chord["chord"], color="white", fontsize=7,
                    ha="center", va="bottom", clip_on=True)

    ax = fig.add_subplot(grid[3, :])
    style(ax, "key")
    ax.set_yticks([])
    for i, segment in enumerate(report["key"]["segments"]):
        ax.axvspan(segment["start"], segment["end"], color=("#1f2937", "#374151")[i % 2], lw=0)
        ax.text((segment["start"] + segment["end"]) / 2, 0.5, segment["key"], color="#f3f4f6", fontsize=8,
                ha="center", va="center", clip_on=True)

    ax = fig.add_subplot(grid[4, :])
    style(ax, "score")
    ax.set_yticks([])
    if score:
        for i, section in enumerate(score["sections"]):
            ax.axvspan(section["start"], section["end"], ymin=0.5, ymax=1.0, color=("#1e3a5f", "#2d4a6f")[i % 2], lw=0)
            match = "-" if section["chord_match"] is None else f"{section['chord_match']:.2f}"
            ax.text((section["start"] + section["end"]) / 2, 0.75, f"{section['name']} {match}", color="#f3f4f6",
                    fontsize=7, ha="center", va="center", clip_on=True)
        for i, region in enumerate(score["keys"]):
            ok = region["key_relation"] == "same"
            ax.axvspan(region["start"], region["end"], ymin=0.0, ymax=0.48, lw=0,
                       color=("#14532d" if ok else "#7f1d1d"), alpha=0.9 if i % 2 == 0 else 0.7)
            ax.text((region["start"] + region["end"]) / 2, 0.25,
                    f"{region['score_key']} -> {region['detected_key']} (rank {region['score_key_rank']})",
                    color="#f3f4f6", fontsize=7, ha="center", va="center", clip_on=True)
            if region["bar"]:
                ax.axvline(region["start"], color="#fbbf24", lw=1)
        ax.set_ylim(0, 1)
    else:
        ax.text(0.5, 0.5, "no score", color="#6b7280", fontsize=8, ha="center", va="center", transform=ax.transAxes)

    ax = fig.add_subplot(grid[5, :])
    style(ax, "onsets/s")
    density = report.get("onsets", {}).get("per_sec") or []
    window = report.get("onsets", {}).get("window_sec", DENSITY_WINDOW_SEC)
    ax.bar([i * window for i in range(len(density))], density, width=window * 0.9, align="edge", color="#a78bfa")
    if score:
        for section in score["sections"]:
            if section["onsets_per_sec"] is not None:
                ax.plot([section["start"], section["end"]], [section["onsets_per_sec"]] * 2, color="#fbbf24", lw=1.5)

    ax = fig.add_subplot(grid[6, :])
    style(ax, "HF share dB")
    ax.plot(frame_t, f.hf_share, color="#60a5fa", lw=0.6)
    for item in report["noise"]:
        ax.axvspan(item["start"], item["end"], color="#ef4444", alpha=0.35, lw=0)
    ax.set_xlabel("seconds", color="#9ca3af", fontsize=9)

    for index, seam in enumerate(seams):
        ax = fig.add_subplot(grid[7 + index // 2, index % 2])
        low, high = max(0.0, seam["time"] - 5), min(duration, seam["time"] + 5)
        style(ax, "band")
        span = slice(int(low / FRAME_SEC), int(high / FRAME_SEC) + 1)
        ax.imshow(f.bands[span].T, origin="lower", aspect="auto", extent=(low, high, 0, BANDS), cmap="magma",
                  vmin=float(np.percentile(f.bands, 5)), vmax=float(np.percentile(f.bands, 99.5)))
        ax.set_xlim(low, high)
        ax.set_yticks([])
        ax.axvline(seam["time"], color="white", lw=1, ls=":")
        twin = ax.twinx()
        mask = (level_t >= low) & (level_t <= high)
        twin.plot(level_t[mask], f.levels[mask], color="#e5e7eb", lw=0.8)
        twin.tick_params(colors="#9ca3af", labelsize=7)
        text = (f"#{seam['image_id']} {seam['operation']} {seam['edge']} {seam['time']:.2f} s | "
                f"step {seam.get('level_step_db')} dB, dip {seam['dip_db']} dB, change x{seam.get('spectral_change')}, "
                f"chroma {seam['chroma_similarity']}, key {seam['key_before']} -> {seam['key_after']}")
        ax.set_title(text, color="#e5e7eb", fontsize=8, loc="left")

    buffer = io.BytesIO()
    canvas.print_png(buffer)
    return buffer.getvalue()
