"""Keys and chords over time from audio.

Front end (as Chordino): an STFT (8192 at 22.05 kHz, hop 1024) mapped to a tenth-of-a-semitone log-frequency
spectrum, tuned to the song's own pitch offset, reduced to one bin per semitone (A0-C8), whitened over +-1 octave,
and explained by non-negative least squares as notes with decaying harmonics. Treble and bass chroma weigh those note
saliences by register.

Beats come from an onset envelope by dynamic programming (Ellis 2007). Local keys are the Viterbi path over the 24
major/minor key profiles (Albrecht & Shanahan) of 16-beat windows. Per beat, every (root, quality, bass) candidate is
scored by the cosine of its chord tones with the treble chroma plus the bass salience of its bass note, a prior that
favours simpler chords, and a Viterbi path that penalises changes. Tensions are the strong non-chord pitch classes of
a chord's span; the local key's scale gives the chord its scale, which names a tension (b9 / #9 / #11 / b13) and
spells roots and basses. All of it is an estimate: melody notes, drums and dense mixes reach the chroma too.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.optimize import nnls
from scipy.signal import resample_poly

from utils import harmony_function

VERSION = "v9"  # cached results are keyed by it; change it with the output
SR = 22050
N_FFT = 8192
HOP = 1024
FRAME_SEC = HOP / SR
MIDI_LOW, MIDI_HIGH = 21, 108
NOTES = MIDI_HIGH - MIDI_LOW + 1
FINE = 10  # log-frequency bins per semitone before tuning
HARMONICS, HARMONIC_DECAY = 20, 0.7
WHITEN_SEMITONES = 12
TREBLE_RANGE, BASS_RANGE = (40, 88), (28, 55)
ONSET_FFT, ONSET_HOP = 1024, 256
TEMPO_CENTRE_BPM, TEMPO_SPREAD_OCTAVES = 120.0, 1.0
BEAT_TIGHTNESS = 100.0
KEY_WINDOW_BEATS, KEY_SWITCH_PENALTY = 16, 9.0
CHORD_CHANGE_PENALTY = 0.6
CHORD_SUBDIVISION = 2  # the final chord path runs on beats cut into this many parts
BASS_WEIGHT = 0.5
BASS_IN_CHORD = 0.5
INVERSION_PENALTY, OUTSIDE_BASS_PENALTY = 0.03, 0.12
INVERSION_COMPLEXITY = 0.5  # an inversion weighs half a tension when choosing between readings
TENSION_LEVEL = 0.5
SILENT_DB = 45.0
OPEN_THIRD_LEVEL = 0.3  # a third at this share of the chord tones turns a chord without one into a triad
SUS_PERSISTENCE = 0.75  # share of a sus chord's beats its suspended tone must sound in, else it is a passing note
PERSIST_LEVEL = 0.5  # a tone "sounds" in a beat at this share of the beat's strongest chord tone
KEY_CHORD_WEIGHT = 0.5  # second key pass: weight of the chords' degrees in a key (chord_key_evidence)
# Second chord pass: score bonus for a chord the beat's key holds, and for one it explains as borrowed, applied
# (secondary dominant or leading-tone chord) or Neapolitan; other chromatic chords get none.
KEY_DIATONIC_BONUS, KEY_FUNCTIONAL_BONUS = 0.15, 0.15
METER_PRIOR = {2: -0.3, 3: -0.1, 4: 0.0}  # beats per bar considered, with a start bias toward 4
METER_HALF_BAR, METER_OFF_BEAT = 0.4, -0.3  # bar-start evidence weight on the half bar and other beats (bar line: 1)
METER_SWITCH, METER_RESTART = 3.0, 4.0  # cost of changing beats per bar at a bar line / of a bar cut short
METER_BASS_WEIGHT, METER_ONSET_WEIGHT = 1.0, 0.5  # bass change and low-register onsets beside the treble change
METER_CONTEXT = 2  # beats on each side compared for a harmonic change
# Weight of a diatonic chord per root degree: the tonic, dominant and subdominant say most about the key.
MAJOR_DEGREE_WEIGHT = {0: 1.0, 5: 0.8, 7: 0.9, 9: 0.6, 2: 0.6, 4: 0.4, 11: 0.3}
MINOR_DEGREE_WEIGHT = {0: 1.0, 5: 0.8, 7: 0.9, 8: 0.6, 3: 0.5, 10: 0.5, 2: 0.4, 11: 0.3}

# Albrecht & Shanahan (2013) major and minor pitch-class distributions.
MAJOR_PROFILE = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
MINOR_PROFILE = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])
MAJOR_SCALE, MINOR_SCALE = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)
# Church modes beside major (Ionian) and minor (Aeolian): intervals and the family (major / minor third) they belong
# to. A key index is 0-11 major, 12-23 minor, and 24 + 12 * (position here) + tonic for these.
CHURCH_MODES = {"dorian": ((0, 2, 3, 5, 7, 9, 10), "minor"), "phrygian": ((0, 1, 3, 5, 7, 8, 10), "minor"),
                "lydian": ((0, 2, 4, 6, 7, 9, 11), "major"), "mixolydian": ((0, 2, 4, 5, 7, 9, 10), "major")}
MODE_ORDER = tuple(CHURCH_MODES)
# A key segment reads as a mode when the mode's characteristic tone outweighs the major / minor scale tone it
# replaces by this factor in the segment's treble chroma (Dorian ♮6 over ♭6, Phrygian ♭2 over 2, Lydian ♯4 over 4,
# Mixolydian ♭7 over 7).
MODE_RATIO = 2.0
MODE_MARKERS = {"minor": {"dorian": (9, 8), "phrygian": (1, 2)}, "major": {"lydian": (6, 5), "mixolydian": (10, 11)}}
MAJOR_TONICS = ("C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
MINOR_TONICS = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "G♯", "A", "B♭", "B")
LETTERS = "CDEFGAB"
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACCIDENTAL = {-2: "𝄫", -1: "♭", 0: "", 1: "♯", 2: "𝄪"}


@dataclass(frozen=True)
class Quality:
    name: str
    intervals: tuple  # semitones above the root, root first
    letters: tuple  # letter steps above the root's letter, one per interval
    suffix: str
    prior: float
    group: str  # display category
    outside_bass: bool = False  # may sit over a bass outside its tones


QUALITIES = (
    Quality("maj", (0, 4, 7), (0, 2, 4), "", 0.0, "major", True),
    Quality("min", (0, 3, 7), (0, 2, 4), "m", 0.0, "minor", True),
    Quality("dom7", (0, 4, 7, 10), (0, 2, 4, 6), "7", -0.02, "dominant 7th", True),
    Quality("maj7", (0, 4, 7, 11), (0, 2, 4, 6), "maj7", -0.02, "major", True),
    Quality("min7", (0, 3, 7, 10), (0, 2, 4, 6), "m7", -0.02, "minor", True),
    Quality("maj6", (0, 4, 7, 9), (0, 2, 4, 5), "6", -0.05, "major"),
    Quality("min6", (0, 3, 7, 9), (0, 2, 4, 5), "m6", -0.05, "minor"),
    Quality("minmaj7", (0, 3, 7, 11), (0, 2, 4, 6), "m(maj7)", -0.05, "minor"),
    # Root and fifth only (rock guitar); a melody note over it must not turn it into a sus chord.
    Quality("power", (0, 7), (0, 4), "5", -0.25, "power"),
    Quality("sus4", (0, 5, 7), (0, 3, 4), "sus4", -0.06, "sus4", True),
    Quality("dom7sus4", (0, 5, 7, 10), (0, 3, 4, 6), "7sus4", -0.06, "sus4"),
    Quality("sus2", (0, 2, 7), (0, 1, 4), "sus2", -0.08, "sus2"),
    Quality("dim", (0, 3, 6), (0, 2, 4), "dim", -0.04, "diminished", True),
    Quality("hdim7", (0, 3, 6, 10), (0, 2, 4, 6), "m7(♭5)", -0.04, "half-diminished"),
    Quality("dim7", (0, 3, 6, 9), (0, 2, 4, 6), "dim7", -0.04, "diminished"),
    Quality("aug", (0, 4, 8), (0, 2, 4), "aug", -0.04, "augmented", True),
    Quality("aug7", (0, 4, 8, 10), (0, 2, 4, 6), "aug7", -0.05, "augmented"),
    Quality("augmaj7", (0, 4, 8, 11), (0, 2, 4, 6), "aug(maj7)", -0.06, "augmented"),
    Quality("quartal", (0, 5, 10), (0, 3, 6), "", -0.08, "quartal"),
    Quality("quartal4", (0, 5, 10, 3), (0, 3, 6, 2), "", -0.09, "quartal"),
    # Augmented triad a whole tone above the bass (E+/D): D7(9,#11) without its third.
    Quality("blackadder", (0, 2, 6, 10), (0, 1, 3, 6), "", -0.08, "blackadder"),
)
QUALITY = {q.name: q for q in QUALITIES}
# Interval above the root -> degree name of a tension, per what the chord already holds.
DEGREE_NAMES = {0: "1", 1: "♭9", 2: "9", 3: "♯9", 4: "3", 5: "11", 6: "♯11", 7: "5", 8: "♭13", 9: "13", 10: "♭7",
                11: "7"}
TENSION_LETTERS = {1: 1, 2: 1, 3: 1, 5: 3, 6: 3, 8: 5, 9: 5}


# --- front end ---------------------------------------------------------------------------------------------------

def mono_from_blocks(blocks, rate: int) -> np.ndarray:
    """Mono at SR from ``[frames, channels]`` float blocks at ``rate``."""
    parts = [np.asarray(block, dtype=np.float32).mean(axis=1) for block in blocks]
    mono = np.nan_to_num(np.concatenate(parts) if parts else np.zeros(0, np.float32), nan=0.0, posinf=0.0,
                         neginf=0.0)
    if not len(mono):
        raise ValueError("The audio has no samples")
    if rate != SR:
        g = math.gcd(int(rate), SR)
        mono = resample_poly(mono, SR // g, int(rate) // g).astype(np.float32)
    return mono


def read_mono(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return mono_from_blocks([audio], rate)


def _fine_map() -> np.ndarray:
    """Linear FFT bins -> tenth-of-a-semitone bins from half a semitone below MIDI_LOW to half above MIDI_HIGH, each
    FFT bin spread with a triangle as wide as the coarser of the two grids (low bins are wider than a tenth)."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    centres = MIDI_LOW - 0.5 + np.arange(NOTES * FINE + 1) / FINE  # bin 10 n + 5 sits on note n
    out = np.zeros((len(centres), len(freqs)), np.float32)
    df = SR / N_FFT
    for j in range(1, len(freqs)):
        f = freqs[j]
        position = 69 + 12 * math.log2(f / 440.0)
        if position < centres[0] - 2 or position > centres[-1] + 2:
            continue
        lo = max(f - df / 2, 1e-3)
        width = max(1.0 / FINE, 12 * math.log2((f + df / 2) / lo))
        near = np.flatnonzero(np.abs(centres - position) < width)
        out[near, j] = 1 - np.abs(centres[near] - position) / width
    return out


def _note_dictionary() -> np.ndarray:
    """[semitone bin, note]: each note's partials at decaying amplitude, placed on the nearest semitone."""
    out = np.zeros((NOTES, NOTES))
    for note in range(NOTES):
        for h in range(1, HARMONICS + 1):
            row = note + int(round(12 * math.log2(h)))
            if row >= NOTES:
                break
            out[row, note] += HARMONIC_DECAY ** (h - 1)
    return out / np.linalg.norm(out, axis=0, keepdims=True)


@dataclass
class Spectra:
    notes: np.ndarray  # [frame, 88] note salience
    level_db: np.ndarray  # [frame] frame level
    tuning: Optional[float]  # semitones; None for silence


def _stft(mono: np.ndarray):
    """``(magnitude, frames)`` per chunk of 128 centred STFT frames."""
    window = np.hanning(N_FFT).astype(np.float32)
    padded = np.concatenate((np.zeros(N_FFT // 2, np.float32), mono, np.zeros(N_FFT // 2, np.float32)))
    count = max(1, 1 + (len(padded) - N_FFT) // HOP)
    for first in range(0, count, 128):
        index = np.minimum(np.arange(first, min(count, first + 128))[:, None] * HOP + np.arange(N_FFT)[None],
                           len(padded) - 1)
        frames = padded[index]
        yield np.abs(np.fft.rfft(frames * window, axis=1)).astype(np.float32), frames


def _semitone_map(fine_map: np.ndarray, offset: int) -> np.ndarray:
    """[FFT bin, note]: the fine map summed over a triangle of +-half a semitone around each tuned note."""
    kernel = 1 - np.abs(np.arange(-FINE // 2, FINE // 2 + 1)) / (FINE / 2 + 1)
    out = np.zeros((fine_map.shape[1], NOTES), np.float32)
    for note in range(NOTES):
        cols = np.arange(-FINE // 2, FINE // 2 + 1) + note * FINE + FINE // 2 + offset
        valid = (cols >= 0) & (cols < fine_map.shape[0])
        out[:, note] = fine_map[cols[valid]].T @ kernel[valid]
    return out


def spectra(mono: np.ndarray) -> Spectra:
    """Note saliences per frame. Two STFT passes (tuning first) keep memory at 88 values per frame."""
    fine_map = _fine_map()
    profile, level = np.zeros(FINE), []
    for magnitude, frames in _stft(mono):
        fine = magnitude @ fine_map.T
        profile += fine[:, :NOTES * FINE].reshape(len(fine), NOTES, FINE).sum((0, 1))
        level.append(10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12))
    level = np.concatenate(level)
    # Tuning: the tenth of a semitone where the song's spectrum peaks, folded over all notes.
    offset = int(np.argmax(profile)) - FINE // 2 if profile.max() > 0 else 0
    tuning = offset / FINE if profile.max() > 0 else None
    to_notes = _semitone_map(fine_map, offset)
    semis = np.concatenate([magnitude @ to_notes for magnitude, _ in _stft(mono)])
    # Whitening over +-1 octave: subtract the running mean, divide by the running deviation, keep the positive part.
    size = 2 * WHITEN_SEMITONES + 1
    pad = np.pad(semis.astype(np.float64), ((0, 0), (WHITEN_SEMITONES, WHITEN_SEMITONES)), mode="edge")
    first = np.concatenate((np.zeros((len(pad), 1)), np.cumsum(pad, axis=1)), axis=1)
    second = np.concatenate((np.zeros((len(pad), 1)), np.cumsum(pad ** 2, axis=1)), axis=1)
    mean = (first[:, size:] - first[:, :-size]) / size
    std = np.sqrt(np.maximum((second[:, size:] - second[:, :-size]) / size - mean ** 2, 0))
    white = np.maximum((semis - mean) / np.maximum(std, 1e-9), 0).astype(np.float32)
    dictionary = _note_dictionary()
    notes = np.zeros_like(white)
    loud = level > level.max() - SILENT_DB
    for frame in np.flatnonzero(loud):
        if white[frame].any():
            notes[frame] = nnls(dictionary, white[frame].astype(np.float64), maxiter=400)[0]
    return Spectra(notes, level, tuning)


def _register_weights(low: int, high: int) -> np.ndarray:
    midi = np.arange(MIDI_LOW, MIDI_HIGH + 1)
    inside = (midi >= low) & (midi <= high)
    weights = np.zeros(NOTES)
    weights[inside] = np.sin(np.pi * (midi[inside] - low + 0.5) / (high - low + 1)) ** 2
    return weights


def chromas(notes: np.ndarray) -> tuple:
    """``(treble chroma, bass chroma)`` per frame."""
    pcs = (np.arange(MIDI_LOW, MIDI_HIGH + 1)) % 12
    fold = np.zeros((NOTES, 12))
    fold[np.arange(NOTES), pcs] = 1
    treble = (notes * _register_weights(*TREBLE_RANGE)) @ fold
    bass = (notes * _register_weights(*BASS_RANGE)) @ fold
    return treble, bass


# --- beats -------------------------------------------------------------------------------------------------------

def onset_envelope(mono: np.ndarray) -> np.ndarray:
    """Positive log-band spectral flux every ONSET_HOP samples, local mean removed, scaled to unit deviation."""
    window = np.hanning(ONSET_FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(ONSET_FFT, 1 / SR)
    edges = np.geomspace(40.0, 10000.0, 41)
    bands = np.zeros((40, len(freqs)), np.float32)
    for b in range(40):
        bands[b, (freqs >= edges[b]) & (freqs < edges[b + 1])] = 1
    padded = np.concatenate((np.zeros(ONSET_FFT // 2, np.float32), mono, np.zeros(ONSET_FFT // 2, np.float32)))
    count = max(2, 1 + (len(padded) - ONSET_FFT) // ONSET_HOP)
    logs = []
    for first in range(0, count, 2048):
        index = np.minimum(np.arange(first, min(count, first + 2048))[:, None] * ONSET_HOP
                           + np.arange(ONSET_FFT)[None], len(padded) - 1)
        power = np.abs(np.fft.rfft(padded[index] * window, axis=1)) ** 2
        logs.append(np.log1p(1000 * (power @ bands.T)))
    logs = np.concatenate(logs)
    flux = np.concatenate(([0.0], np.maximum(np.diff(logs, axis=0), 0).sum(1)))
    width = max(1, min(int(round(0.5 * SR / ONSET_HOP)), len(flux)))
    local = np.convolve(flux, np.ones(width) / width, mode="same")
    flux = np.maximum(flux - local, 0)
    deviation = flux.std()
    return flux / deviation if deviation > 0 else flux


def tempo_period(envelope: np.ndarray) -> Optional[float]:
    """Beat period in onset frames: the autocorrelation peak weighted by a log-Gaussian around 120 BPM; None when the
    envelope is shorter than the shortest period it could hold twice."""
    rate = SR / ONSET_HOP
    centred = envelope - envelope.mean()
    lags = np.arange(int(0.25 * rate), min(int(2.0 * rate), len(centred) // 2) + 1)
    if not len(lags):
        return None
    spectrum = np.fft.rfft(centred, 2 * len(centred))
    correlation = np.fft.irfft(np.abs(spectrum) ** 2)[:len(centred)]
    bpm = 60.0 * rate / lags
    weight = np.exp(-0.5 * (np.log2(bpm / TEMPO_CENTRE_BPM) / TEMPO_SPREAD_OCTAVES) ** 2)
    scores = correlation[lags] * weight
    return float(lags[int(np.argmax(scores))])


def beat_times(mono: np.ndarray) -> np.ndarray:
    """Beat times in seconds by Ellis's dynamic programme over the onset envelope: none for silence, a 0.5 s grid for
    a clip too short to hold a tempo."""
    envelope = onset_envelope(mono)
    rate = SR / ONSET_HOP
    if not envelope.any():
        return np.zeros(0)
    period = tempo_period(envelope)
    if period is None:
        return np.arange(0.0, len(mono) / SR, 0.5)
    sigma = period / 32
    taps = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    local = np.convolve(envelope, np.exp(-0.5 * (taps / max(sigma, 1e-3)) ** 2), mode="same")
    offsets = np.arange(-int(round(2 * period)), -int(round(period / 2)) + 1)
    penalty = -BEAT_TIGHTNESS * np.log(-offsets / period) ** 2
    score = local.copy()
    back = np.full(len(local), -1)
    for t in range(len(local)):
        candidates = t + offsets
        valid = candidates >= 0
        if valid.any():
            prior = score[candidates[valid]] + penalty[valid]
            best = int(np.argmax(prior))
            if prior[best] > 0:
                score[t] = local[t] + prior[best]
                back[t] = candidates[valid][best]
    # The last beat: the best-scoring local maximum in the final period.
    tail = np.arange(max(0, len(score) - int(period)), len(score))
    t = int(tail[np.argmax(score[tail])])
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    return np.array(beats[::-1], dtype=np.float64) / rate


# --- bars --------------------------------------------------------------------------------------------------------

def _change(values: np.ndarray, k: int) -> np.ndarray:
    """Per beat, 1 - cosine between the mean of the k beats from it and of the k beats before it."""
    n = len(values)
    out = np.zeros(n)
    for i in range(1, n):
        before, after = values[max(0, i - k):i].mean(0), values[i:min(n, i + k)].mean(0)
        norm = np.linalg.norm(before) * np.linalg.norm(after)
        out[i] = 1.0 - before @ after / norm if norm > 0 else 0.0
    return out


def _standard(values: np.ndarray) -> np.ndarray:
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else values * 0.0


def low_onsets(notes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Per beat, the strongest rise of the low register's (A0-G♯2) note salience within 50 ms of the beat."""
    low = notes[:, :24].sum(1)
    rise = np.maximum(np.diff(low, prepend=low[:1]), 0.0)
    times = np.arange(len(low)) * FRAME_SEC
    return np.array([rise[(times >= t - 0.05) & (times < t + 0.05)].max(initial=0.0) for t in edges[:-1]])


def bar_positions(beat_treble: np.ndarray, beat_bass: np.ndarray, onsets: np.ndarray) -> list:
    """``(beats per bar, position in the bar)`` per beat: a Viterbi path over 2, 3 and 4 beats per bar, scoring the
    harmonic change (treble and bass chroma) and low-register onsets at each beat as evidence of a bar line (half of
    it on the half bar of 4). Changing the beats per bar costs METER_SWITCH at a bar line; cutting a bar short costs
    METER_RESTART."""
    n = len(beat_treble)
    if not n:
        return []
    evidence = (_standard(_change(beat_treble, METER_CONTEXT))
                + METER_BASS_WEIGHT * _standard(_change(beat_bass, METER_CONTEXT))
                + METER_ONSET_WEIGHT * _standard(onsets))
    states = [(m, q) for m in sorted(METER_PRIOR) for q in range(m)]
    index = {state: s for s, state in enumerate(states)}
    weight = np.array([1.0 if q == 0 else METER_HALF_BAR if m == 4 and q == 2 else METER_OFF_BEAT for m, q in states])
    last_beats = [index[(m, m - 1)] for m in sorted(METER_PRIOR)]
    score = weight * evidence[0] + np.array([METER_PRIOR[m] for m, _ in states])
    back = np.zeros((n, len(states)), int)
    for i in range(1, n):
        best = int(np.argmax(score))
        new = np.empty(len(states))
        for s, (m, q) in enumerate(states):
            options = [(score[index[(m, (q - 1) % m)]], index[(m, (q - 1) % m)])]
            if q == 0:
                options += [(score[k] - METER_SWITCH, k) for k in last_beats if states[k][0] != m]
                options.append((score[best] - METER_RESTART, best))
            value, back[i, s] = max(options)
            new[s] = value + weight[s] * evidence[i]
        score = new
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(score))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return [states[s] for s in path]


# --- keys --------------------------------------------------------------------------------------------------------

def _key_profiles() -> np.ndarray:
    return np.array([np.roll(p, root) for p in (MAJOR_PROFILE, MINOR_PROFILE) for root in range(12)])


def _in_key(c: Candidate, key: int) -> bool:
    """Whether a key holds a chord: its scale (natural minor for a minor key), or a minor key's dominant or
    leading-tone chord on the raised seventh (Ⅴ, Ⅴ7, ⅶ°, ⅶ°7). Counting a minor key's three forms together would let
    it hold more chords than a major key."""
    tonic, _, scale = key_scale(key)
    tones = {(c.root + t) % 12 for t in c.quality.intervals}
    if tones <= set(scale):
        return True
    degree = (c.root - tonic) % 12
    return key_mode(key) == "minor" and tones <= {(tonic + s) % 12 for s in (0, 2, 3, 5, 7, 8, 11)} and (
        (degree == 7 and c.quality.name in ("maj", "dom7")) or (degree == 11 and c.quality.name in ("dim", "dim7")))


def chord_key_evidence(path: np.ndarray, cands: list) -> np.ndarray:
    """Per beat and key, from a chord path: KEY_CHORD_WEIGHT times the chord's weight as a degree of the key when the
    key holds it (_in_key)."""
    out = np.zeros((len(path), 24))
    table: dict = {}
    for i, index in enumerate(path):
        if index < 0:
            continue
        if index not in table:
            c = cands[index]
            table[index] = np.array([(MINOR_DEGREE_WEIGHT if k >= 12 else MAJOR_DEGREE_WEIGHT).get((c.root - k) % 12, 0.0)
                                     if _in_key(c, k) else 0.0 for k in range(24)])
        out[i] = KEY_CHORD_WEIGHT * table[index]
    return out


def key_path(beat_treble: np.ndarray, evidence: Optional[np.ndarray] = None) -> np.ndarray:
    """Key index (0-11 major, 12-23 minor) per beat: Viterbi over 16-beat window correlations, plus the window's mean
    of ``evidence`` (per beat and key) when given."""
    n = len(beat_treble)
    if not n:
        return np.zeros(0, int)
    cumulative = np.concatenate((np.zeros((1, 12)), np.cumsum(beat_treble, axis=0)))
    extra = None if evidence is None else np.concatenate((np.zeros((1, 24)), np.cumsum(evidence, axis=0)))
    half = KEY_WINDOW_BEATS // 2
    profiles = _key_profiles()
    profiles = profiles - profiles.mean(1, keepdims=True)
    profiles /= np.linalg.norm(profiles, axis=1, keepdims=True)
    emission = np.zeros((n, 24))
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half)
        window = cumulative[hi] - cumulative[lo]
        centred = window - window.mean()
        norm = np.linalg.norm(centred)
        if norm > 0:
            emission[i] = profiles @ (centred / norm)
        if extra is not None and hi > lo:
            emission[i] += (extra[hi] - extra[lo]) / (hi - lo)
    score, back = emission[0].copy(), np.zeros((n, 24), int)
    for i in range(1, n):
        switch = score.max() - KEY_SWITCH_PENALTY
        stay = score >= switch
        back[i] = np.where(stay, np.arange(24), int(np.argmax(score)))
        score = np.where(stay, score, switch) + emission[i]
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(score))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def key_mode(key: int) -> str:
    """"major", "minor" or a church mode name."""
    return "major" if key < 12 else "minor" if key < 24 else MODE_ORDER[(key - 24) // 12]


def is_minor(key: int) -> bool:
    """A minor third over the tonic: minor, Dorian, Phrygian."""
    mode = key_mode(key)
    return mode == "minor" or (mode in CHURCH_MODES and CHURCH_MODES[mode][1] == "minor")


def modal_key(key: int, mode: str) -> int:
    """The key index of ``key``'s tonic in ``mode``."""
    return key if mode in ("major", "minor") else 24 + 12 * MODE_ORDER.index(mode) + key % 12


def segment_mode(span: np.ndarray, key: int) -> str:
    """"major" / "minor" or the church mode a key segment (its per-beat treble chroma) reads as: the mode whose
    characteristic tone outweighs the tone it replaces by more than MODE_RATIO, the larger such ratio winning."""
    family = "minor" if key >= 12 else "major"
    energy = span.sum(0) if len(span) else np.zeros(12)
    tonic = key % 12
    ratios = {mode: energy[(tonic + mark) % 12] / max(energy[(tonic + plain) % 12], 1e-12)
              for mode, (mark, plain) in MODE_MARKERS[family].items()}
    best = max(ratios, key=ratios.get)
    return best if ratios[best] > MODE_RATIO else family


SCALE_NAMES = {"major": "Ionian (major)", "minor": "Aeolian (natural minor)", "dorian": "Dorian",
               "phrygian": "Phrygian", "lydian": "Lydian", "mixolydian": "Mixolydian"}


def modal_keys(keys: np.ndarray, beat_treble: np.ndarray) -> np.ndarray:
    """The key path with each segment of one key read in the mode the whole segment reads as (segment_mode). A mode
    used only in places stays a major or minor key, its chords borrowed from that mode."""
    out = keys.copy()
    start = 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[start]:
            out[start:i] = modal_key(int(keys[start]), segment_mode(beat_treble[start:i], int(keys[start])))
            start = i
    return out


def key_scale(key: int) -> tuple:
    """``(tonic pitch class, "major" / "minor" by the third, scale pitch classes)``; a minor key's scale adds the
    raised 7th (harmonic minor) for chord-scale membership elsewhere, not here."""
    tonic, mode = key % 12, key_mode(key)
    intervals = MAJOR_SCALE if mode == "major" else MINOR_SCALE if mode == "minor" else CHURCH_MODES[mode][0]
    return tonic, "minor" if is_minor(key) else "major", tuple((tonic + i) % 12 for i in intervals)


def key_name(key: int) -> str:
    """"D major", "A minor", "E Phrygian"."""
    mode = key_mode(key)
    return f"{_tonic_name(key)} {mode if mode in ('major', 'minor') else mode.capitalize()}"


# --- spelling ----------------------------------------------------------------------------------------------------

def _tonic_spelling(key: int) -> tuple:
    name = _tonic_name(key)
    return name[0], {"♭": -1, "♯": 1}.get(name[1:], 0)


def scale_spelling(key: int) -> dict:
    """{pitch class: (letter, alteration)} of the key's diatonic scale."""
    letter, alter = _tonic_spelling(key)
    tonic, _, scale = key_scale(key)
    start = LETTERS.index(letter)
    out = {}
    for step, pc in enumerate(scale):
        name = LETTERS[(start + step) % 7]
        out[pc] = (name, (pc - NATURAL[name] + 6) % 12 - 6)
    return out


def note_name(letter: str, alter: int) -> str:
    return letter + ACCIDENTAL.get(alter, "")


# Letter steps above the tonic of a degree outside a key's scale, as roman() numbers it: ♭Ⅱ, ♭Ⅲ / ♮Ⅲ, ♯Ⅳ, ♭Ⅵ / ♮Ⅵ,
# ♭Ⅶ / ♮Ⅶ in any mode.
DEGREE_STEPS = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 5, 9: 5, 10: 6, 11: 6}


def _simplest(pc: int, flat: bool) -> tuple:
    for letter in LETTERS:
        if NATURAL[letter] == pc:
            return letter, 0
    for letter in LETTERS:
        if (pc - NATURAL[letter]) % 12 == (11 if flat else 1):
            return letter, -1 if flat else 1
    return "C", 0


def spell_from(root_letter: str, root_pc: int, interval: int, letter_steps: int) -> tuple:
    """Letter and alteration of the note ``interval`` semitones and ``letter_steps`` letters above a root; past a
    double accidental, the plainest name of that pitch."""
    letter = LETTERS[(LETTERS.index(root_letter) + letter_steps) % 7]
    pc = (root_pc + interval) % 12
    alter = (pc - NATURAL[letter] + 6) % 12 - 6
    return (letter, alter) if abs(alter) <= 2 else _simplest(pc, alter < 0)


def spell_root(pc: int, key: int, prefer: Optional[tuple] = None) -> tuple:
    """A chord root's or bass's letter and alteration: the key's own letter when diatonic, else ``prefer`` (letter,
    alteration) when given, else the degree's letter as roman() numbers it (bVI, #IV, natural VII ...)."""
    diatonic = scale_spelling(key)
    if pc in diatonic:
        return diatonic[pc]
    if prefer is not None and abs(prefer[1]) <= 2:
        return prefer
    tonic = key % 12
    letter, _ = _tonic_spelling(key)
    degree = (pc - tonic) % 12
    return spell_from(letter, tonic, degree, DEGREE_STEPS[degree])


# --- chords ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    root: int
    quality: Quality
    bass: int  # pitch class
    role: str  # "root", "3rd", "5th", "7th", ..., or "outside"


def candidates() -> list:
    out = []
    for quality in QUALITIES:
        for root in range(12):
            tones = [(root + i) % 12 for i in quality.intervals]
            for index, tone in enumerate(tones):
                if quality.name in ("blackadder", "quartal", "quartal4") and index:
                    continue
                out.append(Candidate(root, quality, tone, _role(quality, index)))
            if quality.outside_bass:
                for bass in range(12):
                    if bass not in tones:
                        out.append(Candidate(root, quality, bass, "outside"))
    return out


def _role(quality: Quality, index: int) -> str:
    """The bass note's place in the chord: root, 3rd, 5th, 7th (or 2nd, 4th, 6th of sus and sixth chords)."""
    return "root" if index == 0 else {1: "2nd", 2: "3rd", 3: "4th", 4: "5th", 5: "6th", 6: "7th"}[
        quality.letters[index]]


def _templates(cands: list) -> tuple:
    treble = np.zeros((len(cands), 12))
    bass = np.zeros(len(cands), int)
    prior = np.zeros(len(cands))
    for i, c in enumerate(cands):
        for index, interval in enumerate(c.quality.intervals):
            treble[i, (c.root + interval) % 12] = 0.8 if index == 2 and interval == 7 else 1.0
        bass[i] = c.bass
        prior[i] = c.quality.prior - (0 if c.role == "root" else INVERSION_PENALTY if c.role != "outside"
                                      else OUTSIDE_BASS_PENALTY)
    treble /= np.linalg.norm(treble, axis=1, keepdims=True)
    return treble, bass, prior


def key_chord_bonus(cands: list, keys: np.ndarray) -> np.ndarray:
    """Per beat and candidate: KEY_DIATONIC_BONUS for a chord the beat's key holds, KEY_FUNCTIONAL_BONUS for one
    utils.harmony_function reads as borrowed, applied or Neapolitan in that key (without a next chord). An applied
    dominant counts only as a major triad or dominant 7th: an augmented 7th would outscore the plain augmented
    triad, which gets nothing."""
    groups = {(c.root, c.quality.name): None for c in cands}
    order = list(groups)
    member = np.array([order.index((c.root, c.quality.name)) for c in cands])
    bonus = {"diatonic": KEY_DIATONIC_BONUS, "modal_mixture": KEY_FUNCTIONAL_BONUS,
             "secondary_dominant": KEY_FUNCTIONAL_BONUS, "secondary_leading_tone": KEY_FUNCTIONAL_BONUS,
             "neapolitan": KEY_FUNCTIONAL_BONUS}
    tables = {}
    for key in set(int(k) for k in keys):
        categories = [harmony_function.classify(
            _function_chord(Candidate(root, QUALITY[name], root, "root"), key), *_key_of(key))["category"]
            for root, name in order]
        per_group = np.array([0.0 if category == "secondary_dominant" and name not in ("maj", "dom7")
                              else bonus.get(category, 0.0) for category, (_, name) in zip(categories, order)])
        tables[key] = per_group[member]
    return np.array([tables[int(k)] for k in keys]) if len(keys) else np.zeros((0, len(cands)))


def chord_path(beat_treble: np.ndarray, beat_bass: np.ndarray, silent: np.ndarray, cands: list,
               bonus: Optional[np.ndarray] = None) -> np.ndarray:
    """Candidate index per beat (-1 = no chord) by Viterbi over treble cosine + bass salience + prior, plus ``bonus``
    (per beat and candidate) when given."""
    n = len(beat_treble)
    treble, bass, prior = _templates(cands)
    bass_share = beat_bass / np.maximum(beat_bass.max(1, keepdims=True), 1e-9)
    # The bass sounds the chord's root more often than not, rootless voicings included: it counts as a chord tone.
    sounding = beat_treble / np.maximum(beat_treble.max(1, keepdims=True), 1e-9) + BASS_IN_CHORD * bass_share
    norms = np.linalg.norm(sounding, axis=1, keepdims=True)
    unit = np.divide(sounding, norms, out=np.zeros_like(sounding), where=norms > 0)
    emission = unit @ treble.T + BASS_WEIGHT * bass_share[:, bass] + prior[None]
    if bonus is not None:
        emission = emission + bonus
    emission = np.concatenate((emission, np.where(silent, 10.0, -10.0)[:, None]), axis=1)
    count = emission.shape[1]
    score, back = emission[0].copy(), np.zeros((n, count), int)
    for i in range(1, n):
        best = int(np.argmax(score))
        switch = score[best] - CHORD_CHANGE_PENALTY
        stay = score >= switch
        back[i] = np.where(stay, np.arange(count), best)
        score = np.where(stay, score, switch) + emission[i]
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(score)) if n else 0
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return np.where(path == count - 1, -1, path)


def chord_scale(root: int, quality: Quality, key: int, next_root: Optional[int]) -> tuple:
    """``(scale pitch classes, name)`` a chord takes in its key: the key's mode on the root when every chord tone is
    in the key (a minor key also offers its raised 7th), a dominant's Mixolydian (with b9 and b13 toward a minor
    target), else the chord quality's own scale."""
    tonic, mode, scale = key_scale(key)
    tones = {(root + i) % 12 for i in quality.intervals}
    pool = set(scale) | ({(tonic + 11) % 12} if key_mode(key) == "minor" else set())
    if tones <= pool and root in pool:
        if tones <= set(scale):
            ordered = sorted(((pc - root) % 12 for pc in scale))
        else:
            harmonic = [(tonic + i) % 12 for i in (0, 2, 3, 5, 7, 8, 11)]
            ordered = sorted(((pc - root) % 12 for pc in harmonic))
        return tuple(ordered), _mode_name(ordered)
    if quality.name in ("dom7", "dom7sus4", "aug7"):
        target_minor = next_root is not None and (next_root - tonic) % 12 in ((2, 4, 9) if mode == "major" else
                                                                              (0, 5, 7))
        if target_minor or mode == "minor":
            return (0, 1, 4, 5, 7, 8, 10), "Mixolydian ♭9 ♭13"
        if (root - tonic) % 12 in (5, 10):
            return (0, 2, 4, 6, 7, 9, 10), "Lydian dominant"
        return (0, 2, 4, 5, 7, 9, 10), "Mixolydian"
    defaults = {"maj": ((0, 2, 4, 6, 7, 9, 11), "Lydian"), "maj7": ((0, 2, 4, 6, 7, 9, 11), "Lydian"),
                "maj6": ((0, 2, 4, 6, 7, 9, 11), "Lydian"), "min": ((0, 2, 3, 5, 7, 9, 10), "Dorian"),
                "min7": ((0, 2, 3, 5, 7, 9, 10), "Dorian"), "min6": ((0, 2, 3, 5, 7, 9, 10), "Dorian"),
                "minmaj7": ((0, 2, 3, 5, 7, 9, 11), "Melodic minor"), "hdim7": ((0, 2, 3, 5, 6, 8, 10), "Locrian ♮2"),
                "dim": ((0, 2, 3, 5, 6, 8, 9, 11), "Diminished"), "dim7": ((0, 2, 3, 5, 6, 8, 9, 11), "Diminished"),
                "aug": ((0, 2, 4, 6, 8, 10), "Whole tone"), "augmaj7": ((0, 2, 4, 6, 8, 9, 11), "Lydian augmented"),
                "sus4": ((0, 2, 4, 5, 7, 9, 10), "Mixolydian"), "sus2": ((0, 2, 4, 5, 7, 9, 10), "Mixolydian"),
                "quartal": ((0, 2, 3, 5, 7, 9, 10), "Dorian"), "quartal4": ((0, 2, 3, 5, 7, 9, 10), "Dorian"),
                "power": ((0, 2, 4, 5, 7, 9, 10), "Mixolydian"),
                "blackadder": ((0, 2, 4, 6, 8, 10), "Whole tone")}
    return defaults[quality.name]


def _mode_name(ordered: list) -> str:
    names = {(0, 2, 4, 5, 7, 9, 11): "Ionian", (0, 2, 3, 5, 7, 9, 10): "Dorian", (0, 1, 3, 5, 7, 8, 10): "Phrygian",
             (0, 2, 4, 6, 7, 9, 11): "Lydian", (0, 2, 4, 5, 7, 9, 10): "Mixolydian", (0, 2, 3, 5, 7, 8, 10): "Aeolian",
             (0, 1, 3, 5, 6, 8, 10): "Locrian", (0, 2, 3, 5, 7, 8, 11): "Harmonic minor",
             (0, 1, 4, 5, 7, 8, 10): "Mixolydian ♭9 ♭13", (0, 1, 3, 4, 6, 8, 9): "Altered ♭♭7",
             (0, 1, 3, 5, 6, 9, 10): "Locrian ♮6", (0, 2, 4, 5, 8, 9, 11): "Ionian ♯5",
             (0, 2, 3, 6, 7, 9, 10): "Dorian ♯4", (0, 3, 4, 6, 7, 9, 11): "Lydian ♯2"}
    return names.get(tuple(ordered), "Mode")


DOMINANT = ("dom7", "dom7sus4", "aug7")


def available_tensions(quality: Quality, scale: tuple) -> list:
    """Scale tones that are not chord tones and not a minor 9th above one (avoid notes), as tension intervals; on a
    dominant seventh only the third counts, so b9 and b13 stay available."""
    tones = set(quality.intervals)
    guarding = {t for t in tones if t in (3, 4)} if quality.name in DOMINANT else tones
    out = []
    for interval in (1, 2, 3, 5, 6, 8, 9):
        if interval in scale and interval not in tones and not any((interval - t) % 12 == 1 for t in guarding):
            out.append(interval)
    return out


def tension_name(interval: int, quality: Quality) -> str:
    """The degree a non-chord interval takes on this chord: #9 over a major third, b5 on a dominant seventh without
    its fifth and #5 on a major third without it (else #11 / b13), 6 / add9 on a chord without a seventh."""
    tones = set(quality.intervals)
    seventh = 10 in tones or 11 in tones or (9 in tones and quality.name == "dim7")
    if interval == 3 and 4 not in tones:
        return "♭3"
    if interval == 6 and 7 not in tones and 6 not in tones:
        return "♭5" if 4 in tones and 10 in tones else "♯11"
    if interval == 8 and 7 not in tones and 8 not in tones:
        return "♯5" if 4 in tones else "♭13"
    if interval == 9 and not seventh:
        return "6"
    if interval == 2 and not seventh:
        return "add9"
    return DEGREE_NAMES[interval]


def reading(intervals, root_letter: str, root_alter: int) -> str:
    """A chord name for a pitch set (intervals above a given root): third, fifth and seventh first, the rest as
    tensions; sus4 / sus2 only where they replace the third, else the missing third is written "no3"."""
    s = set(intervals) | {0}
    third = 4 if 4 in s else 3 if 3 in s else None
    fifth = 7 if 7 in s else 6 if third == 3 and 6 in s else 8 if third == 4 and 8 in s else None
    seventh = 10 if 10 in s else 11 if 11 in s else 9 if third == 3 and fifth == 6 and 9 in s else None
    sus = None
    if third is None:
        sus = 5 if 5 in s else 2 if 2 in s and fifth == 7 and seventh is None else None
    sixth = 9 if seventh is None and 9 in s and fifth != 6 else None
    used = {0, third, fifth, seventh, sus, sixth} - {None}
    name = note_name(root_letter, root_alter)
    if third == 3 and fifth == 6:
        name += {10: "m7(♭5)", 9: "dim7"}.get(seventh, "dim")
    elif third == 3:
        name += {10: "m7", 11: "m(maj7)"}.get(seventh, "m6" if sixth else "m")
    elif fifth == 8:
        name += {10: "aug7", 11: "aug(maj7)"}.get(seventh, "aug")
    else:
        name += {10: "7", 11: "maj7"}.get(seventh, "6" if sixth else "")
    if sus:
        name += "sus4" if sus == 5 else "sus2"
    names = []
    for i in sorted(s - used, key=lambda i: TENSION_LETTERS.get(i, 9)):
        if i == 6 and fifth is None:
            names.append("♭5" if third == 4 and seventh == 10 else "♯11")
        elif i == 8 and fifth is None:
            names.append("♯5" if third == 4 else "♭13")
        elif seventh is None and i == 9:
            names.append("6")
        else:
            names.append(DEGREE_NAMES[i])
    return with_tensions(name, names) + (" no3" if third is None and not sus else "")


def tertian(intervals, open_fifth: bool = False) -> Optional[str]:
    """The quality a pitch set (intervals above its bass) forms when it has a third and a seventh or sixth (a missing
    fifth taken as perfect), else None. With ``open_fifth``, a set without a third but with a perfect fifth also
    forms one: 7sus4, sus4, sus2 or a power chord."""
    s = set(intervals)
    third = 4 if 4 in s else 3 if 3 in s else None
    if third is None:
        if not open_fifth or 7 not in s:
            return None
        return "dom7sus4" if {5, 10} <= s else "sus4" if 5 in s else "sus2" if 2 in s else "power"
    fifth = 7 if 7 in s else 6 if third == 3 and 6 in s and 7 not in s else 8 if third == 4 and 8 in s else 7
    seventh = 10 if 10 in s else 11 if 11 in s else 9 if third == 3 and fifth == 6 and 9 in s else None
    if seventh is None:
        # A sixth chord needs its fifth: without it the set is a triad's inversion (Em/G is not G6).
        return ("maj6" if third == 4 else "min6") if 9 in s and 7 in s else None
    return {(4, 7, 10): "dom7", (4, 7, 11): "maj7", (3, 7, 10): "min7", (3, 7, 11): "minmaj7",
            (3, 6, 10): "hdim7", (3, 6, 9): "dim7", (4, 8, 10): "aug7", (4, 8, 11): "augmaj7"}.get((third, fifth,
                                                                                                   seventh))


def with_tensions(name: str, tensions: list) -> str:
    """``name`` with tensions in parentheses, joined into a parenthesis it already ends with (m7(♭5) -> m7(♭5,11))."""
    if not tensions:
        return name
    if name.endswith(")"):
        return f"{name[:-1]},{','.join(tensions)})"
    return f"{name}({','.join(tensions)})"


def _label(c: Candidate, tensions: list, key: int, next_root: Optional[int]) -> dict:
    q = c.quality
    prefer = None
    if q.name in ("dom7", "dom7sus4") and next_root is not None and (next_root - c.root) % 12 == 5:
        target = spell_root(next_root, key)
        letter = LETTERS[(LETTERS.index(target[0]) + 4) % 7]
        prefer = (letter, (c.root - NATURAL[letter] + 6) % 12 - 6)
    elif q.name in ("dim", "dim7", "hdim7") and next_root is not None and (next_root - c.root) % 12 == 1:
        target = spell_root(next_root, key)
        letter = LETTERS[(LETTERS.index(target[0]) + 6) % 7]
        prefer = (letter, (c.root - NATURAL[letter] + 6) % 12 - 6)
    root_letter, root_alter = spell_root(c.root, key, prefer)
    root_name = note_name(root_letter, root_alter)
    tension_text = [tension_name(i, q) for i in sorted(tensions, key=lambda i: TENSION_LETTERS.get(i, 9))]
    tones = [(c.root + i) % 12 for i in q.intervals]
    if q.name == "blackadder" or (q.name in ("aug", "aug7") and c.role in ("outside", "7th")
                                  and (c.bass + 2) % 12 in tones):
        # An augmented triad on the note a whole tone above the bass; the reading names it on the bass.
        bass_letter, bass_alter = (root_letter, root_alter) if q.name == "blackadder" else spell_root(c.bass, key)
        bass_name = note_name(bass_letter, bass_alter)
        upper = note_name(*spell_from(bass_letter, c.bass, 2, 1))
        pitch_set = [(t - c.bass) % 12 for t in tones] + [(c.root + t - c.bass) % 12 for t in tensions]
        base = f"{upper}aug/{bass_name}"
        return {"label": base, "base_chord": f"{upper}aug", "root": upper, "special": "blackadder",
                "reading": reading(pitch_set, bass_letter, bass_alter), "tension_names": tension_text,
                "bass": bass_name, "bass_role": "root" if q.name == "blackadder" else c.role, "inversion": None}
    if q.name in ("quartal", "quartal4"):
        stack = [note_name(*spell_from(root_letter, c.root, i, s)) for i, s in zip(q.intervals, q.letters)]
        base = f"{root_name} quartal ({'-'.join(stack)})"
        return {"label": base, "base_chord": base, "root": root_name, "special": "quartal",
                "reading": reading(list(q.intervals) + tensions, root_letter, root_alter), "tension_names": tension_text,
                "bass": root_name, "bass_role": "root", "inversion": 0}
    adds = [t for t in tension_text if t in ("6", "add9")]
    others = [t for t in tension_text if t not in ("6", "add9")]
    suffix = q.suffix
    if "6" in adds and "add9" in adds and q.name in ("maj", "min"):
        suffix, adds = suffix + "6(9)", []
    elif "6" in adds and q.name in ("maj", "min"):
        suffix, adds = suffix + "6", [a for a in adds if a != "6"]
    base = with_tensions(root_name + suffix, adds + others)
    if c.role == "outside":
        bass_letter, bass_alter = spell_root(c.bass, key)
        bass_name = note_name(bass_letter, bass_alter)
        pitch_set = [(c.root + i - c.bass) % 12 for i in q.intervals] + [(c.root + t - c.bass) % 12 for t in tensions]
        return {"label": f"{base}/{bass_name}", "base_chord": base, "root": root_name, "special": None,
                "reading": reading(pitch_set, bass_letter, bass_alter), "tension_names": tension_text,
                "bass": bass_name, "bass_role": "outside", "inversion": None}
    index = [(c.root + i) % 12 for i in q.intervals].index(c.bass)
    bass_name = note_name(*spell_from(root_letter, c.root, q.intervals[index], q.letters[index]))
    label = base if c.role == "root" else f"{base}/{bass_name}"
    return {"label": label, "base_chord": base, "root": root_name, "special": None, "reading": None,
            "tension_names": tension_text, "bass": bass_name, "bass_role": c.role,
            "inversion": 0 if c.role == "root" else index}


def roman(root: int, quality: Quality, key: int, next_root: Optional[int]) -> Optional[str]:
    tonic, mode, scale = key_scale(key)
    degree = (root - tonic) % 12
    numerals = {0: "I", 1: "♭II", 2: "II", 3: "♭III", 4: "III", 5: "IV", 6: "♯IV", 7: "V", 8: "♭VI", 9: "VI",
                10: "♭VII", 11: "VII"}
    if mode == "minor":
        numerals.update({3: "III", 8: "VI", 10: "VII", 4: "♮III", 9: "♮VI", 11: "♮VII"})
    numeral = numerals[degree]
    if quality.name in ("min", "min7", "min6", "minmaj7", "hdim7", "dim", "dim7"):
        numeral = numeral.lower()
    suffix = {"dim": "°", "dim7": "°7", "hdim7": "ø7", "aug": "+", "aug7": "+7", "dom7": "7", "maj7": "maj7",
              "min7": "7", "sus4": "sus4", "dom7sus4": "7sus4"}.get(quality.name, "")
    if quality.name in ("dom7", "dom7sus4") and next_root is not None and (next_root - root) % 12 == 5 \
            and (next_root - tonic) % 12 != 0 and next_root in scale:
        target = (next_root - tonic) % 12
        steps = [(pc - tonic) % 12 for pc in scale]
        third = steps[(steps.index(target) + 2) % 7]
        # The target's diatonic triad decides its case: V7/ii, V7/vi, V7/iv in minor.
        written = numerals[target].lower() if (third - target) % 12 == 3 else numerals[target]
        return f"V{suffix}/{written}"
    return numeral + suffix


def _tensions_of(c: Candidate, span: np.ndarray) -> list:
    """Non-chord intervals above the root whose treble level reaches TENSION_LEVEL of the strongest chord tone."""
    tones = {(c.root + i) % 12 for i in c.quality.intervals}
    level = max(span[t] for t in tones)
    if level <= 0:
        return []
    found = [(pc - c.root) % 12 for pc in range(12) if pc not in tones and pc != c.bass
             and span[pc] >= TENSION_LEVEL * level and (pc - c.root) % 12 in TENSION_LETTERS]
    return sorted(found, key=lambda i: (TENSION_LETTERS[i], i))


# A chord without a third and what it becomes with a minor (3) or major (4) third.
WITH_THIRD = {"power": {3: "min", 4: "maj"}, "sus4": {3: "min", 4: "maj"}, "sus2": {3: "min", 4: "maj"},
              "dom7sus4": {3: "min7", 4: "dom7"}}


def _on_bass(c: Candidate, span: np.ndarray, open_fifth: bool = False) -> Optional[Candidate]:
    """The chord that the chord's tones and sounding tensions form over its bass note (tertian()), or None."""
    found = _tensions_of(c, span)
    pitch_set = {(c.root + i - c.bass) % 12 for i in c.quality.intervals} | {(c.root + t - c.bass) % 12 for t in found}
    quality = tertian(pitch_set, open_fifth=open_fifth)
    return None if quality is None else Candidate(c.bass, QUALITY[quality], c.bass, "root")


def _with_bass(root: int, quality: Quality, bass: int) -> Candidate:
    tones = [(root + i) % 12 for i in quality.intervals]
    return Candidate(root, quality, bass, _role(quality, tones.index(bass)) if bass in tones else "outside")


def _open_chord(c: Candidate, span: np.ndarray, rows: Optional[np.ndarray]) -> Candidate:
    """A chord without a third becomes a triad (seventh) when the span holds a third at OPEN_THIRD_LEVEL of its chord
    tones, or when its suspended tone sounds in fewer than SUS_PERSISTENCE of its beats (a melody's passing note): a
    triad with the stronger third, else the power chord."""
    level = max(span[(c.root + i) % 12] for i in c.quality.intervals)
    thirds = {i: span[(c.root + i) % 12] for i in (3, 4)}
    third = max(thirds, key=thirds.get)
    passing = False
    if c.quality.name in ("sus4", "sus2", "dom7sus4") and SUS_PERSISTENCE > 0 and rows is not None and len(rows):
        sus = (c.root + (2 if c.quality.name == "sus2" else 5)) % 12
        others = [(c.root + i) % 12 for i in c.quality.intervals if (c.root + i) % 12 != sus]
        sounding = rows[:, sus] >= PERSIST_LEVEL * np.maximum(rows[:, others].max(1), 1e-12)
        passing = float(sounding.mean()) < SUS_PERSISTENCE
    if level <= 0 or not (thirds[third] >= OPEN_THIRD_LEVEL * level or passing):
        return c
    if thirds[third] > 0:
        return _with_bass(c.root, QUALITY[WITH_THIRD[c.quality.name][third]], c.bass)
    return _with_bass(c.root, QUALITY["power"], c.bass) if c.quality.name != "dom7sus4" else c


# Qualities whose tones repeat around the octave: semitones between their equal roots.
SYMMETRIC = {"dim7": 3, "aug": 4}


def _symmetric_root(c: Candidate, key: int, prev_root: Optional[int], next_root: Optional[int]) -> Candidate:
    """The root a diminished 7th (four equal roots) or an augmented triad (three) is named on, by weight: resolving to
    the next chord (a leading tone up a half step, a dominant down a fifth), shared with a neighbouring chord, in the
    bass, and how many of its tones the key's scale spells that way."""
    q = c.quality
    spelling = scale_spelling(key)
    if key_mode(key) == "minor":
        # A minor key spells its leading tone too (B in C minor), so its vii°7 is the one it spells.
        letter, alter = spelling[(key + 10) % 12]
        spelling[(key + 11) % 12] = (letter, alter + 1)
    resolution = 1 if q.name == "dim7" else 5

    def weight(root: int) -> float:
        letter, alter = spell_root(root, key)
        tones = [spell_from(letter, root, i, s) for i, s in zip(q.intervals, q.letters)]
        spelled = sum(spelling.get((root + i) % 12) == t for i, t in zip(q.intervals, tones))
        return (2.0 * (next_root is not None and (next_root - root) % 12 == resolution)
                + 1.5 * (root in (prev_root, next_root)) + 1.0 * (root == c.bass) + 0.25 * spelled
                + 0.01 * (root == c.root))

    best = max(((c.root + k * SYMMETRIC[q.name]) % 12 for k in range(12 // SYMMETRIC[q.name])), key=weight)
    return c if best == c.root else _with_bass(best, q, c.bass)


def describe(c: Candidate, span: np.ndarray, key: int, next_root: Optional[int],
             prev_root: Optional[int] = None) -> dict:
    """Names, tensions, chord scale and function of a chord over a span: its per-beat treble chroma rows (or their
    mean). A chord over a bass outside its tones becomes the chord on the bass when that reading has a third and a
    seventh or sixth (a rootless voicing); the slash form stays as its upper structure. ``_candidate`` is the chord
    as finally read and ``_tensions`` its tensions' pitch classes (analyze() takes both out)."""
    rows = span if span.ndim == 2 else None
    span = span.mean(0) if span.ndim == 2 else span
    upper = None
    if c.quality.name in SYMMETRIC:
        c = _symmetric_root(c, key, prev_root, next_root)
    if c.role != "root" and 3 not in c.quality.intervals and 4 not in c.quality.intervals:
        # A chord without a third has no settled root (Dsus4/G = Gsus2): the bass takes it before its third is read.
        rooted = _on_bass(c, span, open_fifth=True)
        if rooted is not None:
            if c.role == "outside":
                upper = _label(c, _tensions_of(c, span), key, next_root)["label"]
            c = rooted
    if c.quality.name in WITH_THIRD:
        c = _open_chord(c, span, rows)
    if c.role == "outside" and c.quality.name not in ("aug", "aug7"):
        rooted = _on_bass(c, span)
        if rooted is not None:
            upper = _label(c, _tensions_of(c, span), key, next_root)["label"]
            c = rooted
    elif c.role != "root" and c.quality.name not in SYMMETRIC:
        # An inversion that needs more tensions than the chord on its bass (Em(b9,11)/G vs G7(9,13)) is that chord.
        rooted = _on_bass(c, span)
        if rooted is not None and len(_tensions_of(rooted, span)) < len(_tensions_of(c, span)) + INVERSION_COMPLEXITY:
            c = rooted
    found = _tensions_of(c, span)
    scale, scale_name = chord_scale(c.root, c.quality, key, next_root)
    available = available_tensions(c.quality, scale)
    tones = {(c.root + i) % 12 for i in c.quality.intervals}
    norm = np.linalg.norm(span)
    template = np.zeros(12)
    template[list(tones)] = 1
    return {**_label(c, found, key, next_root), "upper_structure": upper,
            "quality": c.quality.name, "group": c.quality.group,
            "tensions": [{"degree": tension_name(i, c.quality), "available": i in available} for i in found],
            "available_tensions": [tension_name(i, c.quality) for i in available],
            "chord_scale": scale_name, "function": roman(c.root, c.quality, key, next_root),
            "confidence": round(float(span @ template / (norm * np.linalg.norm(template))), 3) if norm > 0 else 0.0,
            "_candidate": c, "_tensions": tuple((c.root + i) % 12 for i in found)}


# --- functions in the key ----------------------------------------------------------------------------------------

PIVOT_WINDOW_BEATS = KEY_WINDOW_BEATS // 2  # how far from a key change a pivot chord is looked for


def _tonic_name(key: int) -> str:
    return (MINOR_TONICS if is_minor(key) else MAJOR_TONICS)[key % 12]


def _function_chord(c: Candidate, key: int, root_name: Optional[str] = None) -> harmony_function.Chord:
    return harmony_function.Chord(c.root, c.quality.name, c.quality.intervals, c.quality.suffix,
                                  root_name or note_name(*spell_root(c.root, key)), c.bass)


def _key_of(key: int) -> tuple:
    """(tonic, mode, tonic name) as utils.harmony_function takes a key."""
    return key % 12, key_mode(key), _tonic_name(key)


def _functions(chords: list, read: list) -> None:
    """Degree name, category and functional label of every chord in its key (utils.harmony_function); special
    chords (quartal, Blackadder) get none."""
    usable = [None if r is None or chord.get("special") else r for r, chord in zip(read, chords)]
    found = harmony_function.classify_sequence(
        [None if r is None else _function_chord(r[0], r[1], chord["root"]) for r, chord in zip(usable, chords)],
        [None if r is None else _key_of(r[1]) for r in usable])
    for chord, r, f in zip(chords, read, found):
        if r is None:
            continue
        chord.update({"degree": f and f["degree"], "category": f and f["category"],
                      "functional_label": f and f["label"], "borrowed_from": f and f.get("source"),
                      "moll_dur": bool(f and f.get("moll_dur")), "also": f and f.get("also"), "pivot": None})


def _pivot_side(c: Candidate, tensions: tuple, key: int, prev_root: Optional[int], next_chord: Optional[Candidate],
                resolves: bool) -> dict:
    """The chord read in ``key``; the key being left reads it without its resolution into the new key."""
    next_root = next_chord.root if next_chord is not None and resolves else None
    if c.quality.name in SYMMETRIC:
        c = _symmetric_root(c, key, prev_root, next_root)
    following = None if next_chord is None or not resolves else _function_chord(next_chord, key)
    found = harmony_function.classify(_function_chord(c, key), *_key_of(key), following)
    intervals = sorted(((pc - c.root) % 12 for pc in tensions), key=lambda i: (TENSION_LETTERS.get(i, 9), i))
    return {"key": key_name(key), "label": _label(c, intervals, key, next_root)["label"],
            "degree": found["degree"], "functional_label": found["label"]}


def _pivots(chords: list, read: list, runs: list, keys: np.ndarray, window: int = PIVOT_WINDOW_BEATS) -> None:
    """At each key change: the last chord before the first one only the new key holds, when both keys hold it as a
    diatonic chord (a diminished 7th or augmented triad respelled for each key), gets both readings. A chord only
    the old key holds after it means it was not the turning point."""
    for i in range(1, len(keys)):
        if keys[i] == keys[i - 1]:
            continue
        old, new = int(keys[i - 1]), int(keys[i])
        near = [n for n, (index, first, last) in enumerate(runs)
                if read[n] is not None and not chords[n].get("special")
                and last > i - window and first < i + window]
        pivot = None
        for n in near:
            c = read[n][0]
            fits = [harmony_function.classify(_function_chord(c, k), *_key_of(k))["category"] == "diatonic"
                    for k in (old, new)]
            if fits[1] and not fits[0]:
                break
            pivot = n if all(fits) else None if fits[0] else pivot
        if pivot is None:
            continue
        prev_root = next((read[m][0].root for m in range(pivot - 1, -1, -1) if read[m] is not None), None)
        following = next((read[m][0] for m in range(pivot + 1, len(read)) if read[m] is not None), None)
        c, _, tensions = read[pivot]
        chords[pivot]["pivot"] = {"from": _pivot_side(c, tensions, old, prev_root, following, resolves=False),
                                  "to": _pivot_side(c, tensions, new, prev_root, following, resolves=True)}


# --- analysis ----------------------------------------------------------------------------------------------------

def _beat_edges(beats: np.ndarray, duration: float) -> np.ndarray:
    edges = [0.0] + [b for b in beats if 0.05 < b < duration - 0.05] + [duration]
    return np.array(edges)


def _subdivide(edges: np.ndarray, parts: int) -> np.ndarray:
    """Span edges with each span cut into ``parts`` equal parts."""
    if parts <= 1:
        return edges
    inner = [a + (b - a) * np.arange(parts) / parts for a, b in zip(edges[:-1], edges[1:])]
    return np.concatenate(inner + [edges[-1:]])


def _pool(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    times = np.arange(len(values)) * FRAME_SEC
    out = np.zeros((len(edges) - 1, values.shape[1]))
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        rows = np.flatnonzero((times >= a) & (times < b))
        if not len(rows):
            rows = [min(len(values) - 1, int(round(a / FRAME_SEC)))]
        out[i] = np.median(values[rows], axis=0)
    return out


def analyze(mono: np.ndarray) -> dict:
    """Beats, local keys and chords of a mono 22.05 kHz signal."""
    duration = len(mono) / SR
    spec = spectra(mono)
    treble, bass = chromas(spec.notes)
    beats = beat_times(mono)
    edges = _beat_edges(beats, duration)
    beat_treble, beat_bass = _pool(treble, edges), _pool(bass, edges)
    level = _pool(spec.level_db[:, None], edges)[:, 0]
    silent = (level < spec.level_db.max() - SILENT_DB) | (beat_treble.sum(1) <= 1e-9)
    keys = key_path(beat_treble)
    positions = bar_positions(beat_treble, beat_bass, low_onsets(spec.notes, edges))
    cands = candidates()
    path = chord_path(beat_treble, beat_bass, silent, cands)
    if KEY_CHORD_WEIGHT:
        keys = key_path(beat_treble, chord_key_evidence(path, cands))
    keys = modal_keys(keys, beat_treble)
    # The final chord path may run on parts of beats (chords that change faster than the beat tracker's beat).
    parts = max(1, int(CHORD_SUBDIVISION))
    grid = _subdivide(edges, parts)
    grid_treble, grid_bass = (beat_treble, beat_bass) if parts == 1 else (_pool(treble, grid), _pool(bass, grid))
    grid_silent = silent if parts == 1 else np.repeat(silent, parts)
    grid_keys = keys if parts == 1 else np.repeat(keys, parts)
    if KEY_DIATONIC_BONUS or KEY_FUNCTIONAL_BONUS or parts > 1:
        bonus = key_chord_bonus(cands, grid_keys) if KEY_DIATONIC_BONUS or KEY_FUNCTIONAL_BONUS else None
        path = chord_path(grid_treble, grid_bass, grid_silent, cands, bonus)
    key_segments = []
    for i, key in enumerate(keys):
        if key_segments and key_segments[-1]["_key"] == key:
            key_segments[-1]["end"] = round(float(edges[i + 1]), 3)
            continue
        tonic, family, scale = key_scale(int(key))
        spelling = scale_spelling(int(key))
        mode = key_mode(int(key))
        key_segments.append({"_key": int(key), "start": round(float(edges[i]), 3), "end": round(float(edges[i + 1]), 3),
                             "key": key_name(int(key)), "tonic": _tonic_name(int(key)), "mode": family,
                             "church_mode": {"major": "ionian", "minor": "aeolian"}.get(mode, mode),
                             "scale": [note_name(*spelling[pc]) for pc in scale], "scale_name": SCALE_NAMES[mode]})
    runs = []
    for i, index in enumerate(path):
        if runs and runs[-1][0] == index:
            runs[-1][2] = i + 1
        else:
            runs.append([int(index), i, i + 1])
    chords, read = [], []  # read: (the chord as finally read, its key, tension pitch classes), None for "N"
    prev_root = None
    for n, (index, first, last) in enumerate(runs):
        start, end = float(grid[first]), float(grid[last])
        if index < 0:
            chords.append({"start": round(start, 3), "end": round(end, 3), "label": "N", "quality": None})
            read.append(None)
            continue
        key = int(np.bincount(grid_keys[first:last]).argmax())
        next_root = next((cands[r[0]].root for r in runs[n + 1:] if r[0] >= 0), None)
        described = describe(cands[index], grid_treble[first:last], key, next_root, prev_root)
        final, tensions = described.pop("_candidate"), described.pop("_tensions")
        prev_root = final.root
        chords.append({"start": round(start, 3), "end": round(end, 3), **described})
        read.append((final, key, tensions))
    _functions(chords, read)
    _pivots(chords, read, runs, grid_keys, PIVOT_WINDOW_BEATS * parts)
    for segment in key_segments:
        segment.pop("_key")
    meters = [m for m, _ in positions]
    beat_set = set(beats.tolist())
    return {"duration": round(duration, 3),
            "tuning_semitones": None if spec.tuning is None else round(spec.tuning, 2),
            "tempo_bpm": round(60.0 / float(np.median(np.diff(beats))), 1) if len(beats) > 1 else None,
            "beats": [round(float(b), 3) for b in beats],
            "beats_per_bar": max(set(meters), key=meters.count) if len(beats) > 1 else None,
            "downbeats": [round(float(edges[i]), 3) for i, (_, q) in enumerate(positions)
                          if q == 0 and len(beats) > 1 and float(edges[i]) in beat_set],
            "keys": key_segments, "chords": chords}


def analyze_file(path: str) -> dict:
    return analyze(read_mono(path))
