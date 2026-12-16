"""Notes of a single sung or played melody line: YIN pitch every 10 ms, then stable-pitch segments split at
re-articulations (a 6 dB rise) and gaps; two notes of the same pitch with neither read as one. Polyphonic input
(chords, a band) is not supported: YIN follows one periodicity at a time."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import medfilt, resample_poly

SR = 16000
HOP = 160
WINDOW = 512
FMIN, FMAX = 65.0, 1050.0
YIN_THRESHOLD = 0.15
VOICED_MAX = 0.35
SILENCE_DB = 40.0  # below the loudest frame
SILENCE_FLOOR_DBFS = -60.0
SAME_NOTE = 0.7  # semitones
ONSET_RISE_DB = 6.0
MIN_NOTE_SEC = 0.06
CHUNK_FRAMES = 1024


def _resample(mono: np.ndarray, rate: int) -> np.ndarray:
    mono = np.asarray(mono, dtype=np.float32)
    if rate == SR:
        return mono
    g = math.gcd(int(rate), SR)
    return resample_poly(mono, SR // g, int(rate) // g).astype(np.float32)


def _cmnd(frames: np.ndarray, lag_max: int) -> np.ndarray:
    """YIN's cumulative mean normalized difference per frame (1 where the frame holds no energy)."""
    head = frames[:, :WINDOW]
    size = 1 << int(np.ceil(np.log2(frames.shape[1] + WINDOW)))
    corr = np.fft.irfft(np.conj(np.fft.rfft(head, size)) * np.fft.rfft(frames, size), size)[:, :lag_max + 1]
    energy = np.concatenate((np.zeros((len(frames), 1)), np.cumsum(frames ** 2, axis=1)), axis=1)
    lags = np.arange(lag_max + 1)
    shifted = energy[:, lags + WINDOW] - energy[:, lags]
    diff = np.maximum(energy[:, WINDOW:WINDOW + 1] + shifted - 2 * corr, 0)
    cumulative = np.cumsum(diff[:, 1:], axis=1)
    cmnd = np.ones_like(diff)
    cmnd[:, 1:] = np.where(cumulative > 1e-12, diff[:, 1:] * lags[1:] / np.maximum(cumulative, 1e-12), 1.0)
    return cmnd


def track(mono: np.ndarray, rate: int) -> tuple:
    """``(times, midi, level_db)`` per 10 ms frame; ``midi`` is NaN where the frame is unvoiced or quiet (40 dB
    under the loudest frame, or under -60 dBFS)."""
    x = _resample(mono, rate)
    lag_max = int(SR / FMIN)
    lag_min = int(SR / FMAX)
    span = WINDOW + lag_max
    x = np.concatenate((x, np.zeros(span, np.float32)))
    count = max(1, (len(x) - span) // HOP + 1)
    starts = np.arange(count) * HOP
    power = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    level = 10 * np.log10(np.maximum(power[starts + WINDOW] - power[starts], 0.0) / WINDOW + 1e-12)
    loud = (level > level.max() - SILENCE_DB) & (level > SILENCE_FLOOR_DBFS)
    midi = np.full(count, np.nan)
    for begin in range(0, count, CHUNK_FRAMES):
        rows = begin + np.flatnonzero(loud[begin:begin + CHUNK_FRAMES])
        if not rows.size:
            continue
        frames = np.stack([x[s:s + span] for s in starts[rows]]).astype(np.float64)
        for i, curve in zip(rows, _cmnd(frames, lag_max)):
            below = np.flatnonzero(curve[lag_min:] < YIN_THRESHOLD)
            if below.size:
                lag = lag_min + int(below[0])
                while lag + 1 <= lag_max and curve[lag + 1] < curve[lag]:
                    lag += 1
            else:
                lag = lag_min + int(np.argmin(curve[lag_min:]))
            if curve[lag] > VOICED_MAX:
                continue
            if 0 < lag < lag_max:
                a, b, c = curve[lag - 1], curve[lag], curve[lag + 1]
                denom = a - 2 * b + c
                lag = lag + (0.5 * (a - c) / denom if denom > 0 else 0.0)
            midi[i] = 69 + 12 * np.log2(SR / lag / 440.0)
    return starts / SR, midi, level


def notes(mono: np.ndarray, rate: int) -> list:
    """``[(onset_sec, offset_sec, midi)]`` of the melody line, MIDI rounded to semitones."""
    times, midi, level = track(mono, rate)
    voiced = np.isfinite(midi)
    smooth = midi.copy()
    if voiced.any():
        filled = np.where(voiced, midi, np.interp(np.arange(len(midi)), np.flatnonzero(voiced), midi[voiced]))
        smooth = np.where(voiced, medfilt(filled, 5), np.nan)
    rise = np.concatenate(([0.0], level[3:] - level[:-3], [0.0, 0.0]))[:len(level)]
    out, start, members = [], None, []

    def close(end):
        if start is not None and (end - start) * HOP / SR >= MIN_NOTE_SEC:
            out.append((round(start * HOP / SR, 3), round(end * HOP / SR, 3), int(round(float(np.median(members))))))

    for i, value in enumerate(smooth):
        if not np.isfinite(value):
            close(i)
            start, members = None, []
            continue
        if start is not None and (abs(value - np.median(members)) > SAME_NOTE or
                                  (rise[i] > ONSET_RISE_DB and i - start > 3)):
            close(i)
            start, members = None, []
        if start is None:
            start = i
        members.append(value)
    close(len(smooth))
    return out
