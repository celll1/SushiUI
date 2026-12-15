"""Audio measurements for the gallery media player.

Loudness follows ITU-R BS.1770-4 (K-weighting, gated integrated loudness, true
peak) and EBU Tech 3342 (loudness range). Every file-level function streams the
file in blocks, so memory is bounded by one block, not the song.
See docs/plans/MEDIA_PLAYER_DESIGN_2026-12.md §2 for the API contract.
"""
from __future__ import annotations

import io
import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf
from PIL import Image
from scipy import fft as scipy_fft
from scipy.signal import resample_poly, sosfilt

STANDARD = "ITU-R BS.1770-4"
TEMPO_METHOD = "spectral_flux_autocorrelation"
BLOCK_FRAMES = 1 << 17

_LOUDNESS_OFFSET = -0.691
_ABS_GATE_LUFS = -70.0
_REL_GATE_LU = -10.0
_LRA_REL_GATE_LU = -20.0
_HOP_SECONDS = 0.1
_MOMENTARY_HOPS = 4
_SHORT_TERM_HOPS = 30
_CURVE_MAX_VALUES = 20000
_CLIP_LEVEL = 0.999
_CLIP_MIN_RUN = 3
_TRUE_PEAK_OVERSAMPLE = 4
_TRUE_PEAK_CONTEXT = 32  # input samples; resample_poly(4, 1) reaches 10 per side
_TEMPO_BPM_RANGE = (60.0, 200.0)
_TEMPO_PRIOR_BPM = 120.0
_TEMPO_MIN_CONFIDENCE = 0.15
# RMS of the rectified, detrended flux. A steady 997 Hz sine measures 5e-4 (framing ripple that
# autocorrelates at 0.98); a 1 kHz click train at -62 dBFS measures 0.2.
_TEMPO_MIN_ONSET_RMS = 0.01
_SPECTROGRAM_DB_RANGE = (-100.0, 0.0)
_SPECTROGRAM_MAX_FRAMES_PER_COLUMN = 8
_SPECTROGRAM_CHUNK_FRAMES = 64

# matplotlib "magma" (CC0) at 17 evenly spaced stops; linear RGB interpolation stays within 2.3/255.
_MAGMA_STOPS = np.array([
    (0, 0, 4), (10, 8, 34), (29, 17, 71), (54, 16, 107), (81, 18, 124), (106, 28, 129),
    (131, 38, 129), (156, 46, 127), (183, 55, 121), (208, 65, 111), (231, 82, 99),
    (245, 107, 92), (252, 137, 97), (254, 167, 114), (254, 196, 136), (253, 226, 163),
    (252, 253, 191),
], dtype=np.float64)
_MAGMA_LUT = np.stack([
    np.interp(np.linspace(0.0, 1.0, 256), np.linspace(0.0, 1.0, len(_MAGMA_STOPS)), _MAGMA_STOPS[:, i])
    for i in range(3)
], axis=1).round().astype(np.uint8)


def _lufs(power) -> Optional[float]:
    power = float(power)
    return _LOUDNESS_OFFSET + 10.0 * math.log10(power) if power > 0.0 else None


def _db(value: float) -> Optional[float]:
    return 20.0 * math.log10(value) if value > 0.0 else None


def _power_for_lufs(lufs: float) -> float:
    return 10.0 ** ((lufs - _LOUDNESS_OFFSET) / 10.0)


def k_weighting_sos(sample_rate: float) -> np.ndarray:
    """BS.1770-4 pre-filter and RLB high-pass, bilinear-mapped from their analog prototypes for any rate."""
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sample_rate)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sample_rate)
    a0 = 1.0 + k / q + k * k
    highpass = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return np.array([shelf, highpass])


def channel_weights(channels: int) -> np.ndarray:
    """BS.1770 G_i: surrounds 1.41, LFE excluded (WAVE 5.1 order L R C LFE Ls Rs)."""
    if channels == 5:
        return np.array([1.0, 1.0, 1.0, 1.41, 1.41])
    if channels == 6:
        return np.array([1.0, 1.0, 1.0, 0.0, 1.41, 1.41])
    return np.ones(channels)


def read_blocks(path: str, block_frames: int = BLOCK_FRAMES, start: int = 0,
                frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yield float32 [n, channels] blocks; reads until EOF rather than trusting the header frame count."""
    with sf.SoundFile(path) as f:
        if start:
            f.seek(start)
        remaining = frames
        while remaining is None or remaining > 0:
            n = block_frames if remaining is None else min(block_frames, remaining)
            block = f.read(n, dtype="float32", always_2d=True)
            if not len(block):
                return
            if remaining is not None:
                remaining -= len(block)
            yield block


def iter_array_blocks(audio: np.ndarray, block_frames: int = BLOCK_FRAMES) -> Iterator[np.ndarray]:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    for i in range(0, len(audio), block_frames):
        yield audio[i:i + block_frames]


class SoundFileSource:
    """Audio readable by libsndfile. `frames` may be overridden by a decoded count (MP3 headers estimate it)."""

    random_access = True

    def __init__(self, path: str, frames: Optional[int] = None):
        info = sf.info(path)
        self.path = path
        self.sample_rate, self.channels = int(info.samplerate), int(info.channels)
        self.frames = int(info.frames) if frames is None else int(frames)
        self._file = None

    def blocks(self, start: int = 0, frames: Optional[int] = None,
               block_frames: int = BLOCK_FRAMES) -> Iterator[np.ndarray]:
        return read_blocks(self.path, block_frames, start, frames)

    def read(self, start: int, frames: int) -> np.ndarray:
        if self._file is None:
            self._file = sf.SoundFile(self.path)
        self._file.seek(start)
        return self._file.read(frames, dtype="float32", always_2d=True)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


# ---------------------------------------------------------------------------
# Waveform peaks
# ---------------------------------------------------------------------------

def build_base_peaks(blocks: Iterator[np.ndarray], bin_frames: int) -> Tuple[np.ndarray, int]:
    """Min/max per `bin_frames` samples per channel -> ([channels, bins, 2] float32, total frames).

    Blocks must hold a multiple of `bin_frames` samples except the last.
    """
    parts: List[np.ndarray] = []
    frames = 0
    channels = None
    for block in blocks:
        channels = block.shape[1]
        n = len(block)
        frames += n
        full = n // bin_frames
        if full:
            view = block[:full * bin_frames].reshape(full, bin_frames, channels)
            parts.append(np.stack([view.min(axis=1), view.max(axis=1)], axis=-1))
        if n % bin_frames:
            tail = block[full * bin_frames:]
            parts.append(np.stack([tail.min(axis=0), tail.max(axis=0)], axis=-1)[None])
    if channels is None:
        return np.zeros((1, 0, 2), np.float32), 0
    peaks = np.concatenate(parts, axis=0).transpose(1, 0, 2)
    return np.ascontiguousarray(peaks, dtype=np.float32), frames


def reduce_base_peaks(base: np.ndarray, bin_frames: int, start: int, end: int, buckets: int) -> np.ndarray:
    """Reduce cached base bins to `buckets` columns over samples [start, end).

    Needs (end - start) >= buckets * bin_frames. Bucket edges snap to the nearest
    base-bin edge, so every bin lands in exactly one bucket.
    """
    edges = start + (np.arange(buckets + 1, dtype=np.int64) * (end - start)) // buckets
    bins = np.rint(edges / bin_frames).astype(np.int64)
    bins = np.clip(bins, 0, base.shape[1])
    window = base[:, bins[0]:bins[-1]]
    offsets = bins[:-1] - bins[0]
    mins = np.minimum.reduceat(window[:, :, 0], offsets, axis=1)
    maxs = np.maximum.reduceat(window[:, :, 1], offsets, axis=1)
    return np.stack([mins, maxs], axis=-1)


def segment_peaks(source, start: int, end: int, buckets: int) -> np.ndarray:
    """Exact min/max per bucket from samples [start, end) read from the source."""
    return samples_to_peaks(source.read(start, end - start), buckets, source.channels)


def samples_to_peaks(data: np.ndarray, buckets: int, channels: int) -> np.ndarray:
    n = len(data)
    if n == 0:
        return np.zeros((channels, buckets, 2), np.float32)
    # An empty bucket (fewer samples than buckets) holds the sample at its start.
    edges = (np.arange(buckets, dtype=np.int64) * n) // buckets
    mins = np.minimum.reduceat(data, edges, axis=0).T
    maxs = np.maximum.reduceat(data, edges, axis=0).T
    return np.stack([mins, maxs], axis=-1)


def merge_peak_channels(peaks: np.ndarray) -> np.ndarray:
    return np.stack([peaks[:, :, 0].min(axis=0), peaks[:, :, 1].max(axis=0)], axis=-1)[None]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

class _LoudnessMeter:
    """K-weighted, channel-weighted mean power per 100 ms hop."""

    def __init__(self, sample_rate: int, channels: int):
        self.sos = k_weighting_sos(sample_rate)
        self.zi = np.zeros((self.sos.shape[0], 2, channels))
        self.weights = channel_weights(channels)
        self.hop = max(1, int(round(sample_rate * _HOP_SECONDS)))
        self.pending = np.zeros(0)
        self.energies: List[np.ndarray] = []

    def feed(self, block: np.ndarray) -> None:
        filtered, self.zi = sosfilt(self.sos, block.astype(np.float64), axis=0, zi=self.zi)
        power = np.square(filtered) @ self.weights
        if self.pending.size:
            power = np.concatenate((self.pending, power))
        hops = power.size // self.hop
        if hops:
            self.energies.append(power[:hops * self.hop].reshape(hops, self.hop).mean(axis=1))
        self.pending = power[hops * self.hop:]

    def hop_energies(self) -> np.ndarray:
        return np.concatenate(self.energies) if self.energies else np.zeros(0)


class _TruePeakMeter:
    """4x polyphase oversampled peak; block seams carry enough context to match a whole-signal resample."""

    def __init__(self, channels: int):
        c = _TRUE_PEAK_CONTEXT
        self.history = np.zeros((c, channels), np.float32)
        self.carry = np.zeros((0, channels), np.float32)
        self.peak = 0.0

    def _scan(self, segment: np.ndarray, lo: int, hi: int) -> None:
        if hi <= lo:
            return
        up = resample_poly(segment, _TRUE_PEAK_OVERSAMPLE, 1, axis=0)
        part = up[lo * _TRUE_PEAK_OVERSAMPLE:hi * _TRUE_PEAK_OVERSAMPLE]
        if part.size:
            self.peak = max(self.peak, float(np.abs(part).max()))

    def feed(self, block: np.ndarray) -> None:
        c = _TRUE_PEAK_CONTEXT
        self.carry = np.concatenate((self.carry, block))
        if len(self.carry) <= c:
            return
        segment = np.concatenate((self.history, self.carry))
        n = len(segment)
        self._scan(segment, c, n - c)
        self.history = segment[n - 2 * c:n - c]
        self.carry = segment[n - c:]

    def finish(self) -> float:
        segment = np.concatenate((self.history, self.carry))
        self._scan(segment, _TRUE_PEAK_CONTEXT, len(segment))
        self.carry = self.carry[:0]
        return self.peak


class _ClipCounter:
    """Samples inside runs of >= _CLIP_MIN_RUN consecutive |x| >= _CLIP_LEVEL, per channel, across blocks."""

    def __init__(self, channels: int):
        self.carry = np.zeros(channels, np.int64)
        self.count = 0

    def _close(self, run: int) -> int:
        return int(run) if run >= _CLIP_MIN_RUN else 0

    def feed(self, block: np.ndarray) -> None:
        mask = np.abs(block) >= _CLIP_LEVEL
        for ch in range(block.shape[1]):
            m = mask[:, ch]
            carry = int(self.carry[ch])
            if not m.any():
                self.count += self._close(carry)
                self.carry[ch] = 0
                continue
            d = np.diff(np.concatenate(([0], m.view(np.int8), [0])))
            starts = np.flatnonzero(d == 1)
            ends = np.flatnonzero(d == -1)
            lengths = ends - starts
            if starts[0] == 0:
                lengths[0] += carry
            else:
                self.count += self._close(carry)
            trailing = 0
            if ends[-1] == len(m):
                trailing = int(lengths[-1])
                lengths = lengths[:-1]
            self.count += int(lengths[lengths >= _CLIP_MIN_RUN].sum())
            self.carry[ch] = trailing

    def finish(self) -> int:
        for run in self.carry:
            self.count += self._close(int(run))
        self.carry[:] = 0
        return self.count


class _OnsetEnvelope:
    """Log-magnitude spectral flux of the mono mix at a 10 ms hop."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.hop = max(1, int(round(sample_rate * 0.01)))
        self.n_fft = 1 << int(math.ceil(math.log2(max(256.0, sample_rate * 0.04))))
        self.window = np.hanning(self.n_fft).astype(np.float32)
        self.scale = 2.0 / float(self.window.sum())
        self.buffer = np.zeros(0, np.float32)
        self.previous: Optional[np.ndarray] = None
        self.flux: List[np.ndarray] = []

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop

    def feed(self, mono: np.ndarray) -> None:
        buf = np.concatenate((self.buffer, mono))
        if len(buf) < self.n_fft:
            self.buffer = buf
            return
        count = 1 + (len(buf) - self.n_fft) // self.hop
        frames = np.lib.stride_tricks.sliding_window_view(buf, self.n_fft)[::self.hop][:count]
        mag = np.abs(np.fft.rfft(frames * self.window, axis=1)) * self.scale
        logmag = np.log1p(1000.0 * mag)
        if self.previous is None:
            diff = np.diff(logmag, axis=0, prepend=logmag[:1])
        else:
            diff = np.diff(logmag, axis=0, prepend=self.previous[None])
        self.flux.append(np.maximum(diff, 0.0).sum(axis=1))
        self.previous = logmag[-1]
        self.buffer = buf[count * self.hop:]

    def envelope(self) -> np.ndarray:
        return np.concatenate(self.flux) if self.flux else np.zeros(0)


def estimate_tempo(envelope: np.ndarray, frame_rate_hz: float) -> Optional[Dict[str, Any]]:
    """Autocorrelation of the onset envelope over 60-200 BPM with a one-octave log-normal prior at 120 BPM.

    Confidence is the normalised autocorrelation at the chosen lag; a weak envelope or a
    confidence below the threshold returns None.
    """
    lo_bpm, hi_bpm = _TEMPO_BPM_RANGE
    lag_min = int(math.floor(60.0 * frame_rate_hz / hi_bpm))
    lag_max = int(math.ceil(60.0 * frame_rate_hz / lo_bpm))
    n = len(envelope)
    if n < 2 * lag_max:
        return None
    win = int(round(frame_rate_hz)) | 1
    x = envelope - np.convolve(envelope, np.ones(win) / win, mode="same")
    x = np.maximum(x, 0.0)
    x = x - x.mean()
    energy = float(np.dot(x, x))
    if energy <= n * _TEMPO_MIN_ONSET_RMS ** 2:
        return None
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(x, nfft)
    acf = np.fft.irfft(spec * np.conj(spec), nfft)[:lag_max + 2]
    lags = np.arange(len(acf))
    r = (acf / (n - lags)) / (acf[0] / n)
    candidates = np.arange(lag_min, lag_max + 1)
    bpm = 60.0 * frame_rate_hz / candidates
    score = r[candidates] * np.exp(-0.5 * np.log2(bpm / _TEMPO_PRIOR_BPM) ** 2)
    best = int(candidates[int(np.argmax(score))])
    confidence = float(np.clip(r[best], 0.0, 1.0))
    if confidence < _TEMPO_MIN_CONFIDENCE:
        return None
    lag = float(best)
    if lag_min < best < lag_max:
        a, b, c = r[best - 1], r[best], r[best + 1]
        denom = a - 2.0 * b + c
        if denom < 0.0:
            lag += 0.5 * (a - c) / denom
    return {"bpm": round(float(60.0 * frame_rate_hz / lag), 2), "confidence": round(confidence, 3),
            "method": TEMPO_METHOD}


def short_term_curve(hop_energies: np.ndarray, max_values: int = _CURVE_MAX_VALUES) -> Dict[str, Any]:
    """Loudness of the 3 s window centred on i * hop_seconds (truncated at the file edges)."""
    k = len(hop_energies)
    stride = max(1, int(math.ceil(k / max(1, max_values - 1))))
    half = _SHORT_TERM_HOPS // 2
    centres = np.arange(0, k // stride + 1, dtype=np.int64) * stride if k else np.zeros(0, np.int64)
    lo = np.clip(centres - half, 0, k)
    hi = np.clip(centres + half, 0, k)
    cumulative = np.concatenate(([0.0], np.cumsum(hop_energies)))
    sums = cumulative[hi] - cumulative[lo]
    counts = hi - lo
    values = [_round(_lufs(s / c)) if c > 0 else None for s, c in zip(sums, counts)]
    return {"hop_seconds": round(stride * _HOP_SECONDS, 6), "window_seconds": _SHORT_TERM_HOPS * _HOP_SECONDS,
            "values": values}


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


def _sliding_mean(energies: np.ndarray, width: int) -> np.ndarray:
    if len(energies) < width:
        return np.zeros(0)
    cumulative = np.concatenate(([0.0], np.cumsum(energies)))
    return (cumulative[width:] - cumulative[:-width]) / width


def _gated_mean(blocks: np.ndarray, relative_lu: float) -> Optional[np.ndarray]:
    audible = blocks[blocks > _power_for_lufs(_ABS_GATE_LUFS)]
    if not audible.size:
        return None
    gated = audible[audible > audible.mean() * 10.0 ** (relative_lu / 10.0)]
    return gated if gated.size else None


class AudioAnalyzer:
    """Single streaming pass over float32 [n, channels] blocks."""

    def __init__(self, sample_rate: int, channels: int):
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.frames = 0
        self.loudness = _LoudnessMeter(sample_rate, channels)
        self.true_peak = _TruePeakMeter(channels)
        self.clips = _ClipCounter(channels)
        self.onsets = _OnsetEnvelope(sample_rate)
        self.peak = np.zeros(channels)
        self.sum = np.zeros(channels)
        self.sumsq = np.zeros(channels)
        self.cross = 0.0

    def feed(self, block: np.ndarray) -> None:
        if not len(block):
            return
        self.frames += len(block)
        self.loudness.feed(block)
        self.true_peak.feed(block)
        self.clips.feed(block)
        self.onsets.feed(block.mean(axis=1))
        b64 = block.astype(np.float64)
        self.peak = np.maximum(self.peak, np.abs(b64).max(axis=0))
        self.sum += b64.sum(axis=0)
        self.sumsq += np.einsum("ij,ij->j", b64, b64)
        if self.channels >= 2:
            self.cross += float(np.dot(b64[:, 0], b64[:, 1]))

    def result(self) -> Dict[str, Any]:
        frames = self.frames
        energies = self.loudness.hop_energies()
        momentary = _sliding_mean(energies, _MOMENTARY_HOPS)
        short_term = _sliding_mean(energies, _SHORT_TERM_HOPS)

        integrated_blocks = _gated_mean(momentary, _REL_GATE_LU)
        integrated = _lufs(integrated_blocks.mean()) if integrated_blocks is not None else None
        lra_blocks = _gated_mean(short_term, _LRA_REL_GATE_LU)
        lra = None
        if lra_blocks is not None:
            levels = _LOUDNESS_OFFSET + 10.0 * np.log10(lra_blocks)
            lra = float(np.percentile(levels, 95) - np.percentile(levels, 10))

        correlation = None
        if self.channels >= 2:
            denom = math.sqrt(self.sumsq[0] * self.sumsq[1])
            if denom > 0.0:
                correlation = float(np.clip(self.cross / denom, -1.0, 1.0))

        total = frames * self.channels
        rms = math.sqrt(float(self.sumsq.sum()) / total) if total else 0.0
        return {
            "duration": frames / self.sample_rate,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "standard": STANDARD,
            "integrated_lufs": _round(integrated),
            "loudness_range_lu": _round(lra),
            "momentary_max_lufs": _round(_lufs(momentary.max())) if momentary.size else None,
            "short_term_max_lufs": _round(_lufs(short_term.max())) if short_term.size else None,
            "sample_peak_dbfs": [_round(_db(float(p))) for p in self.peak],
            "true_peak_dbtp": _round(_db(self.true_peak.finish())),
            "rms_dbfs": _round(_db(rms)),
            "clipped_samples": self.clips.finish(),
            "dc_offset": [round(float(s / frames), 6) if frames else 0.0 for s in self.sum],
            "stereo_correlation": _round(correlation, 4),
            "short_term_loudness": short_term_curve(energies),
            "tempo_estimate": estimate_tempo(self.onsets.envelope(), self.onsets.frame_rate),
        }


def analyze_blocks(blocks: Iterator[np.ndarray], sample_rate: int, channels: int) -> Dict[str, Any]:
    analyzer = AudioAnalyzer(sample_rate, channels)
    for block in blocks:
        analyzer.feed(block)
    return analyzer.result()


def analyze_array(audio: np.ndarray, sample_rate: int, block_frames: int = BLOCK_FRAMES) -> Dict[str, Any]:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    return analyze_blocks(iter_array_blocks(audio, block_frames), sample_rate, audio.shape[1])


def analyze_source(source, block_frames: int = BLOCK_FRAMES) -> Dict[str, Any]:
    return analyze_blocks(source.blocks(0, None, block_frames), source.sample_rate, source.channels)


def analyze_file(path: str, block_frames: int = BLOCK_FRAMES) -> Dict[str, Any]:
    return analyze_source(SoundFileSource(path), block_frames)


# ---------------------------------------------------------------------------
# Spectrogram
# ---------------------------------------------------------------------------

def _next_pow2(value: float) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(1.0, value)))))


def _row_mapping(n_fft: int, sample_rate: int, height: int, scale: str,
                 min_freq: float, max_freq: float) -> Callable[[np.ndarray], np.ndarray]:
    """[frames, bins] power -> [frames, height]: rows spanning >= 2 bins average them, narrower rows
    interpolate at their centre. A dense [bins, height] matmul measured 15x slower on this venv's BLAS."""
    bins = n_fft // 2 + 1
    bin_hz = sample_rate / n_fft
    t = np.arange(height + 1) / height
    if scale == "log":
        edges = min_freq * (max_freq / min_freq) ** t
    else:
        edges = min_freq + (max_freq - min_freq) * t
    lo, hi = edges[:-1] / bin_hz, edges[1:] / bin_hz
    first = np.ceil(lo).astype(np.int64)
    last = np.minimum(np.floor(hi).astype(np.int64), bins - 1)
    average = last - first >= 1
    centre = np.minimum(0.5 * (lo + hi), bins - 1.0)
    left = np.floor(centre).astype(np.int64)
    frac = (centre - left).astype(np.float32)
    right = np.minimum(left + 1, bins - 1)
    first, stop = np.where(average, first, 0), np.where(average, last + 1, 1)
    count = (stop - first).astype(np.float64)

    def apply(power: np.ndarray) -> np.ndarray:
        cumulative = np.zeros((power.shape[0], bins + 1))
        np.cumsum(power, axis=1, out=cumulative[:, 1:])
        averaged = (cumulative[:, stop] - cumulative[:, first]) / count
        interpolated = power[:, left] * (1.0 - frac) + power[:, right] * frac
        return np.where(average, averaged, interpolated)

    return apply


def _frame_batches(source, starts: np.ndarray, n_fft: int, batch: int) -> Iterator[np.ndarray]:
    """[<=batch, n_fft, channels] float32 frames, zero outside the file.

    Memory is bounded by one batch plus one block whatever the span: frames
    further apart than n_fft are read one by one from a random-access source;
    otherwise the span is streamed and samples between frames are dropped.
    """
    channels, total = source.channels, source.frames
    out = np.zeros((min(batch, len(starts)), n_fft, channels), np.float32)
    filled = 0
    if source.random_access and len(starts) > 1 and int(np.diff(starts).min()) > n_fft:
        def frames() -> Iterator[Tuple[int, int, np.ndarray]]:
            for s in starts:
                lo, hi = max(0, int(s)), min(total, int(s) + n_fft)
                yield int(s), lo, (source.read(lo, hi - lo) if hi > lo else out[:0, 0])
    else:
        def frames() -> Iterator[Tuple[int, int, np.ndarray]]:
            lo, hi = max(0, int(starts[0])), min(total, int(starts[-1]) + n_fft)
            blocks = source.blocks(lo, hi - lo, BLOCK_FRAMES) if hi > lo else iter(())
            buf, buf_start = np.zeros((0, channels), np.float32), lo
            try:
                for s in starts:
                    s = int(s)
                    while buf_start + len(buf) < min(s + n_fft, hi):
                        block = next(blocks, None)
                        if block is None:
                            break
                        buf = np.concatenate((buf, block)) if len(buf) else block
                        drop = min(max(0, s - buf_start), len(buf))
                        buf, buf_start = buf[drop:], buf_start + drop
                    drop = min(max(0, s - buf_start), len(buf))
                    buf, buf_start = buf[drop:], buf_start + drop
                    yield s, buf_start, buf[:max(0, s + n_fft - buf_start)]
            finally:
                close = getattr(blocks, "close", None)
                if close is not None:
                    close()

    for s, data_start, data in frames():
        frame = out[filled]
        frame[:] = 0.0
        a = data_start - s
        n = min(len(data), n_fft - a)
        if n > 0:
            frame[a:a + n] = data[:n]
        filled += 1
        if filled == len(out):
            yield out
            filled = 0
    if filled:
        yield out[:filled]


def render_spectrogram(source, start: int, end: int, width: int, height: int, scale: str,
                       min_freq: float, max_freq: float) -> bytes:
    """STFT dB magnitude as a magma PNG, low frequencies at the bottom.

    Window length follows the column span (2x span, clamped to ~20-170 ms); a
    column wider than half a window averages up to 8 evenly spaced frames.
    Channels are power-averaged, so out-of-phase content does not cancel.
    """
    sample_rate, channels = source.sample_rate, source.channels
    column = (end - start) / width
    n_fft = min(max(_next_pow2(2.0 * column), _next_pow2(sample_rate * 0.02)), _next_pow2(sample_rate * 0.17))
    per_column = int(min(_SPECTROGRAM_MAX_FRAMES_PER_COLUMN, max(1, math.ceil(column / (n_fft / 2)))))
    window = np.hanning(n_fft).astype(np.float32)
    norm = (float(window.sum()) / 2.0) ** 2
    mapping = _row_mapping(n_fft, sample_rate, height, scale, min_freq, max_freq)
    db_lo, db_hi = _SPECTROGRAM_DB_RANGE
    image = np.zeros((height, width, 3), np.uint8)
    offsets = (np.arange(per_column) + 0.5) / per_column
    centres = start + ((np.arange(width)[:, None] + offsets[None, :]) * column).reshape(-1)
    starts = np.floor(centres).astype(np.int64) - n_fft // 2
    columns_per_batch = max(1, _SPECTROGRAM_CHUNK_FRAMES // per_column)
    c0 = 0
    try:
        for frames in _frame_batches(source, starts, n_fft, columns_per_batch * per_column):
            c1 = c0 + len(frames) // per_column
            power = np.zeros((len(frames), n_fft // 2 + 1), np.float32)
            for ch in range(channels):
                windowed = frames[:, :, ch] * window
                spectrum = scipy_fft.rfft(windowed, axis=1)
                power += spectrum.real ** 2 + spectrum.imag ** 2
            power = power.reshape(c1 - c0, per_column, -1).mean(axis=1) / (channels * norm)
            db = 10.0 * np.log10(np.maximum(mapping(power), 1e-20))
            level = np.clip((db - db_lo) / (db_hi - db_lo), 0.0, 1.0)
            image[:, c0:c1] = _MAGMA_LUT[np.rint(level * 255).astype(np.int64)].transpose(1, 0, 2)[::-1]
            c0 = c1
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()
    out = io.BytesIO()
    Image.fromarray(image, "RGB").save(out, format="PNG")
    return out.getvalue()
