"""Gallery audio analysis: numerics on synthetic signals and the /images/{id}/audio/* contract.

Run: venv/Scripts/python.exe -m pytest backend/tests/media_analysis_test.py -q
"""
import asyncio
import io
import math
import os
import subprocess
import sys
import threading
import time

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from PIL import Image
from scipy.signal import resample_poly, sosfreqz
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api.media_analysis_routes as routes  # noqa: E402
from api.error_handlers import register_error_handlers  # noqa: E402
from api.param_defaults import MEDIA_ANALYSIS_CACHE  # noqa: E402
from config.settings import settings  # noqa: E402
from database import get_gallery_db  # noqa: E402
from database.models import GeneratedImage  # noqa: E402
from utils import audio_analysis as aa  # noqa: E402

SR = 48000


def _sine(freq, seconds, amplitude, sr=SR, phase=0.0):
    t = np.arange(int(seconds * sr)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


def _stereo(x):
    return np.stack([x, x], axis=1)


# ---------------------------------------------------------------------------
# Loudness
# ---------------------------------------------------------------------------

def test_k_weighting_matches_published_48k_coefficients():
    sos = aa.k_weighting_sos(48000)
    np.testing.assert_allclose(sos[0], [1.53512485958697, -2.69169618940638, 1.19839281085285,
                                        1.0, -1.69065929318241, 0.73248077421585], atol=1e-9)
    np.testing.assert_allclose(sos[1], [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621], atol=1e-9)


@pytest.mark.parametrize("sr", [48000, 44100])
def test_sine_997hz_minus20_dbfs_stereo_loudness(sr):
    amplitude = 0.1
    result = aa.analyze_array(_stereo(_sine(997, 10, amplitude, sr)), sr)
    _, h = sosfreqz(aa.k_weighting_sos(sr), worN=[997.0], fs=sr)
    # Two channels of mean square A^2/2 through |H(997)|^2.
    expected = -0.691 + 10 * math.log10(2 * amplitude ** 2 / 2 * abs(h[0]) ** 2)
    assert abs(result["integrated_lufs"] - expected) < 0.02
    assert abs(result["integrated_lufs"] - (-20.0)) < 0.1
    assert result["loudness_range_lu"] < 0.1
    assert result["sample_peak_dbfs"] == [pytest.approx(-20.0, abs=0.01)] * 2
    assert abs(result["true_peak_dbtp"] - (-20.0)) < 0.05
    assert abs(result["rms_dbfs"] - (-23.01)) < 0.02
    assert result["stereo_correlation"] == pytest.approx(1.0)
    assert result["clipped_samples"] == 0
    assert result["tempo_estimate"] is None
    assert result["standard"] == "ITU-R BS.1770-4"


def test_integrated_loudness_cross_checks_ace_music_track_gain():
    from core.models.ace_music.vendor.audio_output import TARGET_LUFS, track_gain

    rng = np.random.default_rng(7)
    n = SR * 20
    envelope = 0.05 + 0.25 * (np.sin(2 * np.pi * 0.3 * np.arange(n) / SR) > 0)
    audio = (rng.standard_normal((n, 2)) * envelope[:, None]).astype(np.float32)
    audio[: SR * 2] *= 1e-3  # a quiet intro exercises the relative gate
    reference = TARGET_LUFS - 20 * math.log10(track_gain(audio))
    assert abs(aa.analyze_array(audio, SR)["integrated_lufs"] - reference) < 0.1


def test_silence_reports_nulls():
    result = aa.analyze_array(np.zeros((SR * 5, 2), np.float32), SR)
    for key in ("integrated_lufs", "loudness_range_lu", "momentary_max_lufs", "short_term_max_lufs",
                "true_peak_dbtp", "rms_dbfs", "stereo_correlation", "tempo_estimate"):
        assert result[key] is None, key
    assert result["sample_peak_dbfs"] == [None, None]
    assert result["clipped_samples"] == 0
    assert all(v is None for v in result["short_term_loudness"]["values"])


def test_full_scale_square_is_clipped():
    square = np.sign(_sine(100, 2, 1.0)).astype(np.float32)
    square[square == 0] = 1.0
    result = aa.analyze_array(_stereo(square), SR)
    assert result["clipped_samples"] > 0
    assert result["sample_peak_dbfs"] == [0.0, 0.0]


def test_clip_runs_across_block_seams_match_brute_force():
    rng = np.random.default_rng(3)
    x = (rng.random((5000, 2)) < 0.4).astype(np.float32) * np.where(rng.random((5000, 2)) < 0.5, 1.0, -1.0)
    expected = 0
    for ch in range(2):
        run = 0
        for v in list(np.abs(x[:, ch]) >= 0.999) + [False]:
            if v:
                run += 1
            else:
                expected += run if run >= 3 else 0
                run = 0
    counter = aa._ClipCounter(2)
    for block in aa.iter_array_blocks(x, 7):
        counter.feed(block)
    assert counter.finish() == expected


def test_inter_sample_peak_exceeds_sample_peak_and_streaming_matches_whole_signal():
    x = _stereo(_sine(SR / 4, 1, 0.5, phase=math.pi / 4))
    result = aa.analyze_array(x, SR, block_frames=1000)
    assert result["true_peak_dbtp"] > result["sample_peak_dbfs"][0] + 2.5
    whole = 20 * math.log10(np.abs(resample_poly(x, 4, 1, axis=0)).max())
    assert result["true_peak_dbtp"] == pytest.approx(round(whole, 2), abs=0.011)


def test_out_of_phase_correlation_and_mono():
    x = _sine(440, 2, 0.3)
    assert aa.analyze_array(np.stack([x, -x], axis=1), SR)["stereo_correlation"] == pytest.approx(-1.0)
    assert aa.analyze_array(x, SR)["stereo_correlation"] is None


def test_dc_offset_per_channel():
    x = np.stack([_sine(440, 2, 0.3) + 0.05, _sine(440, 2, 0.3) - 0.02], axis=1)
    assert aa.analyze_array(x, SR)["dc_offset"] == [pytest.approx(0.05, abs=1e-4), pytest.approx(-0.02, abs=1e-4)]


def _click_track(bpm, seconds, sr=SR, level=0.8):
    y = np.zeros(int(seconds * sr), np.float32)
    burst = level * np.sin(2 * np.pi * 1000 * np.arange(48) / sr)
    for p in np.arange(0, len(y) - 48, 60.0 / bpm * sr).astype(int):
        y[p:p + 48] = burst
    return _stereo(y)


@pytest.mark.parametrize("bpm", [120, 87])
def test_click_track_tempo(bpm):
    tempo = aa.analyze_array(_click_track(bpm, 30), SR)["tempo_estimate"]
    assert tempo is not None and abs(tempo["bpm"] - bpm) <= 2
    assert tempo["method"] == aa.TEMPO_METHOD and 0 < tempo["confidence"] <= 1


def test_noise_has_no_tempo():
    noise = np.random.default_rng(0).standard_normal((SR * 20, 2)).astype(np.float32) * 0.1
    assert aa.analyze_array(noise, SR)["tempo_estimate"] is None


def test_short_term_curve_alignment_and_cap():
    energies = np.full(200, aa._power_for_lufs(-23.0))
    curve = aa.short_term_curve(energies)
    assert curve["hop_seconds"] == 0.1 and curve["window_seconds"] == 3.0
    assert len(curve["values"]) == 201 and curve["values"][100] == -23.0
    long_curve = aa.short_term_curve(np.ones(300000))
    assert len(long_curve["values"]) <= 20000
    assert round(long_curve["hop_seconds"] / 0.1, 6) == int(round(long_curve["hop_seconds"] / 0.1))


# ---------------------------------------------------------------------------
# Peaks and spectrogram
# ---------------------------------------------------------------------------

def _brute_peaks(x, ranges):
    return np.stack([np.stack([x[a:b].min(axis=0), x[a:b].max(axis=0)], axis=-1) for a, b in ranges], axis=1)


def test_base_peaks_reduction_matches_brute_force():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((256 * 900 + 77, 2)).astype(np.float32)
    base, frames = aa.build_base_peaks(aa.iter_array_blocks(x, 256 * 16), 256)
    assert frames == len(x) and base.shape == (2, 901, 2)
    for _ in range(50):
        buckets = int(rng.integers(1, 200))
        span = int(rng.integers(buckets * 256, len(x) + 1))
        s0 = int(rng.integers(0, len(x) - span + 1))
        got = aa.reduce_base_peaks(base, 256, s0, s0 + span, buckets)
        edges = s0 + (np.arange(buckets + 1) * span) // buckets
        bins = np.clip(np.rint(edges / 256).astype(int), 0, base.shape[1])
        ranges = [(bins[b] * 256, min(bins[b + 1] * 256, len(x))) for b in range(buckets)]
        np.testing.assert_array_equal(got, _brute_peaks(x, ranges))


def test_segment_peaks_from_file_match_brute_force(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 1, (SR * 3, 2)).astype(np.float32)
    path = str(tmp_path / "noise.wav")
    sf.write(path, x, SR, subtype="FLOAT")
    file_base, frames = aa.build_base_peaks(aa.read_blocks(path, 256 * 64), 256)
    np.testing.assert_array_equal(file_base, aa.build_base_peaks(aa.iter_array_blocks(x, 256 * 64), 256)[0])
    for s0, s1, buckets in [(12345, 12345 + 5000, 100), (0, 300, 1000), (SR * 2, SR * 3, 512)]:
        got = aa.segment_peaks(aa.SoundFileSource(path), s0, s1, buckets)
        n = s1 - s0
        ranges = [(s0 + (b * n) // buckets, s0 + max((b * n) // buckets + 1, ((b + 1) * n) // buckets))
                  for b in range(buckets)]
        np.testing.assert_array_equal(got, _brute_peaks(x, ranges))


def _brightest_row(png, width, height):
    image = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float64)
    assert image.shape == (height, width, 3)
    return int(np.argmax(image.sum(axis=(1, 2))))


@pytest.mark.parametrize("scale", ["log", "linear"])
def test_spectrogram_png_size_and_frequency_placement(tmp_path, scale):
    path = str(tmp_path / "sine.wav")
    sf.write(path, _stereo(_sine(1000, 4, 0.5)), SR, subtype="FLOAT")
    width, height, lo, hi = 300, 128, 20.0, 24000.0
    png = aa.render_spectrogram(aa.SoundFileSource(path), 0, SR * 4, width, height, scale, lo, hi)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    if scale == "log":
        from_bottom = height * math.log(1000 / lo) / math.log(hi / lo)
    else:
        from_bottom = height * (1000 - lo) / (hi - lo)
    assert abs(_brightest_row(png, width, height) - (height - 1 - from_bottom)) <= 2


class _SyntheticSource:
    """A long sine generated on demand; records every read so tests can bound them."""

    def __init__(self, seconds, random_access, sr=SR, channels=2):
        self.sample_rate, self.channels, self.frames = sr, channels, int(seconds * sr)
        self.random_access = random_access
        self.reads = []

    def _samples(self, start, n):
        n = max(0, min(n, self.frames - start))
        self.reads.append(n)
        x = 0.5 * np.sin(2 * np.pi * 1000 * (start + np.arange(n)) / self.sample_rate).astype(np.float32)
        return np.repeat(x[:, None], self.channels, axis=1)

    def read(self, start, n):
        return self._samples(start, n)

    def blocks(self, start=0, frames=None, block_frames=aa.BLOCK_FRAMES):
        end = self.frames if frames is None else min(self.frames, start + frames)
        for i in range(start, end, block_frames):
            yield self._samples(i, min(block_frames, end - i))


def test_spectrogram_reads_are_bounded_for_a_narrow_view_of_a_long_file():
    import tracemalloc

    seconds, width = 3600, 2
    source = _SyntheticSource(seconds, random_access=True)
    aa.render_spectrogram(source, 0, source.frames, width, 64, "log", 20.0, 24000.0)
    n_fft = 8192
    assert max(source.reads) <= n_fft and sum(source.reads) <= width * 8 * n_fft

    streamed = _SyntheticSource(120, random_access=False)
    tracemalloc.start()
    png = aa.render_spectrogram(streamed, 0, streamed.frames, width, 64, "log", 20.0, 24000.0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert max(streamed.reads) <= aa.BLOCK_FRAMES
    assert peak < 16 * 2 ** 20  # the 120 s span alone is 46 MB as float32 stereo
    assert Image.open(io.BytesIO(png)).size == (width, 64)


def test_streamed_and_random_access_spectrograms_agree():
    a = aa.render_spectrogram(_SyntheticSource(20, True), 0, SR * 20, 8, 32, "linear", 0.0, 24000.0)
    b = aa.render_spectrogram(_SyntheticSource(20, False), 0, SR * 20, 8, 32, "linear", 0.0, 24000.0)
    assert a == b


# ---------------------------------------------------------------------------
# Endpoint contract
# ---------------------------------------------------------------------------

class _Client:
    def __init__(self, app):
        self.app = app

    async def aget(self, url, **kwargs):
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(url, **kwargs)

    def get(self, url, **kwargs):
        return asyncio.run(self.aget(url, **kwargs))


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    outputs, cache = tmp_path / "outputs", tmp_path / "cache"
    outputs.mkdir()
    cache.mkdir()
    monkeypatch.setattr(settings, "outputs_dir", str(outputs))
    monkeypatch.setattr(settings, "cache_dir", str(cache))
    for memo in (routes._hash_memo, routes._probe_memo, routes._png_memory):
        memo.clear()
    monkeypatch.setattr(routes, "_png_memory_bytes", 0)
    monkeypatch.setattr(routes, "_index", routes._DiskIndex())
    engine = create_engine(f"sqlite:///{tmp_path / 'gallery.db'}")
    GeneratedImage.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)

    def override():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI()
    register_error_handlers(app)
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[get_gallery_db] = override

    def add(filename, parameters, image_hash=None):
        with Session() as db:
            row = GeneratedImage(filename=filename, prompt="", model_name="", generation_type="txt2aud",
                                 parameters=parameters, image_hash=image_hash)
            db.add(row)
            db.commit()
            return row.id

    add.session = Session
    yield _Client(app), outputs, cache, add
    engine.dispose()


@pytest.fixture
def song(gallery):
    client, outputs, cache, add = gallery
    sf.write(str(outputs / "song.flac"), _stereo(_sine(997, 6, 0.1)), SR, subtype="PCM_24")
    return client, outputs, cache, add("song.flac", {"is_audio": True})


def test_peaks_endpoint_split_merged_and_fine(song):
    client, _, _, image_id = song
    r = client.get(f"/api/v1/images/{image_id}/audio/peaks")
    assert r.status_code == 200
    body = r.json()
    assert (body["sample_rate"], body["channels"], body["buckets"]) == (SR, 2, 1024)
    assert body["duration"] == pytest.approx(6.0) and (body["start"], body["end"]) == (0.0, pytest.approx(6.0))
    assert np.asarray(body["peaks"]).shape == (2, 1024, 2)
    assert max(p[1] for p in body["peaks"][0]) == pytest.approx(0.1, abs=1e-3)

    merged = client.get(f"/api/v1/images/{image_id}/audio/peaks", params={"channels": "merged", "buckets": 16})
    assert np.asarray(merged.json()["peaks"]).shape == (1, 16, 2)

    fine = client.get(f"/api/v1/images/{image_id}/audio/peaks", params={"start": 1.0, "end": 1.01, "buckets": 240})
    assert fine.status_code == 200
    segment = sf.read(str(song[1] / "song.flac"), start=SR, stop=SR + 480, dtype="float32")[0]
    expected = np.round(aa.samples_to_peaks(segment, 240, 2).astype(np.float64), 4)
    np.testing.assert_allclose(np.asarray(fine.json()["peaks"]), expected, atol=1e-9)


def test_analysis_endpoint_and_cache(song):
    client, _, cache, image_id = song
    r = client.get(f"/api/v1/images/{image_id}/audio/analysis")
    assert r.status_code == 200
    body = r.json()
    assert abs(body["integrated_lufs"] - (-20.0)) < 0.1
    assert body["channels"] == 2 and body["tempo_estimate"] is None
    assert set(body["short_term_loudness"]) == {"hop_seconds", "window_seconds", "values"}
    cached = [f for _, _, files in os.walk(cache) for f in files if f.startswith("analysis.")]
    assert len(cached) == 1
    assert client.get(f"/api/v1/images/{image_id}/audio/analysis").json() == body


def _cache_files(cache):
    return sorted(f for _, _, files in os.walk(cache) for f in files)


def test_only_the_default_spectrogram_view_is_persisted(song, monkeypatch):
    client, _, cache, image_id = song
    renders = []
    original = aa.render_spectrogram
    monkeypatch.setattr(aa, "render_spectrogram", lambda *a, **k: renders.append(1) or original(*a, **k))
    url = f"/api/v1/images/{image_id}/audio/spectrogram.png"
    for width in (64, 96, 128, 64):
        r = client.get(url, params={"width": width, "height": 40, "end": 2.0})
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        assert Image.open(io.BytesIO(r.content)).size == (width, 40)
    assert len(renders) == 3
    assert not [f for f in _cache_files(cache) if f.endswith(".png")]

    default = client.get(url)
    assert Image.open(io.BytesIO(default.content)).size == (1024, 256)
    assert [f for f in _cache_files(cache) if f.endswith(".png")] == ["spectrogram_default.v1.png"]
    routes._png_memory.clear()
    assert client.get(url).content == default.content and len(renders) == 4


def test_memory_spectrogram_cache_is_bounded_by_bytes(song, monkeypatch):
    client, _, _, image_id = song
    monkeypatch.setitem(MEDIA_ANALYSIS_CACHE, "spectrogram_memory_bytes", 6000)
    for width in (200, 300, 400, 500):
        client.get(f"/api/v1/images/{image_id}/audio/spectrogram.png", params={"width": width, "height": 40})
    assert 0 < routes._png_memory_bytes <= 6000
    assert routes._png_memory_bytes == sum(len(v) for v in routes._png_memory.values())


def test_disk_budget_evicts_least_recently_used_items(gallery, monkeypatch):
    client, outputs, cache, add = gallery
    ids = []
    for i, freq in enumerate((300, 500, 700)):
        sf.write(str(outputs / f"s{i}.flac"), _stereo(_sine(freq, 3, 0.1)), SR, subtype="PCM_16")
        ids.append(add(f"s{i}.flac", {"is_audio": True}))
    root = cache / "media_analysis"
    client.get(f"/api/v1/images/{ids[0]}/audio/peaks")
    one_item = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    monkeypatch.setitem(MEDIA_ANALYSIS_CACHE, "max_total_bytes", int(one_item * 2.5))
    client.get(f"/api/v1/images/{ids[1]}/audio/peaks")
    client.get(f"/api/v1/images/{ids[0]}/audio/peaks")  # ids[0] becomes most recent
    client.get(f"/api/v1/images/{ids[2]}/audio/peaks")
    dirs = {d.name for d in root.iterdir()}
    assert len(dirs) == 2 and routes._index.total <= one_item * 2.5
    digests = {i: routes._digest_sync(str(outputs / f"s{i}.flac")) for i in range(3)}
    assert dirs == {digests[0], digests[2]}

    monkeypatch.setitem(MEDIA_ANALYSIS_CACHE, "max_total_bytes", 1)
    client.get(f"/api/v1/images/{ids[1]}/audio/peaks")
    assert {d.name for d in root.iterdir()} == {digests[1]}  # the request's own item is pinned


def test_row_hash_is_the_cache_key_and_an_empty_digest_is_404(gallery, monkeypatch):
    client, outputs, cache, add = gallery
    for name in ("a.flac", "b.flac"):
        sf.write(str(outputs / name), _stereo(_sine(440, 2, 0.1)), SR, subtype="PCM_16")
    row_hash = "ab" * 32
    with_hash = add("a.flac", {"is_audio": True}, image_hash=row_hash)
    without_hash = add("b.flac", {"is_audio": True})

    def no_hashing(path):
        raise AssertionError("hashed despite image_hash")

    monkeypatch.setattr(routes, "calculate_file_hash", no_hashing)
    assert client.get(f"/api/v1/images/{with_hash}/audio/peaks").status_code == 200
    assert (cache / "media_analysis" / row_hash).is_dir()

    monkeypatch.setattr(routes, "calculate_file_hash", lambda path: "")
    r = client.get(f"/api/v1/images/{without_hash}/audio/peaks")
    assert r.status_code == 404 and not routes._hash_memo


def test_forget_media_cache_after_delete_keeps_shared_files(gallery):
    client, outputs, cache, add = gallery
    for name in ("a.flac", "b.flac"):
        sf.write(str(outputs / name), _stereo(_sine(440, 2, 0.1)), SR, subtype="PCM_16")
    digest = "cd" * 32
    first = add("a.flac", {"is_audio": True}, image_hash=digest)
    second = add("b.flac", {"is_audio": True}, image_hash=digest)
    client.get(f"/api/v1/images/{first}/audio/peaks")
    directory = cache / "media_analysis" / digest
    with add.session() as db:
        for image_id, survives in ((first, True), (second, False)):
            row = db.get(GeneratedImage, image_id)
            key = routes.media_cache_digest(row)
            db.delete(row)
            db.commit()
            routes.forget_media_cache(db, key)
            assert directory.is_dir() is survives
    assert digest not in routes._index.sizes


def test_concurrent_requests_compute_once(song, monkeypatch):
    client, _, _, image_id = song
    calls = []
    original = aa.analyze_source

    def slow(source, *args, **kwargs):
        calls.append(threading.get_ident())
        time.sleep(0.3)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(aa, "analyze_source", slow)

    async def both():
        url = f"/api/v1/images/{image_id}/audio/analysis"
        return await asyncio.gather(client.aget(url), client.aget(url), client.aget(url))

    responses = asyncio.run(both())
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert len(calls) == 1


@pytest.mark.parametrize("params", [
    {"end": 7.0}, {"start": 3.0, "end": 3.0}, {"start": 4.0, "end": 2.0},
])
def test_invalid_range_is_400(song, params):
    client, _, _, image_id = song
    for endpoint in ("peaks", "spectrogram.png"):
        r = client.get(f"/api/v1/images/{image_id}/audio/{endpoint}", params=params)
        assert r.status_code == 400, (endpoint, params)
        assert r.json()["error"] == "Invalid range"


@pytest.mark.parametrize("params", [
    {"max_freq": 30000}, {"min_freq": 5000, "max_freq": 4000}, {"min_freq": 0, "scale": "log"},
])
def test_invalid_frequency_range_is_400(song, params):
    client, _, _, image_id = song
    r = client.get(f"/api/v1/images/{image_id}/audio/spectrogram.png", params=params)
    assert r.status_code == 400 and r.json()["error"] == "Invalid frequency range"


@pytest.mark.parametrize("endpoint,params", [
    ("peaks", {"buckets": 0}), ("peaks", {"buckets": 8193}), ("peaks", {"channels": "left"}),
    ("peaks", {"start": -1}), ("spectrogram.png", {"width": 4097}), ("spectrogram.png", {"height": 0}),
    ("spectrogram.png", {"scale": "mel"}), ("spectrogram.png", {"max_freq": 0}),
])
def test_out_of_range_query_is_422(song, endpoint, params):
    client, _, _, image_id = song
    r = client.get(f"/api/v1/images/{image_id}/audio/{endpoint}", params=params)
    assert r.status_code == 422
    assert r.json()["error"] == "Validation error"


def test_schema_endpoint_serves_param_defaults():
    from api.param_defaults import MEDIA_ANALYSIS_DEFAULTS, MEDIA_ANALYSIS_LIMITS
    from api.schema_routes import router as schema_router

    app = FastAPI()
    app.include_router(schema_router, prefix="/api/v1")
    r = _Client(app).get("/api/v1/schema/media-analysis-defaults")
    assert r.status_code == 200
    assert r.json() == {"defaults": MEDIA_ANALYSIS_DEFAULTS, "limits": MEDIA_ANALYSIS_LIMITS}


def test_unknown_missing_and_non_media_items(gallery):
    client, outputs, _, add = gallery
    Image.new("RGB", (8, 8)).save(outputs / "picture.png")
    picture = add("picture.png", {})
    missing = add("gone.flac", {"is_audio": True})
    escaping = add("../outside.flac", {"is_audio": True})
    for endpoint in ("peaks", "analysis", "spectrogram.png"):
        assert client.get(f"/api/v1/images/999999/audio/{endpoint}").status_code == 404
        assert client.get(f"/api/v1/images/{missing}/audio/{endpoint}").status_code == 404
        assert client.get(f"/api/v1/images/{escaping}/audio/{endpoint}").status_code == 404
        r = client.get(f"/api/v1/images/{picture}/audio/{endpoint}")
        assert r.status_code == 400 and r.json()["error"] == "Gallery item is not audio or video"


def _ffmpeg():
    from utils.video_utils import _locate_ffmpeg
    try:
        return _locate_ffmpeg()
    except RuntimeError:
        return None


@pytest.mark.skipif(_ffmpeg() is None, reason="ffmpeg not available")
@pytest.mark.parametrize("container,codec", [
    ("wav", None), ("mkv", "pcm_f32le"), ("mkv", "flac"), ("mp4", "flac"), ("mp4", "aac"),
])
def test_ffmpeg_ranges_are_sample_exact(tmp_path, container, codec):
    from utils.video_utils import FfmpegAudioSource, probe_audio_stream

    x = np.random.default_rng(5).uniform(-0.5, 0.5, (SR * 3, 2)).astype(np.float32)
    wav = str(tmp_path / "x.wav")
    sf.write(wav, x, SR, subtype="FLOAT")
    path = wav
    if codec:
        path = str(tmp_path / f"x.{container}")
        subprocess.run([_ffmpeg(), "-v", "error", "-y", "-i", wav, "-c:a", codec, "-strict", "-2", path], check=True)
    source = FfmpegAudioSource(path, *probe_audio_stream(path), stall_seconds=30)
    full = np.concatenate(list(source.blocks(0, None, 10000)))
    if codec is None:
        np.testing.assert_array_equal(full, x)
    for start, n in ((SR + 123, 4000), (7, 1), (SR * 2 + 4799, 2048)):
        np.testing.assert_array_equal(source.read(start, n), full[start:start + n])


def _fake_ffmpeg(monkeypatch, script):
    from utils.video_utils import FfmpegAudioSource

    monkeypatch.setattr(FfmpegAudioSource, "_command", lambda self, start, frames: [sys.executable, "-c", script])
    return FfmpegAudioSource("unused", SR, 2, stall_seconds=1.0)


def _drain_in_thread(source, seconds=20):
    result = {}

    def run():
        try:
            result["blocks"] = list(source.blocks(0, None, 4096))
        except Exception as exc:
            result["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    started = time.perf_counter()
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), "ffmpeg reader hung"
    return result, time.perf_counter() - started


def test_ffmpeg_source_drains_a_stderr_flood(monkeypatch):
    source = _fake_ffmpeg(monkeypatch, (
        "import sys; sys.stderr.write('x' * 100000); sys.stderr.flush(); "
        "sys.stdout.buffer.write(bytes(8 * 1000)); sys.stdout.flush()"))
    result, _ = _drain_in_thread(source)
    assert "error" not in result and np.concatenate(result["blocks"]).shape == (1000, 2)


def test_ffmpeg_source_watchdog_kills_a_stalled_decode(monkeypatch):
    source = _fake_ffmpeg(monkeypatch, (
        "import sys, time; sys.stdout.buffer.write(bytes(8 * 100)); sys.stdout.flush(); "
        "sys.stderr.write('stalled'); sys.stderr.flush(); time.sleep(60)"))
    result, elapsed = _drain_in_thread(source)
    assert isinstance(result.get("error"), RuntimeError) and "no audio for 1 s" in str(result["error"])
    assert "stalled" in str(result["error"]) and elapsed < 10


def test_ffmpeg_source_reports_a_failed_decode(monkeypatch):
    source = _fake_ffmpeg(monkeypatch, "import sys; sys.stderr.write('Invalid data found'); sys.exit(1)")
    result, _ = _drain_in_thread(source)
    assert isinstance(result.get("error"), RuntimeError) and "Invalid data found" in str(result["error"])


def test_ffprobe_without_sample_rate_is_a_handled_error(monkeypatch):
    from utils import dataset_scanner, video_utils

    monkeypatch.setattr(dataset_scanner, "_find_ffprobe", lambda: "ffprobe")
    monkeypatch.setattr(video_utils.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout='{"streams": [{"channels": 2}]}', stderr=""))
    with pytest.raises(RuntimeError, match="sample_rate"):
        video_utils.probe_audio_stream("x.mp4")


def test_partially_removed_entry_is_rebuilt_and_counted(song, monkeypatch):
    client, _, cache, image_id = song
    url = f"/api/v1/images/{image_id}/audio/peaks"
    assert client.get(url).status_code == 200
    (directory,) = [d for d in (cache / "media_analysis").iterdir()]
    base = directory / "peaks_base.v1.npy"

    def locked_rmtree(path, ignore_errors=False):
        os.remove(base)  # peaks_meta.v1.json stays, as if an indexer held it open

    monkeypatch.setattr(routes.shutil, "rmtree", locked_rmtree)
    routes._remove_digest(directory.name)
    left = sum(f.stat().st_size for f in directory.iterdir())
    assert routes._index.sizes[directory.name] == left and routes._index.total == left
    assert client.get(url).status_code == 200 and base.is_file()


@pytest.mark.skipif(_ffmpeg() is None, reason="ffmpeg not available")
def test_video_rows_decode_on_demand_or_refuse(gallery):
    client, outputs, cache, add = gallery
    ffmpeg = _ffmpeg()
    common = [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=32x32:r=10:d=2"]
    subprocess.run(common + ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
                             "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                             str(outputs / "with_audio.mp4")], check=True)
    subprocess.run(common + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(outputs / "silent.mp4")], check=True)
    with_audio = add("with_audio.mp4", {"is_video": True})
    silent = add("silent.mp4", {"is_video": True})

    r = client.get(f"/api/v1/images/{with_audio}/audio/peaks", params={"buckets": 8})
    assert r.status_code == 200 and r.json()["sample_rate"] == 48000
    fine = client.get(f"/api/v1/images/{with_audio}/audio/peaks", params={"start": 1.0, "end": 1.01, "buckets": 48})
    assert fine.status_code == 200 and 0.1 < max(p[1] for p in fine.json()["peaks"][0]) < 1.0
    assert client.get(f"/api/v1/images/{with_audio}/audio/analysis").status_code == 200
    spec = client.get(f"/api/v1/images/{with_audio}/audio/spectrogram.png", params={"width": 50, "height": 20})
    assert spec.status_code == 200
    assert _cache_files(cache) == ["analysis.v1.json", "peaks_base.v1.npy", "peaks_meta.v1.json"]

    for endpoint in ("peaks", "analysis"):
        r = client.get(f"/api/v1/images/{silent}/audio/{endpoint}")
        assert r.status_code == 400 and r.json()["error"] == "Video has no audio stream"
