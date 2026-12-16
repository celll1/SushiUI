"""CPU contracts of ACE Music song endings: extend join selection, stop masking, budget allowance, fades, API."""

import asyncio
import hashlib
import io
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import UploadFile
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.models.ace_music import edit
from core.models.ace_music.pipeline import FADE_IN_SECONDS, edge_fades, ending, fade_samples
from core.models.ace_music.vendor import protocol as p

SPF = p.SAMPLES_PER_FRAME
RATE = p.SAMPLE_RATE


def _song(levels_db, seconds_each, seed=0):
    """Stereo noise whose level follows ``levels_db`` per segment of ``seconds_each`` seconds."""
    rng = np.random.default_rng(seed)
    parts = [rng.standard_normal((round(s * RATE), 2)).astype(np.float32) * np.float32(10 ** (db / 20))
             for db, s in zip(levels_db, seconds_each)]
    audio = np.concatenate(parts)
    return audio[:len(audio) // SPF * SPF]


def _fade_song(body_s=60.0, fade_s=10.0):
    audio = _song([-20.0], [body_s + fade_s])
    t = np.arange(len(audio)) / RATE - body_s
    gain = np.where(t < 0, 1.0, 10 ** (-6.0 * np.clip(t, 0, None) / 20)).astype(np.float32)
    return audio * gain[:, None]


def test_ending_starts_inside_a_fade_out():
    audio = _fade_song()
    frames = len(audio) // SPF
    start = edit.ending_start(audio, frames)
    assert start % 2 == 0 and 60 * 25 <= start <= 62 * 25


def test_sustained_ending_has_no_ending_start():
    audio = _song([-20.0], [45.0])
    assert edit.ending_start(audio, len(audio) // SPF) == len(audio) // SPF


def test_silence_tail_ending_starts_at_the_last_music():
    audio = _song([-20.0, -200.0], [50.0, 5.0])
    start = edit.ending_start(audio, len(audio) // SPF)
    assert start % 2 == 0 and 49.5 * 25 <= start <= 50 * 25


def test_quiet_coda_longer_than_20_s_falls_back_to_the_end():
    audio = _song([-20.0, -50.0], [40.0, 25.0])
    assert edit.ending_start(audio, len(audio) // SPF) == len(audio) // SPF


def test_extend_join_selection():
    audio = _fade_song()
    frames = len(audio) // SPF
    duration = frames / 25
    join, source = edit.extend_join(audio, frames, None, stopped=True)
    assert (join, source) == (edit.ending_start(audio, frames), "ending_start") and join < frames
    assert edit.extend_join(audio, frames, None, stopped=False) == (frames, "song_end")
    assert edit.extend_join(audio, frames, 12.37, stopped=True) == (308, "requested_point")
    assert edit.extend_join(audio, frames, (frames * 1920) / 48000, stopped=True) == (join, "moved_to_ending_start")
    assert edit.extend_join(audio, frames, (join + 4) / 25, stopped=True) == (join, "moved_to_ending_start")
    assert edit.extend_join(audio, frames, join / 25, stopped=True) == (join, "requested_point")
    assert edit.extend_join(audio, frames, (frames * 1920) / 48000, stopped=False) == (frames, "requested_end")
    for bad in (0.0, -1.0, duration + 0.05, float("nan"), 0.03):
        with pytest.raises(ValueError):
            edit.extend_join(audio, frames, bad, stopped=True)


class _StopLovingLM:
    """Every position strongly prefers the stop token."""

    def __init__(self, vocab, stop):
        self.embed_tokens = SimpleNamespace(num_embeddings=vocab)
        self.stop = stop

    def new_cache(self, size):
        return None

    def __call__(self, tokens, cache):
        return torch.zeros(1, tokens.shape[1], 1)

    def logits(self, hidden):
        out = torch.zeros(1, hidden.shape[1], self.embed_tokens.num_embeddings)
        out[..., self.stop] = 50.0
        return out


def _runner(vocab=64, first=10, last=41, stop=60):
    from core.models.ace_music.vendor.stages import StageRunner
    runner = StageRunner.__new__(StageRunner)
    runner.lm, runner.device, runner.context, runner.graphs = _StopLovingLM(vocab, stop), torch.device("cpu"), 24576, False
    runner.first, runner.last, runner.stops, runner.text_limit, runner._masks, runner.warnings = \
        first, last, frozenset({stop}), 50, {}, []
    return runner


RECIPE = {"temperature": 1.0, "top_k": 100, "top_p": 1.0, "penalty": 1.0, "window": 0}


@pytest.mark.parametrize("min_new", [0, 1, 7])
def test_stop_tokens_cannot_be_sampled_before_the_minimum(min_new):
    runner = _runner()
    result = runner.sample("music", [1, 2], [11, 12], seed=3, limit=100, recipe=RECIPE, min_new=min_new)
    assert result.reason == "stop" and result.tokens == min_new + 1
    assert all(10 <= token <= 41 for token in result.ids[2:-1]) and result.ids[-1] == 60


def test_music_budget_allowance_and_cap():
    assert p.music_token_budget(120, 0) == p.code_generation_budget(120) == 3000
    assert p.music_token_budget(120, 10) == 3250
    assert p.music_token_budget(595, 10) == p.MAX_CODE_NEW_TOKENS
    with pytest.raises(ValueError):
        p.music_token_budget(30, -1)


def test_stage_runner_music_limit_uses_the_allowance():
    from core.models.ace_music.vendor.stages import StageResult, StageRunner
    runner = StageRunner.__new__(StageRunner)
    runner.warnings, runner.first, runner.last, runner.context = [], 100, 200, 24576
    limits = {}

    def sample(stage, prefix, ids, *, limit, **kwargs):
        limits[stage] = limit
        return StageResult([150, 151] if stage == "music" else [0], "stop", 1, 0.0, 0.0)

    runner.sample, runner.encode = sample, lambda text: [1]
    runner.decode = lambda ids: "<think>\nbpm: 90\ncaption: c\nduration: 120\n</think>"
    options = dict(caption="c", lyrics="", abc=False, seed=1, duration=120.0, max_duration=None, bpm=None,
                   keyscale=None, timesignature=None, sampling=p.validate_sampling({}), end_allowance=10.0)
    song = runner.run(options)
    assert limits["music"] == 3250 and song.condition.duration_seconds == 120.0


def test_end_fade_only_when_the_budget_stopped_the_song():
    room = 10 * RATE
    assert ending("stop", 2.0, room) == {"ending": "model", "end_fade_sec": 0.0}
    assert ending("length", 2.0, room) == {"ending": "faded_at_budget", "end_fade_sec": 2.0}
    assert ending("length", 0.0, room) == {"ending": "cut_at_budget", "end_fade_sec": 0.0}
    assert ending("length", 2.0, RATE // 2)["end_fade_sec"] == 0.5
    pcm = np.ones((5 * RATE, 2), dtype=np.float32)
    edge_fades(pcm, 0, len(pcm), 0, fade_samples(2.0))
    tail = pcm[-2 * RATE:, 0]
    assert np.all(pcm[:-2 * RATE] == 1) and tail[-1] == 0 and np.all(np.diff(tail) <= 0) and tail[0] > 0.9999


def test_fade_in_shape_and_split_application():
    n = fade_samples(FADE_IN_SECONDS)
    assert n == 240
    pcm = np.ones((RATE, 2), dtype=np.float32)
    edge_fades(pcm, 0, len(pcm), n, 0)
    assert pcm[0, 0] == 0 and abs(pcm[n // 2, 0] - 0.5) < 1e-6 and np.all(np.diff(pcm[:n, 0]) > 0)
    assert np.all(pcm[n:] == 1)
    whole = np.ones((RATE, 2), dtype=np.float32)
    edge_fades(whole, 0, RATE, n, 4000)
    pieces = np.ones((RATE, 2), dtype=np.float32)
    for lo, hi in ((0, 100), (100, 47000), (47000, RATE)):
        edge_fades(pieces[lo:hi], lo, RATE, n, 4000)
    assert np.array_equal(whole, pieces)


def test_ending_validator_ranges():
    from api.error_handlers import ValidationError
    from api.generation_utils import validate_ace_music_ending, validate_ace_music_request
    from api.param_defaults import audio_defaults_for_arch, outpaint_audio_defaults_for_arch
    validate_ace_music_ending(outpaint_audio_defaults_for_arch("ace_music"))
    validate_ace_music_ending(dict(ace_music_end_allowance_sec=0, ace_music_end_fade_sec=0,
                                   ace_music_extend_from_sec=12.5))
    for bad in (dict(ace_music_end_allowance_sec=-1), dict(ace_music_end_allowance_sec=61),
                dict(ace_music_end_fade_sec=10.5), dict(ace_music_end_fade_sec=float("nan")),
                dict(ace_music_end_fade_sec=True), dict(ace_music_extend_from_sec=0),
                dict(ace_music_extend_from_sec=-2), dict(ace_music_end_allowance_sec=None)):
        with pytest.raises(ValidationError):
            validate_ace_music_ending(dict(ace_music_end_allowance_sec=10.0, ace_music_end_fade_sec=2.0) | bad)
    defaults = audio_defaults_for_arch("ace_music")
    params = dict(defaults, prompt="beat", lyrics="", seed=-1)
    validate_ace_music_request(params, {"ace_music_end_allowance_sec": 0, "ace_music_end_fade_sec": 0}, defaults)
    with pytest.raises(ValidationError):
        validate_ace_music_request(dict(params, ace_music_end_fade_sec=20.0), {}, defaults)


def test_openapi_and_param_defaults_agree():
    import yaml
    from api.param_defaults import (ACE_MUSIC_ENDING_DEFAULTS, aud2aud_defaults_for_arch, audio_defaults_for_arch,
                                    outpaint_audio_defaults_for_arch)
    spec = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    schemas = spec["components"]["schemas"]
    resolved = {"Txt2AudRequest": audio_defaults_for_arch("ace_music"),
                "Aud2AudRequest": aud2aud_defaults_for_arch("ace_music"),
                "OutpaintAudioRequest": outpaint_audio_defaults_for_arch("ace_music")}
    keys = {"Txt2AudRequest": tuple(ACE_MUSIC_ENDING_DEFAULTS), "Aud2AudRequest": tuple(ACE_MUSIC_ENDING_DEFAULTS),
            "OutpaintAudioRequest": (*ACE_MUSIC_ENDING_DEFAULTS, "ace_music_extend_from_sec")}
    for schema, names in keys.items():
        props = schemas[schema]["properties"]
        for key in names:
            assert "example" in props[key] and props[key].get("nullable") is True, (schema, key)
            if key in ACE_MUSIC_ENDING_DEFAULTS:
                assert props[key]["example"] == resolved[schema][key] == ACE_MUSIC_ENDING_DEFAULTS[key]
                assert f"resolves to {resolved[schema][key]}" in props[key]["description"], (schema, key)
    assert outpaint_audio_defaults_for_arch("ace_music")["ace_music_extend_from_sec"] is None
    assert "null" in schemas["OutpaintAudioRequest"]["properties"]["ace_music_extend_from_sec"]["description"]
    overlays = spec["paths"]["/schema/generation-defaults"]["get"]["responses"]["200"]["content"]["application/json"]
    text = yaml.safe_dump(overlays)
    for key, value in ACE_MUSIC_ENDING_DEFAULTS.items():
        assert f"{key}: {value}" in text


# --- F3: unsupported-parameter warnings on the ACE Music edit routes ---------------------------------------

class _AceMusicManager:
    is_ace_music_model, is_acestep_model, is_minimax_music3_model, is_minimax_h3_model = True, False, False, False
    current_model_info = {"type": "ace_music"}
    current_pipeline_kind = "ace_music"

    def __init__(self):
        self.captured = None

    def reset_cancel_flag(self):
        pass

    def generate_aud2aud(self, params, source, progress_callback=None):
        self.captured = dict(params)
        raise RuntimeError("stub")

    def generate_aud_outpaint(self, params, source, progress_callback=None):
        self.captured = dict(params)
        raise RuntimeError("stub")


@pytest.fixture
def ace_route(tmp_path, monkeypatch):
    from api import arch_capabilities, routes
    from database.models import GalleryBase, GeneratedImage
    engine = create_engine(f"sqlite:///{tmp_path}/gallery.db")
    GalleryBase.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    content = b"an ace music song generated here"
    session.add(GeneratedImage(filename="song.flac", prompt="p", generation_type="txt2aud",
                               parameters={"is_audio": True}, image_hash=hashlib.sha256(content).hexdigest()))
    session.commit()
    (tmp_path / "song.acemusic.json").write_text("{}", encoding="utf-8")
    import soundfile as sf
    sf.write(tmp_path / "song.flac", np.zeros((2 * RATE, 2), dtype=np.float32), RATE)
    manager = _AceMusicManager()
    monkeypatch.setattr(routes, "pipeline_manager", manager)
    monkeypatch.setattr(routes.settings, "outputs_dir", str(tmp_path))
    emitted = []
    real = arch_capabilities.check_arch_capabilities

    def recording(params, arch, defaults=None):
        emitted.extend(real(params, arch, defaults=defaults))
        return emitted

    monkeypatch.setattr(arch_capabilities, "check_arch_capabilities", recording)
    yield SimpleNamespace(routes=routes, session=session, content=content, manager=manager, emitted=emitted)
    session.close()


def _form(defaults, names, **overrides):
    return {name: defaults[name] for name in names} | overrides


def _aud2aud(env, **overrides):
    from api.param_defaults import AUD2AUD_DEFAULTS
    kwargs = _form(AUD2AUD_DEFAULTS, ("prompt", "lyrics", "seed", "inference_steps", "guidance_scale", "shift",
                                      "cover_strength", "vocal_language", "unet_quantization", "quantized_gemm_mode",
                                      "blocks_to_swap", "use_pinned_memory", "block_swap_ring_size"),
                   mode="repaint", repaint_start=4.0, repaint_end=8.0, loras="[]", music3_repaint_mode=None,
                   num_inference_steps=None, flow_guidance_scale=None, ace_music_repaint_mode="retake",
                   ace_music_end_allowance_sec=None, ace_music_end_fade_sec=None, ace_music_edit_score=None, ace_music_edit_lyrics=None,
                   ace_music_reference_strength=None, ace_music_reference_start_sec=None, ace_music_reference_seconds=None,
                   ace_music_rerender_strength=None, ace_music_guide_strength=None, ace_music_guide_span=None,
                   ace_music_guide_start_sec=None, ace_music_guide_seconds=None, ace_music_guide_image_id=None, ace_music_render_mode=None,
                   reference_audio=UploadFile(file=io.BytesIO(env.content), filename="song.flac"), db=env.session)
    return env.routes.generate_aud2aud(**(kwargs | overrides))


def _outpaint(env, **overrides):
    from api.param_defaults import OUTPAINT_AUDIO_DEFAULTS
    kwargs = _form(OUTPAINT_AUDIO_DEFAULTS, ("prompt", "lyrics", "seed", "inference_steps", "guidance_scale", "shift",
                                             "vocal_language", "total_duration", "input_offset_sec",
                                             "input_trim_start_sec", "input_trim_end_sec", "unet_quantization",
                                             "quantized_gemm_mode", "blocks_to_swap", "use_pinned_memory",
                                             "block_swap_ring_size"),
                   placement="extend_forward", extend_duration_sec=None, num_inference_steps=None,
                   flow_guidance_scale=None, ace_music_extend_from_sec=None, ace_music_end_allowance_sec=None,
                   ace_music_end_fade_sec=None, ace_music_edit_score=None, ace_music_edit_lyrics=None, ace_music_reference_strength=None,
                   ace_music_reference_start_sec=None, ace_music_reference_seconds=None, ace_music_guide_strength=None, ace_music_guide_span=None,
                   ace_music_guide_start_sec=None, ace_music_guide_seconds=None, ace_music_guide_image_id=None, ace_music_render_mode=None,
                   ace_music_prepend_candidates=None,
                   ace_music_prepend_score_sec=None,
                   ace_music_prepend_transition_sec=None, ace_music_prepend_intro_tag=None, loras="[]",
                   reference_audio=UploadFile(file=io.BytesIO(env.content), filename="song.flac"), db=env.session)
    return env.routes.generate_outpaint_audio(**(kwargs | overrides))


@pytest.mark.parametrize("call", [_aud2aud, _outpaint])
def test_edit_routes_warn_only_for_client_supplied_ignored_fields(ace_route, call):
    from api.error_handlers import GenerationError
    with pytest.raises(GenerationError):
        asyncio.run(call(ace_route))
    assert ace_route.emitted == []
    assert ace_route.manager.captured["ace_music_end_allowance_sec"] == 10.0
    assert ace_route.manager.captured["ace_music_end_fade_sec"] == 2.0
    ace_route.manager.captured = None
    with pytest.raises(GenerationError):
        asyncio.run(call(ace_route, guidance_scale=5.0))
    assert [w["message"].split(" is ")[0] for w in ace_route.emitted] == ["guidance_scale/cfg_scale (classifier-free guidance)"]


def test_retake_needs_no_repaint_end(ace_route):
    from api.error_handlers import GenerationError, ValidationError
    with pytest.raises(GenerationError):
        asyncio.run(_aud2aud(ace_route, repaint_start=1.0, repaint_end=0.0))
    assert ace_route.manager.captured["repaint_end"] == 2.0
    with pytest.raises(ValidationError, match="repaint range"):
        asyncio.run(_aud2aud(ace_route, repaint_start=1.0, repaint_end=0.0, ace_music_repaint_mode="rerender"))


def test_outpaint_route_resolves_and_checks_the_extend_fields(ace_route):
    from api.error_handlers import GenerationError, ValidationError
    with pytest.raises(GenerationError):
        asyncio.run(_outpaint(ace_route, ace_music_extend_from_sec=12.5, ace_music_end_fade_sec=0.0))
    captured = ace_route.manager.captured
    assert captured["ace_music_extend_from_sec"] == 12.5 and captured["ace_music_end_fade_sec"] == 0.0
    with pytest.raises(ValidationError):
        asyncio.run(_outpaint(ace_route, ace_music_extend_from_sec=-1.0))
    with pytest.raises(ValidationError):
        asyncio.run(_aud2aud(ace_route, ace_music_end_allowance_sec=100.0))


def test_extend_math_on_a_stopped_song(monkeypatch):
    """Join, plan duration, budget and stop mask handed to the language model by ``extend_forward``."""
    audio = _fade_song(body_s=40.0, fade_s=10.0)
    frames = len(audio) // SPF
    stop = 248046
    seen = {}

    class Tokenizer:
        eos_token_id = 248044

        def convert_tokens_to_ids(self, token):
            return {"<|im_end|>": stop}.get(token)

        def decode(self, ids, skip_special_tokens=False):
            return "chat<think>\nbpm: 90\nduration: 50\n</think>\n\n"

        def encode(self, text, add_special_tokens=False):
            seen["prefix_text"] = text
            return [1] * 40

    def fake_continue(components, artifacts, audio, **kwargs):
        seen.update(kwargs)
        return "ok"

    monkeypatch.setattr(edit, "_continue", fake_continue)
    plan = "<think>\nbpm: 90\nduration: 50\n</think>"
    artifacts = SimpleNamespace(
        metadata={"chat": "chat", "plan": plan, "metadata": {}, "abc": None,
                  "condition": p.Condition(caption="c", lyrics="", duration_seconds=50.0).to_dict(),
                  "effective_config": {"sampling": {"music": {}}}},
        abc_prompt_ids=np.zeros(0, np.int64), abc_ids=np.zeros(0, np.int64), music_prefix_ids=np.ones(5, np.int64),
        music_ids=np.asarray([248077] * frames + [stop]), music_tokens=np.zeros(frames, np.int32))
    edit.extend_forward({"lm_tokenizer": Tokenizer()}, artifacts, audio, 30.0, 7, "cpu", lambda: False,
                        lambda *a: None, extend_from=None, end_allowance=10.0, end_fade=2.0)
    join = edit.ending_start(audio, frames)
    assert seen["keep_frames"] == join < frames and len(seen["kept_ids"]) == join
    assert "duration: 80" in seen["prefix_text"] and seen["condition"].duration_seconds == 80.0
    assert seen["limit"] == p.music_token_budget(80.0, 10.0) == 2250
    assert seen["min_new"] == math.ceil((2000 - join) / 2)
    assert seen["edit"]["join_source"] == "ending_start" and seen["edit"]["source_ended_with_stop"] is True


def _run_continue(monkeypatch, *, join, reason, audio=None, recorded_fade=0.0, frames=100, new_frames=160,
                  reference=None, reference_strength=0.0, render_mode="windowed", passes=None):
    from core.models.ace_music.vendor.stages import StageResult

    class Runner:
        first, last = 0, 32767

        def __init__(self, lm, tokenizer, *, device, **kwargs):
            pass

        def sample(self, stage, prefix, ids, *, min_new, limit, **kwargs):
            assert min_new == 7 and limit == 999
            return StageResult(list(ids) + [5] * (new_frames - len(ids)), reason, new_frames - len(ids), 0.0, 0.0)

    monkeypatch.setattr(edit, "StageRunner", Runner)
    monkeypatch.setattr(edit, "GuidedRunner", Runner)
    monkeypatch.setattr(edit, "_encode", lambda *a: (None, None))
    monkeypatch.setattr(edit.render, "denoise", lambda model, silence, tokens, *a, **k: torch.zeros(len(tokens), 128))
    if passes is not None:
        monkeypatch.setattr(edit.render, "denoise_padded", lambda model, silence, tokens, prompt, lyric, **k: (
            passes.append(dict(k, frames=len(tokens))) or torch.zeros(len(tokens), 128)))
    decodes = []

    def decode(components, latent, start, end, half, device, check, edges=(0, 0)):
        """New latents (longer than the song) decode to 0.25, the stored song latents to 0.5 (unfaded)."""
        decodes.append((start, end))
        left, right = max(0, start - edit.DECODE_MARGIN), min(len(latent), end + edit.DECODE_MARGIN)
        return np.full(((right - left) * SPF, 2), 0.25 if len(latent) > frames else 0.5, dtype=np.float32), left

    monkeypatch.setattr(edit, "_decode", decode)
    lm = torch.nn.Module()
    lm.set_depth = lambda depth: None
    components = {"lm": lm, "lm_tokenizer": None, "model_identity": {},
                  "dit": SimpleNamespace(model=torch.nn.Module(), silence_latents=torch.zeros(1, 10, 128))}
    config = {"sampler": "midpoint", "steps": 16, "forwards_per_window": 32, "shift": 1.0, "render_mode": "windowed",
              "redo": 16, "loop_depth": 2, "decoder_half": False, "listening_master": False, "fade_in_sec": 0.005,
              "end_fade_sec": recorded_fade, "ending": "faded_at_budget" if recorded_fade else "model"}
    artifacts = SimpleNamespace(metadata={"effective_config": config}, latents=np.zeros((frames, 128), np.float32))
    audio = np.full((frames * SPF, 2), 0.5, dtype=np.float32) if audio is None else audio
    monkeypatch.setattr(edit.dataclasses, "replace", lambda obj, **changes: SimpleNamespace(**changes))
    result = edit._continue(components, artifacts, audio, keep_frames=join, song=SimpleNamespace(), prefix_ids=[1],
                            kept_ids=[5] * join, limit=999, sampling={}, seed=1, condition=None, device="cpu",
                            cancelled=lambda: False, progress=lambda *a: None, edit={"mode": "extend_forward"},
                            min_new=7, end_allowance=10.0, end_fade=0.5, reference=reference,
                            reference_strength=reference_strength, render_mode=render_mode)
    return result, result.waveform.T.numpy(), decodes


def test_continue_reports_agreement_with_its_reference(monkeypatch):
    """The written tokens are all 5; a reference of 5 over half its frames and 9 over the rest agrees on half."""
    reference = {frame: 5 if frame < 80 else 9 for frame in range(50, 110)}
    result, _, _ = _run_continue(monkeypatch, join=50, reason="length", reference=reference, reference_strength=4.0)
    edit_info = result.effective_config["edit"]
    assert edit_info["reference_strength"] == 4.0 and edit_info["token_agreement"] == 0.5


@pytest.mark.parametrize("join, reason", [(50, "length"), (100, "length"), (50, "stop"), (50, "context")])
def test_continue_keeps_the_prefix_and_fades_only_new_audio(monkeypatch, join, reason):
    audio = np.full((100 * SPF, 2), 0.5, dtype=np.float32)
    result, out, _ = _run_continue(monkeypatch, join=join, reason=reason, audio=audio)
    keep_until = join * SPF - edit.EXTEND_CROSSFADE
    assert out.shape == (160 * SPF, 2) and np.array_equal(out[:keep_until], audio[:keep_until])
    assert np.all(out[join * SPF:-RATE // 2 - 1] == 0.25), "nothing of the old audio after the cut"
    effective = result.effective_config
    assert effective["music_stop_reason"] == reason and effective["end_allowance_sec"] == 10.0
    if reason in ("length", "context"):
        cap = "budget" if reason == "length" else "context"
        assert effective["ending"] == f"faded_at_{cap}" and effective["end_fade_sec"] == 0.5
        assert out[-1, 0] == 0 and out[-RATE // 2 - 1, 0] == 0.25
    else:
        assert effective["ending"] == "model" and out[-1, 0] == 0.25
    assert effective["edit"]["stop_masked_new_tokens"] == 7 and effective["fade_in_sec"] == 0.005
    assert effective["edit"]["crossfade_samples"] == edit.EXTEND_CROSSFADE
    assert effective["edit"]["end_fade_removed_sec"] == 0.0


def test_a_whole_continuation_draws_the_new_frames_in_one_pass_with_every_kept_frame_locked(monkeypatch):
    passes = []
    audio = np.full((100 * SPF, 2), 0.5, dtype=np.float32)
    result, out, _ = _run_continue(monkeypatch, join=50, reason="stop", audio=audio, render_mode="whole",
                                   passes=passes)
    (only,) = passes
    assert only["frames"] == 160 and only["full_context"] is True and only["blend"] == 0
    assert only["keep"].tolist() == [True] * 50 + [False] * 110 and only["reference"].shape == (160, 128)
    assert result.windows == [(0, 160, 50, 0)] and result.effective_config["edit"]["render_mode"] == "whole"
    keep_until = 50 * SPF - edit.EXTEND_CROSSFADE
    assert np.array_equal(out[:keep_until], audio[:keep_until])


@pytest.mark.parametrize("join", [100, 96, 60, 40])
def test_a_recorded_end_fade_is_removed_from_reused_audio(monkeypatch, join):
    """Extending or retaking a song faded at the budget must not leave that fade inside the new song."""
    frames, n = 100, RATE
    audio = np.full((frames * SPF, 2), 0.5, dtype=np.float32)
    edge_fades(audio, 0, len(audio), 0, n)
    result, out, decodes = _run_continue(monkeypatch, join=join, reason="stop", audio=audio, recorded_fade=1.0)
    info = result.effective_config["edit"]
    first, cut = len(audio) - n, join * SPF
    reused_end = cut - edit.EXTEND_CROSSFADE
    if first < cut:
        assert info["end_fade_removed_sec"] == 1.0 and (first // SPF, frames) in decodes
        # The 10 ms splice crossfade at the fade start mixes in the barely faded old samples.
        assert np.allclose(out[first:reused_end], 0.5, atol=1e-4) and np.array_equal(out[:first], audio[:first])
    else:
        assert info["end_fade_removed_sec"] == 0.0 and np.array_equal(out[:reused_end], audio[:reused_end])


def test_shared_frame_flooring_keeps_grid_points():
    assert edit._frames(2.32, even=True) == 58
    assert edit.extend_join(np.zeros((100 * SPF, 2), np.float32), 100, 2.32, stopped=False)[0] == 58
    assert all(edit._frames(k * 0.08, even=True) == 2 * k for k in range(1, 7500))


def test_retake_budget_keeps_the_auto_ceiling():
    assert edit.retake_budget_base({"duration": 120.0, "max_duration": None}, 120.0, 10.0) == (120.0, 10.0)
    assert edit.retake_budget_base({"duration": 60.0, "max_duration": None}, 90.0, 10.0) == (90.0, 10.0)
    assert edit.retake_budget_base({"duration": None, "max_duration": 120.0}, 45.0, 10.0) == (120.0, 0.0)
    assert edit.retake_budget_base({"duration": None, "max_duration": 120.0}, 150.0, 10.0) == (150.0, 10.0)


def test_auto_duration_keeps_the_release_budget():
    from api.error_handlers import ValidationError
    from api.generation_utils import validate_ace_music_request
    from api.param_defaults import audio_defaults_for_arch
    from core.models.ace_music.pipeline import resolve_options
    defaults = audio_defaults_for_arch("ace_music")
    params = dict(defaults, prompt="beat", lyrics="", seed=-1, ace_music_auto_duration=True)
    assert resolve_options(params, seed=1)["end_allowance"] == 0.0
    assert resolve_options(dict(params, ace_music_auto_duration=False), seed=1)["end_allowance"] == 10.0
    validate_ace_music_request(params, {"ace_music_auto_duration": True, "ace_music_end_allowance_sec": 10.0}, defaults)
    with pytest.raises(ValidationError, match="fixed-duration"):
        validate_ace_music_request(dict(params, ace_music_end_allowance_sec=5.0),
                                   {"ace_music_auto_duration": True, "ace_music_end_allowance_sec": 5.0}, defaults)


def test_context_cap_is_a_distinct_stop_reason():
    runner = _runner()
    runner.context = 10
    result = runner.sample("music", [1, 2], [11, 12], seed=3, limit=100, recipe=RECIPE, min_new=50)
    assert result.reason == "context" and result.tokens == 6
    runner.context = 24576
    assert runner.sample("music", [1, 2], [11, 12], seed=3, limit=8, recipe=RECIPE, min_new=50).reason == "length"
    assert ending("context", 2.0, RATE * 10) == {"ending": "faded_at_context", "end_fade_sec": 2.0}
    assert ending("context", 0.0, RATE * 10)["ending"] == "cut_at_context"
