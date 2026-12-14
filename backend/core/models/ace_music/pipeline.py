"""SushiUI lifecycle for ACE Music V1 Flash: LM stages, DiT windows, one decode."""
from __future__ import annotations

import copy
import time
from typing import NamedTuple

import torch

from .vendor import protocol as p
from .vendor.dit import LYRIC_TOKENS, PROMPT_TOKENS, denoise
from .vendor.decoder import AudioDecoder
from .vendor.sampling import default_steps, evaluations
from .vendor.stages import SongPlan, StageRunner


class AceMusicTxt2AudResult(NamedTuple):
    waveform: torch.Tensor
    sample_rate: int
    seed: int
    song: SongPlan
    latents: torch.Tensor
    windows: list
    effective_config: dict
    timings: dict
    model_identity: dict


def resolve_options(params: dict, seed: int) -> dict:
    """Map resolved API parameters onto the release's request options."""
    caption = str(params.get("prompt") or "").strip()
    if not caption:
        raise ValueError("ACE Music needs a caption (prompt)")
    lyrics = str(params.get("lyrics") or "").strip()
    if len(caption) + len(lyrics) > 4096:
        raise ValueError("ACE Music caption and lyrics must fit 4096 characters together")
    duration = float(params["audio_duration"])
    if not 0.08 <= duration <= p.MAX_DURATION_SECONDS:
        raise ValueError(f"ACE Music duration must be between 0.08 and {p.MAX_DURATION_SECONDS} seconds")
    options = {
        "caption": caption, "lyrics": lyrics, "abc": bool(params["ace_music_abc"]), "seed": seed,
        "duration": None if params["ace_music_auto_duration"] else duration,
        "max_duration": duration if params["ace_music_auto_duration"] else None,
        "bpm": None, "keyscale": None, "timesignature": None,
    }
    bpm = params.get("ace_music_bpm")
    if bpm is not None:
        bpm = float(bpm)
        if not 0.08 <= bpm <= 300:
            raise ValueError("ACE Music bpm must be between 0.08 and 300")
        options["bpm"] = bpm
    for name in ("keyscale", "timesignature"):
        options[name] = str(params.get(f"ace_music_{name}") or "").strip() or None
    score = str(params.get("ace_music_score") or "").strip()
    if score:
        complete = p.completed_abc_prefix(score + "\n")
        if not complete:
            raise ValueError("The ACE Music score needs a K: header and at least one complete bar")
        options["score"] = complete
        options["abc"] = True
        for name, value in p.score_metas(complete).items():
            if options.get(name) is None:
                options[name] = value
    options["sampling"] = p.validate_sampling({"music": {
        "temperature": params["temperature"], "top_k": params["top_k"], "top_p": params["top_p"],
        "penalty": params["repetition_penalty"], "window": params["ace_music_penalty_window"]}})
    return options


def _move(module, device, dtype=None):
    module.to(device=device, **({} if dtype is None else {"dtype": dtype}))


@torch.inference_mode()
def generate(components, params, device, seed, cancelled, progress) -> AceMusicTxt2AudResult:
    lm, dit, decoder = components["lm"], components["dit"], components["decoder"]
    options = resolve_options(params, seed)
    sampler = params["ace_music_sampler"]
    steps = int(params["ace_music_steps"] or default_steps(sampler))
    forwards = evaluations(sampler, steps)
    render_mode = params["ace_music_render_mode"]
    redo = int(params["ace_music_redo"])
    depth = int(params["ace_music_loop_depth"])
    half_decoder = bool(params["ace_music_decoder_half"])
    shift = float(components["sampler_settings"].get("shift", 1.0))
    if render_mode not in ("windowed", "whole"):
        raise ValueError("ACE Music render mode must be windowed or whole")
    timings = {}

    def check():
        if cancelled():
            raise InterruptedError("ACE Music generation cancelled")

    lm_budget = (options["duration"] or options["max_duration"]) * p.MUSIC_TOKEN_RATE_HZ
    counts = {}

    def on_token(stage, produced):
        counts[stage] = produced
        total = {"plan": p.PLAN_TOKENS, "abc": p.ABC_TOKENS, "music": lm_budget}[stage]
        progress(stage, produced, total)

    try:
        started = time.perf_counter()
        lm.set_depth(depth)
        _move(lm, device)
        runner = StageRunner(lm, components["lm_tokenizer"], device=device)
        song = runner.run(options, cancelled=cancelled, on_token=on_token,
                          log=lambda message: print(f"[ACE Music] {message}"))
        timings["lm"] = {"seconds": time.perf_counter() - started, "stages": song.timings}
    finally:
        _move(lm, "cpu")
        torch.cuda.empty_cache()
    check()

    language = str(params.get("ace_music_language") or "").strip()
    condition = song.condition
    if language:
        condition = p.Condition(**{**condition.to_dict(), "vocal_language": language})
    prompt_text, lyric_text = p.format_condition(condition)
    tokenizer = components["dit_tokenizer"]
    started = time.perf_counter()
    encoded = {}
    for name, encoder, text, limit in (("prompt", dit.prompt_encoder, prompt_text, PROMPT_TOKENS),
                                       ("lyric", dit.lyrics_encoder, lyric_text, LYRIC_TOKENS)):
        ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=limit,
                        return_tensors="pt").input_ids
        try:
            _move(encoder, device)
            encoded[name] = encoder(ids.to(device))
        finally:
            _move(encoder, "cpu")
    torch.cuda.empty_cache()
    timings["condition"] = {"seconds": time.perf_counter() - started}
    check()

    tokens = song.music_tokens
    frames = len(tokens)
    windows = ([p.Window(0, frames, 0, 0)] if render_mode == "whole" else p.stream_windows(frames, redo))
    done, total = 0, forwards * len(windows)

    def on_forward():
        nonlocal done
        check()
        done += 1
        progress("dit", done, total)

    started = time.perf_counter()
    latent = torch.zeros((0, 128), dtype=torch.float32, device=device)
    model = dit.model
    try:
        _move(model, device)
        silence = dit.silence_latents[0].to(device)
        for window in windows:
            reference = latent[window.start:window.start + window.overlap]
            result = denoise(model, silence, tokens[window.start:window.end], encoded["prompt"], encoded["lyric"],
                             seed=seed, reference=reference, redo=window.redo, sampler=sampler, forwards=forwards,
                             shift=shift, full_context=render_mode == "whole", on_forward=on_forward)
            latent = torch.cat((latent[:window.start], result))
    finally:
        _move(model, "cpu")
        torch.cuda.empty_cache()
    latent = latent.float().cpu()
    timings["dit"] = {"seconds": time.perf_counter() - started, "windows": len(windows), "forwards": total}
    check()

    started = time.perf_counter()
    network = copy.deepcopy(decoder).half() if half_decoder else decoder
    chunks = {"done": 0}
    chunk_total = max(1, -(-max(0, frames - 128) // 96) + 1)

    def on_chunk():
        check()
        chunks["done"] += 1
        progress("decode", chunks["done"], chunk_total)

    try:
        _move(network, device)
        pcm = AudioDecoder(network, half=half_decoder).decode(latent, on_chunk=on_chunk)
    finally:
        _move(network, "cpu")
        torch.cuda.empty_cache()
    if not torch.isfinite(pcm).all():
        raise FloatingPointError("ACE Music decoder produced non-finite audio")
    pcm = pcm.float().cpu().numpy()
    output_gain = None
    if params["ace_music_listening_master"]:
        from .vendor.audio_output import listening_master
        pcm, output_gain = listening_master(pcm)
    waveform = torch.from_numpy(pcm).T.clamp(-1, 1).contiguous()
    timings["decode"] = {"seconds": time.perf_counter() - started}
    effective = {
        "options": {k: v for k, v in options.items() if k != "sampling"}, "sampling": options["sampling"],
        "sampler": sampler, "steps": steps, "forwards_per_window": forwards, "shift": shift,
        "render_mode": render_mode, "redo": redo, "loop_depth": depth, "decoder_half": half_decoder,
        "listening_master": output_gain is not None, "output_gain": output_gain,
        "dit_language": lyric_text.split("\n", 2)[1], "guidance": "none",
        "decode": "single pass over the assembled latent",
    }
    return AceMusicTxt2AudResult(waveform, p.SAMPLE_RATE, seed, song, latent,
                                 [(w.start, w.end, w.overlap, w.redo) for w in windows], effective, timings,
                                 dict(components["model_identity"]))
