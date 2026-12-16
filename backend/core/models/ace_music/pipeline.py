"""SushiUI lifecycle for ACE Music V1 Flash: LM stages, DiT windows, one decode."""
from __future__ import annotations

import copy
import time
from typing import NamedTuple

import numpy as np
import torch

from . import render
from .vendor import protocol as p
from .vendor.dit import LYRIC_TOKENS, PROMPT_TOKENS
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
        # Auto duration keeps the release ceiling: max_duration is a maximum.
        "end_allowance": 0.0 if params["ace_music_auto_duration"] else float(params["ace_music_end_allowance_sec"]),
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


# Decoded songs start at sample 0 with |x| about 0.04, an audible click.
FADE_IN_SECONDS = 0.005


def fade_samples(seconds) -> int:
    return max(0, round(float(seconds or 0) * p.SAMPLE_RATE))


def _rising(length):
    return (0.5 - 0.5 * np.cos(np.pi * np.arange(length) / length)).astype(np.float32)


def edge_fades(segment, offset, total, fade_in, fade_out):
    """Raised-cosine fades over song samples ``[0, fade_in)`` and ``[total - fade_out, total)``, in place.

    ``segment`` holds song samples ``[offset, offset + len(segment))``; only its share of each fade is applied.
    """
    end = offset + len(segment)
    if fade_in > 0 and offset < fade_in:
        stop = min(fade_in, end)
        segment[:stop - offset] *= _rising(fade_in)[offset:stop, None]
    first = total - fade_out
    if fade_out > 0 and end > first:
        start = max(offset, first)
        segment[start - offset:] *= _rising(fade_out)[::-1][start - first:end - first, None]
    return segment


def ending(reason, fade_seconds, room_samples) -> dict:
    """How a song ends: the model's stop token, or the budget / context cap with an end fade of at most
    ``room_samples``."""
    cap = {"length": "budget", "context": "context"}.get(reason)
    if cap is None:
        return {"ending": "model", "end_fade_sec": 0.0}
    applied = min(fade_samples(fade_seconds), max(0, room_samples))
    return {"ending": f"faded_at_{cap}" if applied else f"cut_at_{cap}", "end_fade_sec": applied / p.SAMPLE_RATE}


class Residency:
    """Stages modules on the device; with ``keep`` a successful generation leaves them there."""

    def __init__(self, device, keep: bool, modules):
        self.device, self.keep, self.modules = device, keep, list(modules)

    def enter(self, module):
        _move(module, self.device)

    def leave(self, module):
        if not self.keep:
            _move(module, "cpu")
            torch.cuda.empty_cache()

    def abort(self):
        """Offload every component, including ones a previous generation kept resident."""
        for module in self.modules:
            _move(module, "cpu")
        torch.cuda.empty_cache()

    def settle(self) -> bool:
        """Whether the modules stay resident; offloads them when free VRAM is below the headroom."""
        if not self.keep:
            return False
        from core.keep_hot import KEEP_HOT_VRAM_HEADROOM_BYTES, _add_generation_warning
        if torch.device(self.device).type == "cuda" and \
                torch.cuda.mem_get_info(self.device)[0] < KEEP_HOT_VRAM_HEADROOM_BYTES:
            self.abort()
            _add_generation_warning("ACE Music models were offloaded after generation: free VRAM is below the "
                                    "keep-models-hot headroom", code="keep_models_hot_offloaded")
            return False
        return True


@torch.inference_mode()
def generate(components, params, device, seed, cancelled, progress, on_stage=None) -> AceMusicTxt2AudResult:
    """``on_stage(stage)`` runs before each language-model stage and with ``None`` once the LM is done.

    A loaded finetune (``lm_overlay``) is swapped in for its stages first and the base restored in every case.
    """
    dit = components["dit"]
    residency = Residency(device, bool(params.get("keep_models_hot")),
                          (components["lm"], dit.prompt_encoder, dit.lyrics_encoder, dit.model, components["decoder"]))
    overlay = components.get("lm_overlay")
    finetuned = []
    hook = on_stage
    if overlay is not None:
        def hook(stage):
            overlay.stage(stage)
            finetuned.append(stage)
            if on_stage is not None:
                on_stage(stage)
    try:
        result = _generate(components, params, device, seed, cancelled, progress, residency, hook)
    except BaseException:
        residency.abort()
        raise
    finally:
        if overlay is not None:
            overlay.rest()
    if overlay is not None:
        result.effective_config["lm_finetune"] = overlay.report(finetuned)
    return result


def _generate(components, params, device, seed, cancelled, progress, residency, on_stage) -> AceMusicTxt2AudResult:
    lm, dit, decoder = components["lm"], components["dit"], components["decoder"]
    options = resolve_options(params, seed)
    sampler = params["ace_music_sampler"]
    steps = int(params["ace_music_steps"] or default_steps(sampler))
    forwards = evaluations(sampler, steps)
    render_mode = params["ace_music_render_mode"]
    redo = int(params["ace_music_redo"])
    depth = int(params["ace_music_loop_depth"])
    half_decoder = bool(params["ace_music_decoder_half"])
    head = render.edge_frames(params.get("ace_music_head_silence_sec"))
    tail = render.edge_frames(params.get("ace_music_tail_silence_sec"))
    shift = float(components["sampler_settings"].get("shift", 1.0))
    if render_mode not in ("windowed", "whole"):
        raise ValueError("ACE Music render mode must be windowed or whole")
    timings = {}

    def check():
        if cancelled():
            raise InterruptedError("ACE Music generation cancelled")

    lm_budget = p.music_token_budget(options["duration"] or options["max_duration"], options["end_allowance"])
    end_fade = float(params["ace_music_end_fade_sec"])
    counts = {}

    def on_token(stage, produced):
        counts[stage] = produced
        total = {"plan": p.PLAN_TOKENS, "abc": p.ABC_TOKENS, "music": lm_budget}[stage]
        progress(stage, produced, total)

    started = time.perf_counter()
    lm.set_depth(depth)
    residency.enter(lm)
    runner = StageRunner(lm, components["lm_tokenizer"], device=device)
    song = runner.run(options, cancelled=cancelled, on_token=on_token,
                      log=lambda message: print(f"[ACE Music] {message}"), on_stage=on_stage)
    if on_stage is not None:
        on_stage(None)
    timings["lm"] = {"seconds": time.perf_counter() - started, "stages": song.timings}
    residency.leave(lm)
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
        residency.enter(encoder)
        encoded[name] = encoder(ids.to(device))
        residency.leave(encoder)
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
    residency.enter(model)
    silence = dit.silence_latents[0].to(device)
    for window in windows:
        reference = latent[window.start:window.start + window.overlap]
        result = render.denoise_window(model, silence, tokens[window.start:window.end], encoded["prompt"],
                                       encoded["lyric"], seed=seed, reference=reference, redo=window.redo,
                                       sampler=sampler, forwards=forwards, shift=shift,
                                       full_context=render_mode == "whole", head=head if window.start == 0 else 0,
                                       tail=tail if window.end == frames else 0, on_forward=on_forward)
        latent = torch.cat((latent[:window.start], result))
    residency.leave(model)
    latent = latent.float().cpu()
    timings["dit"] = {"seconds": time.perf_counter() - started, "windows": len(windows), "forwards": total}
    check()

    started = time.perf_counter()
    network = copy.deepcopy(decoder).half() if half_decoder else decoder
    chunks = {"done": 0}
    chunk_total = max(1, -(-max(0, frames + head + tail - 128) // 96) + 1)
    quiet = dit.silence_latents[0]

    def on_chunk():
        check()
        chunks["done"] += 1
        progress("decode", chunks["done"], chunk_total)

    if half_decoder:
        _move(network, device)
        pcm = render.decode_with_edges(lambda rows: AudioDecoder(network, half=True).decode(rows, on_chunk=on_chunk),
                                       latent, quiet, head, tail, p.SAMPLES_PER_FRAME)
        del network
        torch.cuda.empty_cache()
    else:
        residency.enter(network)
        pcm = render.decode_with_edges(lambda rows: AudioDecoder(network).decode(rows, on_chunk=on_chunk),
                                       latent, quiet, head, tail, p.SAMPLES_PER_FRAME)
        residency.leave(network)
    if not torch.isfinite(pcm).all():
        raise FloatingPointError("ACE Music decoder produced non-finite audio")
    pcm = pcm.float().cpu().numpy()
    output_gain = None
    if params["ace_music_listening_master"]:
        from .vendor.audio_output import listening_master
        pcm, output_gain = listening_master(pcm)
    end = ending(song.timings["music"]["reason"], end_fade, len(pcm))
    fade_in = min(fade_samples(FADE_IN_SECONDS), len(pcm))
    edge_fades(pcm, 0, len(pcm), fade_in, fade_samples(end["end_fade_sec"]))
    waveform = torch.from_numpy(pcm).T.clamp(-1, 1).contiguous()
    timings["decode"] = {"seconds": time.perf_counter() - started}
    effective = {
        "options": {k: v for k, v in options.items() if k != "sampling"}, "sampling": options["sampling"],
        "sampler": sampler, "steps": steps, "forwards_per_window": forwards, "shift": shift,
        "render_mode": render_mode, "redo": redo, "loop_depth": depth, "decoder_half": half_decoder,
        "listening_master": output_gain is not None, "output_gain": output_gain,
        "dit_language": lyric_text.split("\n", 2)[1], "guidance": "none",
        "decode": "single pass over the assembled latent", "keep_models_hot": residency.settle(),
        "music_budget_tokens": lm_budget, "end_allowance_sec": options["end_allowance"],
        "music_stop_reason": song.timings["music"]["reason"], **end, "fade_in_sec": fade_in / p.SAMPLE_RATE,
        "head_silence_frames": head, "tail_silence_frames": tail,
    }
    return AceMusicTxt2AudResult(waveform, p.SAMPLE_RATE, seed, song, latent,
                                 [(w.start, w.end, w.overlap, w.redo) for w in windows], effective, timings,
                                 dict(components["model_identity"]))
