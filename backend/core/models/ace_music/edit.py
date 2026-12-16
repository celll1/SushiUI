"""Edits of a SushiUI-generated ACE Music song from its sidecar: range re-render, retake, extend.

The release ships no audio encoder or music tokenizer, so every edit starts from the tokens and
latents saved at generation time; arbitrary uploads cannot be edited.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import re
import time

import numpy as np
import torch

from .artifacts import AceMusicArtifacts
from .pipeline import FADE_IN_SECONDS, AceMusicTxt2AudResult, _move, edge_fades, ending, fade_samples
from .vendor import protocol as p
from .vendor.decoder import AudioDecoder
from . import render
from .vendor.dit import LYRIC_TOKENS, PROMPT_TOKENS, WINDOW_FRAMES
from .vendor.qwen35 import KVCache
from .vendor.sampling import native_sampler
from .vendor.stages import SongPlan, StageRunner

SPF = p.SAMPLES_PER_FRAME
DECODE_MARGIN = 64
SPLICE_CROSSFADE = int(0.01 * p.SAMPLE_RATE)
EXTEND_CROSSFADE = int(0.1 * p.SAMPLE_RATE)
REPAINT_MODES = ("rerender", "retake", "rearrange")
# Logit added to the song's own token at each frame; 20 makes it all but certain whenever the recipe keeps it.
REFERENCE_STRENGTH_MAX = 20.0
ENDING_WINDOW_FRAMES = 3 * p.FRAME_RATE
ENDING_LEVEL_DB = 12.0
ENDING_MAX_FRAMES = 20 * p.FRAME_RATE
PREPEND_MIN_SECONDS = 2.0
LEAD_IN_MAX_FRAMES = p.FRAME_RATE


def _settings(artifacts: AceMusicArtifacts) -> dict:
    config = artifacts.metadata["effective_config"]
    return {key: config[key] for key in ("sampler", "steps", "forwards_per_window", "shift", "render_mode", "redo",
                                         "loop_depth", "decoder_half")} | {
        "listening_master": bool(config.get("listening_master")), "output_gain": config.get("output_gain"),
        "dit_language": config.get("dit_language"), "fade_in": fade_samples(config.get("fade_in_sec")),
        "end_fade": fade_samples(config.get("end_fade_sec")),
        "edges": (int(config.get("head_silence_frames", 0)), int(config.get("tail_silence_frames", 0)))}


def _condition(artifacts: AceMusicArtifacts, duration=None) -> p.Condition:
    condition = p.Condition(**artifacts.metadata["condition"])
    if duration is not None:
        condition = dataclasses.replace(condition, duration_seconds=float(duration))
    return condition


def _encode(components, condition: p.Condition, language: str | None, device):
    if language:
        condition = dataclasses.replace(condition, vocal_language=language)
    prompt_text, lyric_text = p.format_condition(condition)
    dit, tokenizer = components["dit"], components["dit_tokenizer"]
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
    return encoded["prompt"], encoded["lyric"]


def _decode(components, latent, start, end, half, device, check, edges=(0, 0)):
    """Raw PCM ``[samples, 2]`` of frames ``[start, end)``, decoded with a margin on each side.

    ``edges`` (head, tail) silent frames are decoder context where the margin reaches the song's first or last frame,
    as the song itself was decoded.
    """
    left, right = max(0, start - DECODE_MARGIN), min(len(latent), end + DECODE_MARGIN)
    head = edges[0] if left == 0 else 0
    tail = edges[1] if right == len(latent) else 0
    decoder = components["decoder"]
    network = copy.deepcopy(decoder).half() if half else decoder
    try:
        _move(network, device)
        pcm = render.decode_with_edges(lambda rows: AudioDecoder(network, half=half).decode(rows, on_chunk=check),
                                       latent[left:right], components["dit"].silence_latents[0], head, tail, SPF)
    finally:
        _move(network, "cpu")
        torch.cuda.empty_cache()
    pcm = pcm.float().cpu().numpy()
    if not np.isfinite(pcm).all():
        raise FloatingPointError("ACE Music decoder produced non-finite audio")
    return pcm, left


def _master(raw, raw_start_sample, start_sample, end_sample, settings):
    """Process ``[start_sample, end_sample)`` of the song like the original output (same gain)."""
    local = slice(start_sample - raw_start_sample, end_sample - raw_start_sample)
    if not settings["listening_master"]:
        return np.clip(raw[local], -1, 1).astype(np.float32)
    from .vendor.audio_output import processed_range
    return processed_range(raw, local.start, local.stop, settings["output_gain"]).astype(np.float32)


def _crossfade(old, new, length):
    if length <= 0:
        return new
    weight = np.linspace(0, 1, length + 2, dtype=np.float32)[1:-1, None]
    out = new.copy()
    out[:length] = (1 - weight) * old[:length] + weight * new[:length]
    return out


def _result(artifacts, song, latent, waveform, seed, windows, edit, timings, components, stages_run=(), updates=None):
    effective = dict(artifacts.metadata["effective_config"]) | (updates or {})
    effective["edit"] = edit
    effective.pop("lm_finetune", None)
    if components.get("lm_overlay") is not None:
        effective["lm_finetune"] = components["lm_overlay"].report(stages_run)
    return AceMusicTxt2AudResult(torch.from_numpy(np.ascontiguousarray(waveform.T)), p.SAMPLE_RATE, seed, song,
                                 latent, windows, effective, timings, dict(components["model_identity"]))


def _song(artifacts: AceMusicArtifacts) -> SongPlan:
    m = artifacts.metadata
    return SongPlan(chat=m["chat"], plan=m["plan"], metadata=m["metadata"], condition=_condition(artifacts),
                    abc=m.get("abc"), abc_prompt_ids=artifacts.abc_prompt_ids.tolist(),
                    abc_ids=artifacts.abc_ids.tolist(), music_prefix_ids=artifacts.music_prefix_ids.tolist(),
                    music_ids=artifacts.music_ids.tolist(), music_tokens=artifacts.music_tokens.tolist(),
                    attempts=int(m.get("plan_attempts", 1)), warnings=[])


def _frames(seconds, *, even, ceil=False) -> int:
    """Seconds to frames; the epsilon keeps grid points such as 2.32 s (57.99999 frames) on their frame."""
    scaled = float(seconds) * p.FRAME_RATE
    frames = math.ceil(scaled - 1e-6) if ceil else math.floor(scaled + 1e-6)
    return (frames + (frames % 2 if ceil else -(frames % 2))) if even else frames


@torch.inference_mode()
def rerender_range(components, artifacts: AceMusicArtifacts, audio: np.ndarray, start_s: float, end_s: float, seed,
                   device, cancelled, progress, *, strength=1.0, guide=None, render_mode=None):
    """Re-render ``[start_s, end_s)`` with the DiT, keeping the music tokens; samples outside are unchanged.

    ``strength`` below 1 starts the range from the song's own latents noised to that flow time instead of from noise;
    ``guide`` (a ``GuideSpec``) pulls the range toward a song's latents early in the flow.
    """
    if not 0.0 < float(strength) <= 1.0:
        raise ValueError("The ACE Music re-render strength must be in (0, 1]")
    if guide is not None and float(strength) <= 1.0 - guide.span:
        raise ValueError(f"The ACE Music guide acts above flow time {1.0 - guide.span:g} (1 - span); a re-render from "
                         f"strength {float(strength):g} never reaches it")
    tokens = artifacts.music_tokens.tolist()
    frames = len(tokens)
    fs, fe = max(0, _frames(start_s, even=False)), min(frames, _frames(end_s, even=False, ceil=True))
    if fe - fs < 2:
        raise ValueError("The ACE Music re-render range must cover at least two 40 ms frames")
    latent, out, edit, timings, windows = _render_range(components, artifacts, audio, tokens, fs, fe,
                                                        _condition(artifacts), seed, device, cancelled, progress,
                                                        float(strength), guide, render_mode)
    edit.update(mode="rerender", strength=float(strength))
    return _result(artifacts, _song(artifacts), latent, out, seed, windows, edit, timings, components)


def _render_mode(requested, settings) -> str:
    mode = requested or settings["render_mode"]
    if mode not in ("windowed", "whole"):
        raise ValueError("The ACE Music render mode must be 'windowed' or 'whole'")
    return mode


def _render_range(components, artifacts, audio, tokens, fs, fe, condition, seed, device, cancelled, progress,
                  strength=1.0, guide=None, render_mode=None):
    """DiT pass over ``[fs, fe)`` of ``tokens`` between the song's kept latents (all of them with ``render_mode``
    whole, else 256 frames on each side; None: the song's mode), decoded and spliced into ``audio`` with 10 ms
    crossfades just outside the range: ``(latent, audio, edit, timings, windows)``."""
    settings = _settings(artifacts)
    mode = _render_mode(render_mode, settings)
    latent_old = torch.from_numpy(artifacts.latents).float()
    frames = len(tokens)
    guided = _guide_over(guide, frames, fs, fe)
    lo, hi = (0, frames) if mode == "whole" else (max(0, fs - p.CONTEXT_FRAMES), min(frames, fe + p.CONTEXT_FRAMES))
    full_context = hi - lo > WINDOW_FRAMES
    check = _checker(cancelled)
    started = time.perf_counter()
    prompt, lyric = _encode(components, condition, settings["dit_language"], device)
    total = render.flow_calls(native_sampler(settings["sampler"]), settings["forwards_per_window"], settings["shift"],
                              strength)
    done = 0

    def on_forward():
        nonlocal done
        check()
        done += 1
        progress("dit", done, total)

    keep = torch.ones(hi - lo, dtype=torch.bool)
    keep[fs - lo:fe - lo] = False
    model = components["dit"].model
    try:
        _move(model, device)
        silence = components["dit"].silence_latents[0].to(device)
        head, tail = settings["edges"]
        region = render.denoise_padded(model, silence, tokens[lo:hi], prompt, lyric, reference=latent_old[lo:hi],
                                       keep=keep, seed=seed, sampler=settings["sampler"], forwards=total,
                                       shift=settings["shift"], full_context=full_context, blend=settings["redo"],
                                       head=head if lo == 0 else 0, tail=tail if hi == frames else 0,
                                       on_forward=on_forward, strength=strength,
                                       guide=None if guided is None else guided.window(lo, hi))
    finally:
        _move(model, "cpu")
        torch.cuda.empty_cache()
    latent = latent_old.clone()
    latent[lo:hi] = region.float().cpu()
    dit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    raw, raw_start = _decode(components, latent, fs, fe, settings["decoder_half"], device,
                             lambda: (check(), progress("decode", 1, 1)), settings["edges"])
    a, b = max(0, fs * SPF - SPLICE_CROSSFADE), min(len(audio), fe * SPF + SPLICE_CROSSFADE)
    new = edge_fades(_master(raw, raw_start * SPF, a, b, settings), a, len(audio), settings["fade_in"],
                     settings["end_fade"])
    out = audio.copy()
    segment = _crossfade(audio[a:b], new, fs * SPF - a)
    tail = b - fe * SPF
    if tail > 0:
        segment[-tail:] = _crossfade(new[-tail:], audio[fe * SPF:b], tail)
    out[a:b] = segment
    timings = {"dit": {"seconds": dit_seconds, "forwards": done}, "decode": {"seconds": time.perf_counter() - started}}
    edit = {"frames": [fs, fe], "dit_frames": [lo, hi], "full_context": full_context, "seed": seed,
            "render_mode": mode}
    if guided is not None:
        edit["guide"] = guide.record(guided, latent)
    return latent, out, edit, timings, [(lo, hi, hi - lo, 0)]


def _checker(cancelled):
    def check():
        if cancelled():
            raise InterruptedError("ACE Music generation cancelled")
    return check


class GuidedRunner(StageRunner):
    """The music stage pulled toward reference ids: ``strength`` is added to the logit of ``reference[frame]`` before
    the sampling recipe (frames count from the first music id, which ``history`` starts at)."""

    def __init__(self, *args, reference=None, strength=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference, self.strength = reference or {}, float(strength)

    def pick(self, logits, stage, recipe, history, generator, allow_stop=True):
        target = self.reference.get(len(history)) if stage == "music" and self.strength else None
        if target is not None:
            logits = logits.clone()
            logits[target] += self.strength
        return super().pick(logits, stage, recipe, history, generator, allow_stop)


def _sample_music(components, artifacts, device, cancelled, progress, *, prefix_ids, kept_ids, limit, sampling, seed,
                  min_new, reference=None, reference_strength=0.0):
    """``(StageResult, runner, timing)`` of the music stage after ``kept_ids``."""
    settings = _settings(artifacts)
    lm = components["lm"]
    overlay = components.get("lm_overlay")
    started = time.perf_counter()
    try:
        lm.set_depth(int(settings["loop_depth"]))
        _move(lm, device)
        if overlay is not None:
            overlay.stage("music")
        if reference_strength:
            runner = GuidedRunner(lm, components["lm_tokenizer"], device=device, reference=reference,
                                  strength=reference_strength)
        else:
            runner = StageRunner(lm, components["lm_tokenizer"], device=device)
        result = runner.sample("music", prefix_ids, kept_ids, seed=seed + 1, limit=limit, recipe=sampling,
                               cancelled=cancelled, min_new=min_new,
                               on_token=lambda stage, n: progress("music", n, limit - len(kept_ids)))
    finally:
        try:
            if overlay is not None:
                overlay.rest()
        finally:
            _move(lm, "cpu")
            torch.cuda.empty_cache()
    return result, runner, {"seconds": time.perf_counter() - started, "tokens": result.tokens, "reason": result.reason}


def _continue(components, artifacts, audio, *, keep_frames, song, prefix_ids, kept_ids, limit, sampling, seed,
              condition, device, cancelled, progress, edit, min_new, end_allowance, end_fade, reference=None,
              reference_strength=0.0, guide=None, render_mode=None):
    """LM continues the music stage after ``kept_ids``; the DiT draws the new frames in one pass with every kept
    frame locked (``render_mode`` whole) or resumes windowed behind a 256-frame lock (None: the song's mode).

    Stop tokens are masked until ``min_new`` new tokens exist; a continuation stopped by ``limit`` ends with a
    fade of ``end_fade`` seconds inside the new audio. The last 0.1 s before the cut, where both decode the same
    locked latents, is crossfaded; the old audio after the cut is another continuation and is never mixed in.
    """
    settings = _settings(artifacts)
    mode = _render_mode(render_mode, settings)
    check = _checker(cancelled)
    timings = {}
    result, runner, timings["lm"] = _sample_music(
        components, artifacts, device, cancelled, progress, prefix_ids=prefix_ids, kept_ids=kept_ids, limit=limit,
        sampling=sampling, seed=seed, min_new=min_new, reference=reference, reference_strength=reference_strength)
    tokens = p.raw_music_tokens(result.ids, runner.first, runner.last)
    if len(tokens) <= keep_frames:
        raise ValueError("The ACE Music language model wrote no new music tokens")
    agreement = _reference_agreement(tokens, reference, runner.first) if reference_strength else None
    guided = _guide_over(guide, len(tokens), keep_frames, len(tokens))
    started = time.perf_counter()
    prompt, lyric = _encode(components, condition, settings["dit_language"], device)
    if mode == "whole":
        windows = [p.Window(0, len(tokens), keep_frames, 0)]
    else:
        windows = p.stream_windows(len(tokens), int(settings["redo"]), retake=True, rendered=keep_frames)
    total, done = settings["forwards_per_window"] * len(windows), 0

    def on_forward():
        nonlocal done
        check()
        done += 1
        progress("dit", done, total)

    latent = torch.from_numpy(artifacts.latents[:keep_frames]).float().to(device)
    model = components["dit"].model
    try:
        _move(model, device)
        silence = components["dit"].silence_latents[0].to(device)
        if mode == "whole":
            kept = torch.zeros(len(tokens), dtype=torch.bool)
            kept[:keep_frames] = True
            rows = torch.cat((latent.cpu(), torch.zeros(len(tokens) - keep_frames, 128)))
            latent = render.denoise_padded(model, silence, tokens, prompt, lyric, reference=rows, keep=kept, seed=seed,
                                           sampler=settings["sampler"], forwards=settings["forwards_per_window"],
                                           shift=settings["shift"], full_context=True, blend=0,
                                           head=settings["edges"][0], tail=settings["edges"][1],
                                           on_forward=on_forward, guide=guided)
        else:
            for window in windows:
                overlap = latent[window.start:window.start + window.overlap]
                rows = render.denoise_window(model, silence, tokens[window.start:window.end], prompt, lyric,
                                             seed=seed, reference=overlap, redo=window.redo,
                                             sampler=settings["sampler"], forwards=settings["forwards_per_window"],
                                             shift=settings["shift"], full_context=False,
                                             head=settings["edges"][0] if window.start == 0 else 0,
                                             tail=settings["edges"][1] if window.end == len(tokens) else 0,
                                             on_forward=on_forward,
                                             guide=None if guided is None else guided.window(window.start,
                                                                                             window.end))
                latent = torch.cat((latent[:window.start], rows))
    finally:
        _move(model, "cpu")
        torch.cuda.empty_cache()
    latent = latent.float().cpu()
    timings["dit"] = {"seconds": time.perf_counter() - started, "windows": len(windows)}
    started = time.perf_counter()
    raw, raw_start = _decode(components, latent, keep_frames, len(latent), settings["decoder_half"], device,
                             lambda: (check(), progress("decode", 1, 1)), settings["edges"])
    cut = keep_frames * SPF
    audio, unfaded = _without_end_fade(components, artifacts, audio, settings, cut, device, check)
    join = max(raw_start * SPF, cut - EXTEND_CROSSFADE)
    new = _master(raw, raw_start * SPF, join, len(latent) * SPF, settings)
    out = np.concatenate((audio[:join], _crossfade(audio[join:cut], new, cut - join)))
    fade = cut - join
    end = ending(result.reason, end_fade, len(out) - cut)
    edge_fades(out, 0, len(out), 0, fade_samples(end["end_fade_sec"]))
    timings["decode"] = {"seconds": time.perf_counter() - started}
    new_song = dataclasses.replace(song, music_ids=result.ids, music_tokens=tokens, condition=condition)
    edit = dict(edit, seed=seed, frames=[keep_frames, len(tokens)], lm_reason=result.reason, crossfade_samples=fade,
                stop_masked_new_tokens=min_new, end_fade_removed_sec=unfaded / p.SAMPLE_RATE, render_mode=mode, **end)
    if reference_strength:
        edit.update(reference_strength=float(reference_strength), token_agreement=agreement)
    if guided is not None:
        edit["guide"] = guide.record(guided, latent)
    updates = {"music_budget_tokens": limit, "end_allowance_sec": end_allowance, "music_stop_reason": result.reason,
               **end}
    return _result(artifacts, new_song, latent, out, seed,
                   [(w.start, w.end, w.overlap, w.redo) for w in windows], edit, timings, components, ("music",),
                   updates)


def _without_end_fade(components, artifacts, audio, settings, used_end, device, check):
    """``audio`` with its recorded end fade undone where samples before ``used_end`` reuse it, and the samples undone.

    The faded tail is re-decoded from the stored latents and mastered with the song's own gain.
    """
    length = settings["end_fade"]
    first = len(audio) - length
    if length <= 0 or first >= used_end:
        return audio, 0
    latents = torch.from_numpy(artifacts.latents).float()
    raw, raw_start = _decode(components, latents, first // SPF, len(latents), settings["decoder_half"], device, check,
                             settings["edges"])
    tail = edge_fades(_master(raw, raw_start * SPF, first, len(audio), settings), first, len(audio),
                      settings["fade_in"], 0)
    out = audio.copy()
    out[first:] = _crossfade(audio[first:], tail, min(SPLICE_CROSSFADE, length))
    return out, length


def _music_sampling(artifacts):
    return artifacts.metadata["effective_config"]["sampling"]["music"]


def with_lyrics(tokenizer, artifacts: AceMusicArtifacts, song: SongPlan, lyrics: str) -> SongPlan:
    """``song`` whose chat (in its music prefix) and condition carry ``lyrics`` instead of its own, for the language
    model and the DiT from the edit on. Only when the saved chat is the one the release builds from the song's
    caption and lyrics."""
    caption = artifacts.metadata["effective_config"]["options"].get("caption") or ""
    use_abc = "use_abc: true" in song.chat
    if not caption or p.chat_for(caption, song.condition.lyrics or "", use_abc) != song.chat:
        raise ValueError("The saved ACE Music chat is not the one its caption and lyrics give, so its lyrics cannot be "
                         "replaced")
    text = tokenizer.decode(song.music_prefix_ids, skip_special_tokens=False)
    if text.count(song.chat) != 1:
        raise ValueError("The saved ACE Music chat does not appear once in its music prefix")
    chat = p.chat_for(caption, lyrics, use_abc)
    return dataclasses.replace(song, chat=chat,
                               music_prefix_ids=tokenizer.encode(text.replace(song.chat, chat), add_special_tokens=False),
                               condition=dataclasses.replace(song.condition, lyrics=lyrics))


def scored_prefix(tokenizer, song: SongPlan, plan: str, score: str) -> tuple[SongPlan, list[int], str]:
    """``song`` following the ABC ``score`` from the edit on, its music prefix and whether the score was
    "replaced" or "added".

    The prefix is built as txt2aud builds a score-following song's: the chat with ``use_abc: true``, ``plan``,
    then the score's complete bars. The music kept before the edit is not checked against the score.
    """
    complete = p.completed_abc_prefix(score.strip() + "\n")
    if not complete:
        raise ValueError("The ACE Music score needs a K: header and at least one complete bar")
    if not tokenizer.decode(song.music_prefix_ids, skip_special_tokens=False).startswith(song.chat + song.plan):
        raise ValueError("The saved ACE Music music prefix does not start with its chat and plan")
    chat = song.chat
    if "use_abc: true" not in chat:
        if chat.count("use_abc: false") != 1:
            raise ValueError("The saved ACE Music chat does not say whether it uses a score")
        chat = chat.replace("use_abc: false", "use_abc: true")
    head, body = chat + plan + "\n<abc>\n", complete + "\n</abc>"
    state = "added" if song.abc is None else "replaced"
    prefix_ids = tokenizer.encode(head + body + "\n\n", add_special_tokens=False)
    song = dataclasses.replace(song, chat=chat, plan=plan, abc=complete + "\n", music_prefix_ids=prefix_ids,
                               abc_prompt_ids=tokenizer.encode(head, add_special_tokens=False),
                               abc_ids=tokenizer.encode(body, add_special_tokens=False))
    return song, prefix_ids, state


def _check_reference(strength) -> float:
    strength = float(strength or 0.0)
    if not (math.isfinite(strength) and 0.0 <= strength <= REFERENCE_STRENGTH_MAX):
        raise ValueError(f"The ACE Music reference strength must be in [0, {REFERENCE_STRENGTH_MAX:g}]")
    return strength


def reference_ids(song: SongPlan, first: int, count: int, source_s=None) -> dict:
    """The id each written frame ``first + i`` (``i < count``) is pulled toward: the song's own id at that frame, or,
    with ``source_s``, the id ``i`` frames into the song's passage starting there (while the song lasts)."""
    frames = len(song.music_tokens)
    if source_s is None:
        return {frame: song.music_ids[frame] for frame in range(first, min(first + count, frames))}
    source = _frames(source_s, even=False)
    if not 0 <= source < frames:
        raise ValueError("The ACE Music reference passage must start inside the song")
    return {first + i: song.music_ids[source + i] for i in range(min(count, frames - source))}


@dataclasses.dataclass(frozen=True)
class GuideSpec:
    """A DiT reference guide: ``latents`` of a song (the edited one or another), read from frame ``start`` on (None:
    the same frames as the edit's) for at most ``length`` frames, pulled toward with ``weight`` while the flow time is
    above ``1 - span``."""
    latents: np.ndarray
    start: int | None
    weight: float
    span: float
    other_song: bool = False
    length: int | None = None

    def over(self, frames: int, first: int, last: int) -> render.Guide:
        """The guide over ``[0, frames)`` with rows from ``first`` on (before ``last``) set where the source has
        latents."""
        latents, rows = torch.zeros(frames, 128), torch.zeros(frames, dtype=torch.bool)
        origin = first if self.start is None else self.start
        count = max(0, min(last - first, len(self.latents) - origin, self.length or frames))
        if count:
            latents[first:first + count] = torch.from_numpy(self.latents[origin:origin + count]).float()
            rows[first:first + count] = True
        return render.Guide(latents, rows, self.weight, self.span)

    def record(self, guide: render.Guide, latent: torch.Tensor) -> dict:
        """Settings and the mean cosine similarity of the guided rows to the guide."""
        rows = guide.rows[:len(latent)]
        similarity = (torch.nn.functional.cosine_similarity(latent[:len(rows)][rows], guide.latents[:len(rows)][rows],
                                                            dim=1).mean().item() if rows.any() else None)
        return {"strength": self.weight, "span": self.span, "other_song": self.other_song,
                "start_sec": None if self.start is None else self.start / p.FRAME_RATE,
                "seconds": None if self.length is None else self.length / p.FRAME_RATE, "frames": int(rows.sum()),
                "similarity": None if similarity is None else round(similarity, 4)}


def guide_spec(latents, start_s, weight, span, other_song=False, seconds=None) -> GuideSpec | None:
    """The guide for an edit, or None at weight 0 (where a source, start or length is refused)."""
    weight = float(weight or 0.0)
    if not (math.isfinite(weight) and 0.0 <= weight <= 1.0):
        raise ValueError("The ACE Music guide strength must be in [0, 1]")
    if not weight:
        if start_s is not None or other_song or seconds is not None:
            raise ValueError("An ACE Music guide source, start or length needs a guide strength above 0")
        return None
    length = None
    if seconds is not None:
        if not (math.isfinite(float(seconds)) and float(seconds) > 0):
            raise ValueError("The ACE Music guide length must be positive")
        length = _frames(seconds, even=False, ceil=True)
    span = float("nan") if span is None else float(span)
    if not (math.isfinite(span) and 0.0 < span <= 1.0):
        raise ValueError("The ACE Music guide span must be in (0, 1]")
    start = None
    if start_s is not None:
        start = _frames(start_s, even=False)
        if not 0 <= start < len(latents):
            raise ValueError("The ACE Music guide passage must start inside its song")
    return GuideSpec(np.asarray(latents), start, weight, span, other_song, length)


def _guide_over(spec: GuideSpec | None, frames: int, first: int, last: int) -> render.Guide | None:
    if spec is None:
        return None
    guide = spec.over(frames, first, last)
    if not guide.rows.any():
        raise ValueError("The guide song has no latents for these frames; give a guide passage start")
    return guide


def _check_guide(spec: GuideSpec | None, first: int) -> None:
    """``_guide_over``'s refusal before the language model runs: the guide needs latents for frame ``first``."""
    _guide_over(spec, first + 1, first, first + 1)


def _reference(song: SongPlan, first: int, count: int, source_s, strength: float, seconds=None) -> dict:
    """``reference_ids`` for an edit pulled by ``strength`` (also measured at 0) over its first ``seconds`` (None: all
    it writes); a passage start or a length needs a strength, and a strength needs frames to pull toward."""
    if (source_s is not None or seconds is not None) and not strength:
        raise ValueError("The ACE Music reference passage start and length need a reference strength above 0")
    if seconds is not None:
        if not (math.isfinite(float(seconds)) and float(seconds) > 0):
            raise ValueError("The ACE Music reference length must be positive")
        count = min(count, _frames(seconds, even=False, ceil=True))
    reference = reference_ids(song, first, count, source_s)
    if strength and not reference:
        raise ValueError("The song has no frames of its own after this point to pull toward; give a reference "
                         "passage start")
    return reference


def _reference_agreement(tokens, reference: dict, first_id: int):
    """Share of the referenced frames whose written music token is the reference's (None without any)."""
    pairs = [(tokens[frame], ref - first_id) for frame, ref in reference.items() if frame < len(tokens)]
    return round(float(np.mean([a == b for a, b in pairs])), 4) if pairs else None


@torch.inference_mode()
def retake(components, artifacts: AceMusicArtifacts, audio: np.ndarray, start_s: float, seed, device, cancelled,
           progress, *, end_allowance, end_fade, score=None, reference_strength=0.0, reference_start=None,
           reference_seconds=None, guide=None, render_mode=None, lyrics=None):
    """The release retake: keep everything before an even frame, the LM writes a new continuation (following
    ``score`` and ``lyrics`` when given, pulled toward the song's own tokens by ``reference_strength``: those it
    replaces, or the passage from ``reference_start``)."""
    reference_strength = _check_reference(reference_strength)
    song = _song(artifacts)
    frames = len(song.music_tokens)
    cut = min(_frames(start_s, even=True), frames - frames % 2)
    if cut <= 0 or cut >= frames:
        raise ValueError("The ACE Music retake point must lie inside the song")
    # An allowance or a searched intro length can make the song longer than its plan.
    base, allowance = retake_budget_base(artifacts.metadata["effective_config"]["options"],
                                         max(float(song.condition.duration_seconds), frames / p.FRAME_RATE),
                                         float(end_allowance))
    budget = p.music_token_budget(base, allowance)
    edit = {"mode": "retake"}
    if lyrics:
        song, edit["lyrics"] = with_lyrics(components["lm_tokenizer"], artifacts, song, lyrics), "replaced"
    prefix_ids = song.music_prefix_ids
    if score:
        song, prefix_ids, edit["score"] = scored_prefix(components["lm_tokenizer"], song, song.plan, score)
    reference = _reference(song, cut, budget - cut, reference_start, reference_strength, reference_seconds)
    _check_guide(guide, cut)
    if reference_start is not None:
        edit["reference_start_sec"] = float(reference_start)
    if reference_seconds is not None:
        edit["reference_seconds"] = float(reference_seconds)
    return _continue(components, artifacts, audio, keep_frames=cut, song=song, prefix_ids=prefix_ids,
                     kept_ids=song.music_ids[:cut], limit=budget, sampling=_music_sampling(artifacts), seed=seed,
                     condition=song.condition, device=device, cancelled=cancelled, progress=progress,
                     edit=edit, min_new=0, end_allowance=allowance, end_fade=end_fade, reference=reference,
                     reference_strength=reference_strength, guide=guide, render_mode=render_mode)


def retake_budget_base(options: dict, planned: float, allowance: float) -> tuple[float, float]:
    """Seconds the retake budget covers and the allowance it adds.

    An auto-duration song keeps its ceiling without allowance while the ceiling covers its plan; otherwise the
    larger of the fixed duration and the planned duration (an extended song plans past both) gets the allowance.
    """
    ceiling = options.get("max_duration") if options.get("duration") is None else None
    if ceiling is not None and ceiling >= planned:
        return float(ceiling), 0.0
    return max(float(options.get("duration") or 0.0), planned), allowance


def ending_start(audio: np.ndarray, frames: int) -> int:
    """The even frame where the song's ending starts, or ``frames`` when it has none within the last 20 s.

    A frame's level is the mean power of the 3 s from that frame on (what remains at the end); the ending
    starts after the last frame within 12 dB of the median level.
    """
    if frames <= 0:
        return frames
    power = np.square(audio[:frames * SPF].astype(np.float64)).reshape(frames, -1).mean(axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(power)))
    first = np.arange(frames)
    last = np.minimum(first + ENDING_WINDOW_FRAMES, frames)
    level = 10 * np.log10((cumulative[last] - cumulative[first]) / (last - first) + 1e-12)
    loud = np.flatnonzero(level >= np.median(level) - ENDING_LEVEL_DB)
    if not loud.size:
        return frames
    start = int(loud[-1]) + 1
    if start >= frames:
        return frames
    start -= start % 2
    return frames if start <= 0 or frames - start > ENDING_MAX_FRAMES else start


def extend_join(audio: np.ndarray, frames: int, extend_from, stopped: bool) -> tuple[int, str]:
    """The frame the extension resumes at and how it was chosen.

    ``extend_from`` (seconds) is floored to an even frame inside the song, like a retake point; ``None`` resumes
    at the start of the song's ending when the language model ended the song, otherwise at its end. A requested
    point after that ending start moves back to it ("moved_to_ending_start"): continued past its own ending, the
    model writes noise.
    """
    ending = ending_start(audio, frames) if stopped else frames
    if extend_from is not None:
        seconds, duration = float(extend_from), frames / p.FRAME_RATE
        if not (math.isfinite(seconds) and 0 < seconds <= duration + 1e-6):
            raise ValueError(f"The ACE Music extend point must be in (0, {duration:g}] seconds for this song")
        join = min(frames, _frames(seconds, even=False))
        if join < frames:
            join -= join % 2
        if join <= 0:
            raise ValueError("The ACE Music extend point must keep at least two 40 ms frames")
        if join > ending:
            return ending, "moved_to_ending_start"
        return join, "requested_end" if join == frames else "requested_point"
    return ending, "song_end" if ending == frames else "ending_start"


@torch.inference_mode()
def extend_forward(components, artifacts: AceMusicArtifacts, audio: np.ndarray, seconds: float, seed, device,
                   cancelled, progress, *, extend_from, end_allowance, end_fade, score=None, reference_strength=0.0,
                   reference_start=None, reference_seconds=None, guide=None, render_mode=None, lyrics=None):
    """Continue the song from a join point: ``[0, join)`` is kept, the plan duration becomes the old length plus
    ``seconds`` and the LM resumes after the kept ids (following ``score`` and ``lyrics`` when given, pulled toward
    the song's own passage from ``reference_start`` by ``reference_strength``), unable to stop before half of the
    planned new tokens."""
    reference_strength = _check_reference(reference_strength)
    song = _song(artifacts)
    frames = len(song.music_tokens)
    old_duration = frames / p.FRAME_RATE
    new_duration = old_duration + float(seconds)
    if not 0 < float(seconds) or new_duration > p.MAX_DURATION_SECONDS:
        raise ValueError(f"ACE Music songs are limited to {p.MAX_DURATION_SECONDS} seconds")
    tokenizer = components["lm_tokenizer"]
    stopped = bool(song.music_ids) and song.music_ids[-1] in p.stop_token_ids(tokenizer)
    join, source = extend_join(audio, frames, extend_from, stopped)
    if lyrics:
        song = with_lyrics(tokenizer, artifacts, song, lyrics)
    plan, prefix_ids = _grown_prefix(tokenizer, song, new_duration)
    score_state = None
    if score:
        song, prefix_ids, score_state = scored_prefix(tokenizer, song, plan, score)
    planned = p.code_generation_budget(new_duration)
    if len(prefix_ids) + planned > 24576:
        raise ValueError("The extended ACE Music song would exceed the 24,576-token language-model context")
    limit = p.music_token_budget(new_duration, float(end_allowance))
    min_new = math.ceil((planned - join) / 2)
    condition = dataclasses.replace(song.condition, duration_seconds=new_duration)
    song = dataclasses.replace(song, plan=plan, music_prefix_ids=prefix_ids,
                               metadata=p.parse_cot_metadata(plan))
    edit = {"mode": "extend_forward", "seconds": float(seconds), "old_duration": old_duration,
            "new_plan_duration": new_duration, "extend_from_sec": extend_from, "join_seconds": join / p.FRAME_RATE,
            "join_source": source, "source_ended_with_stop": stopped}
    if score_state:
        edit["score"] = score_state
    if lyrics:
        edit["lyrics"] = "replaced"
    reference = _reference(song, join, limit - join, reference_start, reference_strength, reference_seconds)
    _check_guide(guide, join)
    if reference_start is not None:
        edit["reference_start_sec"] = float(reference_start)
    if reference_seconds is not None:
        edit["reference_seconds"] = float(reference_seconds)
    return _continue(components, artifacts, audio, keep_frames=join, song=song, prefix_ids=prefix_ids,
                     kept_ids=song.music_ids[:join], limit=limit, sampling=_music_sampling(artifacts), seed=seed,
                     condition=condition, device=device, cancelled=cancelled, progress=progress, edit=edit,
                     min_new=min_new, end_allowance=float(end_allowance), end_fade=end_fade,
                     reference=reference, reference_strength=reference_strength, guide=guide,
                     render_mode=render_mode)


@torch.inference_mode()
def rearrange(components, artifacts: AceMusicArtifacts, audio: np.ndarray, start_s: float, end_s: float, seed,
              device, cancelled, progress, *, score=None, reference_strength=0.0, reference_start=None,
              reference_seconds=None, guide=None, render_mode=None, lyrics=None):
    """Rewrite the music of ``[start_s, end_s)`` and keep the rest of the song (``lyrics``, when given, replace the
    song's for the language model, the DiT and later edits).

    The LM writes exactly the range's frames after the music before it (stop masked), following ``score`` when given
    (only for this range: the song keeps its own score) and pulled toward the song's own tokens by
    ``reference_strength`` (the range's own, or the passage from ``reference_start``); the music after the range is
    the song's own. The DiT renders the range between the kept latents on both sides and the audio outside it is
    unchanged.
    """
    reference_strength = _check_reference(reference_strength)
    song = _song(artifacts)
    frames = len(song.music_tokens)
    fs, fe = _frames(start_s, even=True), min(frames, _frames(end_s, even=True, ceil=True))
    if not 0 <= fs < fe <= frames or fe - fs < 2:
        raise ValueError("The ACE Music rearrange range must lie inside the song and cover at least two frames")
    edit = {"mode": "rearrange", "reference_strength": reference_strength}
    if lyrics:
        song, edit["lyrics"] = with_lyrics(components["lm_tokenizer"], artifacts, song, lyrics), "replaced"
    prefix_ids = song.music_prefix_ids
    if score:
        _, prefix_ids, edit["score"] = scored_prefix(components["lm_tokenizer"], song, song.plan, score)
    if len(prefix_ids) + fe > 24576:
        raise ValueError("The ACE Music rearrange would exceed the 24,576-token language-model context")
    reference = _reference(song, fs, fe - fs, reference_start, reference_strength, reference_seconds)
    _check_guide(guide, fs)
    if reference_start is not None:
        edit["reference_start_sec"] = float(reference_start)
    if reference_seconds is not None:
        edit["reference_seconds"] = float(reference_seconds)
    result, runner, lm_timing = _sample_music(
        components, artifacts, device, cancelled, progress, prefix_ids=prefix_ids, kept_ids=song.music_ids[:fs],
        limit=fe, sampling=_music_sampling(artifacts), seed=seed, min_new=fe - fs, reference=reference,
        reference_strength=reference_strength)
    written = p.raw_music_tokens(result.ids[fs:], runner.first, runner.last)
    if len(written) != fe - fs:
        raise ValueError("The ACE Music language model did not write the whole rearrange range")
    tokens = song.music_tokens[:fs] + written + song.music_tokens[fe:]
    latent, out, info, timings, windows = _render_range(components, artifacts, audio, tokens, fs, fe,
                                                        song.condition, seed, device, cancelled, progress,
                                                        guide=guide, render_mode=render_mode)
    edit.update(info, token_agreement=_reference_agreement(tokens, reference, runner.first))
    timings["lm"] = lm_timing
    new_song = dataclasses.replace(song, music_ids=song.music_ids[:fs] + result.ids[fs:fe] + song.music_ids[fe:],
                                   music_tokens=tokens)
    return _result(artifacts, new_song, latent, out, seed, windows, edit, timings, components, ("music",))


def _grown_prefix(tokenizer, song: SongPlan, new_duration: float, chat: str | None = None) -> tuple[str, list[int]]:
    """The plan with its duration rewritten (and the chat replaced by ``chat``) in the re-encoded music prefix."""
    prefix_text = tokenizer.decode(song.music_prefix_ids, skip_special_tokens=False)
    if prefix_text.count(song.plan) != 1:
        raise ValueError("The saved ACE Music plan does not appear once in its music prefix")
    plan = p.replace_cot_duration(song.plan, new_duration)
    prefix_text = prefix_text.replace(song.plan, plan)
    if chat is not None:
        if prefix_text.count(song.chat) != 1:
            raise ValueError("The saved ACE Music chat does not appear once in its music prefix")
        prefix_text = prefix_text.replace(song.chat, chat)
    return plan, tokenizer.encode(prefix_text, add_special_tokens=False)


INTRO_TAG = "[Intro]"


def intro_lyrics(artifacts: AceMusicArtifacts, song: SongPlan, requested: bool) -> tuple[str | None, str]:
    """Lyrics with an ``[Intro]`` section first (a section tag the release documents), and why or why not.

    Only for songs with sung words whose lyrics do not start with an intro tag, and only when the saved chat is
    exactly what the release builds from the generation's caption and lyrics.
    """
    lyrics = song.condition.lyrics or ""
    if not requested:
        return None, "not_requested"
    if not p.lyric_words(lyrics):
        return None, "instrumental"
    first = next((line.strip() for line in lyrics.splitlines() if line.strip()), "")
    if re.match(r"\[\s*intro\b", first, re.I):
        return None, "already_tagged"
    caption = artifacts.metadata["effective_config"]["options"].get("caption") or ""
    use_abc = "use_abc: true" in song.chat
    if not caption or p.chat_for(caption, lyrics, use_abc) != song.chat:
        return None, "chat_mismatch"
    return f"{INTRO_TAG}\n\n{lyrics}", "added"


def lead_in(audio: np.ndarray, frames: int) -> int:
    """Even frames before the song first comes within 12 dB of its median 40 ms level, at most 24.

    A generated song opens like a song start (a little silence, a swell); behind an intro those frames are a gap.
    """
    if frames <= 0:
        return 0
    power = np.square(audio[:frames * SPF].astype(np.float64)).reshape(frames, -1).mean(axis=1)
    level = 10 * np.log10(power + 1e-12)
    loud = np.flatnonzero(level[:LEAD_IN_MAX_FRAMES + 1] >= np.median(level) - ENDING_LEVEL_DB)
    first = int(loud[0]) if loud.size else LEAD_IN_MAX_FRAMES
    return first - first % 2


def meter_tolerance(metadata: dict) -> int:
    """Even frames an intro may grow or shrink to fit the meter: half a bar of the plan (1 s without one), 0.5-3 s."""
    try:
        bar = 60.0 / float(metadata["bpm"]) * int(str(metadata["timesignature"]).split("/")[0])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        bar = 2.0
    if not (math.isfinite(bar) and bar > 0):
        bar = 2.0
    return _frames(min(max(bar / 2, 0.5), 3.0), even=True)


def _score_lengths(runner, prefix, intro, lengths, targets, check, chunk=128) -> list[float]:
    """Mean log-probability of ``targets`` after ``prefix + intro[:l]`` for each of the ascending ``lengths``.

    One cache walks the intro; after each scoring pass the attention lengths and the GDN states (replaced, not
    written in place, outside the static decode) are restored, so a length costs one pass over the targets.
    """
    lm, device = runner.lm, runner.device
    cache = lm.new_cache(len(prefix) + lengths[-1] + len(targets))
    run = lambda ids: lm(torch.tensor([list(ids)], dtype=torch.long, device=device), cache)
    wanted = torch.tensor(targets, dtype=torch.long, device=device)
    mask = runner.mask("music")
    last, position, scores = None, 0, []
    for length in lengths:
        check()
        last = run((list(prefix) + list(intro[:length])) if last is None else intro[position:length])[:, -1:]
        position = length
        saved = cache.length, [(slot, slot.length) if isinstance(slot, KVCache) else (slot, slot.conv, slot.recurrent)
                               for slot in cache.slots]
        hidden = (last if len(targets) == 1 else torch.cat((last, run(targets[:-1])), dim=1))[0]
        total = 0.0
        for start in range(0, len(targets), chunk):
            logits = lm.logits(hidden[start:start + chunk]).float().masked_fill(mask, float("-inf"))
            total += float(torch.log_softmax(logits, dim=-1).gather(1, wanted[start:start + chunk, None]).sum())
        scores.append(total / len(targets))
        cache.length = saved[0]
        for slot, *state in saved[1]:
            if isinstance(slot, KVCache):
                slot.length = state[0]
            else:
                slot.conv, slot.recurrent = state
    return scores


@torch.inference_mode()
def extend_backward(components, artifacts: AceMusicArtifacts, audio: np.ndarray, seconds: float, seed, device,
                    cancelled, progress, *, candidates, score_sec, transition_sec, intro_tag):
    """Prepend an intro of about ``seconds`` to a song the causal LM cannot continue backward.

    The intro replaces the original's lead-in (``lead_in``). ``candidates`` continuations are sampled after the
    plan with the grown duration (seeds ``seed + c``), long enough for the requested intro plus half a bar
    (``meter_tolerance``); every even intro length within that half bar is scored by the LM's mean log-probability
    of the original from its lead-in on, and the best candidate and length win (the LM's own fit of the intro's
    end to the original's opening, beat included). The DiT re-renders the intro plus the first ``transition_sec`` after the lead-in; the
    original from there on is kept sample for sample. ``intro_tag`` puts an ``[Intro]`` section before the lyrics of
    a song with sung words.
    """
    song = _song(artifacts)
    frames = len(song.music_tokens)
    seconds, candidates = float(seconds), int(candidates)
    old_duration = frames / p.FRAME_RATE
    new_duration = old_duration + seconds
    if seconds < PREPEND_MIN_SECONDS:
        raise ValueError(f"An ACE Music intro must be at least {PREPEND_MIN_SECONDS:g} seconds")
    if new_duration > p.MAX_DURATION_SECONDS:
        raise ValueError(f"ACE Music songs are limited to {p.MAX_DURATION_SECONDS} seconds")
    requested = _frames(seconds, even=True)
    skip = lead_in(audio, frames)
    transition = max(2, _frames(transition_sec, even=True))
    if skip + transition >= frames:
        raise ValueError("The ACE Music intro transition must be shorter than the song after its lead-in")
    tolerance = meter_tolerance(song.metadata)
    longest_song = p.MAX_DURATION_SECONDS * p.FRAME_RATE - (frames - skip)
    lengths = [skip + n for n in range(max(_frames(PREPEND_MIN_SECONDS, even=True), requested - tolerance),
                                       requested + tolerance + 1, 2) if skip + n <= longest_song]
    tokenizer = components["lm_tokenizer"]
    lyrics, intro_tag_state = intro_lyrics(artifacts, song, bool(intro_tag))
    chat = None
    if lyrics is not None:
        options = artifacts.metadata["effective_config"]["options"]
        chat = p.chat_for(options["caption"], lyrics, "use_abc: true" in song.chat)
        song = dataclasses.replace(song, chat=chat, condition=dataclasses.replace(song.condition, lyrics=lyrics))
    plan, prefix_ids = _grown_prefix(tokenizer, _song(artifacts), new_duration, chat)
    original_ids = list(song.music_ids)
    targets = original_ids[skip:skip + max(1, min(_frames(score_sec, even=False), frames - skip))]
    longest = lengths[-1]
    if len(prefix_ids) + longest + len(original_ids) - skip > 24576:
        raise ValueError("The prepended ACE Music song would exceed the 24,576-token language-model context")
    settings = _settings(artifacts)
    sampling = _music_sampling(artifacts)
    check = _checker(cancelled)
    lm, overlay = components["lm"], components.get("lm_overlay")
    intros, profiles, sample_seconds, score_seconds = [], [], 0.0, 0.0
    try:
        lm.set_depth(int(settings["loop_depth"]))
        _move(lm, device)
        if overlay is not None:
            overlay.stage("music")
        runner = StageRunner(lm, tokenizer, device=device)
        for index in range(candidates):
            check()
            started = time.perf_counter()
            result = runner.sample("music", prefix_ids, [], seed=seed + index, limit=longest, recipe=sampling,
                                   cancelled=cancelled, min_new=longest,
                                   on_token=lambda stage, n, i=index: progress("music", i * longest + n,
                                                                                candidates * longest))
            sample_seconds += time.perf_counter() - started
            if len(result.ids) != longest:
                raise ValueError("The ACE Music language model could not write the whole intro")
            started = time.perf_counter()
            profiles.append(_score_lengths(runner, prefix_ids, result.ids, lengths, targets, check))
            score_seconds += time.perf_counter() - started
            intros.append(result.ids)
    finally:
        try:
            if overlay is not None:
                overlay.rest()
        finally:
            _move(lm, "cpu")
            torch.cuda.empty_cache()
    best = max(range(candidates), key=lambda c: max(profiles[c]))
    generated = lengths[int(np.argmax(profiles[best]))]
    intro_ids = intros[best][:generated]
    tokens = p.raw_music_tokens(intro_ids, runner.first, runner.last) + list(song.music_tokens[skip:])
    condition = dataclasses.replace(song.condition, duration_seconds=new_duration)
    latent, window, dit_seconds = _render_intro(components, settings, artifacts.latents, tokens, generated,
                                                transition, condition, seed, device, check, progress, skip)
    started = time.perf_counter()
    out, fade_in = _splice_intro(components, settings, latent, audio, generated, transition, device,
                                 lambda: (check(), progress("decode", 1, 1)), skip)
    new_song = dataclasses.replace(song, plan=plan, metadata=p.parse_cot_metadata(plan), music_prefix_ids=prefix_ids,
                                   music_ids=intro_ids + original_ids[skip:], music_tokens=tokens, condition=condition)
    timings = {"lm": {"sample_seconds": sample_seconds, "score_seconds": score_seconds, "candidates": candidates,
                      "intro_tokens": longest, "intro_lengths": len(lengths), "score_tokens": len(targets)},
               "dit": {"seconds": dit_seconds, "forwards": settings["forwards_per_window"]},
               "decode": {"seconds": time.perf_counter() - started}}
    edit = {"mode": "extend_backward", "seconds": seconds, "seed": seed, "old_duration": old_duration,
            "new_plan_duration": new_duration, "requested_intro_frames": requested, "intro_frames": generated - skip,
            "lead_in_frames": skip, "meter_tolerance_frames": tolerance,
            "candidates": [{"seed": seed + index, "mean_logprob": max(profile),
                            "intro_frames": lengths[int(np.argmax(profile))] - skip}
                           for index, profile in enumerate(profiles)],
            "chosen": best, "chosen_scores": [[length - skip, score] for length, score in zip(lengths, profiles[best])],
            "transition_sec": transition / p.FRAME_RATE, "score_sec": len(targets) / p.FRAME_RATE,
            "kept_from_sec": (skip + transition) / p.FRAME_RATE, "dit_frames": list(window[:2]),
            "intro_tag": intro_tag_state}
    return _result(artifacts, new_song, latent, out, seed, [window], edit, timings, components, ("music",),
                   {"fade_in_sec": fade_in / p.SAMPLE_RATE})


def _render_intro(components, settings, latents_old, tokens, intro, transition, condition, seed, device, check,
                  progress, skip=0):
    """DiT over ``[0, intro + transition + 256)``; rows from ``intro + transition`` on follow the original latents
    from ``skip + transition`` on (the intro replaces the original's first ``skip`` frames)."""
    latents_old = torch.from_numpy(latents_old).float()[skip:]
    hi = min(len(tokens), intro + transition + p.CONTEXT_FRAMES)
    reference = torch.cat((torch.zeros(intro, latents_old.shape[1]), latents_old[:hi - intro]))
    keep = torch.ones(hi, dtype=torch.bool)
    keep[:intro + transition] = False
    full_context = hi > WINDOW_FRAMES
    started = time.perf_counter()
    prompt, lyric = _encode(components, condition, settings["dit_language"], device)
    total, done = settings["forwards_per_window"], 0

    def on_forward():
        nonlocal done
        check()
        done += 1
        progress("dit", done, total)

    model = components["dit"].model
    try:
        _move(model, device)
        silence = components["dit"].silence_latents[0].to(device)
        # The blend ramps toward the reference before the lock; past the transition rows it is the zero intro.
        head, tail = settings["edges"]
        region = render.denoise_padded(model, silence, tokens[:hi], prompt, lyric, reference=reference, keep=keep,
                                       seed=seed, sampler=settings["sampler"], forwards=total, shift=settings["shift"],
                                       full_context=full_context, blend=min(int(settings["redo"]), transition),
                                       head=head, tail=tail if hi == len(tokens) else 0, on_forward=on_forward)
    finally:
        _move(model, "cpu")
        torch.cuda.empty_cache()
    latent = torch.cat((region.float().cpu(), latents_old[hi - intro:]))
    return latent, (0, hi, hi, 0), time.perf_counter() - started


def _splice_intro(components, settings, latent, audio, intro, transition, device, check, skip=0):
    """Decoded intro and join, mastered with the song gain, then the original from ``skip + transition`` on, shifted.

    The 10 ms crossfade ends at the join, so the original samples from there on are unchanged. A recorded end fade
    reaching into the re-rendered span is reapplied there, against the new song's length.
    """
    audio = audio[skip * SPF:]
    cut, join = (intro + transition) * SPF, transition * SPF
    raw, raw_start = _decode(components, latent, 0, intro + transition, settings["decoder_half"], device, check,
                             settings["edges"])
    fade_in = fade_samples(FADE_IN_SECONDS)
    new = edge_fades(_master(raw, raw_start * SPF, 0, cut, settings), 0, intro * SPF + len(audio), fade_in,
                     settings["end_fade"])
    tail = _crossfade(new[cut - SPLICE_CROSSFADE:cut], audio[join - SPLICE_CROSSFADE:join], SPLICE_CROSSFADE)
    return np.concatenate((new[:cut - SPLICE_CROSSFADE], tail, audio[join:])), fade_in
