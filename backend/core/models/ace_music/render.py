"""DiT passes with kept rows under any mask, and fixed silence before or after the music (edge silence)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .vendor.dit import WINDOW_FRAMES, denoise
from .vendor.sampling import ab3_sample, euler_sample, euler_times, flow_sample, native_sampler, seeded_noise

EDGE_NOISE_SEED_OFFSET = 1


@dataclass(frozen=True)
class Guide:
    """Regenerated ``rows`` pulled toward ``latents`` early in the flow (the image pipelines' reference guide): while
    the flow time is above ``1 - span`` the clean-sample prediction moves ``weight`` of the way to the guide."""
    latents: torch.Tensor  # [frames, 128]
    rows: torch.Tensor  # [frames] bool
    weight: float
    span: float

    def window(self, start: int, end: int) -> "Guide":
        return Guide(self.latents[start:end], self.rows[start:end], self.weight, self.span)

    def padded(self, head: int, tail: int) -> "Guide":
        return Guide(torch.cat((torch.zeros(head, 128), self.latents.float().cpu(), torch.zeros(tail, 128))),
                     torch.cat((torch.zeros(head, dtype=torch.bool), self.rows.cpu(),
                                torch.zeros(tail, dtype=torch.bool))), self.weight, self.span)


def denoise_keep(model, silence, music_tokens, prompt, lyric, *, reference, keep, seed, sampler, forwards, shift,
                 full_context, blend, on_forward=None, noise=None, silent=None, strength=1.0, guide=None):
    """One DiT pass whose ``keep`` rows follow ``reference`` along the flow, with linear blends at the edges.

    Generalises the release's prefix lock (rows ``[:locked]``) to any row mask; the regenerated rows
    start ``blend`` frames inside each boundary from the reference and ramp to the new sample. Boundaries next to
    ``silent`` rows get no blend: the model's own sample meets the fixed silence. With ``strength`` below 1 the
    flow starts at time ``strength`` from the reference noised to that time (SDEdit) and takes only the schedule's
    later nodes. A ``guide`` pulls its regenerated rows' clean-sample prediction toward its latents early in the flow
    (velocity ``v + weight / t * (x0 - guide)``, so ``x_t - t v`` is the blended prediction).
    """
    device = silence.device
    frames = len(music_tokens)
    reference = torch.as_tensor(reference, device=device, dtype=torch.float32)
    keep = torch.as_tensor(keep, device=device, dtype=torch.bool)
    if reference.shape != (frames, 128) or keep.shape != (frames,):
        raise ValueError("ACE Music keep mask and reference must cover every frame")
    if not full_context and frames > WINDOW_FRAMES:
        raise ValueError("ACE Music music-token input exceeds one streaming window")
    padded = frames + (frames % 2 if full_context else 0)
    source = silence.repeat(math.ceil(padded / len(silence)), 1)[:padded]
    codes = torch.as_tensor(music_tokens, dtype=torch.long, device=device)
    codes = torch.cat((codes, codes[-1:].expand(padded - frames)))
    if noise is None:
        noise = seeded_noise(frames if full_context else WINDOW_FRAMES, int(seed)).to(device)[:frames]
    noise = torch.as_tensor(noise, device=device, dtype=torch.float32)
    initial = torch.cat((noise, source[frames:]))
    mask = torch.arange(padded, device=device) < frames
    window = model.prepare_window(source, mask.long(), codes, prompt, lyric)
    if guide is not None:
        guided = torch.as_tensor(guide.rows, device=device, dtype=torch.bool) & ~keep
        target = torch.as_tensor(guide.latents, device=device, dtype=torch.float32)
        if guided.shape != (frames,) or target.shape != (frames, 128):
            raise ValueError("ACE Music guide must cover every frame")
        if not guided.any():
            guide = None

    def velocity(x0, eps, raw_t):
        state = (1 - raw_t) * x0 + raw_t * eps
        state[:frames][keep] = (1 - raw_t) * reference[keep] + raw_t * noise[keep]
        result = model(torch.where(mask[:, None], state, source), torch.tensor([raw_t], device=device), window).float()
        if guide is not None and float(raw_t) > 1 - guide.span:
            t = float(raw_t)
            predicted = state[:frames][guided] - t * result[:frames][guided]
            result[:frames][guided] += guide.weight / t * (predicted - target[guided])
        if on_forward is not None:
            on_forward()
        return result

    if strength < 1.0:
        initial[:frames] = (1 - strength) * reference + strength * noise
        result = flow_from(native_sampler(sampler), velocity, initial, forwards, shift, strength)[:frames]
    else:
        result = flow_sample(native_sampler(sampler), velocity, initial, forwards, shift)[:frames]
    result[keep] = reference[keep]
    weight = torch.ones(frames, device=device)
    regenerated = (~keep).nonzero().flatten().tolist()
    quiet = (lambda row: False) if silent is None else (lambda row: bool(silent[row]))
    for start, end in _runs(regenerated):
        if start > 0 and not quiet(start - 1):
            span = min(blend, end - start)
            weight[start:start + span] = torch.linspace(0, 1, span, device=device)
        if end < frames and not quiet(end):
            span = min(blend, end - start)
            weight[end - span:end] = torch.minimum(weight[end - span:end], torch.linspace(1, 0, span, device=device))
    weight[keep] = 0
    return torch.lerp(reference, result, weight[:, None])


def flow_from(sampler, predict, state, forwards, shift, start):
    """``flow_sample`` integrated from flow time ``start`` (< 1) on the release schedule's later nodes; ``state`` is
    the state at ``start``. The samplers only read ``(1 - t) * x0 + t * eps``, so ``x0 = 0, eps = state / start``
    starts them there."""
    eps = state / start
    times = flow_nodes(sampler, forwards, shift, start)
    if sampler == "midpoint":
        times = times.tolist()
        x0 = torch.zeros_like(eps)
        for begin, end in zip(times, times[1:]):
            current = (1 - begin) * x0 + begin * eps
            first = predict(x0, eps, begin).float()
            middle = predict(current - begin * first, current + (1 - begin) * first, (begin + end) / 2).float()
            x0, eps = current - begin * middle, current + (1 - begin) * middle
        return x0
    if sampler == "euler":
        return euler_sample(predict, eps, times)
    return ab3_sample(predict, eps, times)


# A schedule node this close below ``start`` makes a near-empty first step; AB3's Lagrange weights then blow up.
NODE_GAP = 1e-3


def flow_nodes(sampler, forwards, shift, start) -> torch.Tensor:
    """``start`` and the release schedule's nodes more than NODE_GAP below it, for ``flow_from``."""
    steps = {"midpoint": forwards // 2, "euler": forwards, "ab3": forwards - 1}[sampler]
    return torch.tensor([start] + [float(t) for t in euler_times(steps, shift) if t < start - NODE_GAP])


def flow_calls(sampler, forwards, shift, start=1.0) -> int:
    """Network calls of ``flow_from`` (``forwards`` when ``start`` is 1)."""
    if start >= 1.0:
        return forwards
    steps = len(flow_nodes(sampler, forwards, shift, start)) - 1
    return {"midpoint": 2 * steps, "euler": steps, "ab3": steps + 1}[sampler]


def _runs(indices):
    runs, start = [], None
    for position, index in enumerate(indices):
        if start is None:
            start = index
        if position + 1 == len(indices) or indices[position + 1] != index + 1:
            runs.append((start, index + 1))
            start = None
    return runs


def silence_rows(silence, count: int) -> torch.Tensor:
    return silence.repeat(math.ceil(max(count, 1) / len(silence)), 1)[:count]


def denoise_padded(model, silence, music_tokens, prompt, lyric, *, reference, keep, seed, sampler, forwards, shift,
                   full_context, blend, head=0, tail=0, on_forward=None, strength=1.0, guide=None):
    """``denoise_keep`` with ``head`` rows of silence before the music and ``tail`` after, held fixed like kept rows.

    The silent rows carry the first / last music token (as the release pads a whole-song pass) and their own noise;
    the music rows keep the noise they get without edges. Returns the music rows only.
    """
    if not head and not tail:
        return denoise_keep(model, silence, music_tokens, prompt, lyric, reference=reference, keep=keep, seed=seed,
                            sampler=sampler, forwards=forwards, shift=shift, full_context=full_context, blend=blend,
                            on_forward=on_forward, strength=strength, guide=guide)
    device = silence.device
    frames = len(music_tokens)
    tokens = list(music_tokens)
    tokens = tokens[:1] * head + tokens + tokens[-1:] * tail
    quiet = silence_rows(silence, head + tail).float()
    reference = torch.as_tensor(reference, device=device, dtype=torch.float32)
    reference = torch.cat((quiet[:head], reference, quiet[head:]))
    flags = torch.zeros(len(tokens), dtype=torch.bool)
    flags[:head] = True
    flags[len(tokens) - tail:] = True
    keep = torch.cat((torch.ones(head, dtype=torch.bool), torch.as_tensor(keep, dtype=torch.bool),
                      torch.ones(tail, dtype=torch.bool)))
    music_noise = seeded_noise(frames if full_context else WINDOW_FRAMES, int(seed)).to(device)[:frames]
    edge_noise = seeded_noise(head + tail, int(seed) + EDGE_NOISE_SEED_OFFSET).to(device)
    noise = torch.cat((edge_noise[:head], music_noise, edge_noise[head:]))
    result = denoise_keep(model, silence, tokens, prompt, lyric, reference=reference, keep=keep, seed=seed,
                          sampler=sampler, forwards=forwards, shift=shift,
                          full_context=full_context or len(tokens) > WINDOW_FRAMES, blend=blend,
                          on_forward=on_forward, noise=noise, silent=flags, strength=strength,
                          guide=None if guide is None else guide.padded(head, tail))
    return result[head:head + frames]


def denoise_window(model, silence, music_tokens, prompt, lyric, *, seed, reference, redo, sampler, forwards, shift,
                   full_context, head=0, tail=0, on_forward=None, guide=None):
    """The release window pass (``reference`` locked but its last ``redo`` rows, which blend in) with edge silence.

    Without edges or a guide it is the release ``denoise`` itself.
    """
    if not head and not tail and guide is None:
        return denoise(model, silence, music_tokens, prompt, lyric, seed=seed, reference=reference, redo=redo,
                       sampler=sampler, forwards=forwards, shift=shift, full_context=full_context,
                       on_forward=on_forward)
    frames = len(music_tokens)
    reference = torch.zeros((0, 128)) if reference is None else torch.as_tensor(reference).float().cpu()
    overlap = len(reference)
    keep = torch.zeros(frames, dtype=torch.bool)
    keep[:overlap - redo] = True
    rows = torch.cat((reference, torch.zeros(frames - overlap, 128)))
    return denoise_padded(model, silence, music_tokens, prompt, lyric, reference=rows, keep=keep, seed=seed,
                          sampler=sampler, forwards=forwards, shift=shift, full_context=full_context, blend=redo,
                          head=head, tail=tail, on_forward=on_forward, guide=guide)


def decode_with_edges(decode, latent: torch.Tensor, silence, head: int, tail: int, samples_per_frame: int):
    """``decode`` of ``latent`` with ``head``/``tail`` silent rows as decoder context, trimmed to ``latent``'s samples."""
    if not head and not tail:
        return decode(latent)
    quiet = silence_rows(silence.to(latent.device, latent.dtype), head + tail)
    pcm = decode(torch.cat((quiet[:head], latent, quiet[head:])))
    return pcm[head * samples_per_frame:len(pcm) - tail * samples_per_frame]


def edge_frames(seconds) -> int:
    """Frames of edge silence for ``seconds`` (0 = none; any positive value is at least one frame)."""
    seconds = float(seconds or 0)
    return 0 if seconds <= 0 else max(1, int(np.ceil(seconds * 25 - 1e-6)))
