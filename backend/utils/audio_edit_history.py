"""Where audio edits changed a gallery song, placed on the song's own timeline through its edit lineage.

Each edit record yields an ``EditStep``: the spans it wrote (in its own timeline) and how the parent's audio was
carried into it (``kept``: parent spans and where they start in the child). Ancestor spans reach the current song
by passing through the ``kept`` maps of every later edit; spans a later edit replaced drop out.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

ACE_MUSIC_FRAME_RATE = 25.0
ACE_MUSIC_CONTEXT_FRAMES = 256
ACE_MUSIC_SAMPLE_RATE = 48000
ACE_MUSIC_JOIN_CROSSFADE_SEC = 0.1
MAX_LINEAGE_DEPTH = 64


@dataclass(frozen=True)
class EditStep:
    operation: str
    regions: tuple  # ((start, end, role), ...); role "regenerated" (new music) or "rerendered" (same notes)
    kept: Optional[tuple]  # ((parent_start, parent_end, child_start), ...); None when not recorded
    exact: bool  # False: the requested range; the model moved the boundaries by an amount it did not record
    # ((start, end, kind, direction), ...) on this edit's timeline: "held" old audio the DiT kept fixed as context,
    # "read" music the language model read before writing, "scored" original music that ranked the candidates,
    # "blend" where old and new audio were mixed (direction "to_new" or "to_old" along time).
    inputs: tuple = ()


def _ace_music_step(effective: dict, duration: float) -> EditStep:
    edit, rate = effective["edit"], ACE_MUSIC_FRAME_RATE
    mode, redo = edit["mode"], int(effective.get("redo") or 0)
    if mode in ("rerender", "rearrange"):
        start, end = edit["frames"]
        low, high = edit.get("dit_frames") or (max(0, start - ACE_MUSIC_CONTEXT_FRAMES),
                                               min(round(duration * rate), end + ACE_MUSIC_CONTEXT_FRAMES))
        span = min(redo, end - start)
        inputs = [(low / rate, start / rate, "held", None), (end / rate, high / rate, "held", None)]
        if mode == "rearrange":
            inputs.append((0.0, start / rate, "read", None))
        if start > 0:
            inputs.append((start / rate, (start + span) / rate, "blend", "to_new"))
        if end < high:
            inputs.append(((end - span) / rate, end / rate, "blend", "to_old"))
        role = "rerendered" if mode == "rerender" else "regenerated"
        return EditStep(mode, ((start / rate, end / rate, role),), ((0.0, duration, 0.0),), True,
                        tuple(item for item in inputs if item[1] > item[0]))
    if mode in ("retake", "extend_forward"):
        frames = edit["frames"][0]
        keep = frames / rate
        fade = float(edit.get("crossfade_samples") or 0) / ACE_MUSIC_SAMPLE_RATE
        # Until the 2026-12-16 fix a retake (and an early extend) mixed the old audio after the cut into the new one.
        blend = ((keep, min(duration, keep + fade)) if fade > ACE_MUSIC_JOIN_CROSSFADE_SEC + 1e-6
                 else (max(0.0, keep - fade), keep))
        inputs = [(0.0, keep, "read", None), (max(0, frames - ACE_MUSIC_CONTEXT_FRAMES) / rate, keep, "held", None),
                  (*blend, "blend", "to_new")]
        return EditStep(mode, ((keep, duration, "regenerated"),), ((0.0, keep, 0.0),), True,
                        tuple(item for item in inputs if item[1] > item[0]))
    if mode == "extend_backward":
        lead = edit.get("lead_in_frames", 0)
        generated = edit["intro_frames"] + lead
        transition = round(float(edit["transition_sec"]) * rate)
        scored = round(float(edit.get("score_sec") or 0) * rate)
        locked, total = generated + transition, round(duration * rate)
        inputs = [((locked - min(redo, transition)) / rate, locked / rate, "blend", "to_old"),
                  (locked / rate, min(total, locked + ACE_MUSIC_CONTEXT_FRAMES) / rate, "held", None),
                  (generated / rate, min(total, generated + scored) / rate, "scored", None)]
        regions = ((0.0, generated / rate, "regenerated"),
                   (generated / rate, min(duration, locked / rate), "rerendered"))
        return EditStep(mode, regions, ((lead / rate, lead / rate + duration - generated / rate, generated / rate),),
                        True, tuple(item for item in inputs if item[1] > item[0]))
    return EditStep(mode, (), None, False)


def _acestep_outpaint_step(params: dict, duration: float, parent_duration: Optional[float]) -> EditStep:
    """The input clip, trimmed by ``input_trim_start_sec`` / ``input_trim_end_sec`` (seconds cut from each end),
    is kept at its offset; the rest of the timeline is new. The effective offset and length win when recorded."""
    trim_start = float(params.get("input_trim_start_sec") or 0.0)
    offset, length = params.get("outpaint_effective_offset_sec"), params.get("outpaint_effective_duration_sec")
    exact = offset is not None and length is not None
    if not exact:
        if parent_duration is None:
            return EditStep("outpaint", (), None, False)
        offset = float(params.get("input_offset_sec") or 0.0)
        length = max(0.0, parent_duration - trim_start - float(params.get("input_trim_end_sec") or 0.0))
    offset = min(float(offset), duration)
    placed_end = min(duration, offset + float(length))
    regions = tuple(span for span in ((0.0, offset, "regenerated"), (placed_end, duration, "regenerated"))
                    if span[1] > span[0])
    held = ((offset, placed_end, "held", None),) if placed_end > offset else ()
    return EditStep("outpaint", regions, ((trim_start, trim_start + placed_end - offset, offset),), exact, held)


def edit_step(generation_type: str, params: dict, duration: float,
              parent_duration: Optional[float]) -> Optional[EditStep]:
    """The edit a gallery audio record made, or None for a record that is not an edit (txt2aud, uploads)."""
    if generation_type not in ("aud2aud", "repaint", "outpaint_aud"):
        return None
    effective = params.get("ace_music_effective_config")
    if isinstance(effective, dict) and isinstance(effective.get("edit"), dict):
        return _ace_music_step(effective, duration)
    if params.get("music3_repaint_mode") == "regenerate":
        start = float(params["repaint_start"])
        return EditStep("regenerate", ((start, duration, "regenerated"),), ((0.0, start, 0.0),), False,
                        ((0.0, start, "read", None),))
    if params.get("music3_repaint_mode") == "rerender":
        start, end = float(params["repaint_start"]), float(params["repaint_end"])
        return EditStep("rerender", ((start, end, "rerendered"),), ((0.0, duration, 0.0),), False)
    if generation_type == "outpaint_aud":
        if params.get("placement") == "extend_forward":
            if parent_duration is None:
                return EditStep("extend_forward", (), None, False)
            regions = ((parent_duration, duration, "regenerated"),) if duration > parent_duration else ()
            return EditStep("extend_forward", regions, ((0.0, parent_duration, 0.0),), False,
                            ((0.0, parent_duration, "read", None),))
        if "input_offset_sec" in params or "total_duration" in params:
            return _acestep_outpaint_step(params, duration, parent_duration)
        return EditStep("outpaint", (), None, False)
    mode = params.get("mode")
    if mode == "repaint" and params.get("repaint_effective_start_sec") is not None:
        start = float(params["repaint_effective_start_sec"])
        end = min(float(params["repaint_effective_end_sec"]), duration)
        return EditStep("repaint", ((start, end, "regenerated"),), ((0.0, duration, 0.0),), True,
                        _held_outside(start, end, duration))
    if mode == "repaint" and params.get("repaint_start") is not None and params.get("repaint_end") is not None:
        start, end = max(0.0, float(params["repaint_start"])), min(float(params["repaint_end"]), duration)
        regions = ((start, end, "regenerated"),) if end > start else ()
        return EditStep("repaint", regions, ((0.0, duration, 0.0),), False,
                        _held_outside(start, end, duration) if regions else ())
    if mode == "cover":
        return EditStep("cover", ((0.0, duration, "regenerated"),), (), True)
    return EditStep(mode or generation_type, (), None, False)


def _held_outside(start: float, end: float, duration: float) -> tuple:
    """ACE-Step repaint: the whole reference latent goes in, the audio outside the range as context."""
    return tuple(item for item in ((0.0, start, "held", None), (end, duration, "held", None)) if item[1] > item[0])


def carry(spans, kept) -> list:
    """``(start, end, ...)`` spans of a parent timeline placed on its child's timeline; spans the child did not keep
    drop out."""
    placed = []
    for start, end, *rest in spans:
        for parent_start, parent_end, child_start in kept:
            low, high = max(start, parent_start), min(end, parent_end)
            if high > low:
                placed.append((low - parent_start + child_start, high - parent_start + child_start, *rest))
    return placed


def record_parameters(record) -> dict:
    params = record.parameters or {}
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except ValueError:
            params = {}
    return params if isinstance(params, dict) else {}


def record_duration(record, params: dict) -> Optional[float]:
    value = params.get("duration")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def lineage(record, find_parent) -> tuple[list, bool]:
    """``[record, parent, grandparent, ...]`` by source hash, and whether it ended at a song that is no edit.

    ``find_parent(hash, before_id)`` returns the gallery record with that file hash or None. The walk stops at a
    record that is not an edit (complete), at a missing parent or the depth limit (incomplete), or at a cycle.
    """
    chain, seen = [record], {record.id}
    while len(chain) <= MAX_LINEAGE_DEPTH:
        current = chain[-1]
        params = record_parameters(current)
        if current.generation_type not in ("aud2aud", "repaint", "outpaint_aud"):
            return chain, True
        source = current.source_image_hash or params.get("source_audio_hash")
        parent = find_parent(source, current.id) if source else None
        if parent is None or parent.id in seen:
            return chain, False
        chain.append(parent)
        seen.add(parent.id)
    return chain, chain[-1].generation_type not in ("aud2aud", "repaint", "outpaint_aud")


def edit_history(record, find_parent) -> dict:
    """The edits that shaped ``record``, newest first, each with its spans placed on ``record``'s timeline."""
    chain, complete = lineage(record, find_parent)
    durations = []
    for item in chain:
        durations.append(record_duration(item, record_parameters(item)))
    steps = []
    for index, item in enumerate(chain):
        duration = durations[index]
        parent_duration = durations[index + 1] if index + 1 < len(chain) else None
        steps.append(edit_step(item.generation_type, record_parameters(item), duration, parent_duration)
                     if duration is not None else None)
    edits = []
    for depth, (item, step) in enumerate(zip(chain, steps)):
        if step is None:
            continue
        regions, inputs, placed = list(step.regions), list(step.inputs), True
        for later in reversed(steps[:depth]):
            if later is None or later.kept is None:
                regions, inputs, placed = [], [], False
                break
            regions, inputs = carry(regions, later.kept), carry(inputs, later.kept)
        edits.append({
            "image_id": item.id,
            "depth": depth,
            "generation_type": item.generation_type,
            "operation": step.operation,
            "created_at": item.created_at.isoformat() if item.created_at else None,
            "exact": step.exact,
            "recorded": bool(step.regions),
            "placed": placed,
            "regions": [{"start": round(start, 4), "end": round(end, 4), "role": role}
                        for start, end, role in regions],
            "inputs": [{"start": round(start, 4), "end": round(end, 4), "kind": kind, "direction": direction}
                       for start, end, kind, direction in inputs],
        })
    origin = chain[-1] if complete else None
    return {
        "image_id": record.id,
        "duration": durations[0],
        "edits": edits,
        "origin": None if origin is None or origin.id == record.id else {
            "image_id": origin.id, "generation_type": origin.generation_type},
        "complete": complete,
    }
