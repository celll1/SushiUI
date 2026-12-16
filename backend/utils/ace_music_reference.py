"""A reference phrase written into an ACE Music song's score, for an edit to follow from a bar on.

The phrase comes from the score of another (or the same) gallery song, or from the notes of a single-line
recording (``utils.pitch_track``). It is reduced to a level (``abc_edit.reduce``), moved into the target key and
register, and either inserted at a bar (extend forward: the score then ends with it) or written over as many bars
from there (retake / rearrange: the target's later bars follow, with their metre, unit, tempo and key restored).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from utils import abc_edit, abc_score
from utils.audio_report import key_scores

LEVELS = ("full", "melody", "skeleton", "chords")
MODES = ("insert", "replace")
SECTION = "reference"
MELODY_CONTEXT_BARS = 8


def check(mode: str, level: str, recorded: bool) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    if level not in LEVELS:
        raise ValueError(f"level must be one of {list(LEVELS)}")
    if recorded and level == "chords":
        raise ValueError("A recorded line has no chords; use full, melody or skeleton")


def key_shift(source_key: str, target_key: str) -> int:
    """Semitones (-5..6) that move ``source_key``'s scale onto ``target_key``'s (keys with one signature share a
    scale: relative keys, modes)."""
    source, target = abc_edit.parse_key(source_key), abc_edit.parse_key(target_key)
    if source is None or target is None:
        raise ValueError(f"Unreadable key {source_key if source is None else target_key!r}; set transpose to false")
    shift = 7 * (abc_edit.sharps(*target) - abc_edit.sharps(*source)) % 12
    return shift - 12 if shift > 6 else shift


def _label(key: str) -> str:
    """A major or minor key as its K: spelling; a mode or an unreadable value as written."""
    parsed = abc_edit.parse_key(key)
    if parsed is None or abc_edit._mode_offset(parsed[2]) not in (0, -3):
        return key
    return abc_edit.key_value(abc_score.key_name(key))


def _quarter_bpm(q_value: str | None) -> float:
    beat, bpm = abc_score.tempo(q_value or "1/4=120")
    return bpm * float(beat / Fraction(1, 4))


def _bar_times(text: str, score: abc_edit.Score, alignment: dict | None, what: str) -> list:
    """Audio seconds of every bar start and of the score's end."""
    parsed = abc_score.parse(text)
    if len(parsed["bar_starts"]) != score.bars:
        raise ValueError(f"{what}'s bars could not be timed ({len(parsed['bar_starts'])} timed, {score.bars} written; "
                         "a bar holding only fields or decorations is not timed)")
    offset, scale = (alignment["offset_sec"], alignment["tempo_scale"]) if alignment else (0.0, 1.0)
    return [offset + scale * t for t in parsed["bar_starts"] + [parsed["duration"]]]


def _nearest(times: list, at: float, last: int) -> int:
    return int(min(range(last + 1), key=lambda i: abs(times[i] - at)))


def _median_pitch(bars: list, key: str, score: abc_edit.Score) -> float | None:
    pitches = [e[3] for bar in bars for e in abc_edit.events(abc_edit._leading_fields(bar)[1], key, score.bar_units)
               if e[2] == "note"]
    return float(np.median(pitches)) if pitches else None


def _context(score: abc_edit.Score, voice: str, at: int) -> list:
    return score.voices[voice][max(0, at - MELODY_CONTEXT_BARS):at] or score.voices[voice][:MELODY_CONTEXT_BARS]


def _register(target: abc_edit.Score, voice: str, at: int) -> float | None:
    """Median pitch of ``voice`` around ``at``, else of the melody voice."""
    for name in (voice, melody_voice(target, at)):
        found = _median_pitch(_context(target, name, at), abc_edit.bar_key(target, name, max(0, at - 1)), target)
        if found is not None:
            return found
    return None


def _octaves(have: float | None, want: float | None) -> int:
    return 0 if have is None or want is None else round((want - have) / 12)


def melody_voice(score: abc_edit.Score, before: int) -> str:
    """The voice with the most notes in the bars before ``before`` (the sung line, or the lead of an instrumental)."""
    def count(name):
        return sum(e[2] == "note" for bar in _context(score, name, before)
                   for e in abc_edit.events(abc_edit._leading_fields(bar)[1], "C", score.bar_units))
    return max(score.voices, key=count)


def quantize(notes: list, bpm: float, unit: Fraction, start_sec: float | None = None) -> list:
    """``[(onset, length, midi)]`` in units of L on a ``bpm`` quarter-note grid from ``start_sec`` (default: the
    first onset); overlaps are cut, every note keeps at least one unit."""
    if not notes:
        return []
    step = 60.0 / bpm * float(unit / Fraction(1, 4))
    origin = notes[0][0] if start_sec is None else start_sec
    out = []
    for onset, offset, midi in notes:
        begin = max(0, round((onset - origin) / step))
        end = max(begin + 1, round((offset - origin) / step))
        if out and out[-1][0] + out[-1][1] > begin:
            previous = out[-1]
            if begin <= previous[0]:
                continue
            out[-1] = (previous[0], begin - previous[0], previous[2])
        out.append((begin, end - begin, midi))
    return [(Fraction(a), Fraction(b), m) for a, b, m in out]


def notes_key(notes: list) -> str:
    """The key that best fits the duration-weighted pitch classes of ``notes`` (``[(onset, length, midi)]``)."""
    histogram = np.zeros(12)
    for _, length, midi in notes:
        histogram[midi % 12] += float(length)
    scores = key_scores(histogram)
    best = int(np.argmax(scores))
    return abc_edit.MAJOR_SPELLING[best % 12] if best < 12 else abc_edit.MINOR_SPELLING[best % 12]


def _inline(bars: list) -> list:
    return [(name, value.strip()) for bar in bars for name, value in abc_edit._INLINE.findall(bar)]


def _source_phrase(source_text, source_alignment, source_start_sec, source_end_sec, target, at, voice, here,
                   level, transpose):
    source = abc_edit.split(source_text)
    if not source.bars:
        raise ValueError("The source score has no bars")
    times = _bar_times(source_text, source, source_alignment, "The source score")
    first = _nearest(times, float(source_start_sec), source.bars - 1)
    end = source.bars if source_end_sec is None else _nearest(times, float(source_end_sec), source.bars)
    end = max(end, first + 1)
    meter, unit = abc_edit.meter_of(here), abc_edit.unit_of(here, target)
    names = list(source.voices)
    origins = {name: name if name in source.voices else names[min(index, len(names) - 1)]
               for index, name in enumerate(target.voices)}
    for origin in set(origins.values()):
        written = {abc_edit.fields_at(source, origin, first)["M"] or "4/4"}
        written |= {value for name, value in _inline(source.voices[origin][first:end]) if name == "M"}
        if {abc_score.meter(value) for value in written} != {meter}:
            raise ValueError(f"The source passage is in metre {', '.join(sorted(written))}; the song at bar {at} is "
                             f"in {here['M'] or '4/4'}")
    source_key = abc_edit.fields_at(source, origins[voice], first)["K"]
    shift = key_shift(source_key, here["K"]) if transpose else 0
    new_key = here["K"] if transpose else source_key
    phrase = {}
    for name, origin in origins.items():
        key = abc_edit.fields_at(source, origin, first)["K"]
        bars = abc_edit.rescale(source.voices[origin][first:end],
                                abc_edit.unit_of(abc_edit.fields_at(source, origin, first, leading=False), source), unit)
        bars = abc_edit.reduce(abc_edit.strip_fields(bars, "MQ"), level, key, meter, unit)
        have = _median_pitch(bars, key, target)
        moved = shift + 12 * _octaves(None if have is None else have + shift, _register(target, name, at))
        phrase[name] = abc_edit.transpose(bars, moved, key, new_key) if moved or transpose else bars
    info = {"bars": [first, end], "seconds": [round(times[first], 3), round(times[end], 3)],
            "key": _label(source_key)}
    return phrase, end - first, shift, new_key, info, source.lyric_lines


def _recorded_phrase(notes, notes_bpm, target, target_alignment, at, voice, here, mode, level, transpose):
    if not notes:
        raise ValueError("No notes were found in the recording (it needs one sung or played line)")
    meter, unit = abc_edit.meter_of(here), abc_edit.unit_of(here, target)
    bpm = notes_bpm or _quarter_bpm(here["Q"]) / (target_alignment or {}).get("tempo_scale", 1.0)
    grid = quantize(notes, bpm, unit)
    source_key = notes_key(grid)
    shift = key_shift(source_key, here["K"]) if transpose else 0
    new_key = here["K"] if transpose else source_key
    grid = [(onset, length, midi + shift) for onset, length, midi in grid]
    octaves = _octaves(float(np.median([m for _, _, m in grid])), _register(target, voice, at))
    grid = [(onset, length, midi + 12 * octaves) for onset, length, midi in grid]
    line = abc_edit.notes_to_bars(grid, new_key, meter, unit)
    if level == "skeleton":
        line = abc_edit.reduce(line, level, new_key, meter, unit)
    phrase = {voice: line}
    if mode == "replace":
        # The accompaniment keeps the song's own bars under the recorded line.
        for name, bars in target.voices.items():
            if name != voice:
                kept = abc_edit.strip_fields(abc_edit.rescale(
                    bars[at:at + len(line)], abc_edit.unit_of(abc_edit.fields_at(target, name, at, leading=False),
                                                              target), unit), "MQ")
                key = abc_edit.fields_at(target, name, at)["K"]
                phrase[name] = kept if new_key == key else abc_edit.transpose(kept, 0, key, new_key)
    info = {"notes": len(notes), "bpm": round(bpm, 2), "key": _label(source_key)}
    return phrase, len(line), shift, new_key, info


def build(target_text: str, target_alignment: dict | None, at_sec: float, *, mode: str, level: str,
          transpose: bool = True, source_text: str | None = None, source_alignment: dict | None = None,
          source_start_sec: float = 0.0, source_end_sec: float | None = None, notes: list | None = None,
          notes_bpm: float | None = None) -> dict:
    """The target score with the reference phrase written at the bar nearest ``at_sec``, and where the edit goes."""
    if (source_text is None) == (notes is None):
        raise ValueError("Give either a source score or recorded notes")
    check(mode, level, recorded=notes is not None)
    target = abc_edit.split(target_text)
    if not target.bars:
        raise ValueError("The song's score has no bars")
    times = _bar_times(target_text, target, target_alignment, "The song's score")
    total = target.bars
    at = _nearest(times, float(at_sec), total if mode == "insert" else total - 1)
    voice = melody_voice(target, at)
    here = abc_edit.fields_at(target, voice, at)
    warnings, lyric_lines = [], target.lyric_lines
    if source_text is not None:
        phrase, count, shift, new_key, source_info, source_lyrics = _source_phrase(
            source_text, source_alignment, source_start_sec, source_end_sec, target, at, voice, here, level,
            transpose)
        lyric_lines += source_lyrics
    else:
        phrase, count, shift, new_key, source_info = _recorded_phrase(
            notes, notes_bpm, target, target_alignment, at, voice, here, mode, level, transpose)
    meter = abc_edit.meter_of(here)
    rest = f"z{abc_edit._length_text(meter / abc_edit.unit_of(here, target))}"
    after = at + count if mode == "replace" else total
    if mode == "replace":
        for name, bars in target.voices.items():
            inside = ([abc_edit._leading_fields(bars[at])[1]] if at < len(bars) else []) + bars[at + 1:after]
            for field, value in _inline(inside):
                if (field == "M" and abc_score.meter(value) != meter
                        or field == "Q" and _quarter_bpm(value) != _quarter_bpm(here["Q"])):
                    raise ValueError(f"The song changes metre or tempo inside the {count} bars from bar {at}; "
                                     "a phrase can replace only bars that keep both")
    start = {"M": here["M"], "L": here["L"], "Q": here["Q"], "K": new_key}
    out = abc_edit.Score(target.header, target.meter, target.unit,
                         sections={b: n for b, n in target.sections.items() if b < at})
    for name, bars in target.voices.items():
        written = list(phrase.get(name, []))
        written += [rest] * (count - len(written))
        before = abc_edit.fields_at(target, name, at, leading=False)
        lead = "".join(f"[{n}:{start[n]}]" for n in abc_edit.HELD_FIELDS
                       if start[n] is not None and start[n] != before[n])
        written[0] = lead + abc_edit._leading_fields(written[0])[1]
        tail = list(bars[after:]) if mode == "replace" else []
        if tail:
            ending, want = abc_edit.fields_after(written, start), abc_edit.fields_at(target, name, after)
            own = {f[1] for f in abc_edit._leading_fields(tail[0])[0]}
            tail[0] = "".join(f"[{n}:{want[n]}]" for n in abc_edit.HELD_FIELDS
                              if n not in own and want[n] is not None and want[n] != ending[n]) + tail[0]
        out.voices[name] = list(bars[:at]) + ["Z"] * max(0, at - len(bars)) + written + tail
    out.sections[at] = SECTION
    for bar, name in target.sections.items():
        if mode == "replace" and bar >= after:
            out.sections[bar] = name
    bar_seconds = float(meter) * 4 * 60.0 / _quarter_bpm(here["Q"])
    if target_alignment:
        bar_seconds *= target_alignment["tempo_scale"]
    if mode == "replace" and after > total:
        warnings.append(f"The phrase runs {after - total} bar(s) past the song's score")
    if lyric_lines:
        warnings.append(f"{lyric_lines} lyric line(s) (w:) in the scores were left out")
    return {
        "score": abc_edit.render(out),
        "edit_start_sec": round(times[at], 3),
        "edit_end_sec": round(times[min(after, total)], 3) if mode == "replace" else None,
        "bar": at, "reference_bars": count, "bar_seconds": round(bar_seconds, 4),
        "melody_voice": voice, "target_key": _label(here["K"]),
        "written_key": _label(new_key), "transposition_semitones": shift,
        "level": level, "mode": mode, "source": source_info, "warnings": warnings,
    }
