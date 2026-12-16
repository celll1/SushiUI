"""Timeline of an ABC score in seconds from its first bar, at the score's own tempo: bars, chord symbols, note
onsets, keys and section comments (a whole-line ``% name``, as ACE Music writes them).

Every voice starts at 0 and is timed on its own; a full bar lasts the metre (M:) and an incomplete first bar is a
pickup. Repeat signs are not expanded. Chord symbols and notes inside a bar are placed by their written lengths.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

PITCHES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Modes are named by their tonic: dorian, phrygian and locrian as minor, lydian and mixolydian as major.
_MINOR_MODES = ("m", "min", "minor", "aeo", "aeolian", "dor", "dorian", "phr", "phrygian", "loc", "locrian")
_TUPLET_Q = {2: 3, 3: 2, 4: 3, 6: 2, 8: 3}
_TOKEN = re.compile(
    r'(?P<chord>"[^"]*")|(?P<deco>![^!\n]*!|\+[^+\n]*\+)|(?P<grace>\{[^}]*\})'
    r'|(?P<field>\[[A-Za-z]:[^\]]*\])|(?P<ending>\[\d+)'
    r'|(?P<bar>:*\|[\]|:]*\d*|\[\||::)'
    r'|(?P<group>\[(?:[\^_=]*[A-Ga-g][,\']*[\d/]*\s*-?)+\][\d/]*)'
    r'|(?P<tuplet>\(\d(?::\d*)?(?::\d*)?)'
    r'|(?P<note>(?:\^\^|\^|__|_|=)?[A-Ga-g][,\']*[\d/]*)'
    r'|(?P<rest>[zx][\d/]*)|(?P<multirest>[ZX]\d*)')


def _length(text: str) -> Fraction:
    """A note-length suffix such as "2", "/", "3/2" or "//" as a multiple of L."""
    if not text:
        return Fraction(1)
    match = re.fullmatch(r"(\d*)(/*)(\d*)", text)
    if not match:
        return Fraction(1)
    numerator = int(match[1]) if match[1] else 1
    if not match[2]:
        return Fraction(numerator)
    if match[3]:
        return Fraction(numerator, int(match[3]))
    return Fraction(numerator, 2 ** len(match[2]))


def _fraction(text: str, default: Fraction) -> Fraction:
    match = re.match(r"\s*(\d+)\s*/\s*(\d+)", text or "")
    return Fraction(int(match[1]), int(match[2])) if match else default


def meter(text: str) -> Fraction:
    text = (text or "").strip()
    if text.startswith("C|"):
        return Fraction(2, 2)
    if text.startswith("C"):
        return Fraction(4, 4)
    return _fraction(text, Fraction(4, 4))


def tempo(text: str) -> tuple:
    """``(beat as a fraction of a whole note, beats per minute)`` of a Q: field; a bare number is quarter notes."""
    text = (text or "").strip()
    match = re.search(r"(\d+)\s*/\s*(\d+)\s*=\s*(\d+(?:\.\d+)?)", text)
    if match:
        return Fraction(int(match[1]), int(match[2])), float(match[3])
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    return Fraction(1, 4), float(match[1]) if match else 120.0


def key_name(text: str) -> Optional[str]:
    """"A major" / "F# minor" for a K: value such as "A", "F#m", "Bbmin" or "Ddor"; None for "none" or a clef."""
    match = re.match(r"\s*([A-G])([#b]?)\s*([A-Za-z]*)", text or "")
    if not match:
        return None
    root = (_NATURAL[match[1]] + (1 if match[2] == "#" else -1 if match[2] == "b" else 0)) % 12
    return f"{PITCHES[root]} {'minor' if match[3].lower() in _MINOR_MODES else 'major'}"


def chord_tones(symbol: str) -> Optional[dict]:
    """Root, triad and pitch classes of a chord symbol such as "F#m7", "E/G#", "Bdim" or "Csus4"; None otherwise."""
    match = re.fullmatch(r"\s*([A-G])([#b]?)([^/\s]*)(?:/([A-G])([#b]?))?\s*", symbol)
    if not match:
        return None
    root = (_NATURAL[match[1]] + (1 if match[2] == "#" else -1 if match[2] == "b" else 0)) % 12
    quality = match[3]
    lower = quality.lower()
    if lower.startswith("maj") or lower.startswith("ma7") or quality.startswith("M"):
        third, fifth, triad = 4, 7, "major"
    elif lower.startswith("dim") or quality.startswith("°") or lower.startswith("o"):
        third, fifth, triad = 3, 6, "minor"
    elif lower.startswith("aug") or quality.startswith("+"):
        third, fifth, triad = 4, 8, "major"
    elif quality.startswith("m") and not lower.startswith("maj"):
        third, fifth, triad = 3, 7, "minor"
    else:
        third, fifth, triad = 4, 7, "major"
    if "sus4" in lower or lower == "sus":
        third, triad = 5, None
    elif "sus2" in lower:
        third, triad = 2, None
    if "b5" in lower or "-5" in lower:
        fifth = 6
    tones = {root, (root + third) % 12, (root + fifth) % 12}
    if "maj7" in lower or "ma7" in lower or quality.startswith("M7"):
        tones.add((root + 11) % 12)
    elif "7" in quality or "9" in quality or "11" in quality or "13" in quality:
        tones.add((root + 9) % 12 if lower.startswith("dim7") else (root + 10) % 12)
    if "6" in quality and "7" not in quality:
        tones.add((root + 9) % 12)
    if match[4]:
        tones.add((_NATURAL[match[4]] + (1 if match[5] == "#" else -1 if match[5] == "b" else 0)) % 12)
    return {"root": root, "triad": None if triad is None else PITCHES[root] + ("m" if triad == "minor" else ""),
            "tones": sorted(tones)}


class _Voice:
    def __init__(self, time: float):
        self.time, self.bars, self.units = time, 0, Fraction(0)
        self.pending: list = []
        self.starts: list = []
        self.tuplet_left, self.tuplet_scale = 0, Fraction(1)


def parse(text: str) -> dict:
    """The score's timeline: ``bars``, ``bar_starts`` (seconds, of the voice with the most bars), ``duration``,
    ``sections``, ``keys``, ``chords``, ``notes`` (onset times), the first ``tempo_bpm`` (quarter notes per minute),
    ``meter`` and ``warnings``."""
    headers = {"M": "4/4", "L": None, "Q": None, "K": None}
    body_lines, in_body = [], False
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        field = re.match(r"^([A-Za-z]):(.*)$", line)
        if not in_body and field:
            if field[1] in headers and headers[field[1]] is None or field[1] == "M":
                headers[field[1]] = field[2].strip()
            if field[1] == "K":
                in_body = True
            continue
        if in_body:
            body_lines.append(line)
    if headers["K"] is None:
        raise ValueError("The ABC score has no K: header")
    state = {"meter": meter(headers["M"]), "unit": None, "beat": None, "bpm": None}
    state["unit"] = _fraction(headers["L"], Fraction(1, 16) if state["meter"] < Fraction(3, 4) else Fraction(1, 8))
    state["beat"], state["bpm"] = tempo(headers["Q"] or "1/4=120")
    first_bpm = state["bpm"] * float(state["beat"] / Fraction(1, 4))
    voices: dict = {}
    current = [None]
    sections, keys, chords, notes, warnings = [], [], [], [], set()
    keys.append({"time": 0.0, "bar": 0, "key": key_name(headers["K"])})

    def whole_seconds() -> float:
        return 60.0 / state["bpm"] / float(state["beat"])

    def voice() -> _Voice:
        if current[0] is None:
            current[0] = ""
        if current[0] not in voices:
            voices[current[0]] = _Voice(0.0)
        return voices[current[0]]

    def now() -> float:
        return max((v.time for v in voices.values()), default=0.0)

    def close_bar(v: _Voice) -> None:
        if v.units <= 0 and not v.pending:
            return
        written = v.units * state["unit"]
        length = written if v.bars == 0 and 0 < written < state["meter"] else state["meter"]
        seconds = float(length) * whole_seconds()
        for kind, at, payload in v.pending:
            offset = float(at / v.units) * seconds if v.units > 0 else 0.0
            if kind == "chord":
                chords.append({"time": v.time + offset, "bar": v.bars, "symbol": payload})
            else:
                notes.append(v.time + offset)
        v.starts.append(v.time)
        v.time += seconds
        v.bars += 1
        v.units, v.pending = Fraction(0), []

    def apply_field(name: str, value: str) -> None:
        if name == "K":
            found = key_name(value)
            if found and keys[-1]["key"] != found:
                v = voice()
                keys.append({"time": v.time, "bar": v.bars, "key": found})
        elif name == "M":
            state["meter"] = meter(value)
        elif name == "L":
            state["unit"] = _fraction(value, state["unit"])
        elif name == "Q":
            state["beat"], state["bpm"] = tempo(value)
        elif name == "V":
            name_ = value.split()[0] if value.split() else ""
            current[0] = name_
            if name_ not in voices:
                voices[name_] = _Voice(0.0)

    for line in body_lines:
        stripped = line.strip()
        if stripped.startswith("%%"):
            continue
        if stripped.startswith("%"):
            name = stripped.lstrip("%").strip()
            if name:
                sections.append({"name": name, "time": now()})
            continue
        field = re.match(r"^([A-Za-z]):(.*)$", stripped)
        if field:
            apply_field(field[1], field[2].strip())
            continue
        if "%" in stripped:
            stripped = stripped[:stripped.index("%")]
        for match in _TOKEN.finditer(stripped):
            kind, token = match.lastgroup, match.group(0)
            v = voice()
            if kind == "chord":
                if re.match(r'"[A-G]', token):
                    v.pending.append(("chord", v.units, token[1:-1]))
            elif kind == "field":
                apply_field(token[1], token[3:-1].strip())
            elif kind == "bar":
                if ":" in token:
                    warnings.add("Repeat signs are not expanded")
                close_bar(v)
            elif kind == "tuplet":
                parts = token[1:].split(":")
                p = int(parts[0])
                q = int(parts[1]) if len(parts) > 1 and parts[1] else _TUPLET_Q.get(p, 2)
                r = int(parts[2]) if len(parts) > 2 and parts[2] else p
                v.tuplet_left, v.tuplet_scale = r, Fraction(q, p)
            elif kind in ("note", "group", "rest"):
                if kind == "group":
                    inner = re.match(r"\[(?:[\^_=]*[A-Ga-g][,']*)([\d/]*)", token)
                    suffix = token[token.rindex("]") + 1:]
                    length = _length(inner[1]) * _length(suffix)
                else:
                    length = _length(re.match(r"[^\d/]*([\d/]*)", token)[1])
                if v.tuplet_left > 0:
                    length *= v.tuplet_scale
                    v.tuplet_left -= 1
                if kind != "rest":
                    v.pending.append(("note", v.units, None))
                v.units += length
            elif kind == "multirest":
                close_bar(v)
                count = int(token[1:]) if len(token) > 1 else 1
                for _ in range(count):
                    v.units = state["meter"] / state["unit"]
                    close_bar(v)
    for v in voices.values():
        close_bar(v)
    duration = now()
    chords.sort(key=lambda item: item["time"])
    unique = []
    for item in chords:
        if not unique or abs(unique[-1]["time"] - item["time"]) > 0.02 or unique[-1]["symbol"] != item["symbol"]:
            unique.append(item)
    for index, item in enumerate(unique):
        item["end"] = unique[index + 1]["time"] if index + 1 < len(unique) else duration
        item["time"], item["end"] = round(item["time"], 3), round(item["end"], 3)
    for item in sections:
        item["time"] = round(item["time"], 3)
    return {"tempo_bpm": round(first_bpm, 2), "meter": headers["M"], "unit": str(state["unit"]),
            "bars": max((v.bars for v in voices.values()), default=0), "duration": round(duration, 3),
            "sections": sections, "keys": [dict(k, time=round(k["time"], 3)) for k in keys if k["key"]],
            "chords": unique, "notes": sorted(round(t, 3) for t in notes), "voices": sorted(voices),
            "bar_starts": [round(t, 3) for t in max((v.starts for v in voices.values()), key=len, default=[])],
            "warnings": sorted(warnings)}
