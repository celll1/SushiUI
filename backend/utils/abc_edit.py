"""Bar-level editing of ABC scores laid out as ACE Music writes them (voices in blocks of bars, ``% section``
comments, ``K:`` lines after a ``V:`` line): split into per-voice bars and back, transpose, reduce a passage to its
melody, its beat skeleton or its chords, and write timed notes into bars.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction

from utils import abc_score

LETTERS = "CDEFGAB"
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_ORDER = "FCGDAEB"
MAJOR_SHARPS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F": -1}
MODE_SHARPS = {"lyd": 1, "ion": 0, "maj": 0, "mix": -1, "dor": -2, "aeo": -3, "phr": -4, "loc": -5}
SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
# The key signature each tonic is written in (the one with fewer accidentals for enharmonic pairs).
MAJOR_SPELLING = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MINOR_SPELLING = ("Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm")
_NOTE = re.compile(r"(\^\^|\^|__|_|=)?([A-Ga-g])([,']*)")
_BAR = re.compile(r":*\|[\]|:]*\d*|\[\||::")
_ACC = {"^^": 2, "^": 1, "__": -2, "_": -1, "=": 0}


@dataclass
class Score:
    header: list
    meter: Fraction
    unit: Fraction
    voices: dict = field(default_factory=dict)  # voice name -> bar texts; a bar may start with "[K:..]"
    sections: dict = field(default_factory=dict)  # bar index -> section name
    lyric_lines: int = 0  # w:/W: lines, which bars do not carry

    @property
    def bar_units(self) -> Fraction:
        return self.meter / self.unit

    @property
    def bars(self) -> int:
        return max((len(bars) for bars in self.voices.values()), default=0)


def split(text: str) -> Score:
    header, body, in_body = [], [], False
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if in_body:
            body.append(line)
        else:
            header.append(line)
            in_body = line.startswith("K:")
    if not in_body:
        raise ValueError("The ABC score has no K: header")
    fields = {m[1]: m[2].strip() for m in (re.match(r"^([A-Za-z]):(.*)$", h) for h in header) if m}
    meter = abc_score.meter(fields.get("M", "4/4"))
    unit = abc_score._fraction(fields.get("L"), Fraction(1, 16) if meter < Fraction(3, 4) else Fraction(1, 8))
    score = Score(header, meter, unit)
    current, pending = "", {}
    for line in body:
        stripped = line.strip()
        if not stripped or stripped.startswith("%%"):
            continue
        if stripped.startswith("%"):
            if stripped.lstrip("%").strip():
                score.sections[score.bars] = stripped.lstrip("%").strip()
            continue
        head = re.match(r"^([A-Za-z]):(.*)$", stripped)
        if head and head[1] == "V":
            current = head[2].split()[0] if head[2].split() else ""
            score.voices.setdefault(current, [])
            continue
        if head and head[1] in "wW":
            score.lyric_lines += 1
            continue
        if head:
            pending.setdefault(current, []).append(f"[{head[1]}:{head[2].strip()}]")
            continue
        if "%" in stripped:
            stripped = stripped[:stripped.index("%")]
        bars = score.voices.setdefault(current, [])
        for segment in _BAR.split(stripped):
            segment = segment.strip()
            if not segment:
                continue
            multi = re.fullmatch(r"([ZX])(\d*)", segment)
            count = int(multi[2] or 1) if multi else 1
            for index in range(count):
                text = "Z" if multi else segment
                if index == 0 and pending.get(current):
                    text = "".join(pending.pop(current)) + text
                bars.append(text)
    return score


def render(score: Score, per_line: int = 4) -> str:
    total = score.bars
    voices = list(score.voices)
    rest = f"z{score.bar_units}" if score.bar_units != 1 else "z"
    starts, bar = [], 0
    while bar < total:
        starts.append(bar)
        end = bar + 1
        while end < total and end - bar < per_line and end not in score.sections and not any(
                _leading_fields(score.voices[v][end])[0] for v in voices if end < len(score.voices[v])):
            end += 1
        bar = end
    out = list(score.header)
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else total
        if start in score.sections:
            out.append(f"% {score.sections[start]}")
        for name in voices:
            bars = [score.voices[name][b] if b < len(score.voices[name]) else rest for b in range(start, end)]
            fields, first = _leading_fields(bars[0])
            out.append(f"V: {name}")
            out += [f"{f[1]}:{f[3:-1]}" for f in fields]
            out.append("|".join([first] + bars[1:]) + "|")
    return "\n".join(out) + "\n"


def _leading_fields(bar: str) -> tuple:
    fields = re.findall(r"^(?:\[[A-Za-z]:[^\]]*\])+", bar)
    if not fields:
        return [], bar
    return re.findall(r"\[[A-Za-z]:[^\]]*\]", fields[0]), bar[len(fields[0]):]


HELD_FIELDS = ("M", "L", "Q", "K")
_INLINE = re.compile(r"\[([A-Za-z]):([^\]]*)\]")


def header_fields(score: Score) -> dict:
    values = dict.fromkeys(HELD_FIELDS)
    for line in score.header:
        match = re.match(r"^([A-Za-z]):(.*)$", line)
        if match and match[1] in values:
            values[match[1]] = match[2].strip()
    return values


def fields_after(bars: list, values: dict) -> dict:
    """``values`` (M:, L:, Q:, K:) updated by every inline field in ``bars``."""
    values = dict(values)
    for text in bars:
        for name, value in _INLINE.findall(text):
            if name in values:
                values[name] = value.strip()
    return values


def fields_at(score: Score, voice: str, bar: int, leading: bool = True) -> dict:
    """The M:, L:, Q: and K: values in effect where ``bar`` of ``voice`` starts, after that bar's leading fields when
    ``leading`` (None: not written)."""
    bars = score.voices.get(voice, [])
    values = fields_after(bars[:bar], header_fields(score))
    if leading and bar < len(bars):
        values = fields_after(["".join(_leading_fields(bars[bar])[0])], values)
    return values


def unit_of(values: dict, score: Score) -> Fraction:
    return abc_score._fraction(values["L"], score.unit)


def meter_of(values: dict) -> Fraction:
    return abc_score.meter(values["M"] or "4/4")


def strip_fields(bars: list, names: str) -> list:
    return [_INLINE.sub(lambda m: "" if m[1] in names else m[0], bar) for bar in bars]


_LENGTHS = re.compile(r'"[^"]*"|![^!]*!|\+[^+]*\+|\{[^}]*\}|(?P<field>\[[A-Za-z]:[^\]]*\])'
                      r'|(?P<group>\[[^\]]*\])(?P<group_len>[\d/]*)'
                      r'|(?P<note>(?:\^\^|\^|__|_|=)?[A-Ga-g][,\']*|[zx])(?P<note_len>[\d/]*)')


def rescale(bars: list, unit_from: Fraction, unit_to: Fraction) -> list:
    """``bars`` written with L:``unit_from`` rewritten for L:``unit_to``; an [L:] change inside is followed and
    dropped. A chord group's length changes through its suffix only."""
    out = []
    for bar in bars:
        def scaled(match):
            nonlocal unit_from
            if match["field"]:
                if match["field"][1] != "L":
                    return match[0]
                unit_from = abc_score._fraction(match["field"][3:-1].strip(), unit_from)
                return ""
            factor = unit_from / unit_to
            if match["group"]:
                return match["group"] + _length_text(abc_score._length(match["group_len"]) * factor)
            if match["note"]:
                return match["note"] + _length_text(abc_score._length(match["note_len"]) * factor)
            return match[0]
        out.append(_LENGTHS.sub(scaled, bar))
    return out


def key_value(name: str) -> str:
    """The K: value written for a key such as "F# minor" (enharmonic keys in the signature with fewer accidentals)."""
    parsed = abc_score.key_name(name) if name and not name.endswith(("major", "minor")) else name
    if not parsed:
        raise ValueError(f"Unreadable key {name!r}")
    tonic, mode = parsed.split()
    pc = (NATURAL[tonic[0]] + tonic[1:].count("#") - tonic[1:].count("b")) % 12
    return (MINOR_SPELLING if mode == "minor" else MAJOR_SPELLING)[pc]


def _mode_offset(word: str) -> int:
    """Sharps of a mode relative to the major key on the same tonic."""
    word = word.lower()
    if word in ("m", "min", "minor"):
        return -3
    return MODE_SHARPS.get(word[:3], 0)


def sharps(letter: str, alter: int, word: str) -> int:
    """Sharps (negative: flats) of the key signature on tonic ``letter`` + ``alter`` in mode ``word``."""
    count = MAJOR_SHARPS[letter] + 7 * alter + _mode_offset(word)
    return count - 12 if count > 7 else count + 12 if count < -7 else count


def parse_key(key: str):
    """``(letter, alteration, mode word)`` of a K: value; None for "none" or a clef only."""
    match = re.match(r"\s*([A-G])([#b]?)\s*([A-Za-z]*)", key or "")
    if not match:
        return None
    return match[1], {"#": 1, "b": -1}.get(match[2], 0), match[3]


def signature(key: str) -> dict:
    """{letter: alteration} of a K: value such as "A", "F#m", "Gb", "Bbmin" or "Ddor" (as written: K:Gb has six
    flats)."""
    parsed = parse_key(key)
    if parsed is None:
        return {}
    count = sharps(*parsed)
    if count >= 0:
        return {letter: 1 for letter in SHARP_ORDER[:count]}
    return {letter: -1 for letter in SHARP_ORDER[::-1][:-count]}


def bar_key(score: Score, voice: str, bar: int) -> str:
    """The K: value in effect at ``bar`` of ``voice``."""
    key = next(h[2:].strip() for h in score.header if h.startswith("K:"))
    for text in score.voices[voice][:bar + 1]:
        for found in re.findall(r"\[K:([^\]]*)\]", text):
            key = found.strip()
    return key


def _midi(acc, letter, octave, sig, bar_acc) -> int:
    base = NATURAL[letter.upper()] + (72 if letter.islower() else 60)
    base += 12 * octave.count("'") - 12 * octave.count(",")
    key = (letter.upper(), octave, letter.islower())
    if acc:
        bar_acc[key] = _ACC[acc]
    return base + bar_acc.get(key, sig.get(letter.upper(), 0))


def spell(midi: int, sig: dict, prefer_flat: bool, bar_acc: dict) -> str:
    """ABC text for ``midi`` in key signature ``sig`` with an accidental only where the bar needs one."""
    pc = midi % 12
    candidates = [(letter, alter) for letter in LETTERS for alter in (0, 1, -1, 2, -2)
                  if (NATURAL[letter] + alter) % 12 == pc]
    letter, alter = min(candidates, key=lambda c: (sig.get(c[0], 0) != c[1], abs(c[1]),
                                                   (c[1] > 0) if prefer_flat else (c[1] < 0)))
    octave = (midi - alter - NATURAL[letter]) // 12 - 5
    text = letter.lower() + "'" * (octave - 1) if octave >= 1 else letter + "," * (-octave)
    slot = (letter, text.count("'") - text.count(","), text[0].islower())
    if bar_acc.get(slot, sig.get(letter, 0)) != alter:
        bar_acc[slot] = alter
        return {2: "^^", 1: "^", 0: "=", -1: "_", -2: "__"}[alter] + text
    return text


def _prefer_flat(key: str) -> bool:
    return any(v < 0 for v in signature(key).values())


def transpose_chord(symbol: str, semitones: int, prefer_flat: bool) -> str:
    """The root and the bass (after "/") of a chord symbol moved by ``semitones``."""
    names = FLAT_NAMES if prefer_flat else SHARP_NAMES
    return re.sub(r"^[A-G][#b]?|(?<=/)[A-G][#b]?",
                  lambda m: names[(NATURAL[m[0][0]] + m[0][1:].count("#") - m[0][1:].count("b") + semitones) % 12],
                  symbol)


def shifted_key(key: str, semitones: int) -> str:
    """The K: value ``semitones`` from ``key``, in the same mode, spelled with the fewest accidentals."""
    parsed = parse_key(key)
    if parsed is None:
        raise ValueError(f"Unreadable key {key!r}")
    letter, alter, word = parsed
    pc, offset = (NATURAL[letter] + alter + semitones) % 12, _mode_offset(word)
    if offset in (0, -3):
        return (MINOR_SPELLING if offset == -3 else MAJOR_SPELLING)[pc]
    letter, alter = min(((name, a) for name in LETTERS for a in (0, 1, -1) if (NATURAL[name] + a) % 12 == pc),
                        key=lambda c: (abs(MAJOR_SHARPS[c[0]] + 7 * c[1] + offset), c[1] < 0))
    return letter + {1: "#", -1: "b", 0: ""}[alter] + word


def transpose(bars: list, semitones: int, old_key: str, new_key: str) -> list:
    """``bars`` moved by ``semitones`` from ``old_key`` into ``new_key``; a K: change inside them moves by the same
    amount (a K: with the signature already in effect is not a change)."""
    old_sig, new_sig, flat = signature(old_key), signature(new_key), _prefer_flat(new_key)
    current = new_key
    out = []
    for bar in bars:
        old_acc, new_acc, pieces, pos = {}, {}, [], 0
        for match in re.finditer(r'"[^"]*"|![^!]*!|\+[^+]*\+|\[[A-Za-z]:[^\]]*\]|' + _NOTE.pattern, bar):
            pieces.append(bar[pos:match.start()])
            token = match[0]
            if token[0] in "!+" or (token.startswith('"') and not re.match(r'"[A-G]', token)):
                pieces.append(token)
            elif token.startswith('"'):
                pieces.append('"' + transpose_chord(token[1:-1], semitones, flat) + '"')
            elif token.startswith("[") and token[1] == "K":
                written = token[3:-1].strip()
                if signature(written) != old_sig:
                    current = shifted_key(written, semitones) if semitones else written
                    old_sig, new_sig, flat = signature(written), signature(current), _prefer_flat(current)
                old_acc, new_acc = {}, {}
                pieces.append(f"[K:{current}]")
            elif token.startswith("["):
                pieces.append(token)
            else:
                midi = _midi(match[1], match[2], match[3], old_sig, old_acc) + semitones
                pieces.append(spell(midi, new_sig, flat, new_acc))
            pos = match.end()
        pieces.append(bar[pos:])
        out.append("".join(pieces))
    return out


_EVENT = re.compile(
    r'(?P<chord>"[^"]*")|(?P<deco>![^!]*!|\+[^+]*\+)|(?P<grace>\{[^}]*\})|(?P<field>\[[A-Za-z]:[^\]]*\])'
    r'|(?P<group>\[[^\]]*\][\d/]*)|(?P<tuplet>\(\d(?::\d*)?(?::\d*)?)'
    r'|(?P<note>(?:\^\^|\^|__|_|=)?[A-Ga-g][,\']*[\d/]*)|(?P<rest>[zxZX][\d/]*)')


def events(bar: str, key: str, bar_units: Fraction = Fraction(1)) -> list:
    """``(offset, length, kind, value)`` of a bar in units of L: kind "note" (value = MIDI pitch, the first note of a
    chord group), "rest" or "chord" (value = symbol, length 0); a whole-bar rest (Z) lasts ``bar_units``."""
    sig, bar_acc, out, at = signature(key), {}, [], Fraction(0)
    tuplet_left, scale = 0, Fraction(1)
    for match in _EVENT.finditer(bar):
        kind, token = match.lastgroup, match[0]
        if kind == "chord":
            if re.match(r'"[A-G]', token):
                out.append((at, Fraction(0), "chord", token[1:-1]))
        elif kind == "field" and token[1] == "K":
            sig = signature(token[3:-1].strip())
        elif kind == "tuplet":
            parts = token[1:].split(":")
            p = int(parts[0])
            q = int(parts[1]) if len(parts) > 1 and parts[1] else abc_score._TUPLET_Q.get(p, 2)
            tuplet_left, scale = int(parts[2]) if len(parts) > 2 and parts[2] else p, Fraction(q, p)
        elif kind in ("note", "group", "rest"):
            if kind == "group":
                inner = _NOTE.search(token)
                first = re.match(r"\[(?:\^\^|\^|__|_|=)?[A-Ga-g][,']*([\d/]*)", token)
                length = abc_score._length(first[1] if first else "") * abc_score._length(token[token.rindex("]") + 1:])
                value = _midi(inner[1], inner[2], inner[3], sig, bar_acc) if inner else None
            elif kind == "note":
                m = re.fullmatch(r"(\^\^|\^|__|_|=)?([A-Ga-g])([,']*)([\d/]*)", token)
                length, value = abc_score._length(m[4]), _midi(m[1], m[2], m[3], sig, bar_acc)
            elif token[0] in "ZX":
                length, value = bar_units * (int(token[1:]) if token[1:].isdigit() else 1), None
            else:
                length, value = abc_score._length(token[1:]), None
            if tuplet_left > 0:
                length *= scale
                tuplet_left -= 1
            out.append((at, length, "note" if value is not None else "rest", value))
            at += length
    return out


def _length_text(length: Fraction) -> str:
    if length == 1:
        return ""
    if length.denominator == 1:
        return str(length.numerator)
    return f"{length.numerator if length.numerator != 1 else ''}/{length.denominator}"


def _beat(meter: Fraction, unit: Fraction) -> Fraction:
    """One beat in units of L: a dotted quarter in compound metres (6/8, 9/8, 12/8), else a quarter."""
    compound = meter.denominator == 8 and meter.numerator % 3 == 0 and meter.numerator > 3
    return (Fraction(3, 8) if compound else Fraction(1, 4)) / unit


def reduce(bars: list, level: str, key: str, meter: Fraction, unit: Fraction) -> list:
    """A passage at ``level``: "full" (as written), "melody" (no chord symbols), "skeleton" (the note sounding at
    each beat, held for the beat; no chord symbols) or "chords" (chord symbols over rests)."""
    if level == "full":
        return list(bars)
    if level == "melody":
        return [re.sub(r'"[A-G][^"]*"', "", bar) for bar in bars]
    out, beat = [], _beat(meter, unit)
    for bar in bars:
        fields, body = _leading_fields(bar)
        key = next((f[3:-1].strip() for f in fields if f[1] == "K"), key)
        items = events(body, key, meter / unit)
        total = sum((e[1] for e in items), Fraction(0)) or meter / unit
        # A key change inside the bar is kept at its end, for the bars after it.
        inner = [value.strip() for name, value in _INLINE.findall(body) if name == "K"]
        trailing = f"[K:{inner[-1]}]" if inner else ""
        if level == "chords":
            text = "".join(f'"{e[3]}"' if e[2] == "chord" else f"z{_length_text(e[1])}" for e in items)
            out.append("".join(fields) + (text or f"z{_length_text(total)}") + trailing)
            key = inner[-1] if inner else key
            continue
        if level != "skeleton":
            raise ValueError(f"Unknown reference level {level!r}")
        sig, flat, bar_acc, text, at = signature(key), _prefer_flat(key), {}, [], Fraction(0)
        while at < total:
            span = min(beat, total - at)
            sounding = next((e for e in items if e[2] in ("note", "rest") and e[0] <= at < e[0] + e[1]), None)
            if sounding is None or sounding[2] == "rest":
                text.append(f"z{_length_text(span)}")
            else:
                text.append(spell(sounding[3], sig, flat, bar_acc) + _length_text(span))
            at += span
        out.append("".join(fields) + "".join(text) + trailing)
        key = inner[-1] if inner else key
    return out


def notes_to_bars(notes: list, key: str, meter: Fraction, unit: Fraction) -> list:
    """Bars of ``notes`` = ``[(onset, length, midi)]`` in units of L from the first bar's start, notes that cross a
    bar line tied; gaps are rests."""
    bar_units = meter / unit
    end = max((onset + length for onset, length, _ in notes), default=Fraction(0))
    count = max(1, -(-end // bar_units))
    sig, flat = signature(key), _prefer_flat(key)
    bars = []
    for index in range(int(count)):
        start, stop = index * bar_units, (index + 1) * bar_units
        text, at, bar_acc = [], start, {}
        for onset, length, midi in sorted(notes):
            lo, hi = max(onset, start), min(onset + length, stop)
            if hi <= lo:
                continue
            if lo > at:
                text.append(f"z{_length_text(lo - at)}")
            tie = "-" if onset + length > stop else ""
            text.append(spell(midi, sig, flat, bar_acc) + _length_text(hi - lo) + tie)
            at = hi
        if at < stop:
            text.append(f"z{_length_text(stop - at)}")
        bars.append("".join(text))
    return bars
