"""Functional reading of chords in a key: degree names (Ⅳm, Ⅱ7, ♭Ⅵ), the chord's category (diatonic, modal mixture,
secondary dominant, tritone substitute ...) and a functional label (Ⅴ7/Ⅴ, subV7/Ⅰ, Ⅱm7/Ⅳ).

Chords are plain values: root pitch class, quality name (utils.harmony's names), interval set and suffix; keys are a
tonic pitch class and a mode ("major", "minor", "dorian", "phrygian", "lydian", "mixolydian"). Degree names count
from the tonic against its major scale in every mode (♭Ⅲ, ♭Ⅵ, ♭Ⅶ in minor, ♭Ⅱ in Phrygian), with the accidental
taken from the root's spelling.
"""
from __future__ import annotations

from typing import Optional

MAJOR = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR = (0, 2, 3, 5, 7, 8, 10)
HARMONIC_MINOR = (0, 2, 3, 5, 7, 8, 11)
HARMONIC_MAJOR = (0, 2, 4, 5, 7, 8, 11)  # major with the minor sixth: the Moll-Dur scale
PHRYGIAN = (0, 1, 3, 5, 7, 8, 10)
DORIAN = (0, 2, 3, 5, 7, 9, 10)
LYDIAN = (0, 2, 4, 6, 7, 9, 11)
MIXOLYDIAN = (0, 2, 4, 5, 7, 9, 10)
MODE_SCALES = {"major": MAJOR, "minor": NATURAL_MINOR, "dorian": DORIAN, "phrygian": PHRYGIAN, "lydian": LYDIAN,
               "mixolydian": MIXOLYDIAN}
# Where a key's out-of-scale chord is looked for, in order: (source name, scales). Modes one note away from the key
# come first (major: Mixolydian ♭7, Lydian ♯4; minor: Dorian ♮6, Phrygian ♭2), so ♭Ⅶ in major reads as Mixolydian and
# Ⅱm or Ⅳ in minor as Dorian.
PARALLEL = {
    "major": (("Mixolydian", (MIXOLYDIAN,)), ("Lydian", (LYDIAN,)), ("minor", (NATURAL_MINOR, HARMONIC_MINOR)),
              ("Phrygian", (PHRYGIAN,))),
    "minor": (("Dorian", (DORIAN,)), ("Phrygian", (PHRYGIAN,)), ("major", (MAJOR,))),
    "dorian": (("minor", (NATURAL_MINOR, HARMONIC_MINOR)), ("major", (MAJOR,)), ("Phrygian", (PHRYGIAN,))),
    "phrygian": (("minor", (NATURAL_MINOR, HARMONIC_MINOR)), ("major", (MAJOR,)), ("Dorian", (DORIAN,))),
    "lydian": (("major", (MAJOR,)), ("minor", (NATURAL_MINOR, HARMONIC_MINOR))),
    "mixolydian": (("major", (MAJOR,)), ("minor", (NATURAL_MINOR, HARMONIC_MINOR))),
}
NUMERALS = ("Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ", "Ⅶ")
LETTERS = "CDEFGAB"
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ALTER = {"♭": -1, "♯": 1, "𝄫": -2, "𝄪": 2, "b": -1, "#": 1}
SIGN = {-2: "𝄫", -1: "♭", 0: "", 1: "♯", 2: "𝄪"}
DOMINANT_SHAPES = ("maj", "dom7", "aug7")
DIMINISHED_SHAPES = ("dim", "dim7", "hdim7")
MINOR_SHAPES = ("min", "min7", "hdim7")

CATEGORIES = ("diatonic", "modal_mixture", "secondary_dominant", "secondary_leading_tone", "related_two",
              "tritone_substitute", "neapolitan", "chromatic")


def _scales(mode: str) -> tuple:
    """The scales a key's diatonic chords come from: a minor key's natural and harmonic forms (its raised 7th), else
    the mode's one scale. A minor key's ♮6 chords (Ⅱm, Ⅳ) read as borrowed from Dorian, not melodic minor."""
    return (NATURAL_MINOR, HARMONIC_MINOR) if mode == "minor" else (MODE_SCALES[mode],)


def _within(tones: set, tonic: int, scales: tuple) -> bool:
    return any(tones <= {(tonic + s) % 12 for s in scale} for scale in scales)


def _spelled(name: str) -> tuple:
    """("E♭") -> ("E", -1)."""
    return name[0], sum(ALTER.get(ch, 0) for ch in name[1:])


def degree_numeral(root_name: str, tonic_name: str) -> str:
    """♭Ⅵ for A♭ in C, ♯Ⅳ for F♯, ♭Ⅴ for G♭: the letter distance gives the numeral, the root's offset from the tonic's
    major-scale degree the accidental."""
    letter, alter = _spelled(root_name)
    tonic_letter, tonic_alter = _spelled(tonic_name)
    step = (LETTERS.index(letter) - LETTERS.index(tonic_letter)) % 7
    tonic_pc = (NATURAL[tonic_letter] + tonic_alter) % 12
    root_pc = (NATURAL[letter] + alter) % 12
    offset = (root_pc - (tonic_pc + MAJOR[step]) + 6) % 12 - 6
    return SIGN.get(offset, "") + NUMERALS[step]


def degree_name(root_name: str, suffix: str, tonic_name: str) -> str:
    return degree_numeral(root_name, tonic_name) + suffix


def _diatonic_triad(degree_root: int, tonic: int, mode: str) -> Optional[str]:
    """"maj" / "min" / None for the triad the key's main scale builds on a root (None: not a scale degree, or a
    diminished triad, which has no dominant of its own); a minor key's Ⅴ is major (harmonic minor)."""
    scale = MODE_SCALES[mode]
    steps = [(tonic + s) % 12 for s in scale]
    if degree_root not in steps:
        return None
    if mode == "minor" and (degree_root - tonic) % 12 == 7:
        return "maj"
    i = steps.index(degree_root)
    third = (steps[(i + 2) % 7] - degree_root) % 12
    fifth = (steps[(i + 4) % 7] - degree_root) % 12
    if fifth != 7:
        return None
    return "maj" if third == 4 else "min"


class Chord:
    __slots__ = ("root", "quality", "tones", "suffix", "root_name", "bass")

    def __init__(self, root: int, quality: str, intervals, suffix: str, root_name: str, bass: Optional[int] = None):
        self.root, self.quality, self.suffix, self.root_name = root, quality, suffix, root_name
        self.tones = {(root + i) % 12 for i in intervals}
        self.bass = root if bass is None else bass


def _dominant(chord: Optional[Chord], tonic: int) -> bool:
    """Ⅴ (triad, 7th, 7sus4, augmented) or the leading-tone chord of Ⅴ."""
    if chord is None:
        return False
    degree = (chord.root - tonic) % 12
    return (degree == 7 and chord.quality in ("maj", "dom7", "dom7sus4", "aug", "aug7")) or (
        degree == 6 and chord.quality in DIMINISHED_SHAPES)


def _cadential_six_four(chord: Optional[Chord], tonic: int) -> bool:
    return chord is not None and chord.root == tonic and chord.quality in ("maj", "min") and \
        chord.bass == (tonic + 7) % 12


def classify(chord: Chord, tonic: int, mode: str, tonic_name: str, next_chord: Optional[Chord] = None,
             after_next: Optional[Chord] = None) -> dict:
    """{"degree", "category", "label", "source"?, "moll_dur"?} of one chord in a key; ``next_chord`` (and the chord
    after it) decide resolutions: a secondary dominant onto its target, a tritone substitute down a semitone, and a
    ♭Ⅱ triad toward the dominant (Neapolitan) rather than back to the tonic (Phrygian ♭Ⅱ, as in rock's i ♭Ⅱ i)."""
    degree = degree_name(chord.root_name, chord.suffix, tonic_name)
    out = {"degree": degree, "category": "diatonic", "label": degree}
    q = chord.quality
    resolves_fifth = next_chord is not None and (next_chord.root - chord.root) % 12 == 5
    resolves_semitone_down = next_chord is not None and (next_chord.root - chord.root) % 12 == 11
    resolves_semitone_up = next_chord is not None and (next_chord.root - chord.root) % 12 == 1
    target = (chord.root + 5) % 12
    target_triad = _diatonic_triad(target, tonic, mode)
    if target_triad and resolves_fifth:
        # The chord it resolves to names the target (Ⅴ7/Ⅳ before a major Ⅳ in minor).
        target_triad = _shape(next_chord.quality) or target_triad

    def target_name(root_pc: int, shape: Optional[str]) -> str:
        numeral = degree_numeral(_name_for(root_pc, chord, tonic_name), tonic_name)
        return numeral + ("m" if shape == "min" else "")

    if _within(chord.tones, tonic, _scales(mode)):
        # A diatonic dominant seventh resolving down a fifth off the tonic is still read as Ⅴ7/x (♭Ⅶ7 -> ♭Ⅲ).
        if q == "dom7" and resolves_fifth and target != tonic and target_triad:
            out["label"] = f"Ⅴ7/{target_name(target, target_triad)}"
        return out
    if q in DOMINANT_SHAPES and target_triad and target != tonic and resolves_fifth \
            and (next_chord.root == target):
        out.update(category="secondary_dominant", label=f"Ⅴ{_seventh(q)}/{target_name(target, target_triad)}")
        return out
    if q == "dom7" and resolves_semitone_down:
        to = next_chord.root
        out.update(category="tritone_substitute",
                   label=f"subⅤ7/{target_name(to, _diatonic_triad(to, tonic, mode))}")
        if (chord.root - tonic) % 12 == 8 and (to - tonic) % 12 == 7:
            out["also"] = "augmented sixth (German)"
        return out
    if q == "maj" and (chord.root - tonic) % 12 == 1 and (
            _dominant(next_chord, tonic) or (_cadential_six_four(next_chord, tonic) and _dominant(after_next, tonic))):
        out.update(category="neapolitan", label="N")
        return out
    for source, scales in PARALLEL[mode]:
        if _within(chord.tones, tonic, scales):
            out.update(category="modal_mixture", source=f"parallel {source}")
            if mode == "major" and source == "minor" and _within(chord.tones, tonic, (HARMONIC_MAJOR,)):
                out["moll_dur"] = True
            return out
    if q in DOMINANT_SHAPES and target_triad and target != tonic:
        out.update(category="secondary_dominant", label=f"Ⅴ{_seventh(q)}/{target_name(target, target_triad)}")
        return out
    leading_target = (chord.root + 1) % 12
    leading_triad = _diatonic_triad(leading_target, tonic, mode)
    if q in DIMINISHED_SHAPES and leading_triad and (resolves_semitone_up or next_chord is None):
        shape = {"dim": "°", "dim7": "°7", "hdim7": "ø7"}[q]
        out.update(category="secondary_leading_tone",
                   label=f"Ⅶ{shape}/{target_name(leading_target, leading_triad)}")
        return out
    out["category"] = "chromatic"
    return out


def _shape(quality: str) -> Optional[str]:
    """"maj" / "min" for a chord with a major or minor third and a perfect fifth, else None."""
    if quality in ("maj", "dom7", "maj7", "maj6", "dom7sus4"):
        return "maj"
    if quality in ("min", "min7", "min6", "minmaj7"):
        return "min"
    return None


def _seventh(quality: str) -> str:
    return {"dom7": "7", "aug7": "+7"}.get(quality, "")


def _name_for(pc: int, chord: Chord, tonic_name: str) -> str:
    """A spelling for a target root: the key's own letter for a scale degree, else the plainest name."""
    tonic_letter, tonic_alter = _spelled(tonic_name)
    tonic_pc = (NATURAL[tonic_letter] + tonic_alter) % 12
    offset = (pc - tonic_pc) % 12
    if offset in MAJOR:
        step = MAJOR.index(offset)
        letter = LETTERS[(LETTERS.index(tonic_letter) + step) % 7]
    else:
        step = {1: 1, 3: 2, 6: 3, 8: 5, 10: 6}[offset]
        letter = LETTERS[(LETTERS.index(tonic_letter) + step) % 7]
    alter = (pc - NATURAL[letter] + 6) % 12 - 6
    return letter + SIGN.get(alter, "")


def classify_sequence(chords: list, keys: list) -> list:
    """Per chord (None for no chord) of ``chords`` with its ``keys`` entry ((tonic pc, mode, tonic name) or None):
    classify() with the next chord, then a minor or half-diminished chord a fourth below a non-diatonic secondary
    dominant becomes that dominant's related Ⅱ (Ⅴm7 -> Ⅰ7 in major is Ⅱm7/Ⅳ -> Ⅴ7/Ⅳ)."""
    out = []
    for i, (chord, key) in enumerate(zip(chords, keys)):
        if chord is None or key is None:
            out.append(None)
            continue
        ahead = [c for c in chords[i + 1:i + 4] if c is not None]
        out.append(classify(chord, key[0], key[1], key[2], *(ahead[:2] + [None, None])[:2]))
    for i, (chord, result) in enumerate(zip(chords, out)):
        if result is None or chord.quality not in MINOR_SHAPES:
            continue
        j = next((k for k in range(i + 1, len(chords)) if chords[k] is not None), None)
        if j is None or out[j] is None or out[j]["category"] != "secondary_dominant":
            continue
        if (chords[j].root - chord.root) % 12 != 5:
            continue
        target = out[j]["label"].split("/", 1)[1]
        two = "Ⅱm7" if chord.quality == "min7" else "Ⅱm" if chord.quality == "min" else "Ⅱm7(♭5)"
        if result["category"] == "diatonic":
            result["label"] = f"{result['degree']} ({two}/{target})"
        else:
            result.pop("source", None)
            result.pop("moll_dur", None)
            result.update(category="related_two", label=f"{two}/{target}")
    return out
