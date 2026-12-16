"""Measure backend/utils/harmony.py on gallery songs written from ABC scores (ACE Music songs with a stored score).

Every 0.1 s of the score's chords, the estimated chord is compared with the score's chord symbol at that time; the
score is aligned to the audio by audio_report.score_alignment (an offset and a tempo scale fitted on chord symbols).
Sampling the estimate's own beats instead would favour its grid (half-beat chords change exactly at beat midpoints).
Read-only:
the gallery database is opened read-only and nothing is written.

A score is what the song was written from, not a transcription of it: where the song leaves its score the numbers
drop. Compare settings on the same songs instead of reading the numbers as accuracy.

    venv/Scripts/python.exe tools/harmony_eval.py
    venv/Scripts/python.exe tools/harmony_eval.py --ids 101 102 --set CHORD_CHANGE_PENALTY=1.0 --set prior.power=-0.1
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from utils import abc_score, audio_report, harmony  # noqa: E402

# Score chord suffix -> harmony quality name (the qualities a score symbol names unambiguously).
SCORE_QUALITY = {"": "maj", "maj7": "maj7", "M7": "maj7", "7": "dom7", "m": "min", "m7": "min7", "m7b5": "hdim7",
                 "dim": "dim", "dim7": "dim7", "aug": "aug", "+": "aug", "sus4": "sus4", "sus": "sus4", "6": "maj6",
                 "m6": "min6", "7sus4": "dom7sus4", "sus2": "sus2", "mmaj7": "minmaj7", "m(maj7)": "minmaj7"}
# Quality -> major/minor class for the "majmin" measure (MIREX-style); others are left out of it.
MAJMIN = {"maj": "maj", "maj7": "maj", "dom7": "maj", "maj6": "maj", "aug": "maj", "aug7": "maj", "augmaj7": "maj",
          "min": "min", "min7": "min", "min6": "min", "minmaj7": "min"}
SEVENTHS = ("maj", "min", "dom7", "maj7", "min7")
OPEN = ("sus4", "sus2", "dom7sus4", "power")  # chords without a third
MEASURES = ("root", "majmin", "sevenths", "open_estimated", "open_in_score")
TIME_STEP = 0.1  # seconds between samples
ACCIDENTALS = {"♯": 1, "♭": -1, "𝄪": 2, "𝄫": -2}


def score_chord(symbol: str):
    """``(root pitch class, quality name)`` of a score chord symbol; ``(None, None)`` when it is not one."""
    match = re.fullmatch(r"\s*([A-G][#b]?)([^/\s]*)(?:/([A-G][#b]?))?\s*", symbol)
    tones = abc_score.chord_tones(symbol) if match else None
    if tones is None:
        return None, None
    return tones["root"], SCORE_QUALITY.get(match[2].replace("min", "m"))


def pitch_class(name: str) -> int:
    return (harmony.NATURAL[name[0]] + sum(ACCIDENTALS.get(ch, 0) for ch in name[1:])) % 12


def scored_songs(db_path: Path, ids) -> list:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute("select id, filename, parameters from generated_images "
                      "where parameters like '%ace_music_abc_text%' order by id").fetchall()
    seen, out = set(), []
    for image_id, filename, params in rows:
        text = (json.loads(params or "{}") or {}).get("ace_music_abc_text")
        if text and text not in seen and (not ids or image_id in ids):
            seen.add(text)
            out.append((image_id, filename, text))
    return out


def evaluate(path: Path, text: str) -> tuple:
    started = time.perf_counter()
    result = harmony.analyze_file(str(path))
    seconds = time.perf_counter() - started
    parsed = abc_score.parse(text)
    alignment = audio_report.score_alignment(audio_report.features(audio_report.load_mono(str(path))), parsed) or \
        {"offset_sec": 0.0, "tempo_scale": 1.0}
    truth = [(alignment["offset_sec"] + alignment["tempo_scale"] * c["time"],
              alignment["offset_sec"] + alignment["tempo_scale"] * c["end"], c["symbol"]) for c in parsed["chords"]]
    counts = {key: [0, 0] for key in MEASURES}
    # Every 0.1 s of the score's chords (not the estimate's beats, which would favour its own grid).
    for start, end, symbol in truth:
        root, quality = score_chord(symbol)
        if root is None:
            continue
        for middle in np.arange(start + TIME_STEP / 2, end, TIME_STEP):
            mine = next((c for c in result["chords"] if c["start"] <= middle < c["end"]), None)
            if mine is None or mine.get("quality") is None:
                continue
            tally(counts, mine, root, quality)
    return counts, result, seconds, alignment


def tally(counts: dict, mine: dict, root: int, quality) -> None:
    hit_root = pitch_class(mine["root"]) == root
    counts["root"][0] += hit_root
    counts["root"][1] += 1
    # Share of time read as a chord without a third, against the share the score writes as one.
    counts["open_estimated"][0] += mine["quality"] in OPEN
    counts["open_estimated"][1] += 1
    counts["open_in_score"][0] += quality in OPEN
    counts["open_in_score"][1] += 1
    if quality in MAJMIN:
        counts["majmin"][0] += hit_root and MAJMIN.get(mine["quality"]) == MAJMIN[quality]
        counts["majmin"][1] += 1
    if quality in SEVENTHS:
        counts["sevenths"][0] += hit_root and mine["quality"] == quality
        counts["sevenths"][1] += 1


def apply_settings(settings: list) -> None:
    """``NAME=VALUE`` sets a module constant of utils.harmony; ``prior.<quality>=VALUE`` a quality's prior."""
    for item in settings:
        name, _, raw = item.partition("=")
        value = ast.literal_eval(raw)
        if name.startswith("prior."):
            qualities = tuple(dataclasses.replace(q, prior=float(value)) if q.name == name[6:] else q
                              for q in harmony.QUALITIES)
            if qualities == harmony.QUALITIES:
                raise SystemExit(f"Unknown quality in {item}")
            harmony.QUALITIES = qualities
            harmony.QUALITY = {q.name: q for q in qualities}
        elif hasattr(harmony, name):
            setattr(harmony, name, value)
        else:
            raise SystemExit(f"utils.harmony has no {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, default=ROOT / "gallery.db")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--ids", type=int, nargs="*", default=None, help="gallery ids (default: every scored song)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a utils.harmony constant or prior.<quality> for this run")
    parser.add_argument("--min-fit", type=float, default=0.0,
                        help="leave out songs whose score aligns with a chord fit below this (a song that left its "
                             "score, or an alignment that failed)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    apply_settings(args.set)
    totals = {key: [0, 0] for key in MEASURES}
    for image_id, filename, text in scored_songs(args.db, set(args.ids or ())):
        counts, result, seconds, alignment = evaluate(args.outputs / filename, text)
        if (alignment.get("chord_fit") or 0.0) < args.min_fit:
            print(f"#{image_id} left out: chord fit {alignment.get('chord_fit')}")
            continue
        for key in totals:
            totals[key][0] += counts[key][0]
            totals[key][1] += counts[key][1]
        print(f"#{image_id} {seconds:5.1f}s tempo {result['tempo_bpm']} chord fit {alignment.get('chord_fit')} | "
              + " ".join(f"{k} {c[0] / max(c[1], 1):.3f} ({c[1]})" for k, c in counts.items()))
    print("ALL", " ".join(f"{k} {c[0] / max(c[1], 1):.3f} ({c[1]})" for k, c in totals.items()))


if __name__ == "__main__":
    main()
