"""Measure fine structures in aligned reconstructions and native-input upscales."""
import unicodedata

import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


def transcription(expected, observed):
    """Normalized edit count; keep diacritics, long vowels and punctuation significant."""
    def normalize(value):
        return "".join(unicodedata.normalize("NFKC", value).split())
    expected, observed = normalize(expected), normalize(observed)
    if not expected:
        raise ValueError("A nonempty transcription is required")
    row = list(range(len(observed) + 1))
    for i, a in enumerate(expected, 1):
        following = [i]
        for j, b in enumerate(observed, 1):
            following.append(min(following[-1]+1, row[j]+1, row[j-1]+(a != b)))
        row = following
    return {"exact": expected == observed, "edits": row[-1], "cer": row[-1]/len(expected)}


def _gray(image):
    return np.asarray(image.convert("L"), dtype=np.uint8)


def _check_box(box, size):
    left, top, right, bottom = box
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise ValueError("Annotation box falls outside the source")


def _ink_thresholds(ref):
    dark, light = np.percentile(ref, (5, 90))
    if light - dark < 20:
        raise ValueError("Reference ink does not separate from background")
    return light - np.array([0.4, 0.5, 0.6]) * (light-dark)


def _boundary(mask):
    filled = mask.astype(np.uint8)
    return (filled - cv2.erode(filled, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                               borderValue=0)).astype(bool)


def _boundary_f1(a, b, tolerance):
    a, b = _boundary(a), _boundary(b)
    if not a.any():
        raise ValueError("Glyph reference must contain ink")
    if not b.any():
        return 0.0
    da = ndimage.distance_transform_edt(~a)
    db = ndimage.distance_transform_edt(~b)
    precision, recall = (da[b] <= tolerance).mean(), (db[a] <= tolerance).mean()
    return float(2*precision*recall/(precision+recall)) if precision+recall else 0.0


def glyph_boundaries(reference, output, boxes, tolerance=1.5):
    """Boxes are non-overlapping HR glyph crops. Each glyph has the same vote."""
    if reference.size != output.size or not boxes:
        raise ValueError("Aligned crops and at least one annotated glyph are required")
    levels = _ink_thresholds(_gray(reference))
    scores = []
    for box in boxes:
        _check_box(box, reference.size)
        a, b = _gray(reference.crop(box)), _gray(output.crop(box))
        scores.append(float(np.mean([_boundary_f1(a < level, b < level, tolerance) for level in levels])))
    return {"per_glyph": scores, "mean": float(np.mean(scores)), "worst": min(scores)}


def enclosed_counter(reference, output, box, center, tolerance=1.5):
    """Does the annotated light hole remain enclosed at the reference location?"""
    if reference.size != output.size:
        raise ValueError("Counter check requires aligned crops")
    _check_box(box, reference.size)
    if not (box[0] <= center[0] < box[2] and box[1] <= center[1] < box[3]):
        raise ValueError("Counter center falls outside its box")
    def present(gray, level):
        ink = gray < level
        holes = ndimage.binary_fill_holes(ink) & ~ink
        yy, xx = np.nonzero(holes)
        return bool(np.any((xx+box[0]-center[0])**2 + (yy+box[1]-center[1])**2 <= tolerance**2))
    levels = _ink_thresholds(_gray(reference))
    a, b = _gray(reference.crop(box)), _gray(output.crop(box))
    valid = [level for level in levels if present(a, level)]
    if len(valid) < 2:
        raise ValueError("Reference counter is unstable across ink thresholds")
    return {"levels_observed": sum(present(b, level) for level in valid), "levels_tested": len(valid)}


def separated_boundaries(reference, output, segments, count=2, tolerance=1.5):
    """On each annotated cross-section, count dark ridges separated by a light gap."""
    if reference.size != output.size:
        raise ValueError("Cross-sections require aligned crops")
    a, b = _gray(reference).astype(float), _gray(output).astype(float)
    passed = 0
    for start, end in segments:
        for x, y in (start, end):
            if not (0 <= x <= reference.width-1 and 0 <= y <= reference.height-1):
                raise ValueError("Profile endpoint falls outside the annotation")
        length = np.linalg.norm(np.subtract(end, start))
        if length < 3:
            raise ValueError("Cross-section too short")
        xx, yy = np.linspace(start, end, round(length*4)+1).T
        coords = np.stack((yy, xx))
        ref = ndimage.map_coordinates(a, coords, order=1, mode="nearest")
        candidate = ndimage.map_coordinates(b, coords, order=1, mode="nearest")
        threshold = 0.30 * np.ptp(ref)
        if threshold < 8:
            raise ValueError("Reference section has insufficient contrast")
        target = find_peaks(-ref, prominence=threshold, distance=6)[0]
        if len(target) != count:
            raise ValueError("Reference ridges disagree with annotation")
        observed = find_peaks(-candidate, prominence=threshold, distance=6)[0]
        spacing = length/(len(xx)-1)
        passed += int(len(observed) == count and np.all(np.abs(target-observed)*spacing <= tolerance))
    if not segments:
        raise ValueError("No cross-sections")
    return {"passed": passed, "tested": len(segments)}


_DISTANCES = np.arange(-8, 8.25, 0.25)
_ANGLES = np.arange(4)*np.pi/4


def _line_samples(gray, paths, scale):
    x, y, nx, ny = paths.T[:, :, None]
    xx = (x + nx*_DISTANCES + 0.5)*scale - 0.5
    yy = (y + ny*_DISTANCES + 0.5)*scale - 0.5
    return ndimage.map_coordinates(gray, (yy, xx), order=1, output=np.float32, mode="nearest")


def select_repeated_lines(reference, spacing=24):
    """Select one cross-section per grid cell from four angles and both ink polarities."""
    if spacing < 1:
        raise ValueError("Grid spacing must be positive")
    gray = _gray(reference)
    paths = [(x, y, np.cos(angle), np.sin(angle))
             for y in range(9, gray.shape[0]-9, spacing)
             for x in range(9, gray.shape[1]-9, spacing) for angle in _ANGLES]
    paths = np.asarray(paths, dtype=float).reshape(-1, 4)
    samples = _line_samples(gray, paths, 1)
    selected, targets = [], []
    for start in range(0, len(paths), len(_ANGLES)):
        best = 0.0
        choice = None
        for i in range(start, start+len(_ANGLES)):
            profile = samples[i]
            prominence = max(18, 0.25*float(np.ptp(profile)))
            for sign in (-1, 1):
                peaks, info = find_peaks(sign*profile, prominence=prominence, distance=6)
                if len(peaks) < 2:
                    continue
                score = float(info["prominences"].sum())
                if score > best:
                    choice = (paths[i], (sign, prominence, peaks))
                    best = score
        if choice is not None:
            path, target = choice
            selected.append(path)
            targets.append(target)
    return reference.size, np.asarray(selected, dtype=float).reshape(-1,4), targets


def score_repeated_lines(probes, output, tolerance):
    """Match visible ridges in order. Report missing and additional ridges separately."""
    size, paths, targets = probes
    scale, remainder = divmod(output.width, size[0])
    if scale < 1 or remainder or size[1]*scale != output.height or tolerance < 0:
        raise ValueError("Expected an aligned integer upscale and nonnegative source-pixel tolerance")
    samples = _line_samples(_gray(output), paths, scale)
    matched = expected = observed = 0
    for profile, (sign, prominence, peaks) in zip(samples, targets):
        found = find_peaks(sign*profile, prominence=prominence, distance=6)[0]
        expected += len(peaks)
        observed += len(found)
        i = j = 0
        while i < len(peaks) and j < len(found):
            delta = _DISTANCES[found[j]] - _DISTANCES[peaks[i]]
            if delta < -tolerance:
                j += 1
            elif delta > tolerance:
                i += 1
            else:
                matched += 1
                i += 1
                j += 1
    return {"sections": len(paths), "matched": matched, "expected": expected, "observed": observed,
            "recall": matched/expected if expected else None,
            "precision": matched/observed if observed else None}


def main():
    import argparse
    import json
    from pathlib import Path

    from PIL import Image, ImageOps
    from sr_native_metrics import evaluate_native, select_native_probes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("paired", "native"))
    parser.add_argument("source", type=Path, help="HR teacher in paired mode, original input in native mode")
    parser.add_argument("output", type=Path, help="Aligned full-frame upscale")
    parser.add_argument("--annotations", type=Path, help="Optional paired-region annotations in source pixels")
    args = parser.parse_args()
    with Image.open(args.source) as image:
        source = ImageOps.exif_transpose(image).convert("RGB")
    with Image.open(args.output) as image:
        candidate = ImageOps.exif_transpose(image).convert("RGB")
    result = {}
    if args.mode == "paired":
        if source.size != candidate.size:
            parser.error("Paired images must have equal dimensions")
        if args.annotations:
            for roi in json.loads(args.annotations.read_text(encoding="utf-8")):
                name = roi["name"]
                if name in result:
                    parser.error(f"Duplicate region name: {name}")
                _check_box(roi["box"], source.size)
                ref = source.crop(roi["box"])
                out = candidate.crop(roi["box"])
                region = {}
                if "glyphs" in roi:
                    region["glyphs"] = glyph_boundaries(ref, out, roi["glyphs"])
                if "counter" in roi:
                    region["counter"] = enclosed_counter(ref, out, **roi["counter"])
                if "segments" in roi:
                    region["ridges"] = separated_boundaries(ref, out, roi["segments"], roi.get("count", 2))
                if not region:
                    parser.error(f"No measurements specified for {name}")
                result[name] = region
    else:
        if args.annotations:
            parser.error("Annotations require paired mode")
        result = evaluate_native(source, candidate, select_native_probes(source))
    probes = select_repeated_lines(source)
    repeated = score_repeated_lines(probes, candidate, tolerance=1.5 if args.mode == "paired" else 0.75)
    print(json.dumps({"mode": args.mode, "repeated_lines": repeated, "measurements": result}, indent=2))


if __name__ == "__main__":
    main()
