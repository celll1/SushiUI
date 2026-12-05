"""Compare an integer upscale with visible structures in its native input."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


_NORMAL = np.linspace(-3.5, 3.5, 57)
_TANGENT = np.linspace(-1, 1, 5)


def _profiles(gray, edges, scale):
    x, y, nx, ny = edges.T[:, :, None, None]
    t, n = _TANGENT[None, :, None], _NORMAL[None, None, :]
    xx = (x + nx*n - ny*t + 0.5)*scale - 0.5
    yy = (y + ny*n + nx*t + 0.5)*scale - 0.5
    return map_coordinates(gray, [yy, xx], order=1, output=np.float32, mode="nearest")


def _crossings(profiles, level):
    # First rising crossing, linearly interpolated. A missing edge must remain visible in the report.
    lo, hi = profiles[..., :-1], profiles[..., 1:]
    hits = (lo <= level) & (hi > level)
    indices = np.argmax(hits, axis=-1)[..., None]
    a = np.take_along_axis(lo, indices, axis=-1)
    b = np.take_along_axis(hi, indices, axis=-1)
    fraction = (level-a)/np.maximum(b-a, 1e-6)
    values = _NORMAL[indices] + fraction*(_NORMAL[1]-_NORMAL[0])
    return np.where(hits.any(axis=-1), values[..., 0], np.nan)


@dataclass
class NativeProbes:
    size: tuple
    edges: np.ndarray
    profiles: np.ndarray
    flats: np.ndarray


def select_native_probes(source, spacing=24):
    """Freeze a grid of isolated step edges and flat patches using only the source."""
    if spacing < 8:
        raise ValueError("Grid spacing must be at least eight source pixels")
    gray = np.asarray(source.convert("L"))
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    edges, flats = [], []
    kernel = np.ones((7, 7), dtype=np.uint8)
    local_range = cv2.dilate(gray, kernel) - cv2.erode(gray, kernel)
    for y in range(6, h-6, spacing):
        for x in range(6, w-6, spacing):
            tile = mag[y:min(y+spacing,h-6), x:min(x+spacing,w-6)]
            dy, dx = np.unravel_index(tile.argmax(), tile.shape)
            yy, xx = y+dy, x+dx
            if mag[yy, xx] >= 80:
                edges.append((xx, yy, gx[yy,xx]/mag[yy,xx], gy[yy,xx]/mag[yy,xx]))
            if local_range[y,x] <= 4:
                flats.append((x,y))
    edges = np.asarray(edges, dtype=float).reshape(-1, 4)
    profiles = _profiles(gray, edges, 1)
    left, right = profiles[..., :6].mean(-1), profiles[..., -6:].mean(-1)
    contrast = right-left
    reverse = np.maximum(-np.diff(profiles), 0).sum(-1)
    centers = _crossings(profiles, ((left+right)/2)[...,None])
    valid = ((contrast >= 30) & (reverse <= contrast*0.15) & (np.abs(centers) <= 1)).all(axis=1)
    return NativeProbes(source.size, edges[valid], profiles[valid], np.asarray(flats, dtype=int).reshape(-1,2))


def _percentile(values, q):
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, q)) if len(finite) else None


def evaluate_native(source, output, probes):
    """Positions and widths use input pixels, luminance excursions use the 0–255 scale."""
    scale = output.width//source.width
    if probes.size != source.size or scale < 1 or output.size != (scale*source.width, scale*source.height):
        raise ValueError("Use the same native input and an aligned, isotropic integer scale")
    gray = np.asarray(output.convert("L"))
    a, b = probes.profiles, _profiles(gray, probes.edges, scale)
    left, right = a[..., :6].mean(-1, keepdims=True), a[..., -6:].mean(-1, keepdims=True)
    contrast = right-left
    def geometry(profiles):
        center = _crossings(profiles, left+0.5*contrast)
        width = _crossings(profiles, left+0.9*contrast) - _crossings(profiles, left+0.1*contrast)
        return center, np.where(width > 0, width, np.nan)
    ref_center, ref_width = geometry(a)
    center, width = geometry(b)
    delta = center-ref_center
    width_ratio = np.divide(width, ref_width)
    reversal = np.maximum(-np.diff(b), 0).sum(-1)/contrast[...,0]
    patches = []
    for x,y in probes.flats:
        tile = gray[(y-1)*scale:(y+2)*scale, (x-1)*scale:(x+2)*scale]
        low, high = np.percentile(tile, (5,95))
        patches.append(high-low)
    back = np.asarray(output.resize(source.size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.int16)
    mae = np.abs(back-np.asarray(source.convert("RGB"), dtype=np.int16)).mean()
    return dict(edge_count=len(a), flat_count=len(patches), missing_centers=int((~np.isfinite(center)).sum()),
                profiles=int(center.size), missing_widths=int((~np.isfinite(width_ratio)).sum()),
                shift_p90=_percentile(np.abs(delta), 90),
                width_ratio_p50=_percentile(width_ratio, 50),
                reverse_fraction_p90=_percentile(reversal,90),
                contour_d2_p90=_percentile(np.abs(np.diff(delta, n=2, axis=1)),90),
                flat_spread_p90=_percentile(np.asarray(patches),90),
                flat_above_8=float(np.mean(np.asarray(patches)>8)) if patches else None,
                roundtrip_rgb_mae=float(mae))
