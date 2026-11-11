"""Animated GIF and WebP frame timing for dataset media."""
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from PIL import Image


ANIMATED_IMAGE_EXTS = frozenset({".gif", ".webp"})


def is_animated_image(path):
    suffix = Path(path).suffix.lower()
    if suffix not in ANIMATED_IMAGE_EXTS:
        return False
    try:
        if suffix == ".webp":
            # VP8X flags distinguish animated WebP without decoding static dataset images.
            with open(path, "rb") as source:
                header = source.read(21)
            if (len(header) != 21 or header[:4] != b"RIFF" or header[8:16] != b"WEBPVP8X"
                    or not header[20] & 2):
                return False
        with Image.open(path) as image:
            return bool(getattr(image, "is_animated", False))
    except (OSError, ValueError):
        return False


@lru_cache(maxsize=128)
def _read_timing(path, _mtime_ns, _size):
    with Image.open(path) as image:
        ends = []
        current = 0
        for index in range(image.n_frames):
            image.seek(index)
            image.load()
            current += image.info.get("duration") or 100
            ends.append(current)
        return tuple(ends), image.size, image.format.lower()


def animation_timing(path):
    path = Path(path)
    stat = path.stat()
    return _read_timing(str(path), stat.st_mtime_ns, stat.st_size)


def frame_rgb(image):
    frame = image.convert("RGBA")
    background = Image.new("RGBA", frame.size, (128, 128, 128, 255))
    return Image.alpha_composite(background, frame).convert("RGB")


class AnimatedImageCapture:
    """The frame-count, seek, and read ports used by the clip loader."""

    def __init__(self, path, cv2):
        self.path = path
        self.cv2 = cv2
        self.image = Image.open(path)
        self.next_index = 0

    def get(self, property_id):
        if property_id == self.cv2.CAP_PROP_FRAME_COUNT:
            return self.image.n_frames
        if property_id == self.cv2.CAP_PROP_FPS:
            ends, _, _ = animation_timing(self.path)
            return len(ends) * 1000 / ends[-1]
        return 0

    def set(self, property_id, value):
        if property_id != self.cv2.CAP_PROP_POS_FRAMES:
            return False
        self.next_index = int(value)
        return True

    def timestamp_indices(self, clip_length, start_frame, stride, fps, start_time):
        ends, _, _ = animation_timing(self.path)
        if start_time is None:
            index = min(start_frame, len(ends) - 1)
            start_ms = ends[index - 1] if index else 0
        else:
            start_ms = start_time * 1000
        # Keep a nominal boundary on its next frame despite float rounding.
        return [min(bisect_right(ends, start_ms + i * stride * 1000 / fps + 1e-7), len(ends) - 1)
                for i in range(clip_length)]

    def read(self):
        import numpy as np

        if not 0 <= self.next_index < self.image.n_frames:
            return False, None
        self.image.seek(self.next_index)
        self.next_index += 1
        return True, np.asarray(frame_rgb(self.image))[:, :, ::-1].copy()

    def release(self):
        self.image.close()
