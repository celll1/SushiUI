"""Owned reference images and caption-stage nulls for Iris training."""
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from .runtime import IrisCancelled


def reference_capable(encoder):
    if not hasattr(encoder, "reference_model"):
        return False
    from .reference_encoder import IrisReferenceTextEncoder
    return isinstance(encoder, IrisReferenceTextEncoder)


def has_trainable_conditioner(encoder):
    modules = [encoder.decoder]
    if reference_capable(encoder):
        modules.append(encoder.vision)
    return any(parameter.requires_grad for module in modules for parameter in module.parameters())


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise IrisCancelled('Iris reference loading cancelled')


@contextmanager
def load_rows(encoder, prompts, reference_image_paths=None, cfg_null=None, *, cancelled=None):
    if not isinstance(prompts, (list, tuple)) or any(not isinstance(p, str) for p in prompts):
        raise ValueError('Iris training captions require an ordered string batch')
    captions = list(prompts)
    nulls = [False] * len(captions) if cfg_null is None else cfg_null
    if (not isinstance(nulls, (list, tuple)) or len(nulls) != len(captions) or
            any(type(value) is not bool for value in nulls)):
        raise ValueError('Iris CFG null rows must match the caption batch and contain booleans')
    paths = [None] * len(captions) if reference_image_paths is None else reference_image_paths
    if not isinstance(paths, (list, tuple)) or len(paths) != len(captions):
        raise ValueError('Iris reference path rows must match the caption batch')
    planned = []
    for index, (row, null) in enumerate(zip(paths, nulls)):
        if row is None:
            row = []
        if (not isinstance(row, (list, tuple)) or
                any(not isinstance(path, (str, Path)) or not str(path) for path in row)):
            raise ValueError('Iris reference paths require ordered nonempty paths per row')
        if null:
            captions[index] = ''
            row = []
        if row:
            if not reference_capable(encoder):
                raise ValueError('Iris reference conditioning requires its multimodal encoder')
            if len(row) > encoder.max_reference_tokens:
                raise ValueError('Iris reference row exceeds the image/token budget')
        planned.append(row)
    owned, rows = [], []
    try:
        for paths in planned:
            images = []
            for path in paths:
                _check_cancelled(cancelled)
                with Image.open(path) as source:
                    image = source.convert('RGB')
                    image.load()
                owned.append(image)
                images.append(image)
            rows.append(images)
        _check_cancelled(cancelled)
        yield captions, rows if any(rows) else None
    finally:
        for image in owned:
            image.close()
