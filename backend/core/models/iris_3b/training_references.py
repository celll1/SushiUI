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


@contextmanager
def route_decoder_gradients(trainer, active):
    encoder = trainer.iris_3b_encoder
    if not active:
        yield
        return
    parameters = [(p, p.requires_grad) for p in encoder.decoder.parameters()]
    checkpoints = [(m, m.gradient_checkpointing) for m in encoder.decoder.modules()
                   if hasattr(m, 'gradient_checkpointing')]
    try:
        encoder.decoder.requires_grad_(False)
        # Recompute after ownership restoration would re-enable decoder gradients.
        for module, _ in checkpoints:
            module.gradient_checkpointing = False
        yield
    finally:
        for parameter, flag in parameters:
            parameter.requires_grad_(flag)
        for module, flag in checkpoints:
            module.gradient_checkpointing = flag


def routing_enabled(trainer):
    from api.param_defaults import TRAINING_DEFAULTS
    value = getattr(trainer, '_iris_gradient_routing_ve',
                    trainer.config.get('gradient_routing_ve', TRAINING_DEFAULTS['gradient_routing_ve']))
    if type(value) is not bool:
        raise ValueError('Iris gradient_routing_ve requires a boolean')
    return value


def validate_routed_gradient_path(trainer, states):
    if states.requires_grad:
        return
    modules = [trainer.transformer, getattr(trainer, 'controlnet', None)]
    if any(module is not None and any(p.requires_grad for p in module.parameters()) for module in modules):
        return
    raise ValueError('Iris routed reference batches require trainable Vision, RGB model or Control; '
                     'decoder-only training has no remaining gradient path')


def batch_routing_enabled(trainer, batch, cfg_null):
    return routing_enabled(trainer) and any(
        item.get('reference_images') and not (cfg_null is not None and bool(cfg_null[index]))
        for index, (item, _) in enumerate(batch))
