"""MOSS image-first REPA capture and strict training-only projector sidecars."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import torch
from api.param_defaults import TRAINING_DEFAULTS as D

_ACTIVE = ContextVar('moss_repa_capture', default=None)
_METADATA = 'moss.repa.recipe'


def validate(config):
    if not config.get('repa_enable', D['repa_enable']):
        return
    if config.get('repa_target_source', D['repa_target_source']) != 'pixel':
        raise ValueError('MOSS REPA requires pixel targets; existing latent stems are bound to the SDXL codec')
    if config.get('repa_encoder_source', D['repa_encoder_source']) not in ('tagger', 'siglip2'):
        raise ValueError('MOSS REPA encoder source must be tagger or siglip2')
    for key, minimum in (('repa_align_depth', -1), ('repa_encoder_resolution', 0), ('repa_profile_steps', 0)):
        value = config.get(key, D[key])
        if type(value) is not int or value < minimum:
            raise ValueError(f'MOSS {key} must be an integer >= {minimum}')
    import math
    for key in ('repa_weight', 'repa_proj_lr_factor'):
        value = config.get(key, D[key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'MOSS {key} must be finite and nonnegative')


class Capture:
    def __init__(self, model, batch):
        self.model = model
        self.batch = batch
        self.depth = getattr(model, '_repa_tap_depth', None)
        self.items = {}
        self.grid = None

    def record(self, sample, depth, hidden, height, width):
        # First physical invocation is the live coarse path, before teacher/skip replay.
        if depth != self.depth or sample in self.items:
            return
        if self.grid is not None and self.grid != (height, width):
            raise ValueError('MOSS REPA batch has inconsistent tapped grids')
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] < height * width:
            raise ValueError('MOSS REPA expects one image-first joint stream per item')
        self.grid = (height, width)
        self.items[sample] = hidden[:, :height * width]

    def finish(self):
        if set(self.items) != set(range(self.batch)):
            raise RuntimeError(f'MOSS REPA tap depth {self.depth} did not capture every training item')
        self.model._repa_tap_out = torch.cat([self.items[index] for index in range(self.batch)])


@contextmanager
def capture(model, batch, enabled):
    if not enabled:
        yield None
        return
    model = getattr(model, 'module', model)
    state = Capture(model, batch)
    model._repa_tap_out = None
    token = _ACTIVE.set(state)
    try:
        yield state
        state.finish()
    finally:
        _ACTIVE.reset(token)
        state.items.clear()


@contextmanager
def suspended():
    token=_ACTIVE.set(None)
    try:yield
    finally:_ACTIVE.reset(token)


def record(model, sample, depth, hidden, height, width):
    state = _ACTIVE.get()
    if state is not None and state.model is model:
        state.record(sample, depth, hidden, height, width)



def current_capture(model):
    state=_ACTIVE.get()
    return state if state is not None and state.model is model else None


def accept_partition_capture(model,features,height,width):
    state=current_capture(model)
    if state is None or state.items or features.shape[:2]!=(state.batch,height*width):
        raise ValueError('MOSS partition REPA capture disagrees with its outer scope')
    state.grid=(height,width)
    state.items={index:features[index:index+1] for index in range(state.batch)}


def teacher_config(encoder):
    config=getattr(encoder,'config',None) or {}
    config=config.to_dict() if hasattr(config,'to_dict') else config if isinstance(config,dict) else vars(config)
    ignored={'transformers_version','architectures','torch_dtype','dtype','id2label','label2id','finetuning_task'}
    def clean(value):
        if isinstance(value,dict):return {str(key):clean(item) for key,item in value.items() if not str(key).startswith('_') and str(key) not in ignored}
        if isinstance(value,(tuple,list)):return [clean(item) for item in value]
        return str(value) if isinstance(value,torch.dtype) else value
    return dict(type=type(encoder).__name__,config=clean(config))


def metadata(trainer, checkpoint_path):
    from core.training.repa_latent_stem import teacher_content_identity
    identity = getattr(trainer, '_moss_repa_teacher_identity', None)
    if identity is None:
        identity = teacher_content_identity(trainer.repa_encoder)
        trainer._moss_repa_teacher_identity = identity
    model = getattr(trainer.transformer, 'module', trainer.transformer)
    from .residual_unet import native_config
    value = dict(format='moss-repa-v1', teacher=identity, teacher_config=teacher_config(trainer.repa_encoder), size=trainer.repa_size,
        depth=trainer.repa_align_depth, weight=trainer.repa_weight,
        lr_factor=trainer.repa_proj_lr_factor, model=native_config(model),
        topology=getattr(model, '_residual_unet_spec', None), target_source='pixel',
        checkpoint_entry=Path(checkpoint_path).name)
    return {_METADATA: json.dumps(value, sort_keys=True)}


def restore(trainer, checkpoint_path):
    from core.training.repa import repa_sidecar_path, repa_enabled
    from safetensors import safe_open
    from safetensors.torch import load_file
    path = Path(repa_sidecar_path(str(checkpoint_path)))
    enabled = repa_enabled(trainer)
    if not path.is_file():
        if enabled:
            raise ValueError('MOSS REPA continuation requires its projector sidecar')
        return
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        saved = handle.metadata() or {}
    if not enabled:
        if _METADATA in saved:
            raise ValueError('MOSS REPA continuation cannot disable its trained projector')
        return
    expected=metadata(trainer,checkpoint_path)[_METADATA]
    if saved.get(_METADATA)!=expected:
        from .structure_transition import source_view
        source=source_view(trainer)
        if source is None or saved.get(_METADATA)!=metadata(source,checkpoint_path)[_METADATA]:
            raise ValueError('MOSS REPA continuation teacher/tap/recipe/entry differs from its sidecar')
    values = load_file(str(path))
    expected = trainer.repa_projector.state_dict()
    if values.keys() != expected.keys() or any(values[key].shape != expected[key].shape or values[key].dtype != torch.float32 or not torch.isfinite(values[key]).all() for key in expected):
        raise ValueError('MOSS REPA projector sidecar has invalid tensors')
    trainer.repa_projector.load_state_dict(values, strict=True)
