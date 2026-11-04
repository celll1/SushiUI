"""Opt-in CNN math fusion, independent of the experimental training objective."""
from functools import wraps
from api.param_defaults import TRAINING_DEFAULTS


def validate(config, *, arch=None, full=None):
    enabled = config.get('anima_fuse_pointwise', TRAINING_DEFAULTS['anima_fuse_pointwise'])
    if type(enabled) is not bool:
        raise ValueError('anima_fuse_pointwise must be boolean')
    if not enabled:
        return False
    if arch is not None and arch != 'anima' or full is False:
        raise ValueError('CNN pointwise fusion requires Anima Full FT')
    if config.get('torch_compile', TRAINING_DEFAULTS['torch_compile']) not in ('off', None, False):
        raise ValueError('CNN pointwise fusion requires whole-model torch_compile=off')
    return True


def pointwise_batch(function):
    @wraps(function)
    def run(trainer, *args, **kwargs):
        config = getattr(trainer, 'config', {})
        if config.get('anima_fuse_pointwise', TRAINING_DEFAULTS['anima_fuse_pointwise']) is False:
            return function(trainer, *args, **kwargs)
        validate(config, arch='anima' if getattr(trainer, 'is_anima', False) else 'other',
                 full=getattr(trainer, 'trains_base_weights', None))
        from core.rewiring.pointwise import fusion_scope
        record = getattr(trainer, '_anima_pointwise_record', None)
        if record is None:
            record = trainer._anima_pointwise_record = dict(calls=0)
        before = record['calls']
        failed = set(record.get('rewiring_failed', {}))
        try:
            with fusion_scope(record):
                return function(trainer, *args, **kwargs)
        finally:
            failures = record.get('rewiring_failed', {})
            for kind in failures.keys() - failed:
                print(f'{trainer.log_prefix} CNN fusion {kind} disabled; eager fallback: {failures[kind]}')
            emit = getattr(trainer, 'log_extra_metric', None)
            if callable(emit):
                emit('anima_fusion_calls', float(record['calls'] - before))
                emit('anima_fusion_disabled_kernels', float(len(failures)))
    return run
