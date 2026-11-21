"""Opt-in CNN and DiT math fusion, independent of the training objective."""
from functools import wraps
from api.param_defaults import TRAINING_DEFAULTS


def validate(config, *, arch=None, full=None):
    enabled = config.get('anima_fuse_pointwise', TRAINING_DEFAULTS['anima_fuse_pointwise'])
    if type(enabled) is not bool:
        raise ValueError('anima_fuse_pointwise must be boolean')
    mode = config.get('anima_fusion_mode', TRAINING_DEFAULTS['anima_fusion_mode'])
    if mode not in ('native_norm', 'fused_norm'):
        raise ValueError('anima_fusion_mode must be native_norm or fused_norm')
    if not enabled:
        return False
    if arch is not None and arch != 'anima' or full is False:
        raise ValueError('Pointwise fusion requires Anima Full FT')
    if config.get('torch_compile', TRAINING_DEFAULTS['torch_compile']) not in ('off', None, False):
        raise ValueError('Pointwise fusion requires whole-model torch_compile=off')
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
        from torch._dynamo.utils import counters
        from .training_pointwise import fusion_scope as dit_scope, _compiled
        record = getattr(trainer, '_anima_pointwise_record', None)
        if record is None:
            record = trainer._anima_pointwise_record = dict(calls=0)
        before = record['calls']
        before_dit = record.get('dit_calls', 0)
        before_backward = record.get('dit_backward_calls', 0)
        before_graphs = counters['stats']['unique_graphs']
        failed = {scope: set(record.get(scope + '_failed', {})) for scope in ('rewiring', 'dit')}
        try:
            with fusion_scope(record), dit_scope(record, mode=config.get(
                    'anima_fusion_mode', TRAINING_DEFAULTS['anima_fusion_mode'])):
                return function(trainer, *args, **kwargs)
        finally:
            disabled = 0
            for scope in failed:
                failures = record.get(scope + '_failed', {})
                disabled += len(failures)
                for kind in failures.keys() - failed[scope]:
                    print(f'{trainer.log_prefix} {scope} fusion {kind} disabled; eager fallback: {failures[kind]}')
            emit = getattr(trainer, 'log_extra_metric', None)
            if callable(emit):
                emit('anima_fusion_calls', float(record['calls'] - before))
                emit('anima_fusion_dit_calls', float(record.get('dit_calls', 0) - before_dit))
                emit('anima_fusion_dit_backward_calls', float(record.get('dit_backward_calls', 0) - before_backward))
                emit('anima_fusion_disabled_kernels', float(disabled))
                emit('anima_fusion_signatures', float(_compiled.cache_info().currsize))
                emit('anima_fusion_graphs_compiled', float(counters['stats']['unique_graphs'] - before_graphs))
    return run
