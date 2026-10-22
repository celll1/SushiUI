"""Per-trajectory, branch-isolated Spectrum and native joint-residual FBCache."""
from contextvars import ContextVar
import math
import torch
from api.param_defaults import GENERATION_DEFAULTS as D
from core.inference.fbcache import FirstBlockCache
from core.inference.spectrum_forecaster import SpectrumForecaster

KEYS = tuple(key for key in D if key.startswith(('spectrum_', 'fbcache_')))

_ACTIVE = ContextVar('moss_inference_cache', default=None)

def normalize(values=None, depth=None):
    options = {key: (values or {}).get(key, D[key]) for key in KEYS}
    for prefix in ('spectrum', 'fbcache'):
        if type(options[prefix + '_enable']) is not bool:
            raise ValueError(f'MOSS {prefix}_enable must be boolean')
    if options['spectrum_enable']:
        for key, minimum in (('spectrum_m', 1), ('spectrum_warmup_steps', 0), ('spectrum_window_size', 1), ('spectrum_max_cache', 0), ('spectrum_cache_branch', 0)):
            value = options[key]
            if type(value) is not int or value < minimum:
                raise ValueError(f'MOSS {key} must be an integer >= {minimum}')
        for key in ('spectrum_w', 'spectrum_w_decay', 'spectrum_delta_cap', 'spectrum_lam', 'spectrum_flex_window', 'spectrum_tail'):
            value = options[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)):
                raise ValueError(f'MOSS {key} must be finite')
            if key != 'spectrum_w' and value < 0:
                raise ValueError(f'MOSS {key} must be nonnegative')
            if key in ('spectrum_flex_window', 'spectrum_tail') and value > 1:
                raise ValueError(f'MOSS {key} must be in [0,1]')
        if options['spectrum_feature_mode'] not in ('output', 'block'):
            raise ValueError('MOSS Spectrum mode must be output or block')
        if depth is not None and options['spectrum_feature_mode'] == 'block' and (options['spectrum_cache_branch'] >= depth):
            raise ValueError('MOSS Spectrum joint prefix endpoint exceeds model depth')
    if options['fbcache_enable']:
        for key in ('fbcache_warmup_steps', 'fbcache_cache_branch'):
            if type(options[key]) is not int or options[key] < 0:
                raise ValueError(f'MOSS {key} must be a nonnegative integer')
        value = options['fbcache_threshold']
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)) or (value < 0):
            raise ValueError('MOSS FBCache threshold must be finite and nonnegative')
        if depth is not None and options['fbcache_cache_branch'] >= depth:
            raise ValueError('MOSS FBCache indicator block exceeds model depth')
    return options

class _ReuseJoint(Exception):
    pass

class TrajectoryCache:

    def __init__(self, model, steps, options):
        self.model = model
        self.steps = steps
        self.options = options
        self.banks = {}
        self.index = 0
        self.coordinate = 0.0
        self.role = None
        self.revision = None
        self.invalidations = 0
        self.fallbacks = 0
        self.output_hits = 0
        self.joint_hits = 0
        self.block_forecasts = 0
        self.block_anchors = 0
        spectrum = options['spectrum_enable']
        self.mode = 'off'
        self.reason = None
        if steps == 0:
            self.reason = 'no_denoising'
        elif spectrum:
            if steps < options['spectrum_warmup_steps'] + 3:
                self.reason = 'too_few_steps'
            else:
                self.mode = 'spectrum_' + options['spectrum_feature_mode']
        elif options['fbcache_enable']:
            if options['fbcache_threshold'] > 0:
                self.mode = 'fbcache'
            else:
                self.reason = 'zero_threshold'
        refiner = getattr(model, 'latent_detail_refiner', None)
        if self.mode != 'off' and refiner is not None and (refiner.training or torch.is_grad_enabled()):
            raise ValueError('MOSS local refiner inference caches require eval and no-grad execution')
        if self.mode != 'off' and model.training:
            raise ValueError('MOSS inference caches require model.eval()')

    def step(self, index, revision):
        if self.mode == 'off':
            self.index = index
            return
        if index and revision != self.revision:
            self.banks.clear()
            self.invalidations += 1
        self.index = index
        self.revision = revision

    def restart(self):
        if self.mode=='off':return False
        self.banks.clear()
        self.invalidations+=1
        return True

    def forecaster(self):
        p = self.options
        return SpectrumForecaster(
            self.steps, num_basis=p['spectrum_m'], lam=p['spectrum_lam'],
            w=p['spectrum_w'], w_decay=p['spectrum_w_decay'],
            warmup_steps=p['spectrum_warmup_steps'], window_size=p['spectrum_window_size'],
            flex_window=p['spectrum_flex_window'], tail_fraction=p['spectrum_tail'],
            max_cache=p['spectrum_max_cache'] or (6 if self.mode == 'spectrum_block' else 5),
            delta_cap=p['spectrum_delta_cap'],
        )

    def bank(self, key, factory):
        if key not in self.banks:
            self.banks[key] = factory()
        return self.banks[key]

    def record(self, fc, value):
        with torch.autocast(device_type=value.device.type, enabled=False):
            fc.record(self.index, value.detach().clone(), coordinate=self.coordinate)

    def forecast(self, fc):
        with torch.autocast(device_type=fc._device.type, enabled=False):
            return fc.forecast(self.index, coordinate=self.coordinate)

    def predict(self, role, sigma, forward):
        if self.mode == 'off':
            return (forward(), True)
        self.role = role
        self.coordinate = 1 - float(sigma)
        if self.mode == 'spectrum_output':
            key = ('output', role)
            fc = self.bank(key, self.forecaster)
            if not fc.is_anchor(self.index) and fc.stats()['anchors'] >= max(1, self.options['spectrum_warmup_steps']):
                try:
                    value = self.forecast(fc)
                    if torch.isfinite(value).all():
                        self.output_hits += 1
                        return (value, False)
                except (RuntimeError, ValueError) as error:
                    if isinstance(error, torch.OutOfMemoryError):
                        raise
                self.banks.pop(key, None)
                fc = self.bank(key, self.forecaster)
                self.fallbacks += 1
            value = forward()
            self.record(fc, value)
            return (value, True)
        token = _ACTIVE.set(self)
        try:
            return (forward(), True)
        finally:
            _ACTIVE.reset(token)

    def joint(self, image_index, value, prefix, execute):
        base = (self.role, image_index, tuple(value.shape), str(value.dtype), str(value.device))
        if self.mode == 'fbcache':
            key = ('joint', base)
            bank = self.bank(key, lambda: FirstBlockCache(self.options['fbcache_threshold'], self.options['fbcache_warmup_steps']))
            seen = False

            # A preservation replay must not replace the first indicator.
            def hook(_module, args, output):
                nonlocal seen
                if seen:
                    return
                seen = True
                count = output.shape[1] - prefix
                if count <= 0:
                    return
                indicator = output[:, :count].detach().float() - args[0][:, :count].detach().float()
                if bank.use_cache(indicator, self.index, guard_indicator=indicator):
                    raise _ReuseJoint()
            handle = self.model.layers[self.options['fbcache_cache_branch']].register_forward_hook(hook)
            try:
                try:
                    result = execute()
                except _ReuseJoint:
                    self.joint_hits += 1
                    return value + bank.get()
                if seen:
                    bank.store((result - value).detach().clone())
                return result
            finally:
                handle.remove()
        if self.mode == 'spectrum_block':
            originals = []
            counts = {}
            try:
                for index, layer in enumerate(self.model.layers[:self.options['spectrum_cache_branch'] + 1]):
                    existed = 'forward' in layer.__dict__
                    raw = layer.__dict__.get('forward')
                    original = layer.forward
                    originals.append((layer, existed, raw))

                    def wrapper(*args, _index=index, _original=original, **kwargs):
                        # Native, coarse and preservation calls have separate trajectories.
                        ordinal = counts.get(_index, 0)
                        counts[_index] = ordinal + 1
                        key = ('block', base, _index, ordinal, tuple(args[0].shape))
                        fc = self.bank(key, self.forecaster)
                        if not fc.is_anchor(self.index) and fc.stats()['anchors'] >= max(1, self.options['spectrum_warmup_steps']):
                            try:
                                out = self.forecast(fc)
                                if torch.isfinite(out).all():
                                    self.block_forecasts += 1
                                    return out
                            except (RuntimeError, ValueError) as error:
                                if isinstance(error, torch.OutOfMemoryError):
                                    raise
                            self.banks.pop(key, None)
                            fc = self.bank(key, self.forecaster)
                            self.fallbacks += 1
                        out = _original(*args, **kwargs)
                        self.record(fc, out)
                        self.block_anchors += 1
                        return out
                    layer.forward = wrapper
                return execute()
            finally:
                for layer, existed, raw in reversed(originals):
                    if existed:
                        layer.forward = raw
                    else:
                        delattr(layer, 'forward')
        return execute()

    def report(self):
        return dict(
            requested=self.options, effective_mode=self.mode, disabled_reason=self.reason,
            spectrum_precedes_fbcache=bool(self.options['spectrum_enable'] and self.options['fbcache_enable']),
            coordinate='1-native_flow_sigma', output_forecasts=self.output_hits,
            joint_cache_hits=self.joint_hits, block_forecasts=self.block_forecasts,
            block_anchors=self.block_anchors, invalidations=self.invalidations,
            forecast_fallbacks=self.fallbacks, entries_before_cleanup=len(self.banks),
            local_refiner_policy=(None if getattr(self.model, 'latent_detail_refiner', None) is None else
                'whole_refined_prediction_forecast' if self.mode == 'spectrum_output' else
                'fresh_from_reused_joint_features' if self.mode != 'off' else 'fresh'),
        )

    def close(self, receipt):
        if receipt is not None:
            receipt['acceleration'] = self.report()
        self.banks.clear()

def joint(model, image_index, value, prefix, execute):
    cache = _ACTIVE.get()
    return execute() if cache is None or cache.model is not model else cache.joint(image_index, value, prefix, execute)
