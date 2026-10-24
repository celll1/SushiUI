"""Exact request-local reuse; architecture hooks own projection semantics."""
from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

_ACTIVE = ContextVar("fixed_condition_kv", default=None)


def tensor_identity(tensor, *, transport=False):
    if tensor is None:
        return None
    # Inference tensors have no mutation counter; unknown ownership must miss.
    version = tensor._version
    return (id(tensor), version, tuple(tensor.shape), tuple(tensor.stride()),
            str(tensor.dtype), None if transport else str(tensor.device))


def module_identity(modules, *, transport=False):
    result = []
    for root in modules:
        if root is None:
            continue
        for name, module in root.named_modules():
            if module._forward_hooks or module._forward_pre_hooks:
                raise ValueError("dynamic_forward_hooks")
            if getattr(module, "_base_execution_requests", None):
                raise ValueError("dynamic_adapter_base_execution")
            state = tuple((key, repr(getattr(module, key))) for key in
                ("scale", "strength", "multiplier", "_active", "_strengths", "_names",
                 "scaling", "active_adapters", "disable_adapters", "merged_adapters", "_disable_adapters")
                if hasattr(module, key))
            result.append((name, id(module), type(module), module.training,
                           id(module.__dict__.get("forward", type(module).forward)), state))
        for name, value in (*root.named_parameters(), *root.named_buffers()):
            result.append((name, tensor_identity(value, transport=transport)))
    return tuple(result)


def tensor_bytes(values):
    seen, total = set(), 0
    for value in values:
        storage = value.untyped_storage()
        key = (str(value.device), storage._cdata)
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


class CacheMetrics:
    def __init__(self):
        self.calls = Counter()
        self.retained_bytes = self.peak_bytes = 0

    def retained(self, size):
        self.retained_bytes = size
        self.peak_bytes = max(self.peak_bytes, size)

    def receipt(self):
        return dict(calls=dict(self.calls), retained_bytes=self.retained_bytes,
                    peak_bytes=self.peak_bytes)


class FixedKVCache:
    def __init__(self, max_bytes):
        self.training = False
        self.scope_owner = None
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.metrics = CacheMetrics()

    def get(self, owner, sources, modules, compute, tag, extra=()):
        stats = self.metrics
        if torch.is_grad_enabled() or owner.training:
            stats.calls["bypass:training_or_autograd"] += 1
            return compute()
        try:
            if any(module.training and (isinstance(module, torch.nn.modules.batchnorm._BatchNorm) or
                    isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p > 0)
                    for root in modules if root is not None for module in root.modules()):
                raise ValueError("stochastic_training_producer")
            identities = tuple(tensor_identity(t) for t in sources)
            key = (id(owner), tag, identities, module_identity(modules), extra,
                   torch.is_autocast_enabled(sources[0].device.type),
                   str(torch.get_autocast_dtype(sources[0].device.type)))
        except (RuntimeError, ValueError):
            stats.calls["bypass:untrackable_source_or_producer"] += 1
            return compute()
        entry = self.entries.get(key)
        if entry is not None:
            values, output_ids, refs, size = entry
            if tuple(tensor_identity(t) for t in values) == output_ids:
                self.entries.move_to_end(key)
                stats.calls["hit:" + tag] += 1
                return values
            self.entries.pop(key)
            stats.retained(stats.retained_bytes - size)
            stats.calls["invalidated:output_mutation"] += 1
        stats.calls["miss:" + tag] += 1
        values = compute()
        size = tensor_bytes((*values, *(t for t in sources if t is not None)))
        try:
            output_ids = tuple(tensor_identity(t) for t in values)
        except RuntimeError:
            stats.calls["bypass:untrackable_output"] += 1
            return values
        if size > self.max_bytes:
            stats.calls["bypass:budget"] += 1
            return values
        while self.entries and stats.retained_bytes + size > self.max_bytes:
            _, old = self.entries.popitem(last=False)
            stats.retained(stats.retained_bytes - old[3])
            stats.calls["eviction"] += 1
        # Strong references prevent object/address reuse from producing false hits.
        self.entries[key] = (values, output_ids, (owner, *sources, *modules), size)
        stats.retained(stats.retained_bytes + size)
        return values

    def clear(self):
        self.entries.clear()
        self.scope_owner = None
        self.metrics.retained(0)


def cached_condition(owner, sources, modules, compute, *, tag, extra=()):
    cache = _ACTIVE.get()
    if cache is None or torch.compiler.is_compiling():
        return compute()
    return cache.get(owner, sources, modules, compute, tag, extra)


def cross_kv_active():
    return _ACTIVE.get() is not None


def fixed_condition_cat(tensors, dim=0):
    cache = _ACTIVE.get()
    if cache is None or any(t.requires_grad for t in tensors) or torch.compiler.is_compiling():
        return torch.cat(tensors, dim=dim)
    # Sampling assembles CFG outside no_grad; only detached conditioning is eligible.
    with torch.no_grad():
        return cache.get(cache, tuple(tensors), (), lambda: (torch.cat(tensors, dim=dim),),
                         "condition_cat", extra=(dim,))[0]


def sd_cross_kv(attn, context, *, is_cross=True, training=False):
    def compute():
        source = attn.norm_encoder_hidden_states(context) if is_cross and attn.norm_cross else context
        return attn.to_k(source), attn.to_v(source)
    if not is_cross or training:
        return compute()
    return cached_condition(attn, (context,), (attn.to_k, attn.to_v,
        attn.norm_cross if isinstance(attn.norm_cross, torch.nn.Module) else None), compute, tag="sd_cross")


@contextmanager
def fixed_kv_scope(max_bytes):
    cache = FixedKVCache(max_bytes)
    token = _ACTIVE.set(cache)
    try:
        yield cache
    finally:
        cache.clear()
        _ACTIVE.reset(token)


def cross_kv_generation(function):
    @wraps(function)
    def wrapped(self, params, *args, **kwargs):
        from api.param_defaults import GENERATION_DEFAULTS as D
        requested = params.get("cross_attention_kv_cache", D["cross_attention_kv_cache"])
        budget = params.get("cross_attention_kv_cache_max_mb", D["cross_attention_kv_cache_max_mb"])
        if type(requested) is not bool or type(budget) is not int or not 1 <= budget <= 4096:
            raise ValueError("cross_attention_kv_cache requires a boolean and a 1..4096 MiB integer budget")
        if not requested:
            params.pop("cross_attention_kv_cache_actual", None)
            token = _ACTIVE.set(None)
            try:
                return function(self, params, *args, **kwargs)
            finally:
                _ACTIVE.reset(token)
        eligible = getattr(self, "is_anima_model", False) or getattr(self, "is_sdxl_model", False)
        eligible = eligible or getattr(self, "model_type", None) in ("sd15", "sdxl", "anima")
        # SD pipelines may expose only the loaded model_info discriminator.
        info = getattr(self, "current_model_info", None)
        eligible = eligible or isinstance(info, dict) and info.get("type") in ("sd15", "sdxl")
        params.pop("cross_attention_kv_cache_actual", None)
        reason = "compile_requested" if params.get("use_torch_compile") else None
        if not eligible:
            reason = "architecture_not_supported"
        if reason:
            params["cross_attention_kv_cache_actual"] = dict(requested=True, applied=False, reason=reason)
            token = _ACTIVE.set(None)
            try:
                return function(self, params, *args, **kwargs)
            finally:
                _ACTIVE.reset(token)
        parent = _ACTIVE.get()
        if parent is not None and parent.scope_owner is self and parent.max_bytes == budget * 2**20:
            return function(self, params, *args, **kwargs)
        with fixed_kv_scope(budget * 2**20) as cache:
            cache.scope_owner = self
            try:
                return function(self, params, *args, **kwargs)
            finally:
                cache.clear()
                receipt = cache.metrics.receipt()
                params["cross_attention_kv_cache_actual"] = dict(requested=True,
                    applied=any(k in receipt["calls"] for k in ("hit:sd_cross", "hit:anima_cross")),
                    conditioning_applied=any(k in receipt["calls"] for k in ("hit:condition_cat", "hit:anima_conditioner")),
                    budget_mb=budget, **receipt)
    return wrapped
