"""Request-local approximation for explicitly declared noncausal image sites."""
from __future__ import annotations

import inspect
import json
import math
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

_ACTIVE = ContextVar("sparse_attention", default=None)


def parse_options(value):
    from api.param_defaults import SPARSE_ATTENTION_DEFAULTS
    if value is None or isinstance(value, str) and not value.strip():
        value = {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError) as exc:
            raise ValueError("sparse_attention must be a JSON object") from exc
    if not isinstance(value, dict) or set(value) - SPARSE_ATTENTION_DEFAULTS.keys():
        raise ValueError("sparse_attention has unknown options or is not an object")
    options = {**SPARSE_ATTENTION_DEFAULTS, **value}
    if options["method"] not in ("off", "sol", "sla_topk"):
        raise ValueError("sparse_attention method must be off, sol, or sla_topk")
    for name in ("tau", "topk_ratio"):
        number = options[name]
        if type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError(f"sparse_attention {name} must be finite")
    if options["tau"] < 0 or not 0 < options["topk_ratio"] <= 1:
        raise ValueError("sparse_attention requires tau >= 0 and 0 < topk_ratio <= 1")
    if type(options["min_tokens"]) is not int or options["min_tokens"] < 64:
        raise ValueError("sparse_attention min_tokens must be an integer >= 64")
    layers = options["dense_layers"]
    if not isinstance(layers, list) or any(type(i) is not int or i < 0 for i in layers):
        raise ValueError("sparse_attention dense_layers must be nonnegative integer indices")
    options["dense_layers"] = sorted(set(layers))
    if options["failure_policy"] not in ("fallback", "error"):
        raise ValueError("sparse_attention failure_policy must be fallback or error")
    return options


def canonical_options(value):
    options = parse_options(value)
    return "" if options["method"] == "off" else json.dumps(options, separators=(",", ":"))


@contextmanager
def sparse_scope(value):
    options = parse_options(value)
    state = {"options": options, "calls": Counter(), "disabled": None}
    token = _ACTIVE.set(state if options["method"] != "off" else None)
    try:
        yield state
    finally:
        _ACTIVE.reset(token)


def sparse_generation(function):
    @wraps(function)
    def wrapped(self, params, *args, **kwargs):
        if _ACTIVE.get() is not None:
            return function(self, params, *args, **kwargs)
        params.pop("sparse_attention_actual", None)
        if parse_options(params.get("sparse_attention"))["method"] != "off" and params.get("use_torch_compile"):
            raise ValueError("shared sparse_attention with use_torch_compile requires a separate capture gate")
        with sparse_scope(params.get("sparse_attention")) as state:
            try:
                from .instance_sites import declared_instance_sites
                if state["options"]["method"] == "off":
                    return function(self, params, *args, **kwargs)
                with declared_instance_sites(self, state):
                    return function(self, params, *args, **kwargs)
            finally:
                if state["options"]["method"] != "off":
                    params["sparse_attention_actual"] = {
                        "format": "shared-sparse-v1", "options": state["options"],
                        "calls": dict(state["calls"]), "kernel_failure": state["disabled"],
                    }
                    if not any(key.startswith("sparse:") for key in state["calls"]):
                        from api.generation_status import add_warning
                        add_warning("Shared sparse option did not apply; see sparse_attention_actual for eligibility or kernel reasons.",
                            code="sparse_attention_not_applied")
    return wrapped


def _topk_kernel(q, k, v, *, tau, topk_ratio, start, count, scale):
    import comfy_kitchen as ck
    kernel = getattr(ck, "sol_attn", None)
    available = getattr(ck, "sol_attn_is_available", None)
    if not callable(kernel) or not callable(available) or not available(q.device):
        raise RuntimeError("sla_topk requires a comfy-kitchen build with sol_attn/topk_ratio support")
    if "topk_ratio" not in inspect.signature(kernel).parameters:
        raise RuntimeError("installed comfy-kitchen sol_attn has no topk_ratio contract")
    sink = [start // 64, (start + count + 63) // 64] if count else [0, 0]
    # sink_blocks is [start, end), measured in 64-token blocks.
    return kernel(q, k, v, tau=tau, topk_ratio=topk_ratio, scale=scale, sink_blocks=sink, tail=True)


def try_sparse(q, k, v, *, site, exact, layer, backend, mode, mask, causal, dropout, scale):
    if torch.compiler.is_compiling():
        return None
    state = _ACTIVE.get()
    if state is None:
        return None
    calls, options = state["calls"], state["options"]
    reason = None
    if site not in ("spatial", "joint"):
        reason = "undeclared_or_exact_component"
    elif getattr(mode, "value", mode) == "training" or torch.is_grad_enabled():
        reason = "training_or_autograd"
    elif mask is not None or causal or dropout:
        reason = "mask_causal_or_dropout"
    elif q.shape != k.shape or q.shape != v.shape:
        reason = "cross_gqa_or_appended_kv"
    elif q.shape[-1] != 128:
        reason = "head_dim"
    elif q.shape[1] < options["min_tokens"]:
        reason = "short_sequence"
    elif options["dense_layers"] and (layer is None or layer in options["dense_layers"]):
        reason = "dense_or_unknown_layer"
    elif not _device_eligible(q):
        reason = "device_or_dtype"
    elif state["disabled"] is not None:
        reason = "kernel_disabled_after_failure"
    if reason:
        calls["dense:" + reason] += 1
        return None
    start, count = exact
    if type(start) is not int or type(count) is not int or not 0 <= start <= q.shape[1] or not 0 <= count <= q.shape[1] - start:
        raise ValueError("sparse site declares an invalid exact conditioning range")
    q, k, v = (t.contiguous() for t in (q, k, v))
    from .sol import run_sol_kernel, restore_exact_rows
    try:
        if options["method"] == "sol":
            output = run_sol_kernel(q, k, v, tau=options["tau"], threshold_type="diag",
                kv_splits=1, sink_start=start, sink_tokens=count, scale=scale)
        else:
            output = _topk_kernel(q, k, v, tau=options["tau"], topk_ratio=options["topk_ratio"],
                start=start, count=count, scale=scale)
        if output.shape != q.shape or output.dtype != q.dtype or output.device != q.device:
            raise RuntimeError("sparse kernel output violates QKV shape/dtype/device contract")
        output = restore_exact_rows(output, q, k, v, start=start, count=count,
            scale=scale, dense_backend=backend)
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        state["disabled"] = f"{type(exc).__name__}: {exc}"
        calls["dense:kernel_failure"] += 1
        if options["failure_policy"] == "error":
            raise
        return None
    from .observed import note_backend
    note_backend("sol_attn" if options["method"] == "sol" else "sla_topk")
    calls["sparse:" + options["method"]] += 1
    calls["exact_query_rows"] += count
    return output


def _device_eligible(q):
    return q.device.type == "cuda" and q.dtype == torch.bfloat16
