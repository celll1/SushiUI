"""API exports; defaults and contracts can load without constructing the router."""

from importlib import import_module

__all__ = ["router", "websocket_endpoint", "manager"]

_EXPORTS = {"router": ".routes", "websocket_endpoint": ".websocket", "manager": ".websocket"}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
