"""Training entry points; importing configuration leaves trainer loading deferred."""

from importlib import import_module

__all__ = ["BaseTrainer", "LoRATrainer", "FullParameterTrainer"]

_EXPORTS = {
    "BaseTrainer": ".base_trainer",
    "LoRATrainer": ".lora_trainer",
    "FullParameterTrainer": ".full_parameter_trainer",
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
