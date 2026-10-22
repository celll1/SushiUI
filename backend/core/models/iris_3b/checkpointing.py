"""Iris trunk checkpoint prefix with mandatory mutable-swap recomputation."""
from api.param_defaults import TRAINING_DEFAULTS
import torch


def block_limit(options, depth=None):
    canonical, legacy = "dit_gradient_checkpointing_blocks", "qwen_gradient_checkpointing_blocks"
    a, b = options.get(canonical), options.get(legacy)
    if a is not None and b is not None and a != b:
        raise ValueError(f"{canonical} conflicts with {legacy}")
    value = a if a is not None else b if b is not None else TRAINING_DEFAULTS[canonical]
    if value is not None and (type(value) is not int or value < 0 or (depth is not None and value > depth)):
        bound = f" between 0 and {depth}" if depth is not None else " >= 0"
        raise ValueError(f"{canonical} must be an integer{bound}")
    return value


def configure(model, options):
    blocking = options.get("cpu_offload_checkpointing", TRAINING_DEFAULTS["cpu_offload_checkpointing"])
    pinned = options.get("async_cpu_offload_checkpointing", TRAINING_DEFAULTS["async_cpu_offload_checkpointing"])
    if type(blocking) is not bool or type(pinned) is not bool:
        raise ValueError("Iris checkpoint offload flags require booleans")
    model._iris_checkpoint_offload = "pinned" if pinned else "blocking" if blocking else None
    limit = block_limit(options, len(model.blocks))
    model._training_gradient_checkpointing_blocks = limit
    swapped = options.get("blocks_to_swap", TRAINING_DEFAULTS["blocks_to_swap"])
    total = len(model.blocks) + len(model.pixel_blocks or [])
    if type(swapped) is not int or not 0 <= swapped < total:
        raise ValueError(f"Iris blocks_to_swap must be between 0 and {total-1}")
    model._iris_checkpoint_swap_start = total - swapped


def main_policy(model, policy, index):
    limit = getattr(model, "_training_gradient_checkpointing_blocks", None)
    swapped_start = getattr(model, "_iris_checkpoint_swap_start", len(model.blocks))
    return policy if limit is None or index < limit or index >= swapped_start else "none"


def training_replay_enabled(model):
    return torch.is_grad_enabled() and (model.training or getattr(model, "_iris_control_checkpoint_replay", False))


def run_region(model, fn, args, policy, index, every):
    """Offload checkpoint inputs; keep PyTorch RNG and recomputation ownership."""
    from .vendor.models import ac
    mode = getattr(model, "_iris_checkpoint_offload", None)
    if not training_replay_enabled(model) or mode is None or not ac.should_checkpoint(policy, index, every):
        return ac.run(fn, args, policy, index, every)
    from torch.autograd.graph import save_on_cpu
    with save_on_cpu(pin_memory=mode == "pinned"):
        return ac.run(fn, args, policy, index, every)
