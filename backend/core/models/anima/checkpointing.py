"""Checkpoint placement preserves Anima's selected activation-offload mode."""
from contextlib import contextmanager

from core.models.ming_image_01.checkpointing import block_limit
from api.param_defaults import TRAINING_DEFAULTS
from core.rewiring.checkpoint_policy import checkpoint_indices, policy_value


def configure(model, config):
    modes = tuple(block.gradient_checkpoint_mode for block in model.blocks)
    model._anima_checkpoint_modes = modes
    limit = block_limit(config, len(modes))
    if limit is not None:
        selected = checkpoint_indices(len(modes), limit, getattr(model, '_residual_unet_spec', None),
                                      policy=policy_value(config))
        for index, block in enumerate(model.blocks):
            block.gradient_checkpoint_mode = modes[index] if index in selected else "none"
    model._training_gradient_checkpointing_policy = policy_value(config)
    swapped = config.get("blocks_to_swap", TRAINING_DEFAULTS["blocks_to_swap"])
    if swapped:
        if type(swapped) is not int or not 0 < swapped < len(modes):
            raise ValueError("Anima blocks_to_swap must be below block count")
        for index in range(len(modes)-swapped, len(modes)):
            if modes[index] == "none":
                raise ValueError("Anima swapped blocks require gradient checkpointing")
            model.blocks[index].gradient_checkpoint_mode = modes[index]
    print('[Anima checkpoint] policy='+policy_value(config)+' indices='+
          str([index for index, block in enumerate(model.blocks) if block.gradient_checkpoint_mode != 'none']))


@contextmanager
def partition_scope(model, config):
    original = tuple(block.gradient_checkpoint_mode for block in model.blocks)
    configured = getattr(model, "_anima_checkpoint_modes", original)
    if len(configured) != len(original):
        raise ValueError("Anima checkpoint configuration disagrees with model depth")
    limit = block_limit(config, len(original), partition=True)
    try:
        if limit is not None:
            selected = checkpoint_indices(len(original), limit, getattr(model, '_residual_unet_spec', None),
                                          policy=policy_value(config))
            for index, block in enumerate(model.blocks):
                block.gradient_checkpoint_mode = configured[index] if index in selected else "none"
        yield
    finally:
        for block, mode in zip(model.blocks, original):
            block.gradient_checkpoint_mode = mode
