"""Share deterministic forwards only when their expanded inputs are identical."""
from dataclasses import dataclass

from torch import distributed, nn

from .core import PartitionBox, PartitionRegion


@dataclass(frozen=True)
class PartitionInputGroup:
    input: PartitionBox
    members: tuple[tuple[int, PartitionRegion], ...]


def group_partition_inputs(regions, *, share=True):
    """Indices refer to the supplied core order, not to a sorted spatial grid."""
    groups = {}
    for index, region in enumerate(regions):
        key = region.input if share else index
        groups.setdefault(key, []).append((index, region))
    return tuple(PartitionInputGroup(items[0][1].input, tuple(items))
                 for items in groups.values())


def can_share_partition_inputs(model, config):
    """Audited adapters also require identical conditioning, positions and state."""
    if distributed.is_initialized():
        return False  # Different group counts must not change collective ordering.
    if any(config.get(key) for key in ('block_skip_rate', 'blockskip_enable', 'tread_enable')):
        return False
    model = getattr(model, 'module', model)
    for module in model.modules():
        if not module.training:
            continue
        if isinstance(module, (nn.RReLU, nn.modules.batchnorm._BatchNorm)):
            return False
        if isinstance(module, nn.modules.instancenorm._InstanceNorm) and module.track_running_stats:
            return False
        if isinstance(module, nn.modules.dropout._DropoutNd) and module.p:
            return False
        if type(module).__name__ in ('StochasticDepth', 'DropPath') and getattr(module, 'p', 0) > 0:
            return False
        for key in ('dropout', 'attention_dropout', 'dropout_p', 'drop_prob', 'drop_path_rate',
                    'rank_dropout', 'module_dropout', 'neuron_dropout'):
            value = getattr(module, key, 0)
            if isinstance(value, (float, int)) and value > 0:
                return False
    return True
