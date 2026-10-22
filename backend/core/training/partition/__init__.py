"""Architecture-gated complete-coverage DiT partition primitives."""

from .core import (
    PartitionBox,
    PartitionPlan,
    PartitionRegion,
    build_fixed_partition_plan,
    flatten_region,
    validate_partition_regions,
)
from .adapter import DiTPartitionAdapter, PartitionTopology
from .execution import PartitionInputGroup, group_partition_inputs, can_share_partition_inputs

__all__ = [
    "PartitionBox",
    "PartitionPlan",
    "PartitionRegion",
    "build_fixed_partition_plan",
    "flatten_region",
    "validate_partition_regions",
    "DiTPartitionAdapter",
    "PartitionTopology",
    "PartitionInputGroup",
    "group_partition_inputs",
    "can_share_partition_inputs",
]
