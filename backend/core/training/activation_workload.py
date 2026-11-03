"""Scalar memory geometry, independent of the tensors used for training."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ActivationWorkload:
    height: int
    width: int
    frames: int
    batch: int
    scope: str
    sequential: bool = False
    cold_extra_bytes: int = 0
    use_cross_bucket_fit: bool = True
    reserve_allocator_slack: bool = False

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in
               (self.height, self.width, self.frames, self.batch)):
            raise ValueError('Activation workload dimensions must be positive integers')
        if not self.scope:
            raise ValueError('Activation workload requires an execution scope')
        if type(self.cold_extra_bytes) is not int or self.cold_extra_bytes < 0:
            raise ValueError('Activation cold-start reserve must be nonnegative bytes')
        if type(self.use_cross_bucket_fit) is not bool:
            raise ValueError('Activation cross-bucket fit flag must be boolean')
        if type(self.reserve_allocator_slack) is not bool:
            raise ValueError('Activation allocator reserve flag must be boolean')

    def registry_key(self, family):
        return family, self.scope


def dispatcher_key(info):
    return info[10] if len(info) > 10 else info[9] if len(info) > 9 else 'image'
