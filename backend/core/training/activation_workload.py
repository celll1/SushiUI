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

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in
               (self.height, self.width, self.frames, self.batch)):
            raise ValueError('Activation workload dimensions must be positive integers')
        if not self.scope:
            raise ValueError('Activation workload requires an execution scope')

    def registry_key(self, family):
        return family, self.scope


def dispatcher_key(info):
    return info[10] if len(info) > 10 else info[9] if len(info) > 9 else 'image'
