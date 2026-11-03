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
    sample_rows: tuple[int, ...] = ()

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
        if (type(self.sample_rows) is not tuple or any(type(rows) is not int or rows < 1 for rows in self.sample_rows)
                or self.sample_rows and sum(self.sample_rows) != self.batch):
            raise ValueError('Activation sample row counts must be positive integers summing to the model batch')

    def microbatch_rows(self, primary_size):
        """Maximum model rows in the primary-sample chunks actually executed."""
        if type(primary_size) is not int or primary_size < 1:
            raise ValueError('Primary microbatch size must be a positive integer')
        rows = self.sample_rows or (1,) * self.batch
        return max(sum(rows[start:start + primary_size]) for start in range(0, len(rows), primary_size))

    def primary_microbatch_size(self, row_limit):
        """Largest fixed primary chunk that fits; one sample is the minimum."""
        if type(row_limit) is not int or row_limit < 1:
            raise ValueError('Model-row capacity must be a positive integer')
        count = len(self.sample_rows) if self.sample_rows else self.batch
        for size in range(min(count, row_limit), 0, -1):
            if self.microbatch_rows(size) <= row_limit:
                return size
        return 1

    def registry_key(self, family):
        return family, self.scope


def dispatcher_key(info):
    return info[10] if len(info) > 10 else info[9] if len(info) > 9 else 'image'
