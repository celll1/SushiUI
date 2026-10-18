"""MOSS tracking follows optimizer ownership, including external Control/REPA."""
import torch
from api.param_defaults import TRAINING_DEFAULTS as D


def validate(config):
    if type(config.get('param_tracking',D['param_tracking'])) is not bool:
        raise ValueError('MOSS param_tracking must be boolean')
    interval=config.get('param_tracking_interval',D['param_tracking_interval'])
    if type(interval) is not int or interval<1:
        raise ValueError('MOSS param_tracking_interval must be a positive integer')


def components(trainer):
    from core.training.base_trainer import all_optimizers,grad_norm_bucket
    grouped={};owners={}
    for optimizer in all_optimizers(trainer):
        for group in optimizer.param_groups:
            bucket=grad_norm_bucket(group.get('component') or group.get('name'))
            bucket='te1' if bucket=='te' else bucket
            for parameter in group['params']:
                if not parameter.requires_grad:continue
                previous=owners.get(id(parameter))
                if previous is not None:
                    if previous!=bucket:raise ValueError('MOSS tracked parameter has conflicting component ownership')
                    continue
                owners[id(parameter)]=bucket
                grouped.setdefault(bucket,[]).append(parameter)
    return {name:torch.nn.ParameterList(parameters) for name,parameters in grouped.items()}


def measure(trainer,*,updated):
    if not updated:return None
    return trainer._param_tracker.compute(trainer._optimizer_update_step+1)


from core.training.parameter_change_tracker import ParameterChangeTracker

CHUNK=65536


def sum_squares(value,other=None):
    import math
    left=value.reshape(-1)
    right=None if other is None else other.reshape(-1)
    def terms():
        for start in range(0,left.numel(),CHUNK):
            block=left[start:start+CHUNK].to(dtype=torch.float64,copy=True)
            if right is not None:block.sub_(right[start:start+CHUNK])
            yield block.square_().sum().item()
    return math.fsum(terms())


class MossParameterChangeTracker(ParameterChangeTracker):
    """FP16 CPU storage with chunked FP64 reductions for large parameter leaves."""
    @staticmethod
    def _norm_sq(tensors):
        import math
        return math.fsum(sum_squares(tensor) for tensor in tensors)

    @staticmethod
    def _delta_norm_sq(current,reference):
        import math
        return math.fsum(sum_squares(c,r) for c,r in zip(current,reference))
