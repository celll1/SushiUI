"""Validate the effective MOSS optimizer hyperparameters before loading weights."""
import math
from api.param_defaults import TRAINING_DEFAULTS as D

KEYS=('optimizer_beta1','optimizer_beta2','optimizer_epsilon','optimizer_weight_decay')


def validate(config):
    for key in KEYS:
        value=config.get(key)
        value=D[key] if value is None else value
        beta=key in KEYS[:2]
        if (isinstance(value,bool) or not isinstance(value,(int,float))
                or not math.isfinite(value) or value<0 or beta and value>=1):
            raise ValueError(f'MOSS {key} must be finite and '+('[0,1)' if beta else 'nonnegative'))
