"""Match generation compute precision to training previews without recasting weights."""
from functools import wraps
from inspect import signature

import torch


def sampling_autocast(function):
    parameters = signature(function)

    @wraps(function)
    def sample(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        device = torch.device(bound.arguments["device"])
        dtype = bound.arguments["dtype"]
        if device.type in ("cpu", "cuda") and dtype in (torch.float16, torch.bfloat16):
            # Full FP32 checkpoints and FP32 adapter weights need the preview compute policy.
            with torch.autocast(device_type=device.type, dtype=dtype):
                return function(*args, **kwargs)
        return function(*args, **kwargs)

    return sample
