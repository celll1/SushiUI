"""Validate shared activation-dispatch controls before training loads weights."""
import math
from api.param_defaults import TRAINING_DEFAULTS


def validate_options(options):
    for key in ("activation_dispatch_enable", "activation_dispatch_allow_batch_reduction"):
        if type(options.get(key,TRAINING_DEFAULTS[key])) is not bool:
            raise ValueError(f"{key} requires a boolean")
    for key in ("activation_dispatch_margin_gb", "activation_dispatch_seed_coef", "activation_dispatch_residual_frac"):
        value=options.get(key,TRAINING_DEFAULTS[key])
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f"{key} requires a finite nonnegative number")
        if key=="activation_dispatch_residual_frac" and value>1:
            raise ValueError(f"{key} must be in [0,1]")
    for key,low,high in (("activation_dispatch_threshold_mb",0,None),("activation_offload_pinned_budget_mb",64,16384)):
        value=options.get(key,TRAINING_DEFAULTS[key])
        if type(value) is not int or value<low or (high is not None and value>high):
            bound=f"[{low},{high}]" if high is not None else f">={low}"
            raise ValueError(f"{key} requires an integer {bound}")
    mode=options.get("activation_offload_transfer_mode",TRAINING_DEFAULTS["activation_offload_transfer_mode"])
    if not isinstance(mode,str) or mode.lower() not in {"sync","async"}:
        raise ValueError("activation_offload_transfer_mode must be sync or async")
