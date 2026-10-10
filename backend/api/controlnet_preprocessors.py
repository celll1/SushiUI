"""Validated arguments shared by native control generation and preview."""
from .param_defaults import CONTROLNET_PREPROCESSOR_DEFAULTS
from .controlnet_inputs import finite_number


def resolve_preprocessor_params(options):
    if options is not None and not isinstance(options,dict):raise ValueError("Control preprocessor parameters require an object or null")
    options={} if options is None else options
    if set(options)-set(CONTROLNET_PREPROCESSOR_DEFAULTS):raise ValueError("Unknown control preprocessor parameter")
    values=CONTROLNET_PREPROCESSOR_DEFAULTS|dict(options)
    for key in ("low_threshold","high_threshold"):
        if type(values[key]) is not int or not 0<=values[key]<=255:raise ValueError("Canny thresholds require integers in 0..255")
    if values["low_threshold"]>values["high_threshold"]:raise ValueError("Canny thresholds require low <= high")
    for key,minimum in (("down_sampling_rate",1),("sharpness",0)):
        if not finite_number(values[key]) or values[key]<minimum:raise ValueError(f"Invalid control preprocessor {key}")
    if type(values["kernel_size"]) is not int or values["kernel_size"]<1:raise ValueError("Blur kernel size requires a positive integer")
    blur=values["blur_strength"]
    if blur is not None and (not finite_number(blur) or not 0<=blur<=10):raise ValueError("Blur percentage requires null or a finite number in 0..10")
    return values
