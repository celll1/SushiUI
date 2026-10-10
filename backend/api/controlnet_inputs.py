"""Control entry defaults and native Iris input validation without model loading."""
from copy import deepcopy
import math
from .param_defaults import CONTROLNET_ITEM_DEFAULTS


def finite_number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)):return False
    try:return math.isfinite(value)
    except OverflowError:return False


def resolve_controlnet_item(config,*,native=False):
    if not isinstance(config,dict):raise ValueError("ControlNet entry requires an object")
    result=deepcopy(CONTROLNET_ITEM_DEFAULTS)|dict(config)
    if not native:return result
    if not isinstance(result.get("model_path"),str) or not result["model_path"]:
        raise ValueError("Iris control requires a model path")
    strength=result["strength"]
    if not finite_number(strength):
        raise ValueError("Iris control strength requires a finite number")
    start,end=result["start_step"],result["end_step"]
    if type(start) is not int or type(end) is not int or not 0<=start<=end<=1000:
        raise ValueError("Iris control bounds require ordered integers in 0..1000")
    weights=result["layer_weights"]
    if weights is not None and (not isinstance(weights,dict) or any(not isinstance(k,str) for k in weights)
            or any(not finite_number(v) or not math.isfinite(float(strength)*float(v)) for v in weights.values())):
        raise ValueError("Iris control layer weights require finite numbers and projection names")
    for key in ("is_lllite","is_reference_guide","enable_preprocessor","is_style_transfer","use_input_image"):
        if type(result[key]) is not bool:raise ValueError(f"Iris control {key} requires a boolean")
    for key in ("image_base64","prompt","preprocessor"):
        if result[key] is not None and not isinstance(result[key],str):
            raise ValueError(f"Iris control {key} requires a string or null")
    if result["is_reference_guide"] or result["is_style_transfer"]:
        raise ValueError("Iris native control does not implement reference-guide/style-transfer semantics")
    if result["prompt"]:raise ValueError("Iris image-only LLLite does not accept a separate control prompt")
    if result["preprocessor_params"] is not None:
        from .controlnet_preprocessors import resolve_preprocessor_params
        resolve_preprocessor_params(result["preprocessor_params"])
        result["preprocessor_params"]=dict(result["preprocessor_params"])
    return result
