"""Control entry defaults and native Iris input validation without model loading."""
from copy import deepcopy
import math
from .param_defaults import CONTROLNET_ITEM_DEFAULTS, REFERENCE_GUIDE_DEFAULTS, STYLE_TRANSFER_UI_DEFAULTS


def finite_number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)):return False
    try:return math.isfinite(value)
    except OverflowError:return False


def resolve_controlnet_item(config,*,native=False):
    if not isinstance(config,dict):raise ValueError("ControlNet entry requires an object")
    defaults=deepcopy(CONTROLNET_ITEM_DEFAULTS)
    if config.get('is_reference_guide') is True:defaults.update(REFERENCE_GUIDE_DEFAULTS)
    elif config.get('is_style_transfer') is True:defaults.update(STYLE_TRANSFER_UI_DEFAULTS)
    result=defaults|dict(config)
    if not native:
        for key in ("is_lllite","is_reference_guide","enable_preprocessor","is_style_transfer","use_input_image"):
            if type(result[key]) is not bool:raise ValueError(f"Image condition {key} requires a boolean")
        if result["is_reference_guide"] and result["is_style_transfer"]:
            raise ValueError("An image condition cannot be both Reference Guide and Style Transfer")
        if not finite_number(result["strength"]):raise ValueError("Image condition strength requires a finite number")
        if (type(result["start_step"]) is not int or type(result["end_step"]) is not int
                or not 0<=result["start_step"]<=result["end_step"]<=1000):
            raise ValueError("Image condition bounds require ordered integer steps in 0..1000")
        if not isinstance(result["model_path"],str) or not result["model_path"]:
            raise ValueError("Image condition requires a model path or reference mode identifier")
        weights=result["layer_weights"]
        if weights is not None and (not isinstance(weights,dict) or any(not isinstance(k,str) or not finite_number(v) for k,v in weights.items())):
            raise ValueError("Image condition layer weights require names and finite numbers")
        return result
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
    if result["is_style_transfer"]:
        validate_native_style_item(result)
        return result
    if result["is_reference_guide"]:
        if not -2<=result["strength"]<=2:
            raise ValueError("Iris Reference Guide strength must lie within [-2,2]")
        if result["is_lllite"] or result["layer_weights"] is not None or result["prompt"] or result["preprocessor"] or result["preprocessor_params"]:
            raise ValueError("Iris Reference Guide does not accept control modules, weights, prompts or preprocessors")
        if any(key.startswith("style_") and value is not None for key,value in result.items()):
            raise ValueError("Iris Reference Guide does not accept style-transfer options")
        return result
    if result["prompt"]:raise ValueError("Iris image-only LLLite does not accept a separate control prompt")
    if result["preprocessor_params"] is not None:
        from .controlnet_preprocessors import resolve_preprocessor_params
        resolve_preprocessor_params(result["preprocessor_params"])
        result["preprocessor_params"]=dict(result["preprocessor_params"])
    return result


def validate_native_style_item(result):
    import re
    if result["strength"]<0:raise ValueError("Iris style strength must be nonnegative")
    if result["is_reference_guide"] or result["is_lllite"] or result["use_input_image"]:
        raise ValueError("Iris style cannot combine control/reference/input-reuse modes")
    if result["layer_weights"] is not None or result["prompt"] or result["preprocessor"] or result["preprocessor_params"]:
        raise ValueError("Iris style does not accept control weights, prompts or preprocessors")
    if result.get("style_transfer_type") not in (None,"style","character"):
        raise ValueError("Iris style transfer type is unsupported")
    if result.get("style_combine_mode") not in (None,"stack","common_concept"):
        raise ValueError("Iris style combine mode is unsupported")
    fractions=("style_adain_strength","style_value_adain_strength","style_ref_value_mix","style_late_release")
    for key in fractions+("style_high_scale_start","style_high_scale_end","style_low_scale_start","style_low_scale_end","style_beta"):
        value=result.get(key)
        if value is not None and (not finite_number(value) or value<0 or key in fractions and value>1):
            raise ValueError(f"Iris {key} requires a finite nonnegative value"+(" within [0,1]" if key in fractions else ""))
    if result.get("style_value_mode") not in (None,"target_adain","ref_raw"):
        raise ValueError("Iris style value mode is unsupported")
    blocks=result.get("style_blocks")
    if blocks is not None and blocks!="":
        if not isinstance(blocks,str) or not re.fullmatch(r"\d+-\d+",blocks.strip()):
            raise ValueError("Iris style blocks require an inclusive lo-hi main-block range")
        first,last=map(int,blocks.split("-"))
        if first>last:raise ValueError("Iris style block bounds must be ordered")
    offset=result.get("style_rope_offset")
    if offset is not None and (type(offset) is not int or offset!=0):
        raise ValueError("Iris nonzero style RoPE offsets are not implemented")
    guidance=result.get("style_guidance_scale")
    if guidance is not None and (not finite_number(guidance) or guidance!=0):
        raise ValueError("Iris separate style guidance is not implemented")
