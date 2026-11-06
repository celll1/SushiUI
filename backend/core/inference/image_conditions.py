"""Image condition intake shared across architecture dispatch and operations."""
from functools import wraps
import inspect

from PIL import Image


def preprocess_condition(image,name,options=None,processor=None):
    from api.controlnet_preprocessors import resolve_preprocessor_params
    from core.extensions.controlnet_preprocessor import ControlNetPreprocessor
    options=resolve_preprocessor_params(options)
    processor=processor or ControlNetPreprocessor(device="cpu")
    alpha=image.convert("RGBA").getchannel("A") if "A" in image.getbands() or "transparency" in image.info else None
    try:
        result=processor.preprocess(image.convert("RGB"),name,_strict=True,**options)
    except Exception as exc:
        raise ValueError(f"Control image preprocessor failed: {name}") from exc
    if not isinstance(result,Image.Image):
        raise ValueError("Control image preprocessor must return an image")
    if alpha is not None:
        result=result.convert("RGBA")
        result.putalpha(alpha.resize(result.size,Image.Resampling.BILINEAR))
    return result


def prepare_conditions(entries,*,input_image=None):
    from api.param_defaults import CONTROLNET_ITEM_DEFAULTS
    if not isinstance(entries,(list,tuple)):
        raise ValueError("Image conditions require an ordered entry list")
    result=[]
    processor=None
    for raw in entries:
        if not isinstance(raw,dict):raise ValueError("Image condition requires an object")
        entry=CONTROLNET_ITEM_DEFAULTS|raw
        image=entry.get("image")
        if entry["use_input_image"]:
            if not isinstance(input_image,Image.Image):
                raise ValueError("Image condition input reuse requires an input image")
            image=input_image.copy()
        if not isinstance(image,Image.Image):raise ValueError("Image condition requires a decoded image")
        name=entry["preprocessor"]
        if entry["enable_preprocessor"] and not entry["is_reference_guide"]:
            from core.extensions.controlnet_preprocessor import ControlNetPreprocessor
            if processor is None:processor=ControlNetPreprocessor(device="cpu")
            if name is None:name=processor.detect_preprocessor_from_model_name(entry["model_path"])
            if name not in (None,"","none"):
                image=preprocess_condition(image,name,entry["preprocessor_params"],processor)
        result.append(dict(raw,image=image))
    return result


def image_condition_request(function):
    signature=inspect.signature(function)
    @wraps(function)
    def run(*args,**kwargs):
        values=signature.bind(*args,**kwargs).arguments
        manager,params=values["self"],values["params"]
        entries=params.get("controlnet_images")
        # Iris resolves after its resize and mask inversion; its adapter shares the preprocessor.
        if not entries or getattr(manager,"is_iris_3b_model",False):
            return function(*args,**kwargs)
        try:
            prepared=prepare_conditions(entries,input_image=values.get("init_image"))
        except ValueError as exc:
            from api.error_handlers import ValidationError
            raise ValidationError(str(exc)) from exc
        params["controlnet_images"]=prepared
        try:
            return function(*args,**kwargs)
        finally:
            params["controlnet_images"]=entries
    return run
