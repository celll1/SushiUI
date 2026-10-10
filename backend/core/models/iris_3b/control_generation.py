"""Request-scoped native control loading, image fields and CPU residency cleanup."""
from contextlib import contextmanager
from dataclasses import replace
import numpy as np
from PIL import Image
import torch
from .control_network import IrisControlBundle


def request_controls(params):
    configs=params.get("controlnets") or []
    images=params.get("controlnet_images") or []
    if not isinstance(configs,list) or not isinstance(images,list):
        raise ValueError("Iris controls require lists of configs and decoded images")
    if not configs:
        if images:raise ValueError("Iris control images require matching configs")
        return []
    if images and len(images)!=len(configs):
        raise ValueError("Iris controls require one decoded image per config")
    result=[]
    for index,config in enumerate(configs):
        if not isinstance(config,dict):raise ValueError("Iris control config requires a mapping")
        if config.get("is_reference_guide") or config.get("is_style_transfer"):
            raise ValueError("Iris native control does not implement reference-guide/style-transfer semantics")
        if config.get("preprocessor") not in (None,"","none") and config.get("enable_preprocessor") is not False:
            raise ValueError("Iris native control requires resolved/preprocessed condition images")
        if config.get("prompt"):
            raise ValueError("Iris image-only LLLite does not accept a separate control prompt")
        image=config.get("image")
        if image is None and images:
            decoded=images[index]
            if isinstance(decoded,dict):
                if decoded.get("model_path")!=config.get("model_path"):
                    raise ValueError("Iris decoded condition does not match its control config")
                image=decoded.get("image")
            else:image=decoded
        if not isinstance(image,Image.Image):raise ValueError("Iris control requires a decoded condition image")
        if not isinstance(config.get("model_path"),str) or not config["model_path"]:
            raise ValueError("Iris control requires a model path")
        if not all(key in config for key in ("strength","start_step","end_step")):
            raise ValueError("Iris control requires resolved strength and start/end bounds")
        result.append(dict(config,image=image))
    return result


def condition_pixels(image,width,height,channels,device,dtype):
    if channels==4 and "A" not in image.getbands() and "transparency" not in image.info:
        raise ValueError("Iris mask control requires an explicit condition alpha/known-mask channel")
    rgb=image.convert("RGB").resize((width,height),Image.Resampling.LANCZOS)
    values=torch.from_numpy(np.asarray(rgb).copy()).permute(2,0,1).unsqueeze(0).float()/255
    if channels==4:
        alpha=image.convert("RGBA").getchannel("A").resize((width,height),Image.Resampling.LANCZOS)
        known=torch.from_numpy(np.asarray(alpha).copy()).unsqueeze(0).unsqueeze(0).float()/255
        # Unknown RGB is neutral gray, matching the training crop-mask contract.
        values=torch.cat((values*known+.5*(1-known),known),dim=1)
    return values.to(device=device,dtype=dtype)



@contextmanager
def generation_controls(model,configs,*,width,height,device,manager):
    if not configs:
        yield None
        return
    contexts=[];modules={};loaded={}
    dtype=next(model.parameters()).dtype
    try:
        with torch.no_grad():
            for config in configs:
                path=config["model_path"]
                if path not in loaded:loaded[path]=manager.load_iris_control(path,model,device="cpu",dtype=dtype)
                module=loaded[path]
                if id(module) not in modules:
                    modules[id(module)]=(module,next(module.parameters()).device)
                    module.to(device).eval()
                pixels=condition_pixels(config["image"],width,height,module.control_dimensions["input_channels"],device,dtype)
                context=module.context(pixels,strength=config["strength"])
                contexts.append(replace(context,layer_weights=dict(config["layer_weights"]) if config.get("layer_weights") is not None else None,
                    step_range=(config["start_step"],config["end_step"])))
            yield IrisControlBundle(tuple(contexts))
    finally:
        for module,original in reversed(list(modules.values())):module.to(original)
