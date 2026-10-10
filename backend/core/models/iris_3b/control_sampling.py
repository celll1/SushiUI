"""Native control previews with explicit source geometry and restored module residency."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from core.training.image_preprocessing import flatten_to_rgb


def condition_path(trainer,ctx):
    if ctx.condition_image_path:
        return Path(ctx.condition_image_path)
    for dataset in getattr(trainer,"_training_datasets",None) or []:
        items=dataset.get("items",[]) if isinstance(dataset,dict) else getattr(dataset,"items",[])
        for item in items:
            path=item.get("image_path") if trainer._is_outpaint_mode else next(iter(item.get("reference_images") or []),None)
            if path:return Path(path)
    raise ValueError("Iris control sample requires a condition image or dataset source")


def prepare(trainer,ctx):
    path=condition_path(trainer,ctx)
    try:
        with Image.open(path) as image:
            rgb=np.asarray(flatten_to_rgb(image).resize((ctx.width,ctx.height),Image.Resampling.LANCZOS)).copy()
    except (OSError,ValueError) as exc:
        raise ValueError(f"Iris control sample cannot read condition image: {path}") from exc
    unit=torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0).float()/255
    options={}
    if trainer._is_outpaint_mode:
        from core.utils.crop_mask_condition import build_crop_mask_condition
        planner=trainer.get_outpaint_planner()
        # Fixed preview epoch keeps the same known region across training updates.
        rect=planner.rect_for(0,str(path),ctx.width,ctx.height)
        condition,gate=build_crop_mask_condition(rgb,rect,(ctx.width,ctx.height),edge_feather_px=planner.feather_for(0,str(path)))
        condition=torch.from_numpy(condition).permute(2,0,1).unsqueeze(0).float()
        if trainer.conditioning_channels==3:condition=condition[:,:3]
        options.update(source=(unit*2-1).to(trainer.device),
            mask=torch.from_numpy(gate.copy()).unsqueeze(0).unsqueeze(0).to(trainer.device),outpaint_noise_init=True)
    else:condition=unit
    options["control_context"]=trainer.adapter.make_context(trainer.controlnet,condition)
    return options


@contextmanager
def sample_control(trainer,ctx):
    if not getattr(trainer,"use_condition_images",False):
        yield {}
        return
    from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
    from .control_network import IrisLLLiteControl
    module=getattr(trainer,"controlnet",None)
    if not isinstance(getattr(trainer,"adapter",None),Iris3BControlAdapter) or not isinstance(module,IrisLLLiteControl):
        raise ValueError("Iris control sample requires the native adapter/module")
    device=next(module.parameters()).device;training=module.training
    try:
        module.to(trainer.device).eval()
        with torch.no_grad():yield prepare(trainer,ctx)
    finally:
        module.to(device).train(training)
