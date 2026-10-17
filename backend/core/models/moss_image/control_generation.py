"""Resolve native Control artifacts and aligned pixels before model residency changes."""
import math
import numpy as np
import torch
from PIL import Image
from api.param_defaults import CONTROLNET_ITEM_DEFAULTS as D
from .control import MossImageControl,MossControlStack


def prepare(model,records,configs,*,height,width,batch):
    if configs and len(records)!=len(configs):raise ValueError('Every MOSS Control entry requires a decoded condition image')
    if not records:return None,None,[]
    from core.extensions.controlnet_manager import controlnet_manager
    from .relora import file_digest
    from .vae_alignment import codec_contract
    entries=[];images=[];metadata=[]
    for record in records:
        if record.get('is_reference_guide') or record.get('prompt'):
            raise ValueError('MOSS Control does not implement reference guidance or separate Control prompts')
        image=record.get('image')
        if not isinstance(image,Image.Image):raise ValueError('MOSS Control requires a decoded RGB condition image')
        path=controlnet_manager._resolve_controlnet_path(record['model_path'])
        if path is None:raise ValueError('MOSS Control artifact was not found')
        strength=record.get('strength',D['strength']);start=record.get('start_step',D['start_step']);end=record.get('end_step',D['end_step'])
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or strength<0:
            raise ValueError('MOSS Control strength must be finite and nonnegative')
        if any(type(value) is not int or not 0<=value<=1000 for value in (start,end)) or start>end:
            raise ValueError('MOSS Control step range must be ordered integers in [0,1000]')
        labels={f'MMB{index:02d}':index for index in range(len(model.layers))}
        weights=record.get('layer_weights') or {}
        if not isinstance(weights,dict) or any(key not in labels or isinstance(value,bool) or not isinstance(value,(int,float))
                or not math.isfinite(value) or value<0 for key,value in weights.items()):
            raise ValueError('MOSS Control block weights require finite nonnegative MMB00..MMBxx entries')
        control=MossImageControl.load(path,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).requires_grad_(False).eval()
        pixels=np.array(image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS),dtype=np.float32)/255
        images.append(torch.from_numpy(pixels).permute(2,0,1)[None].repeat(batch,1,1,1))
        entries.append(dict(control=control,strength=strength,start=start,end=end,weights={labels[key]:value for key,value in weights.items()}))
        metadata.append(dict(path=str(path.resolve()),sha256=file_digest(path),format=control.artifact_format,strength=strength,
            start_step=start,end_step=end,layer_weights=weights,topology=control.topology,codec_geometry=control.codec_geometry))
    return MossControlStack(entries),images,metadata
