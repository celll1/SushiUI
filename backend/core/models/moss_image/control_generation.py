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
        if not isinstance(image,(Image.Image,np.ndarray,torch.Tensor)):raise ValueError('MOSS Control requires a decoded condition image')
        path=controlnet_manager._resolve_controlnet_path(record['model_path'])
        if path is None:raise ValueError('MOSS Control artifact was not found')
        strength=record.get('strength',D['strength']);start=record.get('start_step',D['start_step']);end=record.get('end_step',D['end_step'])
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or strength<0:
            raise ValueError('MOSS Control strength must be finite and nonnegative')
        if any(type(value) is not int or not 0<=value<=1000 for value in (start,end)) or start>end:
            raise ValueError('MOSS Control step range must be ordered integers in [0,1000]')
        labels={f'MMB{index:02d}':index for index in range(len(model.layers))};labels['GLOBAL']='GLOBAL'
        weights=record.get('layer_weights') or {}
        if not isinstance(weights,dict) or any(key not in labels or isinstance(value,bool) or not isinstance(value,(int,float))
                or not math.isfinite(value) or value<0 for key,value in weights.items()):
            raise ValueError('MOSS Control block weights require finite nonnegative MMB00..MMBxx or GLOBAL entries')
        control=MossImageControl.load(path,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).requires_grad_(False).eval()
        from .control_global import bind
        bind(control,model)
        if record.get('required_conditioning_mode') not in (None,control.conditioning_mode):
            raise ValueError('MOSS Control conditioning mode does not match the automatic canvas input')
        gate=record.get('spatial_gate')
        if gate is not None:
            gate=torch.as_tensor(gate,dtype=torch.float32)
            if gate.shape!=(height,width) or not torch.isfinite(gate).all() or torch.any((gate<0)|(gate>1)):
                raise ValueError('MOSS Control spatial gate must match the canvas and lie in [0,1]')
            gate=gate[None,None]
        pixels=condition_pixels(image,control,height=height,width=width)
        images.append(pixels.repeat(batch,1,1,1))
        entries.append(dict(control=control,strength=strength,start=start,end=end,spatial_gate=gate,global_weight=weights.get('GLOBAL',1.),weights={labels[key]:value for key,value in weights.items() if key!='GLOBAL'}))
        metadata.append(dict(path=str(path.resolve()),sha256=file_digest(path),format=control.artifact_format,strength=strength,
            start_step=start,end_step=end,layer_weights=weights,topology=control.topology,codec_geometry=control.codec_geometry,
            conditioning_mode=control.conditioning_mode,input_channels=control.input_channels))
        references=getattr(control,'_moss_reference_training',None)
        if references is not None:metadata[-1]['reference_training']=references
        convrot=getattr(control,'_moss_convrot_record',None)
        if convrot is not None:metadata[-1]['convrot_base_forward']=dict(base_function=convrot['base_function'],target_count=len(convrot['targets']))
        fp8=getattr(control,'_moss_fp8_record',None)
        if fp8 is not None:metadata[-1]['fp8_base']=dict(dtype=fp8['dtype'],material_dtype=fp8['material_dtype'],function_sha256=fp8['function_sha256'])
    return MossControlStack(entries),images,metadata


def condition_pixels(image,control,*,height,width):
    channels=control.input_channels
    if isinstance(image,Image.Image):
        if channels==4 and image.mode!='RGBA':
            raise ValueError('MOSS outpaint Control requires an explicit known-mask alpha channel')
        rgb=image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
        value=np.array(rgb,dtype=np.float32)/255
        if channels==4:
            mask=image.getchannel('A').resize((width,height),Image.Resampling.NEAREST)
            value=np.concatenate((value,np.array(mask,dtype=np.float32)[...,None]/255),axis=-1)
        result=torch.from_numpy(value).permute(2,0,1)[None]
    elif isinstance(image,np.ndarray):
        if image.shape!=(height,width,channels):raise ValueError('MOSS prebuilt condition must match target HWC geometry')
        value=image.astype(np.float32)
        if image.dtype==np.uint8:value=value/255
        result=torch.from_numpy(value).permute(2,0,1)[None]
    else:
        result=image.detach().to(device='cpu',dtype=torch.float32)
    if result.shape!=(1,channels,height,width) or not torch.isfinite(result).all() or torch.any((result<0)|(result>1)):
        raise ValueError('MOSS prepared condition must be finite [1,C,H,W] in [0,1]')
    return result
