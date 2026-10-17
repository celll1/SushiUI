"""Native image-token Control residuals; artifacts are distinct from SD LLLite."""
import json
import math
import torch
from torch import nn
from torch.nn import functional as F
from api.param_defaults import TRAINING_DEFAULTS as D
from .model import CONFIG_FIELDS

FORMAT='moss-image-control-v1'


class MossImageControl(nn.Module):
    def __init__(self,config,*,rank=None,conditioning_channels=None):
        super().__init__()
        from core.training.lllite_module import LLLiteConditioningEncoder,LLLiteLinearLayers
        self.native_config={key:config[key] for key in CONFIG_FIELDS}
        self.rank=D['lllite_rank'] if rank is None else rank
        self.conditioning_channels=D['lllite_conditioning_channels'] if conditioning_channels is None else conditioning_channels
        if any(type(value) is not int or value<1 for value in (self.rank,self.conditioning_channels)):
            raise ValueError('MOSS Control rank and conditioning channels must be positive integers')
        self.encoder=LLLiteConditioningEncoder(conditioning_channels=self.conditioning_channels)
        self.blocks=nn.ModuleList([LLLiteLinearLayers(config['dim'],self.conditioning_channels,self.rank)
            for _ in range(config['num_layers'])])

    def encode(self,images,*,batch,height,width):
        if images is None or images.ndim!=4 or images.shape[:2]!=(batch,3) or images.shape[-2:]!=(height*16,width*16):
            raise ValueError('MOSS Control requires aligned RGB [B,3,H*16,W*16] conditions')
        if not torch.isfinite(images).all() or torch.any((images<0)|(images>1)):
            raise ValueError('MOSS Control conditions must be finite in [0,1]')
        reference=next(self.parameters())
        pixels=images.to(device=reference.device,dtype=reference.dtype)*2-1
        if min(pixels.shape[-2:])<32:
            pixels=F.interpolate(pixels,scale_factor=2,mode='bilinear',align_corners=False)
        with torch.autocast(device_type=reference.device.type,enabled=False):features=self.encoder(pixels)
        return F.interpolate(features,size=(height,width),mode='bilinear',align_corners=False)

    def select_batch(self,features,index):return features[index:index+1]

    def image_residual(self,image,features,index):
        with torch.autocast(device_type=image.device.type,enabled=False):
            return self.blocks[index](image.to(next(self.parameters()).dtype),features)

    def apply_block(self,tokens,features,index,height,width,strength):
        count=height*width
        image=tokens[:,:count]
        # Resize in two spatial dimensions before the shared primitive flattens.
        residual=self.image_residual(image,features,index)
        return torch.cat((image+residual.to(image.dtype)*strength,tokens[:,count:]),dim=1)

    def save(self,path,*,step=0,epoch=0,extra_metadata=None):
        import os
        from pathlib import Path
        from safetensors.torch import save_file
        if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in self.state_dict().values()):
            raise ValueError('MOSS Control artifacts require finite FP32 parameters')
        metadata=dict(extra_metadata or {},format=FORMAT,model_type='moss_image',moss_control_config=json.dumps(self.native_config,sort_keys=True),
            rank=str(self.rank),conditioning_channels=str(self.conditioning_channels),step=str(step),epoch=str(epoch))
        path=Path(path);temporary=path.with_name(path.name+'.tmp')
        try:
            save_file({key:value.detach().cpu().contiguous() for key,value in self.state_dict().items()},str(temporary),metadata=metadata)
            os.replace(temporary,path)
        finally:temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls,path,config,*,device='cpu'):
        from safetensors import safe_open, SafetensorError
        from safetensors.torch import load_file
        try:
            with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        except (SafetensorError,OSError) as exc:raise ValueError('Invalid MOSS Control artifact header') from exc
        expected={key:config[key] for key in CONFIG_FIELDS}
        if metadata.get('format')!=FORMAT or json.loads(metadata.get('moss_control_config','null'))!=expected:
            raise ValueError('MOSS Control artifact format/native model identity mismatch')
        try:rank=int(metadata['rank']);channels=int(metadata['conditioning_channels'])
        except (KeyError,ValueError,TypeError) as exc:raise ValueError('Invalid MOSS Control rank/channel metadata') from exc
        control=cls(config,rank=rank,conditioning_channels=channels)
        values=load_file(str(path))
        if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in values.values()):
            raise ValueError('MOSS Control artifacts require finite FP32 parameters')
        control.load_state_dict(values,strict=True)
        return control.to(device)


class MossControlStack(nn.Module):
    def __init__(self,entries):
        super().__init__()
        self.controls=nn.ModuleList([entry['control'] for entry in entries])
        self.entries=entries
        self.native_config=self.controls[0].native_config
        self.position=0

    def set_step(self,index,total):self.position=1000*index/total

    def encode(self,images,*,batch,height,width):
        return [control.encode(image,batch=batch,height=height,width=width)
            if entry['start']<=self.position<entry['end'] and entry['strength'] else None
            for control,image,entry in zip(self.controls,images,self.entries)]

    def select_batch(self,features,index):
        return [None if value is None else value[index:index+1] for value in features]

    def apply_block(self,tokens,features,index,height,width,strength):
        image=tokens[:,:height*width];output=image
        for control,entry,feature in zip(self.controls,self.entries,features):
            scale=strength*entry['strength']*entry['weights'].get(index,1.)
            if feature is not None and scale:
                output=output+control.image_residual(image,feature,index).to(image.dtype)*scale
        return torch.cat((output,tokens[:,height*width:]),dim=1)


def validate_control(model,control,images,strength,height,width,batch):
    if control is None:
        if images is not None:raise ValueError('MOSS condition images require a native Control module')
        return None
    if getattr(model,'_residual_unet_spec',None) is not None:
        raise ValueError('MOSS Control with U-Net grids is not accepted yet')
    if not isinstance(control,(MossImageControl,MossControlStack)) or control.native_config!={key:model.config[key] for key in CONFIG_FIELDS}:
        raise ValueError('MOSS Control native model identity mismatch')
    if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or strength<0:
        raise ValueError('MOSS Control strength must be finite and nonnegative')
    if next(control.parameters()).device!=next(model.parameters()).device:
        raise ValueError('MOSS Control and DiT must reside on the same device')
    return control.encode(images,batch=batch,height=height,width=width)
