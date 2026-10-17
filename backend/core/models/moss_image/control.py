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
        if min(images.shape[-2:])<32:raise ValueError('MOSS Control conditions require both dimensions >=32')
        reference=next(self.parameters())
        features=self.encoder(images.to(device=reference.device,dtype=reference.dtype)*2-1)
        return F.interpolate(features,size=(height,width),mode='bilinear',align_corners=False)

    def apply_block(self,tokens,features,index,height,width,strength):
        count=height*width
        image=tokens[:,:count]
        # Resize in two spatial dimensions before the shared primitive flattens.
        residual=self.blocks[index](image.to(next(self.parameters()).dtype),features)
        return torch.cat((image+residual.to(image.dtype)*strength,tokens[:,count:]),dim=1)

    def save(self,path,*,step=0,epoch=0):
        from safetensors.torch import save_file
        if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in self.state_dict().values()):
            raise ValueError('MOSS Control artifacts require finite FP32 parameters')
        metadata=dict(format=FORMAT,model_type='moss_image',moss_control_config=json.dumps(self.native_config,sort_keys=True),
            rank=str(self.rank),conditioning_channels=str(self.conditioning_channels),step=str(step),epoch=str(epoch))
        save_file({key:value.detach().cpu().contiguous() for key,value in self.state_dict().items()},str(path),metadata=metadata)

    @classmethod
    def load(cls,path,config,*,device='cpu'):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        expected={key:config[key] for key in CONFIG_FIELDS}
        if metadata.get('format')!=FORMAT or json.loads(metadata.get('moss_control_config','null'))!=expected:
            raise ValueError('MOSS Control artifact format/native model identity mismatch')
        control=cls(config,rank=int(metadata['rank']),conditioning_channels=int(metadata['conditioning_channels']))
        values=load_file(str(path))
        if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in values.values()):
            raise ValueError('MOSS Control artifacts require finite FP32 parameters')
        control.load_state_dict(values,strict=True)
        return control.to(device)


def validate_control(model,control,images,strength,height,width,batch):
    if control is None:
        if images is not None:raise ValueError('MOSS condition images require a native Control module')
        return None
    if getattr(model,'_residual_unet_spec',None) is not None:
        raise ValueError('MOSS Control with U-Net grids is not accepted yet')
    if not isinstance(control,MossImageControl) or control.native_config!={key:model.config[key] for key in CONFIG_FIELDS}:
        raise ValueError('MOSS Control native model identity mismatch')
    if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or strength<0:
        raise ValueError('MOSS Control strength must be finite and nonnegative')
    if next(control.parameters()).device!=next(model.parameters()).device:
        raise ValueError('MOSS Control and DiT must reside on the same device')
    return control.encode(images,batch=batch,height=height,width=width)
