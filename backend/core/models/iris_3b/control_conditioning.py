"""Full-canvas RGB control fields for native trunk and per-patch PiT tokens."""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from core.training.lllite_module import LLLiteLinearLayers
from .partition import IrisPartitionInput,validate_input
from core.training.partition import PartitionBox


def positive_integer(value,name):
    if type(value) is not int or value<1:raise ValueError(f"Iris control {name} requires a positive integer")
    return value


@dataclass(frozen=True)
class IrisControlField:
    values:torch.Tensor
    patch_size:int

    def __post_init__(self):
        p=positive_integer(self.patch_size,"patch_size")
        v=self.values
        if (not isinstance(v,torch.Tensor) or v.ndim!=4 or min(v.shape)<1 or not v.is_floating_point()
                or not torch.isfinite(v).all() or any(n%p for n in v.shape[-2:])):
            raise ValueError("Iris control field requires finite patch-aligned BCHW features")

    def _region(self,box,grid):
        v,p=self.values,self.patch_size
        h,w=v.shape[-2]//p,v.shape[-1]//p
        box=PartitionBox(0,0,h,w) if box is None else box
        validate_input(IrisPartitionInput(h,w,box))
        if grid is None:grid=(box.height,box.width)
        if (not isinstance(grid,(tuple,list)) or len(grid)!=2 or any(type(n) is not int or n<1 for n in grid)
                or box.height%grid[0] or box.width%grid[1]):
            raise ValueError("Iris control grid requires integer coarsening of its global patch region")
        return v[...,p*box.top:p*box.bottom,p*box.left:p*box.right],tuple(grid)

    def main_tokens(self,box=None,grid=None):
        region,grid=self._region(box,grid)
        return F.adaptive_avg_pool2d(region,grid).flatten(2).transpose(1,2)

    def pixel_tokens(self,box=None,grid=None):
        region,(h,w)=self._region(box,grid);p=self.patch_size
        b,c=region.shape[:2];fine_h,fine_w=region.shape[-2]//p,region.shape[-1]//p
        # PiT coarsens the patch grid while retaining each intra-patch pixel slot.
        slots=region.reshape(b,c,fine_h,p,fine_w,p).permute(0,3,5,1,2,4).reshape(b*p*p,c,fine_h,fine_w)
        pooled=F.adaptive_avg_pool2d(slots,(h,w))
        return pooled.reshape(b,p,p,c,h,w).permute(0,4,5,1,2,3).reshape(b*h*w,p*p,c)

    def select(self,indices):
        if (not isinstance(indices,torch.Tensor) or indices.ndim!=1 or indices.numel()<1 or indices.dtype!=torch.long
                or (indices<0).any() or (indices>=self.values.shape[0]).any()):
            raise ValueError("Iris control selection requires valid nonempty long batch indices")
        return IrisControlField(self.values[indices.to(self.values.device)],self.patch_size)


class IrisControlEncoder(nn.Module):
    def __init__(self,*,input_channels,conditioning_channels,patch_size):
        super().__init__()
        if type(input_channels) is not int or input_channels not in (3,4):
            raise ValueError("Iris control input_channels requires RGB or RGB plus known mask")
        c=positive_integer(conditioning_channels,"conditioning_channels")
        self.patch_size=positive_integer(patch_size,"patch_size");self.input_channels=input_channels
        self.layers=nn.Sequential(nn.Conv2d(input_channels,c,3,padding=1),nn.ReLU(),nn.Conv2d(c,c,1),nn.ReLU())

    def forward(self,images):
        if (not isinstance(images,torch.Tensor) or images.ndim!=4 or images.shape[1]!=self.input_channels
                or min(images.shape)<1 or not images.is_floating_point() or not torch.isfinite(images).all()
                or (images<0).any() or (images>1).any() or any(n%self.patch_size for n in images.shape[-2:])):
            raise ValueError("Iris control requires finite patch-aligned BCHW RGB[/known-mask] in [0,1]")
        rgb=2*images[:,:3]-1
        normalized=rgb if self.input_channels==3 else torch.cat((rgb,images[:,3:4]),dim=1)
        return IrisControlField(self.layers(normalized),self.patch_size)


class IrisLLLiteResidual(LLLiteLinearLayers):
    def __init__(self,*,hidden_dim,conditioning_channels,rank):
        super().__init__(positive_integer(hidden_dim,"hidden_dim"),
            positive_integer(conditioning_channels,"conditioning_channels"),positive_integer(rank,"rank"))

    def forward(self,hidden,condition,*,prefix_tokens=0):
        if (type(prefix_tokens) is not int or prefix_tokens<0 or not isinstance(hidden,torch.Tensor)
                or not isinstance(condition,torch.Tensor) or hidden.ndim!=3 or condition.ndim!=3
                or hidden.shape[0]!=condition.shape[0] or hidden.shape[1]-prefix_tokens!=condition.shape[1]
                or min(condition.shape)<1 or hidden.shape[2]!=self.down.in_features
                or condition.shape[2]!=self.mid.in_features-self.down.out_features
                or not hidden.is_floating_point() or not condition.is_floating_point()
                or hidden.device!=condition.device):
            raise ValueError("Iris LLLite requires matching native image-token features and an explicit text prefix")
        image=hidden[:,prefix_tokens:]
        residual=self.up(self.mid(torch.cat((condition.to(image.dtype),self.down(image)),dim=-1)))
        return F.pad(residual,(0,0,prefix_tokens,0)) if prefix_tokens else residual
