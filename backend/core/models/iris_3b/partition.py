"""Iris patch-canvas coordinates shared by DiT and compacted PiT attention."""
from dataclasses import dataclass
import torch
from core.training.partition import DiTPartitionAdapter,PartitionBox,PartitionTopology


@dataclass(frozen=True)
class IrisPartitionInput:
    full_height:int
    full_width:int
    box:PartitionBox
    full_pixels:torch.Tensor | None = None


def validate_input(value,grid=None):
    if not isinstance(value,IrisPartitionInput):
        raise ValueError('Iris partition input requires patch-canvas geometry')
    h,w,box=value.full_height,value.full_width,value.box
    if not isinstance(box,PartitionBox) or any(type(n) is not int for n in
            (h,w,box.top,box.left,box.bottom,box.right)):
        raise ValueError('Iris partition coordinates require integers')
    if not (0<=box.top<box.bottom<=h and 0<=box.left<box.right<=w):
        raise ValueError('Iris partition lies outside the full patch canvas')
    if grid is not None and tuple(grid)!=(box.height,box.width):
        raise ValueError('Iris partition input pixels disagree with patch coordinates')
    return value


class IrisPartitionAdapter(DiTPartitionAdapter):
    topology=PartitionTopology(prefix_attends_target=True,global_position_ids=True,input_token_multiple=1)

    def build_fixed_plan(self,height,width,**kwargs):
        return super().build_fixed_plan(height,width,allow_odd_sides=True,**kwargs)

    def position_ids(self,full_height,full_width,box,*,device=None):
        validate_input(IrisPartitionInput(full_height,full_width,box))
        y,x=torch.meshgrid(torch.arange(box.top,box.bottom,device=device),
            torch.arange(box.left,box.right,device=device),indexing='ij')
        return torch.stack((y.flatten(),x.flatten()),dim=-1)


def region_rope(model,grid,device,stream,partition_input=None):
    fetch=model._fetch_rope_img if stream=='main' else model._fetch_rope_pix if stream=='pixel' else None
    if fetch is None:raise ValueError('Unknown Iris partition stream')
    if partition_input is None:return fetch(grid,device)
    value=validate_input(partition_input);box=value.box
    h,w=grid
    if any(type(n) is not int or n<1 for n in grid) or box.height%h or box.width%w:
        raise ValueError('Iris partition grid must divide its input patch extent')
    fh,fw=box.height//h,box.width//w
    if box.top%fh or box.left%fw or value.full_height%fh or value.full_width%fw:
        raise ValueError('Iris partition must align with cumulative U-Net factors')
    full_grid=(value.full_height//fh,value.full_width//fw)
    full=fetch(full_grid,device)
    # Full-canvas aspect/centering must survive the local crop at every level.
    return full.reshape(*full_grid,-1)[box.top//fh:box.bottom//fh,
        box.left//fw:box.right//fw].reshape(h*w,-1)
