"""Explicit Iris low-rank control contexts with checkpoint-local projection hooks."""
from dataclasses import dataclass,replace
import math
from torch import nn
from .control_conditioning import IrisControlEncoder,IrisLLLiteResidual


def target_projections(model):
    result={}
    for stream,blocks in (("blocks",model.blocks),("pixel_blocks",model.pixel_blocks or [])):
        for index,block in enumerate(blocks):
            prefix=f"{stream}.{index}"
            if stream=="blocks" and hasattr(block,"qkv"):
                owner=block
            else:owner=block.attn;prefix+=".attn"
            names=("qkv_x","q_proj_x","k_proj_x","v_proj_x") if hasattr(owner,"qkv_x") else ("qkv","q_proj","k_proj","v_proj")
            for name in names:
                module=getattr(owner,name,None)
                if module is not None:
                    width=getattr(module,"in_features",None)
                    if type(width) is not int or width<1:raise ValueError("Iris control projection lacks its native input width")
                    result[prefix+"."+name]=module
    if not result:raise ValueError("Iris control model has no native image attention projections")
    return result


class IrisLLLiteControl(nn.Module):
    def __init__(self,model,*,input_channels,conditioning_channels,rank):
        super().__init__()
        self.patch_size=model.cfg.patch_size
        self.control_dimensions=dict(input_channels=input_channels,conditioning_channels=conditioning_channels,rank=rank)
        from .control_artifacts import base_contract
        self.base_contract=base_contract(model)
        targets=target_projections(model)
        self.target_widths={name:module.in_features for name,module in targets.items()}
        self.encoder=IrisControlEncoder(input_channels=input_channels,conditioning_channels=conditioning_channels,patch_size=self.patch_size)
        self.residuals=nn.ModuleDict({name.replace(".","__"):IrisLLLiteResidual(hidden_dim=width,
            conditioning_channels=conditioning_channels,rank=rank) for name,width in self.target_widths.items()})
        self._target_keys={name:name.replace(".","__") for name in self.target_widths}
        if len(set(self._target_keys.values()))!=len(self._target_keys):raise ValueError("Iris control target keys collide")

    def context(self,images,*,strength):
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength):
            raise ValueError("Iris control strength requires a finite number")
        return IrisControlContext(self,self.encoder(images),strength)


@dataclass(frozen=True)
class IrisControlContext:
    network:IrisLLLiteControl
    field:object
    strength:float
    box:object=None

    def select(self,indices):return replace(self,field=self.field.select(indices))


def prepare_context(model,images,context,partition_input):
    if context is None:return None
    if not isinstance(context,IrisControlContext):raise ValueError("Iris control requires an explicit native context")
    from .control_conditioning import IrisControlField
    if not isinstance(context.network,IrisLLLiteControl) or not isinstance(context.field,IrisControlField):
        raise ValueError("Iris control context has invalid module/field ownership")
    from .control_artifacts import validate_base
    validate_base(context.network,model)
    p=model.cfg.patch_size
    if context.field.patch_size!=p or context.network.patch_size!=p:raise ValueError("Iris control patch size disagrees with base")
    widths={name:module.in_features for name,module in target_projections(model).items()}
    if widths!=context.network.target_widths:raise ValueError("Iris control targets disagree with base projections")
    if context.field.values.shape[0]!=images.shape[0] or context.field.values.device!=images.device:
        raise ValueError("Iris control requires an explicit matching batch/device")
    if isinstance(context.strength,bool) or not isinstance(context.strength,(int,float)) or not math.isfinite(context.strength):
        raise ValueError("Iris control strength requires a finite number")
    if context.box is not None and partition_input is None:
        raise ValueError("Iris control regions require explicit partition geometry")
    if partition_input is not None:
        if tuple(context.field.values.shape[-2:])!=(partition_input.full_height*p,partition_input.full_width*p):
            raise ValueError("Iris control full canvas disagrees with partition geometry")
        if context.box is not None and context.box!=partition_input.box:raise ValueError("Iris control region disagrees with partition")
        context=replace(context,box=partition_input.box)
    region,_=context.field._region(context.box,None)
    if tuple(region.shape[-2:])!=tuple(images.shape[-2:]):raise ValueError("Iris control region disagrees with image pixels")
    return context


def controlled_block(block,context,*,stream,index,grid):
    if context is None or context.strength==0:return block
    prefix=f"{stream}.{index}"
    single=stream=="blocks" and hasattr(block,"qkv")
    owner=block if single else block.attn
    if not single:prefix+=".attn"
    names=("qkv_x","q_proj_x","k_proj_x","v_proj_x") if hasattr(owner,"qkv_x") else ("qkv","q_proj","k_proj","v_proj")
    targets=[(prefix+"."+name,getattr(owner,name,None)) for name in names if getattr(owner,name,None) is not None]
    def execute(*args):
        tokens=context.field.main_tokens(context.box,grid)
        text_prefix=args[1].shape[1] if single else 0
        handles=[]
        try:
            for name,module in targets:
                layer=context.network.residuals[context.network._target_keys[name]]
                def inject(projection,inputs,_layer=layer):
                    hidden=inputs[0]
                    delta=_layer(hidden,tokens,prefix_tokens=text_prefix)
                    return (hidden+context.strength*delta,*inputs[1:])
                handles.append(module.register_forward_pre_hook(inject))
            return block(*args)
        finally:
            for handle in reversed(handles):handle.remove()
    return execute
