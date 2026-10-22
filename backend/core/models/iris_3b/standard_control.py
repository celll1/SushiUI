"""Independent native DiT control branch with zero image-block outputs."""
from copy import deepcopy
from dataclasses import replace
import math
import torch
from contextlib import nullcontext
from torch import nn
from .control_conditioning import IrisControlEncoder
from .control_network import IrisControlContext


class IrisStandardControl(nn.Module):
    def __init__(self, model, *, input_channels, conditioning_channels, init_from_base):
        super().__init__()
        if type(init_from_base) is not bool:
            raise ValueError("Iris standard initialization requires a boolean")
        from .vendor.models import IrisDiT
        from .residual_unet import restore_topology
        from .partition_global import install
        from .control_artifacts import base_contract
        self.base_contract = base_contract(model)
        self.patch_size = model.cfg.patch_size
        self.control_dimensions = dict(input_channels=input_channels, conditioning_channels=conditioning_channels)
        with torch.device("meta") if init_from_base else nullcontext():
            self.branch = IrisDiT(deepcopy(model.cfg))
            if self.base_contract["topology"] is not None:
                restore_topology(self.branch, deepcopy(self.base_contract["topology"]))
            if self.base_contract["global_summary"] is not None:
                install(self.branch, deepcopy(self.base_contract["global_summary"]))
        if init_from_base:
            from .quantization import copied_native_state
            copied=copied_native_state(model,self.branch.state_dict())
            self.branch.load_state_dict(copied,assign=True)
        self.branch.requires_grad_(True)
        self.branch.final_layer.requires_grad_(False)
        self.branch.activation_checkpointing = "none"
        self.checkpoint_conditioning = False
        self.encoder = IrisControlEncoder(input_channels=input_channels,
            conditioning_channels=conditioning_channels, patch_size=self.patch_size)
        self.main_input = nn.Linear(conditioning_channels, model.cfg.hidden_size)
        self.pixel_input = nn.Linear(conditioning_channels, model.cfg.pixel.hidden_size) if model.pixel_blocks is not None else None
        self.target_widths = {f"blocks.{index}":model.cfg.hidden_size for index in range(len(model.blocks))}
        self.target_widths.update({f"pixel_blocks.{index}":model.cfg.pixel.hidden_size for index in range(len(model.pixel_blocks or []))})
        self.outputs = nn.ModuleDict({name.replace(".", "__"):nn.Linear(width, width) for name,width in self.target_widths.items()})
        for layer in self.outputs.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if init_from_base:self.to(dtype=next(self.branch.parameters()).dtype)

    def enable_gradient_checkpointing(self):
        self.branch.activation_checkpointing = "full"
        self.checkpoint_conditioning = True

    def disable_gradient_checkpointing(self):
        self.branch.activation_checkpointing = "none"
        self.checkpoint_conditioning = False

    def context(self, images, *, strength):
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength):
            raise ValueError("Iris control strength requires a finite number")
        if self.checkpoint_conditioning and self.training and torch.is_grad_enabled():
            from .checkpointing import run_region
            from .control_conditioning import IrisControlField
            values=run_region(self.branch,lambda value:self.encoder(value).values,(images,),"full",0,1)
            field=IrisControlField(values,self.patch_size)
        else:field=self.encoder(images)
        return IrisControlContext(self,field,strength)

    def prepare(self, context, noisy, time, text, mask, partition,*,tread_config=None,tread_indices=None,block_skip_config=None,block_skip_state=None,blockskip_config=None):
        residuals = {}
        handles = []
        field = context.field
        def main_embedding(module, inputs, output):
            return output + self.main_input(field.main_tokens(context.box))
        def pixel_embedding(module, inputs, output):
            return output + self.pixel_input(field.pixel_tokens(context.box))
        handles.append(self.branch.s_embedder.register_forward_hook(main_embedding))
        if self.pixel_input is not None:
            handles.append(self.branch.pixel_embedder.register_forward_hook(pixel_embedding))
        def capture(key,image):
            residuals[key]=self.outputs[key.replace(".","__")](image)
        try:
            self.branch(noisy,time,text,y_mask=mask,partition_input=partition,block_capture=capture,
                **({"tread_config":tread_config,"tread_indices":tread_indices} if tread_config is not None else {}),
                **({"block_skip_config":block_skip_config,"block_skip_state":block_skip_state} if block_skip_config is not None else {}),
                **({"blockskip_config":blockskip_config} if blockskip_config is not None else {}))
        finally:
            for handle in reversed(handles):handle.remove()
        if set(residuals)!=set(self.target_widths):
            raise ValueError("Iris standard branch must execute every declared image block")
        return replace(context,block_residuals=dict(residuals))
