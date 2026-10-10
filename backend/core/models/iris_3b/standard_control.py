"""Independent native DiT control branch with zero image-block outputs."""
from copy import deepcopy
from dataclasses import replace
import math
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
        self.branch = IrisDiT(deepcopy(model.cfg))
        if self.base_contract["topology"] is not None:
            restore_topology(self.branch, deepcopy(self.base_contract["topology"]))
        if self.base_contract["global_summary"] is not None:
            install(self.branch, deepcopy(self.base_contract["global_summary"]))
        if init_from_base:
            state = model.state_dict()
            if set(state) != set(self.branch.state_dict()) or any(not value.is_floating_point() for value in state.values()):
                raise ValueError("Iris standard copied initialization requires a floating base")
            self.branch.load_state_dict(state)
        self.branch.requires_grad_(True)
        self.branch.final_layer.requires_grad_(False)
        self.branch.activation_checkpointing = "none"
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

    def context(self, images, *, strength):
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength):
            raise ValueError("Iris control strength requires a finite number")
        return IrisControlContext(self,self.encoder(images),strength)

    def prepare(self, context, noisy, time, text, mask, partition):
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
        for stream,blocks in (("blocks",self.branch.blocks),("pixel_blocks",self.branch.pixel_blocks or [])):
            for index,block in enumerate(blocks):
                name=f"{stream}.{index}"
                def capture(module, inputs, output, key=name):
                    image=output[0] if isinstance(output,tuple) else output
                    residuals[key]=self.outputs[key.replace(".","__")](image)
                handles.append(block.register_forward_hook(capture))
        try:
            self.branch(noisy,time,text,y_mask=mask,partition_input=partition)
        finally:
            for handle in reversed(handles):handle.remove()
        if set(residuals)!=set(self.target_widths):
            raise ValueError("Iris standard branch must execute every declared image block")
        return replace(context,block_residuals=residuals)
