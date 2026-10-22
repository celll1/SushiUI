"""Iris request-owned frozen generation placement and encoder-phase suspension."""
import torch
from api.param_defaults import GENERATION_DEFAULTS
from .training_memory import block_layers

KEYS=("enable_block_swap","blocks_to_swap","use_pinned_memory","block_swap_h2d_only","block_swap_ring_size")


def require_cuda(device):
    if torch.device(device).type!="cuda":raise ValueError("Iris generation Block Swap requires CUDA")


def validate(model,params,device):
    values={key:params.get(key,GENERATION_DEFAULTS[key]) for key in KEYS}
    if type(values["enable_block_swap"]) is not bool:raise ValueError("Iris enable_block_swap requires a boolean")
    if not values["enable_block_swap"]:return values
    count=len(block_layers(model))
    amount=values["blocks_to_swap"]
    if type(amount) is not int or not 0<=amount<count:
        raise ValueError(f"Iris generation blocks_to_swap must be between 0 and {count-1}")
    for key in ("use_pinned_memory","block_swap_h2d_only"):
        if type(values[key]) is not bool:raise ValueError(f"Iris {key} requires a boolean")
    ring=values["block_swap_ring_size"]
    if type(ring) is not int or ring<1:raise ValueError("Iris generation block_swap_ring_size must be a positive integer")
    if amount:
        require_cuda(device)
        if getattr(model,"_layer_offload_conductor",None) is not None or getattr(model,"_block_offloader",None) is not None:
            raise ValueError("Iris generation Block Swap cannot replace an existing conductor")
    return values


def conductor_factory(**kwargs):
    from core.memory_management import FrozenModuleOffloadConductor
    return FrozenModuleOffloadConductor(**kwargs)


class ModelPlacement:
    def __init__(self,model,params,device):
        self.model=model;self.device=torch.device(device)
        self.values=validate(model,params,device)
        self.swapped=self.values["enable_block_swap"] and self.values["blocks_to_swap"]>0
        self.conductor=None;self.active=False
        self.previous_offloader=model.__dict__.get("_block_offloader")

    def __enter__(self):return self

    def __exit__(self,*error):self.release()

    def stage(self):
        if self.active:return
        try:
            if self.swapped:
                self.conductor=conductor_factory(root=self.model,modules=block_layers(self.model),
                    blocks_to_swap=self.values["blocks_to_swap"],device=self.device,
                    use_pinned_memory=self.values["use_pinned_memory"],ring_size=self.values["block_swap_ring_size"])
                self.model._block_offloader=self.conductor
                self.conductor.register_hooks()
            else:self.model.to(self.device)
            self.active=True
        except BaseException:
            self.release();raise

    def release(self):
        try:
            if self.conductor is not None:self.conductor.cleanup()
        finally:
            self.conductor=None;self.active=False
            if self.previous_offloader is None:self.model.__dict__.pop("_block_offloader",None)
            else:self.model._block_offloader=self.previous_offloader
            self.model.to("cpu")

    def suspend(self):
        active=self.active
        self.release()
        return active
