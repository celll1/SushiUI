"""Average effective dense ReLoRA weights across adapter basis changes."""
from contextlib import contextmanager
import torch
from core.training.ema_stash import EmaParameterStash


@torch.no_grad()
def effective_weight(layer):
    weight=layer.original_module.weight.detach().float().clone()
    up=layer.lora_up.weight.detach().to(device=weight.device,dtype=torch.float32)
    down=layer.lora_down.weight.detach().to(device=weight.device,dtype=torch.float32)
    return weight.addmm_(up,down,beta=1.,alpha=float(layer.scale))


def setup(owner):
    targets={"iris_relora_dense."+name:layer for name,layer in owner.lora_layers.items()
             if all(hasattr(layer,key) for key in ("original_module","lora_up","lora_down"))}
    factor_ids={id(param) for layer in targets.values()
                for module in (layer.lora_up,layer.lora_down) for param in module.parameters()}
    base_ids={id(layer.original_module.weight) for layer in targets.values()}
    order=[(name,param) for name,param in owner._ema_param_order
           if id(param) not in factor_ids|base_ids]
    shadow={name:owner.ema_shadow[name] for name,_ in order}
    for name,layer in targets.items():
        param=layer.original_module.weight
        order.append((name,param))
        device=param.device if owner.ema_device=="cuda" else torch.device("cpu")
        shadow[name]=effective_weight(layer).to(device=device,copy=True)
    owner._iris_relora_ema_targets=targets
    owner._ema_param_order=order
    owner.ema_shadow=shadow
    count=sum(value.numel() for value in shadow.values())
    print(f"{owner.log_prefix} Iris ReLoRA dense EMA: {count*4/1024**3:.3f} GiB FP32 shadow")


@torch.no_grad()
def update(owner):
    owner._ema_step_counter+=1
    if owner._ema_step_counter%owner.ema_update_every:
        return
    decay=owner.ema_decay**owner.ema_update_every
    for name,param in owner._ema_param_order:
        layer=owner._iris_relora_ema_targets.get(name)
        value=effective_weight(layer) if layer is not None else param.detach().float()
        shadow=owner.ema_shadow[name]
        value=value.to(device=shadow.device,non_blocking=shadow.device.type=="cuda")
        shadow.mul_(decay).add_(value,alpha=1.-decay)


@contextmanager
def zero_adapter_ups(owner):
    parameters=[(name,layer.lora_up.weight) for name,layer in owner._iris_relora_ema_targets.items()]
    stash=EmaParameterStash(parameters)
    try:
        stash.capture();stash.mutating=True
        with torch.no_grad():
            for _,param in parameters:
                param.zero_()
        yield
    finally:
        stash.restore();stash.close()


def validate_shadow(owner,saved):
    expected={name:param for name,param in owner._ema_param_order}
    values=saved.get("shadow") if isinstance(saved,dict) else None
    if not isinstance(values,dict) or set(values)!=set(expected):
        raise ValueError("Iris ReLoRA EMA requires the complete dense effective-weight shadow")
    for name,param in expected.items():
        value=values[name]
        if (not torch.is_tensor(value) or value.dtype!=torch.float32
                or value.shape!=param.shape or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid Iris ReLoRA dense EMA tensor: {name}")


def restore(owner,path,step):
    if not path.is_file():
        print(f"{owner.log_prefix} No Iris ReLoRA EMA state at step {step}; initializing from live weights")
        return False
    saved=torch.load(path,map_location="cpu",weights_only=True)
    validate_shadow(owner,saved)
    counter=saved.get("step_counter")
    if type(counter) is not int or counter<0:
        raise ValueError("Iris ReLoRA EMA state has an invalid update counter")
    shadow={name:saved["shadow"][name].to(device=param.device if owner.ema_device=="cuda" else "cpu")
            for name,param in owner._ema_param_order}
    owner.ema_shadow=shadow
    owner._ema_step_counter=counter
    print(f"{owner.log_prefix} Restored Iris ReLoRA dense EMA ({len(shadow)} tensors) from {path.name}")
    return True
