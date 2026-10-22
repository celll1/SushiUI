"""Named pending gradients for checkpoints inside an exposure GAS window."""

import os
import math
from pathlib import Path

import torch


def named_parameters(trainer, optimizers):
    names = trainer._build_ema_param_name_map()
    result = {}
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if id(parameter) not in names:
                    raise ValueError("Exposure resume requires named optimizer parameters")
                if names[id(parameter)] in result and result[names[id(parameter)]] is not parameter:
                    raise ValueError("Exposure parameter names must be unique")
                result[names[id(parameter)]] = parameter
    return result


def save_pending(trainer, optimizers, step):
    if not getattr(trainer, "_concept_multiplier_active", False):
        return None
    if getattr(trainer, "is_ming_image_01", False):
        # Native Ming's optimizer payload already owns gradients and scaler.
        return None
    parameters = named_parameters(trainer, optimizers)
    gradients = {name: p.grad.detach().cpu() for name, p in parameters.items() if p.grad is not None}
    if not gradients:
        return None
    file = trainer.output_dir / f"{trainer.run_name}_step_{step:06d}_gradients.pt"
    pending = file.with_suffix(".pt.tmp")
    scaler = getattr(trainer, "grad_scaler", None)
    payload = {"version": 1, "step": step, "gas": trainer._grad_accum_steps,
               "gradients": gradients, "shapes": {name: list(p.shape) for name, p in parameters.items()},
               "scaler": scaler.state_dict() if getattr(trainer, "use_grad_scaler", False) else None}
    try:
        with pending.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, file)
    finally:
        pending.unlink(missing_ok=True)
    return {"version": 1, "file": file.name, "step": step, "size": file.stat().st_size,
            "gas": trainer._grad_accum_steps, "parameter_count": len(gradients)}


def validate_pending(parameters, reference, file, *, gas=None, use_grad_scaler=None):
    if (not isinstance(reference,dict) or set(reference)!={'version','file','step','size','gas','parameter_count'}
            or type(reference['version']) is not int or reference['version']!=1
            or any(type(reference[key]) is not int or reference[key]<0 for key in ('step','size','gas','parameter_count'))
            or reference['gas']<1 or reference['parameter_count']<1):
        raise ValueError('Invalid exposure gradient checkpoint reference')
    name=reference['file'];suffix=f"_step_{reference['step']:06d}_gradients.pt"
    if not isinstance(name,str) or not name.endswith(suffix) or Path(name).name!=name:
        raise ValueError('Invalid exposure gradient checkpoint reference')
    file=Path(file)
    if file.name!=name or file.stat().st_size!=reference['size']:
        raise ValueError('Exposure gradient checkpoint size/name mismatch')
    saved=torch.load(file,map_location='cpu',weights_only=True)
    if (not isinstance(saved,dict) or set(saved)!={'version','step','gas','gradients','shapes','scaler'}
            or any(type(saved[key]) is not int for key in ('version','step','gas'))
            or saved['version']!=1 or saved['step']!=reference['step'] or saved['gas']!=reference['gas']
            or gas is not None and saved['gas']!=gas
            or saved['shapes']!={name:list(p.shape) for name,p in parameters.items()}
            or not isinstance(saved['gradients'],dict) or len(saved['gradients'])!=reference['parameter_count']):
        raise ValueError('Exposure gradient checkpoint settings or parameters changed')
    for name,gradient in saved['gradients'].items():
        if (name not in parameters or not torch.is_tensor(gradient)
                or list(gradient.shape)!=saved['shapes'][name] or gradient.dtype!=parameters[name].dtype
                or not torch.isfinite(gradient).all()):
            raise ValueError('Invalid exposure pending gradient')
    if use_grad_scaler is not None and (saved['scaler'] is not None)!=bool(use_grad_scaler):
        raise ValueError('Cannot change GradScaler with pending exposure gradients')
    if saved['scaler'] is not None:
        probe=torch.amp.GradScaler('cpu')
        if (not isinstance(saved['scaler'],dict) or set(saved['scaler'])!=set(probe.state_dict())
                or any(type(value) not in (int,float) or not math.isfinite(value) for value in saved['scaler'].values())
                or saved['scaler']['scale']<=0 or saved['scaler']['growth_factor']<=1
                or not 0<saved['scaler']['backoff_factor']<1
                or type(saved['scaler']['growth_interval']) is not int or saved['scaler']['growth_interval']<1
                or type(saved['scaler']['_growth_tracker']) is not int or saved['scaler']['_growth_tracker']<0):
            raise ValueError('Invalid exposure GradScaler state')
        probe.load_state_dict(saved['scaler'])
    return saved


def restore_pending(trainer, optimizers, reference):
    if reference is None:return
    name=reference.get('file')
    if not isinstance(name,str) or Path(name).name!=name:
        raise ValueError('Invalid exposure gradient checkpoint reference')
    file=trainer.output_dir/name
    loaded=getattr(trainer,'_loaded_checkpoint_path',None)
    if getattr(trainer,'is_iris_3b',False) and loaded:
        file=Path(loaded).parent/name
    elif not file.exists() and loaded:
        file=Path(loaded).parent/name
    parameters=named_parameters(trainer,optimizers)
    saved=validate_pending(parameters,reference,file,gas=trainer._grad_accum_steps,
                           use_grad_scaler=bool(getattr(trainer,'use_grad_scaler',False)))
    if saved['scaler'] is not None:trainer.grad_scaler.load_state_dict(saved['scaler'])
    for name,parameter in parameters.items():
        gradient=saved['gradients'].get(name)
        parameter.grad=None if gradient is None else gradient.to(device=parameter.device,dtype=parameter.dtype)
