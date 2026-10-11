"""Step-bound REPA projector state for native Iris Control training."""
import os
from pathlib import Path
import tempfile
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from core.training.repa import repa_sidecar_path,repa_enabled


def prepare_projector(trainer,path,step,epoch):
    if not repa_enabled(trainer):return None
    with safe_open(repa_sidecar_path(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata() or {}
        if metadata!={'model_type':'iris_3b','component':'repa_projector','step':str(step),'epoch':str(epoch)}:
            raise ValueError('Iris Control REPA projector counters/component disagree')
        expected=trainer.repa_projector.state_dict()
        if set(handle.keys())!=set(expected):raise ValueError('Iris Control REPA projector tensor names disagree')
        converted={}
        for name,target in expected.items():
            value=handle.get_tensor(name)
            if value.dtype!=torch.float32 or value.shape!=target.shape or not torch.isfinite(value).all():
                raise ValueError('Invalid Iris Control REPA projector tensor')
            value=value.to(device=target.device,dtype=target.dtype)
            if not torch.isfinite(value).all():raise ValueError('Iris Control REPA projector conversion overflow')
            converted[name]=value
    return converted


def save_projector(trainer,path,step,epoch):
    if not repa_enabled(trainer):return
    target=Path(repa_sidecar_path(path))
    state={name:value.detach().to(device='cpu',dtype=torch.float32).contiguous() for name,value in trainer.repa_projector.state_dict().items()}
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Invalid Iris Control REPA projector export')
    fd,temporary=tempfile.mkstemp(prefix='.'+target.name+'.',suffix='.tmp',dir=target.parent);os.close(fd)
    try:
        save_file(state,temporary,metadata={'model_type':'iris_3b','component':'repa_projector','step':str(step),'epoch':str(epoch)})
        os.replace(temporary,target)
    finally:Path(temporary).unlink(missing_ok=True)
