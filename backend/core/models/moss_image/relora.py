"""Cumulative FP32 ReLoRA exports remain relative to the original floating base."""
import torch


def artifact_is_packed(path):
    import json
    from .model import _package_files
    from core.models.common.convrot_export import read_safetensors_header
    _,_,entry=_package_files(__import__('pathlib').Path(path))
    if entry.name.endswith('.index.json'):
        keys=json.loads(entry.read_text(encoding='utf-8-sig'))['weight_map']
    else:keys=read_safetensors_header(str(entry))[0]
    return any(key.endswith(('.weight_scale','.comfy_quant')) for key in keys)


def require_floating_artifact(path):
    if artifact_is_packed(path):raise ValueError('MOSS ReLoRA requires an exported floating base; ConvRot codes cannot receive dense merges')


def collect_merge(trainer):
    history={}
    for name,layer in trainer.lora_layers.items():
        if layer.original_module.weight.dtype!=torch.float32:
            raise ValueError('MOSS cumulative ReLoRA requires FP32 base weights')
        history[name]=(layer.lora_down.weight.detach().float().cpu().clone(),
            layer.lora_up.weight.detach().float().cpu().clone()*layer.scale)
    return history


def commit_merge(trainer,values,merged_count):
    if merged_count!=len(values):
        trainer._moss_relora_failed=True
        raise RuntimeError('Incomplete MOSS ReLoRA merge; refusing further checkpoint export')
    trainer._moss_relora_history.append(values)


def export_cumulative(adapter,layers):
    if getattr(adapter.trainer,'_moss_relora_failed',False):raise ValueError('Cannot export an incomplete ReLoRA merge')
    history=adapter.trainer._moss_relora_history
    output={}
    for name,layer in layers.items():
        down=[cycle[name][0] for cycle in history]+[layer.lora_down.weight.detach().float().cpu()]
        up=[cycle[name][1] for cycle in history]+[layer.lora_up.weight.detach().float().cpu()*layer.scale]
        rank=sum(value.shape[0] for value in down)
        output[name+'.lora_down.weight']=torch.cat(down,0).contiguous()
        output[name+'.lora_up.weight']=torch.cat(up,1).contiguous()
        output[name+'.alpha']=torch.tensor(float(rank))
    return output
