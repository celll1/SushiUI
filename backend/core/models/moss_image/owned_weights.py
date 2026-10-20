"""Packed-weight preflight and Full preparation follow component ownership."""
from pathlib import Path
import json
from api.param_defaults import TRAINING_DEFAULTS as D


def owns_path(config,path,depth,*,adapter=False):
    from .fp8_ownership import refiner_only
    if refiner_only(config) and not path.startswith('latent_detail_refiner.'):
        return False
    dit=bool(config.get('train_unet',D['train_unet']))
    bridge=config.get('train_adapter',D['train_adapter'])
    if path.startswith('text_embedder.'):
        return dit if bridge is None else bool(bridge)
    if not dit:return False
    if path.startswith('layers.'):
        index=int(path.split('.')[1])
        if config.get('blockskip_enable',D['blockskip_enable']):
            return config.get('blockskip_front',D['blockskip_front'])<=index<depth-config.get('blockskip_back',D['blockskip_back'])
        return True
    return not adapter


def artifact_owned_packed(path,config,*,adapter=False):
    from .model import _package_files
    from core.models.common.convrot_export import read_safetensors_header
    _,shape,entry=_package_files(Path(path))
    keys=json.loads(entry.read_text(encoding='utf-8-sig'))['weight_map'] if entry.name.endswith('.index.json') else read_safetensors_header(str(entry))[0]
    names={key.rsplit('.',1)[0] for key in keys if key.endswith(('.weight_scale','.comfy_quant'))
        and not key.startswith(('text_encoder.','vae.'))}
    return sorted(name for name in names if owns_path(config,name,shape['num_layers'],adapter=adapter))


def selected(trainer):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    config=dict(trainer.config,train_unet=bool(trainer.train_unet))
    model=trainer.transformer
    return [(name,module) for name,module in model.named_modules() if isinstance(module,ConvRotInt8Linear)
        and owns_path(config,name,len(model.layers))]


def require_floating(trainer,*,label='MOSS full fine-tuning'):
    from core.training.adapters.base_adapter import reject_quantized_base
    for name,module in selected(trainer):reject_quantized_base(module,model_label=label+' '+name)


def prepare(trainer):
    from torch import nn
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    from .full_text import align_cpu_storage
    if trainer.config.get('full_finetune_dequantize_int8_base',D['full_finetune_dequantize_int8_base']):
        targets=selected(trainer)
        for name,module in targets:
            parent_path,slot=name.rsplit('.',1);parent=trainer.transformer.get_submodule(parent_path)
            holder=nn.Module();holder.add_module('target',module)
            materialize_convrot_linears(holder,trainer.weight_dtype)
            align_cpu_storage(holder.target)
            setattr(parent,slot,holder.target)
        trainer.moss_full_dequantized_from_int8=bool(targets) or bool(getattr(trainer,'moss_full_dequantized_from_int8',False))
    require_floating(trainer)
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    if any(isinstance(module,ConvRotInt8Linear) for module in trainer.transformer.modules()):
        align_cpu_storage(trainer.transformer)
