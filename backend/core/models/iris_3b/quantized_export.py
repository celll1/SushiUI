"""Publish loaded Iris packed state through its strict native artifact writer."""
from pathlib import Path
import json
import os
import tempfile
import torch
from torch import nn


def inventory(model):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    counts=dict(int8=0,e4m3=0,e5m2=0,plain=0,total=0,formats={})
    for name,module in model.named_modules():
        if isinstance(module,(ConvRotInt8Linear,Int8Linear)):kind='int8'
        elif isinstance(module,Fp8Linear):kind='e5m2' if module.weight.dtype==torch.float8_e5m2 else 'e4m3'
        elif isinstance(module,nn.Linear):kind='plain'
        else:continue
        counts[kind]+=1;counts['total']+=1;counts['formats']['transformer.'+name]=kind
    return counts


def export_loaded(components,output_path,audit,audit_note,progress):
    from .loader import save_model
    from .text_artifacts import decoder_artifact
    from core.models.common.quantized_export import DEFAULT_EXPORT_SHARD_BYTES
    model=components['transformer'];encoder=components['text_encoder'];cfg=components['config']
    reference=encoder if components.get('reference_recipe') is not None else None
    decoder=decoder_artifact(encoder.decoder) if reference is None and getattr(model,'_iris_has_bundled_text_decoder',False) else None
    destination=Path(output_path).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
    written=[]
    with tempfile.TemporaryDirectory(prefix='.iris-export-',dir=destination.parent) as temporary:
        staging=Path(temporary).resolve()
        if staging.parent!=destination.parent:raise ValueError('Invalid Iris export staging directory')
        progress(0,len(model.state_dict()),'Iris native checkpoint')
        result=Path(save_model(model,cfg,staging/destination.name,dtype=None,
            text_decoder=decoder,reference_encoder=reference,max_shard_bytes=DEFAULT_EXPORT_SHARD_BYTES))
        report=staging/(destination.name+'.quantization.json')
        report.write_text(json.dumps(dict(kind='iris_native_packed',inventory=inventory(model),
            runtime_audit=audit,audit_note=audit_note),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        files=sorted(staging.iterdir(),key=lambda item:item==result)
        try:
            if destination.exists() or destination.with_name(destination.name+'.index.json').exists():
                raise FileExistsError('Iris export requires a new destination')
            for source in files:
                target=destination.parent/source.name
                os.link(source,target);written.append(target)
        except BaseException:
            for target in written:target.unlink()
            raise
    progress(len(model.state_dict()),len(model.state_dict()),'Iris native checkpoint')
    return dict(output_path=str(destination.parent/result.name),output_kind='single_file',
        inventory=inventory(model),quantization_metadata_path=str(destination.parent/report.name),linked_siblings=[])
