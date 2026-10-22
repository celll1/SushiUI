"""Explicit CPU decoded-weight copies for fresh MOSS training runs."""
import hashlib
import json
from pathlib import Path
import tempfile
import torch
from safetensors import safe_open

KEY='moss_weight_materialization'
FORMAT='convrot-decoded-fp32-v1'
FP8_FORMAT='quantized-decoded-fp32-v2'
from .materialization_schedule_free import FORMAT as SF_FORMAT


class Cancelled(RuntimeError):pass


def summary(metadata):
    if KEY not in metadata:return None
    try:
        value=json.loads(metadata[KEY])
        if (not isinstance(value,dict) or set(value)!={'format','targets','sources','source_execution','optimizer','math'}
                or value['format'] not in (FORMAT,FP8_FORMAT,SF_FORMAT) or value['optimizer']!='fresh-run-required' or value['math']!='decoded-weight-linear'
                or not isinstance(value['source_execution'],dict) or not isinstance(value['targets'],list)
                or not value['targets'] and value['format']!=SF_FORMAT
                or any(not isinstance(name,str) or not name or any(not part for part in name.split('.')) for name in value['targets'])
                or len(set(value['targets']))!=len(value['targets']) or not isinstance(value['sources'],dict) or not value['sources']):raise ValueError()
        for name,digest in value['sources'].items():
            if (not isinstance(name,str) or Path(name).name!=name or any(c in name for c in '/\\:')
                    or not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):raise ValueError()
    except (TypeError,ValueError,KeyError) as exc:raise ValueError('Invalid MOSS weight materialization receipt') from exc
    if value['format']==SF_FORMAT:
        from .materialization_schedule_free import validate_receipt
        validate_receipt(value)
    return value


def validate_paths(source,output_dir):
    source,destination=Path(source).resolve(),Path(output_dir).absolute()
    if (not source.is_file() or destination.resolve()!=destination or destination.exists()
            or not destination.parent.is_dir() or source.is_relative_to(destination)):
        raise ValueError('MOSS materialization requires a checkpoint and a new unlinked output directory with an existing parent')
    from core.models.common.single_file_format import read_metadata
    metadata=read_metadata(str(source))
    if (metadata.get('model_type')!='moss_image' or not {'moss_image_config','step','epoch','moss_full_dequantized_from_int8'}<=set(metadata)):
        raise ValueError('MOSS materialization requires a Full checkpoint')
    return source,destination,metadata


def source_inventory(source,metadata):
    from core.training.moss_full_export import inventory
    from . import fp8_base,fp8_full
    headers,locations,packed=inventory(source)
    record=fp8_full.record(metadata)
    if fp8_base.KEY in metadata and record is None:raise ValueError('MOSS materialization requires complete FP8 Full encoding')
    scales={key for key in headers if key.startswith(fp8_full.SCALES)}
    expected=set() if record is None else {fp8_full.SCALES+name for name in record['targets']}
    if scales!=expected:raise ValueError('MOSS materialization FP8 scales are incomplete or orphaned')
    if record is not None and set(packed)&set(record['targets']):raise ValueError('MOSS materialization has conflicting quantized targets')
    if not packed and not (record or {}).get('targets'):
        from .schedule_free_export import read_record
        sf_record=read_record(metadata)
        if sf_record is None or sf_record['weight_mode']!='evaluation_x':raise ValueError('MOSS materialization requires packed projections or verified evaluation-x')
    return headers,locations,packed,record


def _digest(path,check):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(8*1024*1024):check();result.update(block)
    check();return result.hexdigest()


@torch.no_grad()
def export_checkpoint(source,output_dir,*,cancel_check=None,progress=None):
    check=(lambda:None) if cancel_check is None else cancel_check
    update=(lambda value:None) if progress is None else progress
    if not callable(check) or not callable(update):raise ValueError('MOSS materialization callbacks must be callable')
    check();source,destination,metadata=validate_paths(source,output_dir)
    from .materialization_schedule_free import select,source_files,TRAINING,SELECTION
    from .schedule_free_export import KEY as SF_KEY
    requested=source
    plan=select(source,metadata)
    if plan is not None:
        source,metadata=plan['source'],dict(plan['metadata'])
        if destination.is_relative_to(source.parent):raise ValueError('Schedule-Free materialization output must stay outside the evaluation bundle')
    headers,locations,packed,fp8_record=source_inventory(source,metadata)
    from .execution import KEY as EXECUTION,read as read_execution,OPTIMIZED_FORMAT
    from .convrot_training import KEY as BASE_FUNCTION,packed as packed_layers
    execution=read_execution(metadata)
    update(dict(phase='hashing'))
    files=sorted({source,*locations.values()})
    sidecar=source.with_name(source.name+'.components.json')
    if sidecar.is_file():files.append(sidecar)
    files=source_files(plan,files)
    identities={key:_digest(path,check) for key,path in files.items()}
    update(dict(phase='loading'));check()
    from .loader import load_components
    parts=load_components(source,torch_dtype=torch.bfloat16 if execution and execution['format']==OPTIMIZED_FORMAT else torch.float32)
    check()
    from .full_text import packed_language,read_record,EXECUTION as TEXT_EXECUTION
    layers=packed_layers(parts['transformer'])
    if read_record(source) is not None:layers.update({'text_encoder.'+name:child for name,child in packed_language(parts['text_encoder']).items()})
    if set(layers)!=set(packed):raise ValueError('MOSS materialization packed inventory differs from loaded components')
    from . import fp8_base,fp8_full
    fp8_layers={name:child for name,child in parts['transformer'].named_modules() if isinstance(child,fp8_base.FrozenFP8Linear)}
    if set(fp8_layers)!=set((fp8_record or {}).get('targets',{})):
        raise ValueError('MOSS materialization FP8 ownership differs from loaded components')
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    report=dict(format=SF_FORMAT if plan is not None else FP8_FORMAT if fp8_record is not None else FORMAT,targets=sorted([*layers,*fp8_layers]),sources=identities,
        source_execution={key:metadata[key] for key in (EXECUTION,BASE_FUNCTION,TEXT_EXECUTION,KEY,fp8_base.KEY,fp8_full.KEY,SF_KEY,'quant_format','moss_training_export','moss_export_source') if key in metadata},
        optimizer='fresh-run-required',math='decoded-weight-linear')
    for key in (EXECUTION,BASE_FUNCTION,TEXT_EXECUTION,KEY,fp8_base.KEY,fp8_full.KEY,SF_KEY,'quant_format','moss_training_export','moss_export_source','moss_optimizer_warmstart'):metadata.pop(key,None)
    if plan is not None:
        report['source_execution'].update({TRAINING:plan['training_record'],SELECTION:json.dumps(plan['selection'],sort_keys=True)})
    metadata[KEY]=json.dumps(report,sort_keys=True);summary(metadata)
    if layers:metadata['moss_full_dequantized_from_int8']='true'
    from core.models.common.quantized_export import ShardWriter,DEFAULT_EXPORT_SHARD_BYTES
    staging=Path(tempfile.mkdtemp(prefix='.moss-materialize-',dir=destination.parent))
    writer=None;published=[];reserved=False
    try:
        writer=ShardWriter(str(staging/'moss_image_materialized.safetensors'),metadata,DEFAULT_EXPORT_SHARD_BYTES)
        removed={name+suffix for name in layers for suffix in ('.weight_scale','.comfy_quant')}
        removed.update(fp8_full.SCALES+name for name in fp8_layers)
        for index,key in enumerate(sorted(headers)):
            check();update(dict(phase='writing',current=index,total=len(headers)))
            if key in removed:continue
            name=key.removesuffix('.weight') if key.endswith('.weight') else None
            if name in layers:
                child=layers[name]
                value=dequantize_int8_convrot_weight(child.weight,child.weight_scale.reshape(-1,1),child.convrot_groupsize).float()
            elif name in fp8_layers:
                child=fp8_layers[name]
                value=child.weight.float()*child.weight_scale[:,None]
            else:
                with safe_open(str(locations[key]),framework='pt',device='cpu') as handle:value=handle.get_tensor(key)
            if value.is_floating_point() and not torch.isfinite(value).all():raise ValueError('Nonfinite MOSS materialized tensor: '+key)
            writer.add(key,value.contiguous())
        check();written=Path(writer.close())
        paths=parts['component_paths']
        written.with_name(written.name+'.components.json').write_text(json.dumps(dict(format='moss-components-v2',**{key:paths[key] for key in ('text_encoder','vae','tokenizer')}),indent=2)+'\n',encoding='utf-8')
        update(dict(phase='source_verification'))
        if identities!={key:_digest(path,check) for key,path in files.items()}:raise ValueError('MOSS source changed during materialization')
        if plan is not None:
            from core.models.common.single_file_format import read_metadata
            select(requested,read_metadata(str(requested)))
        check();destination.mkdir();reserved=True
        for path in sorted(staging.iterdir()):
            target=destination/path.name;path.rename(target);published.append(target)
        staging.rmdir()
        return destination/written.name,report
    except BaseException:
        if writer is not None:writer.abort()
        for path in published:path.unlink(missing_ok=True)
        if reserved:destination.rmdir()
        if staging.exists():
            for path in staging.iterdir():
                if path.is_file() and not path.is_symlink():path.unlink()
            staging.rmdir()
        raise
