"""Stream a MOSS Full checkpoint into a separate CPU ConvRot inference artifact."""
import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors import safe_open
from core.models.common.single_file_format import read_metadata
from core.models.common.convrot_export import read_safetensors_header,rotate_and_quantize
from core.models.common.convrot_marker import int8_convrot_layers_from_markers
from core.models.common.quantized_checkpoint_guard import encode_comfy_quant_marker
from core.models.common.quantized_export import ShardWriter,DEFAULT_EXPORT_SHARD_BYTES


def inventory(path):
    path=Path(path)
    mapping=None
    if path.name.endswith('.index.json'):
        mapping=json.loads(path.read_text(encoding='utf-8-sig')).get('weight_map')
        if not isinstance(mapping,dict) or not mapping:raise ValueError('Empty MOSS export weight map')
        members=list(mapping.values())
        if any(not isinstance(name,str) or Path(name).name!=name or ':' in name for name in members):
            raise ValueError('MOSS export shard names must be local basenames')
        files=[path.parent/name for name in sorted(set(members))]
    else:files=[path]
    headers={};locations={}
    for file in files:
        if file.resolve().parent!=path.parent.resolve():raise ValueError('MOSS export shard escapes checkpoint directory')
        values,_=read_safetensors_header(str(file))
        for key,value in values.items():
            if key in headers or mapping is not None and mapping.get(key)!=file.name:
                raise ValueError('MOSS export duplicate tensor or shard map mismatch')
            headers[key]=value;locations[key]=file
    if mapping is not None and set(mapping)!=set(headers):raise ValueError('MOSS export shard map has missing tensors')
    def get_tensor(key):
        with safe_open(str(locations[key]),framework='pt',device='cpu') as handle:return handle.get_tensor(key)
    quant=int8_convrot_layers_from_markers(SimpleNamespace(get_tensor=get_tensor),headers,path=str(path))
    for key,value in headers.items():
        if key.endswith('.comfy_quant') and key.removesuffix('.comfy_quant') not in quant:
            raise ValueError('Unsupported MOSS export quantization marker')
        if key.endswith('.weight_scale') and key.removesuffix('.weight_scale') not in quant:
            raise ValueError('Unmarked MOSS export quantization scale')
        if key.endswith('.weight') and value['dtype'] not in ('F32','F16','BF16') and key.removesuffix('.weight') not in quant:
            raise ValueError('Unmarked MOSS export quantized weight')
    return headers,locations,quant


def export_moss_full_checkpoint(checkpoint,output_dir,*,overwrite=False):
    checkpoint,root=Path(checkpoint).resolve(),Path(output_dir).resolve()
    if checkpoint.parent!=root or not checkpoint.is_file():raise ValueError('MOSS export source must be a checkpoint file inside this run')
    metadata=read_metadata(str(checkpoint))
    from core.models.moss_image.schedule_free_export import read_record as sf_record,evaluation_entry
    record=sf_record(metadata)
    if record is not None and record['weight_mode']=='training_y':
        checkpoint=evaluation_entry(checkpoint)
        metadata=read_metadata(str(checkpoint))
    if metadata.get('model_type')!='moss_image' or not {'moss_image_config','step','epoch','moss_full_dequantized_from_int8'}<=set(metadata):
        raise ValueError('MOSS export requires a Full checkpoint')
    from core.models.moss_image.model import validate_config,is_moss_signature
    from core.models.moss_image.conversion import eligible_linears
    from core.models.moss_image.full_text import read_record
    from core.models.moss_image.execution import KEY,FORMAT,validate_record
    config=validate_config(json.loads(metadata['moss_image_config']))
    headers,locations,all_packed=inventory(checkpoint)
    packed={name:value for name,value in all_packed.items() if not name.startswith(('text_encoder.','vae.'))}
    if not is_moss_signature(headers):raise ValueError('MOSS export transformer signature missing')
    text_record=read_record(checkpoint)
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.components.spatial_swap import read_declaration,install
    from core.models.common.vae_source import read_vae_declaration
    from core.rewiring.spec import read_checkpoint_metadata
    from core.models.moss_image.residual_unet import restore_topology
    from core.models.moss_image.local_refiner import install_from_metadata
    from core.models.components.local_refiner import METADATA_KEY as REFINER_KEY
    refiner_state={}
    for key,file in locations.items():
        if key.startswith('latent_detail_refiner.'):
            with safe_open(str(file),framework='pt',device='cpu') as handle:refiner_state[key]=handle.get_tensor(key)
    with torch.device('meta'):
        model=MOSSImageTransformer(**config)
        install(model,read_declaration(metadata))
        from core.models.components import native_codec_io
        native_codec_io.install(model,native_codec_io.read(metadata))
        restore_topology(model,read_checkpoint_metadata(metadata))
        install_from_metadata(model,metadata,read_vae_declaration(metadata),state_dict=refiner_state,quant_layers=packed)
        from core.models.moss_image.partition_global import install as install_global
        install_global(model,metadata)
    from core.models.moss_image import fp8_full,fp8_base
    def get_fp8_tensor(key):
        with safe_open(str(locations[key]),framework='pt',device='cpu') as handle:return handle.get_tensor(key)
    fp8_full.prepare_export(metadata,headers,get_fp8_tensor,fp8_base.native_paths(model))
    expected={key:tuple(value.shape) for key,value in model.state_dict().items()}
    actual={key:tuple(value['shape']) for key,value in headers.items()
        if not key.startswith(('text_encoder.','vae.')) and not key.endswith(('.weight_scale','.comfy_quant'))}
    if actual!=expected:raise ValueError('MOSS export transformer tensors are incomplete or have invalid shapes')
    if text_record is not None:
        from core.models.moss_image.text import build_text_encoder
        text=build_text_encoder(text_record['config'])
        expected={'text_encoder.'+key:tuple(value.shape) for key,value in text.state_dict().items()}
        actual={key:tuple(value['shape']) for key,value in headers.items()
            if key.startswith('text_encoder.') and not key.endswith(('.weight_scale','.comfy_quant'))}
        if actual!=expected:raise ValueError('MOSS export text encoder tensors are incomplete or have invalid shapes')
    from core.models.moss_image.loader import component_paths
    from core.models.moss_image.full_text import validate_tokenizer
    paths=component_paths(checkpoint,require_native_vae=not bool(read_vae_declaration(metadata)))
    validate_tokenizer(text_record,paths['tokenizer'])
    locator=checkpoint.with_name(checkpoint.name+'.components.json')
    locators=json.loads(locator.read_text(encoding='utf-8-sig'))
    expected={'format','text_encoder','vae'} if locators.get('format')=='moss-components-v1' else {'format','text_encoder','vae','tokenizer'}
    if set(locators)!=expected or locators['format'] not in ('moss-components-v1','moss-components-v2'):
        raise ValueError('Invalid MOSS export component locators')
    for key in expected-{'format'}:
        value=locators[key]
        if not isinstance(value,str) or not value:raise ValueError('Invalid MOSS export component locator')
        locators[key]=str((checkpoint.parent/value).resolve())
    candidates=eligible_linears(config)
    selected={name for name,shape in candidates.items() if name+'.weight' in headers and name not in packed}
    for name in selected:
        if tuple(headers[name+'.weight']['shape'])!=candidates[name]:raise ValueError('MOSS export Linear shape differs from config')
    if not selected and not packed:raise ValueError('MOSS export has no eligible ConvRot layers')
    if KEY in metadata:validate_record(json.loads(metadata[KEY]),packed)
    if KEY in metadata or REFINER_KEY in metadata:
        metadata[KEY]=json.dumps(dict(format=FORMAT,targets=sorted(set(packed)|selected)),sort_keys=True)
    metadata.update(moss_training_export='int8-convrot-v1',quant_format='int8_tensorwise_convrot',
        moss_export_source=checkpoint.name)
    parent=root/'exports';parent.mkdir(exist_ok=True)
    if parent.resolve().parent!=root:raise ValueError('MOSS export directory must stay inside this run')
    published,backup=parent/'int8_convrot',parent/'.int8_convrot_previous'
    for target in (published,backup):
        if target.resolve()!=parent.resolve()/target.name:raise ValueError('MOSS export refuses linked destinations')
    if os.path.lexists(backup):raise FileExistsError('Previous export replacement is incomplete')
    if os.path.lexists(published) and (not overwrite or not published.is_dir()):raise FileExistsError('INT8 ConvRot export already exists; choose overwrite')
    marker=encode_comfy_quant_marker(dict(format='int8_tensorwise',convrot=True,convrot_groupsize=256))
    with tempfile.TemporaryDirectory(prefix='.moss_int8_convrot_',dir=parent) as temporary:
        staging=Path(temporary)/'artifact';staging.mkdir()
        writer=ShardWriter(str(staging/'moss_image_int8_convrot.safetensors'),metadata,DEFAULT_EXPORT_SHARD_BYTES)
        try:
            for file in sorted(set(locations.values())):
                with safe_open(str(file),framework='pt',device='cpu') as handle:
                    for key in handle.keys():
                        if key not in headers:continue
                        value=handle.get_tensor(key)
                        if value.is_floating_point() and not torch.isfinite(value).all():raise ValueError('Nonfinite MOSS export tensor: '+key)
                        if key.endswith('.weight_scale') and not torch.all(value>0):raise ValueError('Nonpositive MOSS export scale: '+key)
                        name=key.removesuffix('.weight') if key.endswith('.weight') else ''
                        if name in selected:
                            codes,scale=rotate_and_quantize(value)
                            recovered=torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(codes,scale.reshape(-1,1),256,0)
                            relative=(recovered-value.float()).norm()/value.float().norm().clamp_min(1e-12)
                            if not torch.isfinite(scale).all() or not torch.all(scale>0) or not torch.isfinite(relative) or relative>.05:
                                raise ValueError('MOSS export reconstruction check failed: '+key)
                            writer.add(key,codes.contiguous());writer.add(name+'.weight_scale',scale.reshape(-1).contiguous())
                            writer.add(name+'.comfy_quant',marker.clone())
                        else:writer.add(key,value.contiguous())
            entry=Path(writer.close())
        except BaseException:
            writer.abort();raise
        actual,_,quant=inventory(entry)
        wanted=set(headers)|{name+suffix for name in selected for suffix in ('.weight_scale','.comfy_quant')}
        if set(actual)!=wanted or set(quant)!=set(all_packed)|selected:raise ValueError('MOSS export readback inventory differs')
        entry.with_name(entry.name+'.components.json').write_text(json.dumps(locators,indent=2)+'\n',encoding='utf-8')
        relative=entry.name
        if published.exists():os.replace(published,backup)
        try:os.replace(staging,published)
        except BaseException:
            if backup.exists():os.replace(backup,published)
            raise
        if backup.exists():shutil.rmtree(backup)
    return published/relative
