"""Explicit decoder-only replacement with byte-preserved shared checkpoint tensors."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open

KEY='moss_vae_decoder_rebind'
FORMAT='moss-decoder-rebind-v1'
DECODER=('decoder.','post_quant_conv.')


class Cancelled(RuntimeError):pass


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _identity(value):
    return torch.tensor(list(hashlib.sha256(_canonical(value).encode()).digest()),dtype=torch.uint8)


def _config(module):
    ignored={'_class_name','_diffusers_version','_name_or_path','_use_default_values'}
    return _canonical({key:value for key,value in dict(module.config).items() if key not in ignored})


def byte_equal(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(
        a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8))


def _proof(original,replacement):
    if type(original).__name__!=type(replacement).__name__ or _config(original)!=_config(replacement):
        raise ValueError('Decoder rebind requires the same raw codec class, geometry and normalization config')
    old,new=original.state_dict(),replacement.state_dict()
    if old.keys()!=new.keys():raise ValueError('Decoder rebind codec state keys differ')
    digest=hashlib.sha256();changed=[];frozen=0
    for name in sorted(old):
        a,b=old[name],new[name]
        if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('Decoder rebind codec tensor geometry differs: '+name)
        if b.is_floating_point() and not torch.isfinite(b).all():raise ValueError('Nonfinite replacement codec tensor: '+name)
        equal=byte_equal(a,b)
        if name.startswith(DECODER):
            if not equal:changed.append(name)
        else:
            if not equal:raise ValueError('Decoder rebind cannot change encoder/normalization state: '+name)
            digest.update(name.encode());digest.update(str((tuple(a.shape),str(a.dtype))).encode())
            digest.update(memoryview(a.contiguous().reshape(-1).view(torch.uint8).numpy()))
            frozen+=1
    if not changed:raise ValueError('Replacement decoder is unchanged')
    return dict(frozen_sha256=digest.hexdigest(),frozen_tensors=frozen,changed_decoder_tensors=changed)


def _metadata(metadata,old_identity,resolved,module):
    from core.models.common.single_file_format import build_component_metadata
    from core.models.common.vae_source import read_vae_declaration,content_hash_for_state_dict,latent_space_hash
    from core.models.components import spatial_swap,native_codec_io
    from core.models.components.latent_adapter import validate_declaration
    old=deepcopy(metadata);updated=deepcopy(metadata)
    original_codec=read_vae_declaration(old)
    config=dict(module.config,_class_name=type(module).__name__)
    target_hash=content_hash_for_state_dict(module.state_dict())
    latent_hash=latent_space_hash(target_hash,config)
    for name in list(updated):
        if name.startswith('component.vae.') and name not in (spatial_swap.META_KEY,native_codec_io.META_KEY):del updated[name]
    updated.update(build_component_metadata(vae_type=resolved.family,vae_channels=resolved.latent_channels,
        vae_embedded=True,vae_prefix='vae.',vae_class=resolved.vae_class,vae_config=config,
        vae_scale_factor=resolved.scale_factor,vae_scale_temporal=resolved.scale_temporal,
        vae_norm=resolved.norm,vae_norm_pack=resolved.norm_pack,vae_hash=target_hash,
        vae_struct_native=original_codec.get('struct_native',old_identity.get('struct_native',False)),
        vae_identity_native=False,vae_provenance='decoder-only-rebind'))
    alignment=spatial_swap.read_declaration(old);native=native_codec_io.read(old)
    identities={}
    if alignment is not None:
        rebound=dict(validate_declaration(dict(alignment,target_identity=latent_hash)))
        updated[spatial_swap.META_KEY]=json.dumps(rebound,sort_keys=True)
        for name in ('vae_latent_bridge.identity','vae_latent_bridge.noise_alignment.identity'):
            identities[name]=(_identity(alignment),_identity(rebound))
    else:
        if native is None:
            if resolved.vae_class!='AutoencoderKLFlux2':raise ValueError('Unaligned MOSS source must use its native FLUX.2 codec')
            native=dict(version=1,channels=resolved.latent_channels,scale=resolved.scale_factor,ndim=resolved.ndim,
                norm=resolved.norm,norm_pack=resolved.norm_pack,input_channels=resolved.facts()['pixel_channels'],
                source=resolved.source,target_identity=latent_hash)
        native=dict(native_codec_io.validate(dict(native,target_identity=latent_hash)))
        updated[native_codec_io.META_KEY]=json.dumps(native,sort_keys=True)
    from core.models.components.local_refiner import read_manifest,RefinerSpec,make_manifest,manifest_entry,METADATA_KEY
    from .local_refiner import make_spec
    from core.rewiring.spec import read_checkpoint_metadata
    manifest=read_manifest(old);refiner=None
    if manifest is not None:
        if len(manifest['entries'])!=1:raise ValueError('MOSS decoder rebind requires one declared image refiner')
        entry=manifest['entries'][0];saved=RefinerSpec.from_dict(entry['spec'])
        settings=dict(width=saved.width,normalization_channels=saved.normalization_channels,step_embedding_width=saved.step_embedding_width)
        model_config=json.loads(old['moss_image_config']);topology=read_checkpoint_metadata(old)
        expected=make_spec(model_config,original_codec,saved.profile,alignment=alignment,native_io=native_codec_io.read(old),topology=topology,**settings)
        if saved!=expected:raise ValueError('Source refiner identity disagrees with its codec')
        spec=make_spec(model_config,read_vae_declaration(updated),saved.profile,
            alignment=spatial_swap.read_declaration(updated),native_io=native_codec_io.read(updated),topology=topology,**settings)
        target=make_manifest([manifest_entry(spec,**{key:entry[key] for key in ('prefix','seed','stream','owner')})])
        refiner=dict(source=manifest,target=target,weights='unchanged',history='source resize lineage retained in this receipt')
        updated[METADATA_KEY]=json.dumps(target,sort_keys=True)
    return updated,identities,dict(source_codec_hash=old_identity['content_hash'],target_codec_hash=target_hash,
        target_latent_hash=latent_hash,refiner=refiner)


def validate_paths(source_path,vae_path,output_directory):
    source,vae,destination=map(lambda value:Path(value).resolve(),(source_path,vae_path,output_directory))
    if not source.is_file() or not vae.is_dir():raise ValueError('Select a local MOSS Full file/index and raw VAE export directory')
    if destination.exists() or Path(output_directory).is_symlink():raise FileExistsError('Decoder rebind destination already exists')
    if not destination.parent.is_dir():raise ValueError('Decoder rebind output parent must already exist')
    if destination.is_relative_to(vae):raise ValueError('Decoder rebind output must stay outside the VAE export')
    from core.models.common.single_file_format import read_metadata
    from .model import validate_config
    metadata=read_metadata(str(source))
    if metadata.get('model_type')!='moss_image':raise ValueError('Decoder rebind requires a MOSS Full checkpoint')
    validate_config(json.loads(metadata.get('moss_image_config','{}')))
    from .schedule_free_export import read_record
    record=read_record(metadata)
    if record and record['weight_mode']=='training_y':raise ValueError('Select the Schedule-Free evaluation-x artifact for decoder rebind')
    return source,vae,destination,metadata


def export_checkpoint(source_path,vae_path,output_directory,*,cancel_check=None,progress=None):
    with torch.device('cpu'),torch.no_grad():
        return _export_checkpoint(source_path,vae_path,output_directory,cancel_check=cancel_check,progress=progress)


def _export_checkpoint(source_path,vae_path,output_directory,*,cancel_check=None,progress=None):
    cancel_check=(lambda:None) if cancel_check is None else cancel_check
    progress=(lambda value:None) if progress is None else progress
    source,vae,destination,metadata=validate_paths(source_path,vae_path,output_directory)
    from core.training.moss_full_export import inventory
    from core.models.common.quantized_export import ShardWriter,DEFAULT_EXPORT_SHARD_BYTES
    headers,locations,source_quant=inventory(source)
    members=set(locations.values())|{source}
    component_sidecar=source.with_name(source.name+'.components.json')
    if component_sidecar.is_file():members.add(component_sidecar)
    snapshot={str(path):(path.stat().st_size,path.stat().st_mtime_ns) for path in members}
    cancel_check();progress(dict(phase='codec_proof'))
    sidecar=vae/'sushi_vae_training.json'
    if sidecar.is_file():
        declaration=json.loads(sidecar.read_text(encoding='utf-8'))
        if declaration.get('encoder_trained') is not False or declaration.get('train_decoder') is not True:
            raise ValueError('Decoder rebind refuses encoder-trained or unverified training exports')
    from .vae_training import load_training_vae
    from core.models.common.vae_source import resolve_vae_source
    original,old_identity=load_training_vae(source)
    resolved=resolve_vae_source('file:'+str(vae),arch='moss_image',download=False,require_backbone=False)
    replacement=resolved.load_module(torch_dtype=torch.float32)
    proof=_proof(original,replacement);del original
    cancel_check()
    updated,identity_updates,details=_metadata(metadata,old_identity,resolved,replacement)
    report=dict(format=FORMAT,source=str(source),replacement=str(vae),optimizer='fresh-run-required',**proof,**details)
    if KEY in metadata:report['previous_rebind']=json.loads(metadata[KEY])
    updated[KEY]=json.dumps(report,sort_keys=True)
    from .loader import component_paths
    paths=component_paths(source,require_native_vae=False)
    locators=dict(format='moss-components-v2',text_encoder=str(paths['text_encoder']),tokenizer=str(paths['tokenizer']),vae=str(vae))
    stage=Path(tempfile.mkdtemp(prefix='.'+destination.name+'-',dir=destination.parent));writer=None
    try:
        writer=ShardWriter(str(stage/'moss_image_decoder.safetensors'),updated,DEFAULT_EXPORT_SHARD_BYTES)
        count=0;changed_identity=[]
        for file in sorted(set(locations.values())):
            with safe_open(str(file),framework='pt',device='cpu') as handle:
                for name in handle.keys():
                    cancel_check()
                    if name.startswith(('vae.','first_stage_model.')):continue
                    tensor=handle.get_tensor(name)
                    if name in identity_updates:
                        expected,value=identity_updates[name]
                        if not torch.equal(tensor,expected):raise ValueError('Source bridge identity buffer disagrees: '+name)
                        tensor=value;changed_identity.append(name)
                    writer.add(name,tensor);count+=1
                    if count%max(1,len(headers)//100)==0:progress(dict(phase='copying_shared',current=count,total=len(headers)))
        for name,tensor in replacement.state_dict().items():
            cancel_check();writer.add('vae.'+name,tensor.contiguous())
        written=Path(writer.close());cancel_check()
        progress(dict(phase='verifying'))
        actual,read_locations,quant=inventory(written)
        expected={name for name in headers if not name.startswith(('vae.','first_stage_model.'))}|{'vae.'+name for name in replacement.state_dict()}
        if set(actual)!=expected or set(quant)!=set(source_quant):raise ValueError('Decoder rebind readback inventory differs')
        checked=resolve_vae_source('model:'+str(written),arch='moss_image',download=False,require_backbone=False)
        if checked.content_hash!=report['target_codec_hash']:raise ValueError('Decoder rebind VAE readback hash differs')
        del checked
        from core.models.common.single_file_format import read_metadata
        summary(read_metadata(str(written)))
        from .decoder_rebind_verification import verify_pair
        verification=verify_pair(source,written,cancel_check=cancel_check,progress=progress)
        from core.models.components.local_refiner import read_manifest,MODULE_NAME
        refiner_state={}
        for file in sorted(set(read_locations.values())):
            names=[name for name in actual if name.startswith(MODULE_NAME+'.') and read_locations[name]==file]
            if names:
                with safe_open(str(file),framework='pt',device='cpu') as handle:
                    refiner_state.update({name:handle.get_tensor(name) for name in names})
        read_manifest(updated,refiner_state)
        cancel_check()
        verification['target']=str(destination/written.name)
        report.update(shared_tensors=count,identity_buffers_rebound=changed_identity,verification=verification)
        written.with_name(written.name+'.components.json').write_text(json.dumps(locators,indent=2)+'\n',encoding='utf-8')
        (stage/'decoder_rebind.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        for path,value in snapshot.items():
            current=Path(path).stat()
            if (current.st_size,current.st_mtime_ns)!=value:raise ValueError('Source checkpoint changed during decoder rebind')
        cancel_check()
        if destination.exists():raise FileExistsError('Decoder rebind destination appeared during export')
        stage.rename(destination)
        return destination/written.name,report
    except BaseException:
        if writer is not None:writer.abort()
        if stage.exists():
            if stage.resolve().parent!=destination.parent or not stage.name.startswith('.'+destination.name+'-'):
                raise RuntimeError('Decoder rebind cleanup escaped its owned staging directory')
            shutil.rmtree(stage)
        raise


def summary(metadata):
    raw=metadata.get(KEY)
    if raw is None:return None
    from core.models.common.vae_source import read_vae_declaration
    from core.models.common.vae_source import latent_space_hash
    value=json.loads(raw);codec=read_vae_declaration(metadata)
    if not isinstance(value,dict):raise ValueError('Invalid MOSS decoder rebind receipt')
    for name,size in (('source_codec_hash',16),('target_codec_hash',16),('target_latent_hash',16),('frozen_sha256',64)):
        text=value.get(name)
        if not isinstance(text,str) or len(text)!=size or any(c not in '0123456789abcdef' for c in text):
            raise ValueError('Invalid MOSS decoder rebind digest')
    if value['target_latent_hash']!=latent_space_hash(codec.get('hash',''),codec.get('config') or {}):
        raise ValueError('MOSS decoder rebind normalization identity differs')
    if value.get('format')!=FORMAT or value.get('target_codec_hash')!=codec.get('hash') or value.get('optimizer')!='fresh-run-required':
        raise ValueError('Invalid MOSS decoder rebind identity')
    return {key:value[key] for key in ('format','source_codec_hash','target_codec_hash','target_latent_hash','frozen_sha256','optimizer')}
