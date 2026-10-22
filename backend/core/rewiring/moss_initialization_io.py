"""Native MOSS source ownership and atomic Hybrid initialization publication."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open

from .fitting import InitializationCancelled, state_digest
from .initialized_export import validate_package_name
from .spec import digest, read_checkpoint_metadata


def source_info(source, *, verify=True, cancelled=lambda: False, progress=lambda *a: None):
    from core.models.moss_image.model import _package_files
    from core.models.moss_image.depth_conversion import source_description
    root,config,entry=_package_files(Path(source))
    description=source_description(source)
    files=description['files']
    mapping=json.loads(entry.read_text(encoding='utf-8-sig'))['weight_map'] if entry.name.endswith('.index.json') else None
    metadata=None;locations={};shapes={};fingerprints={}
    paths=sorted(set(files+[entry]+([root/'config.json'] if (root/'config.json').is_file() else [])))
    total=sum(path.stat().st_size for path in paths);done=0
    for path in paths if verify else ():
        before=path.stat();sha=hashlib.sha256()
        with path.open('rb') as stream:
            while chunk:=stream.read(8*1024*1024):
                if cancelled():raise InitializationCancelled('MOSS source verification cancelled')
                sha.update(chunk);done+=len(chunk);progress(done,total)
        after=path.stat()
        if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError('MOSS initialization source changed during verification')
        fingerprints[path.name]=sha.hexdigest()
    for path in files:
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            current=handle.metadata() or {}
            if metadata is not None and current!=metadata:raise ValueError('MOSS shard metadata differs')
            metadata=current
            for name in handle.keys():
                if name in locations or mapping is not None and mapping.get(name)!=path.name:
                    raise ValueError('MOSS initialization shard ownership differs')
                locations[name]=path;shapes[name]=tuple(handle.get_slice(name).get_shape())
    if mapping is not None and set(mapping)!=set(locations):raise ValueError('MOSS initialization index is incomplete')
    return dict(config=config,entry=entry,metadata=metadata or {},locations=locations,shapes=shapes,
        sha256=digest(dict(config=config,files=fingerprints)) if verify else None,components=description['moss_components'])


def validate_source(model,info,*,verify_weights=True,cancelled=lambda:False):
    from core.models.components import native_codec_io
    if native_codec_io.read(info['metadata']) is not None:raise ValueError('MOSS initialization requires a native codec')
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.adapters import is_adapter_covered
    if (read_checkpoint_metadata(info['metadata']) is not None or getattr(model,'_residual_unet_spec',None) is not None
            or any(hasattr(model,key) for key in ('vae_latent_bridge','rewiring_modules','latent_detail_refiner'))):
        raise ValueError('MOSS initialization requires a native source without U-Net, codec swap or refiner')
    conductor=getattr(model,'_layer_offload_conductor',None)
    if getattr(model,'_block_offloader',None) is not None or conductor is not None and not getattr(conductor,'_closed',False):
        raise ValueError('MOSS initialization requires resident blocks')
    if any(parameter.grad is not None for parameter in model.parameters()) or any(is_adapter_covered(module) for module in model.modules()):
        raise ValueError('MOSS initialization requires no gradients or active adapters')
    from core.models.moss_image.residual_unet import native_config
    if native_config(model)!=info['config']:raise ValueError('Loaded MOSS native config differs from source')
    state=model.state_dict()
    names={name for name in info['locations'] if not name.startswith(('vae.','text_encoder.'))}
    if set(state)!=names or any(tuple(value.shape)!=info['shapes'][name] for name,value in state.items()):
        raise ValueError('Loaded MOSS native parameter layout differs from source')
    if any('fp8' in type(module).__name__.lower() for module in model.modules()):
        raise ValueError('MOSS Hybrid initialization requires floating or ConvRot native weights')
    for path in sorted(set(info['locations'].values())) if verify_weights else ():
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            for name in handle.keys():
                if cancelled():raise InitializationCancelled('MOSS loaded source verification cancelled')
                if name in state:
                    value=state[name].detach().cpu();expected=handle.get_tensor(name)
                    if value.shape!=expected.shape or not torch.equal(value,expected.to(value.dtype)):
                        raise ValueError('Loaded MOSS native weights differ from source: '+name)
    return {name:module for name,module in model.named_modules() if isinstance(module,ConvRotInt8Linear)}


def export_initialized_moss(model,source,destination,info,*,cancelled=lambda:False):
    from core.models.common.quantized_export import ShardWriter,DEFAULT_EXPORT_SHARD_BYTES
    from core.models.moss_image.residual_unet import model_topology_metadata
    from core.models.moss_image.execution import metadata_for
    from .provenance import validate_record
    destination=Path(destination);validate_package_name(destination.name)
    if destination.exists() or destination.is_symlink():raise FileExistsError('MOSS initialized output already exists')
    record=validate_record(model._hybrid_initialization,model._residual_unet_spec)
    if record['source_sha256']!=info['sha256'] or state_digest(model.rewiring_modules.state_dict())!=record['initialized_weights_sha256']:
        raise ValueError('MOSS fitted weights or source identity changed before publication')
    def check():
        if cancelled():raise InitializationCancelled('MOSS initialized export cancelled')
    check()
    if source_info(source,cancelled=cancelled)['sha256']!=info['sha256']:
        raise ValueError('MOSS initialization source changed before publication')
    appended={name:value.detach().cpu().contiguous().clone() for name,value in model.state_dict().items()
        if name.startswith(('rewiring_modules.','rewiring_detail_gates.','rewiring_phase_lift.','rewiring_preservation.'))}
    for name,value in appended.items():
        if name.startswith('rewiring_preservation.') and name.endswith('.coarse_only'):
            if value.dtype!=torch.bool or value.ndim!=0:
                raise ValueError('MOSS teacher retirement flags must be scalar booleans')
        elif value.dtype not in (torch.float32,torch.float16,torch.bfloat16) or not torch.isfinite(value).all():
            raise ValueError('MOSS initialized modules require finite floating weights')
    from .preservation import validate_loaded as validate_preservation
    validate_preservation(model)
    from .detail_gate import validate_loaded
    validate_loaded(model)
    from .phase import validate_loaded as validate_phase
    validate_phase(model)
    metadata=dict(info['metadata'],model_type='moss_image',moss_image_config=json.dumps(info['config']))
    metadata.update(model_topology_metadata(model));metadata.update(metadata_for(model))
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.moss-hybrid-init-') as temporary:
        stage=Path(temporary)/'model';stage.mkdir()
        writer=ShardWriter(str(stage/'moss_image_hybrid.safetensors'),metadata,DEFAULT_EXPORT_SHARD_BYTES)
        try:
            for path in sorted(set(info['locations'].values())):
                with safe_open(str(path),framework='pt',device='cpu') as handle:
                    for name in handle.keys():check();writer.add(name,handle.get_tensor(name))
            for name,value in appended.items():check();writer.add(name,value)
            entry=Path(writer.close())
            entry.with_name(entry.name+'.components.json').write_text(json.dumps(dict(format='moss-components-v2',**info['components']),indent=2)+'\n',encoding='utf-8')
            check()
            if source_info(source,cancelled=cancelled)['sha256']!=info['sha256']:
                raise ValueError('MOSS initialization source changed during publication')
            from core.models.moss_image.model import _package_files
            _,_,written=_package_files(entry)
            written_files=([written.parent/name for name in set(json.loads(written.read_text())['weight_map'].values())]
                if written.name.endswith('.index.json') else [written])
            restored={}
            for path in written_files:
                with safe_open(str(path),framework='pt',device='cpu') as handle:
                    if read_checkpoint_metadata(handle.metadata() or {})!=model._residual_unet_spec:
                        raise ValueError('MOSS initialized topology verification failed')
                    for name in handle.keys():
                        if name in appended:restored[name]=handle.get_tensor(name)
            if restored.keys()!=appended.keys() or any(not torch.equal(value,restored[name]) for name,value in appended.items()):
                raise ValueError('MOSS initialized module verification failed')
            check()
            if destination.exists() or destination.is_symlink():raise FileExistsError('MOSS initialized output already exists')
            stage.rename(destination)
        except BaseException:
            writer.abort();raise
    return dict(model_path=str(destination/entry.name),initialization=deepcopy(record))

def validate_components(components,info):
    from core.adapters import is_adapter_covered
    if components.get('declared_vae') is not None:
        raise ValueError('MOSS initialization requires a native codec')
    if any(is_adapter_covered(module) for module in components['text_encoder'].modules()):
        raise ValueError('MOSS initialization requires no active text adapters')
    paths=components.get('component_paths',{})
    if any(Path(paths.get(key,'')).resolve()!=Path(value).resolve() for key,value in info['components'].items()):
        raise ValueError('MOSS initialization component paths differ from source')