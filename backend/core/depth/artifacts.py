"""Exact source weights and atomic native artifact publication for depth conversions."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from safetensors import safe_open
import torch

from core.rewiring.spec import canonical_json, checkpoint_metadata, digest
from core.rewiring.initialized_export import validate_output_name, validate_package_name
from .conversion import clone_native
from .ports import port_for

META = 'sushi.depth.conversion'
META_HASH = 'sushi.depth.conversion_sha256'
DTYPES = {torch.float32:'F32', torch.float16:'F16', torch.bfloat16:'BF16', torch.uint8:'U8',
          torch.int64:'I64', torch.int32:'I32', torch.int16:'I16', torch.int8:'I8', torch.bool:'BOOL'}


def describe_source(path, architecture):
    path = Path(path).resolve(strict=True)
    result = dict(root=path, files=[], package=None, metadata={}, config=None, external={})
    if architecture=='moss_image':
        from core.models.moss_image.depth_conversion import source_description
        result.update(source_description(path))
    elif architecture == 'qwen_image_21' and (path.is_dir() or path.name == 'manifest.json'):
        from core.models.qwen_image_21.artifact import load_manifest
        manifest = load_manifest(str(path))
        result.update(root=path if path.is_dir() else path.parent, files=[Path(manifest.transformer)], package='qwen_image_21', manifest=manifest,
                      config=deepcopy(manifest.transformer_config))
    elif architecture == 'ming_image_01':
        from core.models.ming_image_01.artifact import inspect_artifact
        from core.rewiring.ming_source import transformer_files
        artifact = inspect_artifact(path)
        files, _ = transformer_files(artifact.components['transformer'])
        result.update(root=artifact.root,files=files, package='ming_image_01', artifact=artifact,
                      config=deepcopy(artifact.configs['transformer']))
        if artifact.configs['transformer'].get('vae_alignment') is not None:
            from core.models.ming_image_01.vae_alignment import WEIGHTS,NAME
            result['external'][NAME+'.']=artifact.root/WEIGHTS
    else:
        if not path.is_file() or path.suffix.lower() != '.safetensors':
            raise ValueError('This depth port requires a native standalone safetensors source')
        result['files'] = [path]
    with safe_open(str(result['files'][0]), framework='pt', device='cpu') as h:
        result['metadata'] = h.metadata() or {}
    result['config_key'] = {'anima':'transformer_config', 'zimage':'transformer_config',
                            'krea2':'krea2_config', 'qwen_image_21':'config',
                            'ming_image_01':'transformer_config','moss_image':'moss_image_config'}[architecture]
    if result['config'] is None:
        raw = result['metadata'].get(result['config_key'])
        result['config'] = json.loads(raw) if raw else None
    tracked=result['files']+list(result['external'].values())
    result['identities'] = {str(p): _identity(p.stat()) for p in tracked}
    return result


def _identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def verify_source(source):
    if any(_identity(Path(p).stat()) != identity for p,identity in source['identities'].items()):
        raise ValueError('Depth source changed during conversion')


def source_digest(source, cancelled=lambda: False):
    h = hashlib.sha256()
    for path in source['files']+list(source['external'].values()):
        h.update(path.name.encode() + b'\0')
        with path.open('rb') as stream:
            while chunk := stream.read(8*1024*1024):
                if cancelled():
                    from core.rewiring.fitting import InitializationCancelled
                    raise InitializationCancelled('Depth source verification cancelled')
                h.update(chunk)
    verify_source(source)
    return h.hexdigest()


def _handles(source, stack):
    handles, keys = [], {}
    for path in source['files']:
        h = stack.enter_context(safe_open(str(path), framework='pt', device='cpu'))
        for key in h.keys():
            if key in keys:
                raise ValueError('Depth source has duplicate native tensor keys')
            keys[key] = h
        handles.append(h)
    return handles, keys


def source_prefix(model, keys, excluded=()):
    names = {n:p for n,p in model.named_parameters() if not any(n.startswith(prefix) for prefix in excluded)}
    anchor = next(iter(names))
    prefixes = [key[:-len(anchor)] for key in keys if key.endswith(anchor)]
    valid = [prefix for prefix in prefixes if all(prefix+n in keys and
             tuple(keys[prefix+n].get_slice(prefix+n).get_shape()) == tuple(p.shape) for n,p in names.items())]
    if len(valid) != 1:
        raise ValueError('Source keys do not uniquely match the native transformer; export a native checkpoint first')
    return valid[0]


def load_exact(template, architecture, source):
    """Restore checkpoint precision instead of cloning rounded inference weights."""
    port = port_for(architecture)
    from core.block_ops.ports import read as read_operators
    if read_operators(source['metadata'],architecture)!=getattr(template,'_block_operators',[]):raise ValueError('Loaded block operators differ from source metadata')
    if source['config'] is not None:
        declared = port.topology_port().native_config(source['config'])
        if canonical_json(declared) != canonical_json(port.config(template)):
            raise ValueError('Loaded native config differs from the depth source checkpoint')
    if architecture == 'anima':
        from core.models.components.native_codec_io import read
        if read(source['metadata']) != getattr(template,'_native_codec_io',None):
            raise ValueError('Loaded native codec identity differs from the depth source')
    model = clone_native(template, port).cpu()
    with ExitStack() as stack:
        _, keys = _handles(source, stack)
        prefix = source_prefix(model, keys,source['external'])
        external={prefix:stack.enter_context(safe_open(str(path),framework='pt',device='cpu'))
                  for prefix,path in source['external'].items()}
        native_names=set(model.state_dict())
        if any(key.startswith(prefix+port.blocks+'.') and key[len(prefix):] not in native_names for key in keys):
            raise ValueError('Source has native blocks outside its declared depth')
        state = {}
        for name, value in model.state_dict().items():
            key = prefix + name
            owner=next((p for p in external if name.startswith(p)),None)
            if owner is not None:
                state[name]=external[owner].get_tensor(name[len(owner):])
            elif key in keys:
                state[name] = keys[key].get_tensor(key)
            else:
                state[name] = value.detach().cpu().clone()
        if any(p.dtype not in (torch.float32, torch.float16, torch.bfloat16)
               for name,p in state.items() if name in dict(model.named_parameters())):
            raise ValueError('Depth conversion requires a floating source checkpoint')
        model.load_state_dict(state, strict=True, assign=True)
    port.validate(model)
    source['prefix'] = prefix
    return model


def model_metadata(model):
    record=getattr(model,'_depth_conversion',None)
    result={} if record is None else {META:canonical_json(record),META_HASH:digest(record)}
    if getattr(model,'_block_operators',None):
        from core.block_ops.ports import metadata
        result.update(metadata(model,model._block_operator_architecture))
    return result


def restore_metadata(model,metadata):
    present={META,META_HASH}.intersection(metadata)
    if not present:
        return
    if present!={META,META_HASH} or not all(isinstance(metadata[k],str) for k in present):
        raise ValueError('Incomplete depth conversion metadata')
    if len(metadata[META].encode())>4*1024*1024:
        raise ValueError('Depth conversion record exceeds its size limit')
    record=json.loads(metadata[META])
    if not isinstance(record,dict) or record.get('version')!=1 or digest(record)!=metadata[META_HASH]:
        raise ValueError('Invalid depth conversion record identity')
    port=port_for(record.get('architecture'))
    if type(record.get('target_count')) is not int or record['target_count']!=len(getattr(model,port.blocks)):
        raise ValueError('Depth record differs from the loaded native block count')
    if record.get('target_operators',[])!=getattr(model,'_block_operators',[]):raise ValueError('Depth record differs from block operator declaration')
    model._depth_conversion=record


def _write_component(model, teacher, source, plan, output, cancelled):
    from core.rewiring.fitting import InitializationCancelled
    verify_source(source)
    port = port_for(plan['architecture'])
    md = deepcopy(source['metadata'])
    for key in list(md):
        if key.startswith(('sushi.rewire.', 'sushi.hybrid.')) or key=='sushi.dit_structure_transition':
            del md[key]
    if plan['target_topology'] is not None:
        md.update(checkpoint_metadata(plan['target_topology']))
    if plan['architecture']=='moss_image':
        from core.models.moss_image.depth_conversion import export_metadata
        md=export_metadata(model,md,source["metadata"])
    config = deepcopy(source['config'] or port.config(teacher))
    config[port.count] = plan['target_count']
    md[source['config_key']] = canonical_json(config)
    record = json.loads(canonical_json(plan))
    record['source_sha256'] = source_digest(source, cancelled)
    record['source_digest_method']='named_files_sha256_v1'
    if META_HASH in md:
        record['parent_record_sha256'] = md[META_HASH]
    encoded_record=canonical_json(record)
    if len(encoded_record.encode('utf-8'))>4*1024*1024:raise ValueError('Depth conversion record exceeds its size limit')
    md.update({META:encoded_record, META_HASH:digest(record)})
    from core.block_ops.ports import metadata as operator_metadata,META as OP_META,HASH as OP_HASH
    md.pop(OP_META,None);md.pop(OP_HASH,None);md.update(operator_metadata(model,plan['architecture']))
    state = {n:v for n,v in model.state_dict().items() if not any(n.startswith(p) for p in source['external'])}
    prefix = source.get('prefix', '')
    with ExitStack() as stack:
        _, keys = _handles(source, stack)
        old_native = {prefix + name for name in teacher.state_dict()}
        foreign = sorted(set(keys) - old_native)
        if any(key.startswith(prefix+port.blocks+'.') for key in foreign):
            raise ValueError('Source has unexplained native blocks outside its declared depth')
        header, offset = {'__metadata__':md}, 0
        tensors = [(key, keys[key].get_tensor(key),keys[key].get_slice(key).get_dtype()) for key in foreign]
        tensors.extend((prefix+name,value,DTYPES.get(value.dtype)) for name,value in state.items())
        for key,value,label in tensors:
            if key in header or label is None:
                raise ValueError('Depth export has a duplicate key or unsupported native dtype')
            size = value.numel()*value.element_size()
            header[key] = dict(dtype=label, shape=list(value.shape), data_offsets=[offset,offset+size])
            offset += size
        encoded = canonical_json(header).encode()
        encoded += b' '*(-len(encoded)%8)
        if len(encoded)>64*1024*1024:
            raise ValueError('Depth checkpoint header exceeds its size limit')
        with output.open('xb') as stream:
            stream.write(struct.pack('<Q',len(encoded))); stream.write(encoded)
            for _,value,_ in tensors:
                if cancelled():
                    raise InitializationCancelled('Depth publication cancelled')
                data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                stream.write(memoryview(data))
            stream.flush(); os.fsync(stream.fileno())
    verify_source(source)
    with safe_open(str(output),framework='pt',device='cpu') as h:
        saved = h.metadata()
        if json.loads(saved[META]) != record or saved[META_HASH] != digest(record):
            raise ValueError('Depth publication metadata verification failed')
        for name,value in state.items():
            if not torch.equal(h.get_tensor(prefix+name),value.detach().cpu()):
                raise ValueError('Depth publication tensor verification failed')
    return config, record


def destination(source, output_name, output_directory=None):
    package = source['package']
    (validate_package_name if package else validate_output_name)(output_name)
    directory=source['root'].parent if output_directory is None else Path(output_directory).resolve(strict=True)
    if not directory.is_dir():raise ValueError('Depth output directory must already exist')
    if package and directory.is_relative_to(source['root'] if source['root'].is_dir() else source['root'].parent):
        raise ValueError('Depth output must remain outside its source package')
    return directory / ((output_name if package else Path(output_name).stem) + '.depth')


def publish(model, teacher, source, plan, output_name, *, cancelled=lambda: False, sidecars=None, output_directory=None, register_staging=None):
    root = source['root']
    directory = root.parent if output_directory is None else Path(output_directory).resolve(strict=True)
    package = source['package']
    (validate_package_name if package else validate_output_name)(output_name)
    output = destination(source, output_name, output_directory)
    if os.path.lexists(output):
        raise FileExistsError('Depth conversion never overwrites an existing artifact')
    with tempfile.TemporaryDirectory(dir=directory,prefix='.sushi-depth-') as tmp:
        if register_staging is not None:register_staging(Path(tmp))
        staging = Path(tmp)/'artifact'; staging.mkdir()
        target = staging/output_name if package else staging
        if package:target.mkdir()
        if not package:
            _,record = _write_component(model,teacher,source,plan,target/output_name,cancelled)
        elif package == 'qwen_image_21':
            manifest = source['manifest']
            manifest_path = root/'manifest.json' if root.is_dir() else root
            raw = json.loads(manifest_path.read_text(encoding='utf-8'))
            config,record = _write_component(model,teacher,source,plan,target/'transformer.safetensors',cancelled)
            raw['components'] = {key:getattr(manifest,key) for key in
                                 ('text_encoder','vae','processor','text_encoder_config','scheduler')}
            raw['components']['transformer'] = 'transformer.safetensors'
            raw['transformer_config'] = config
            (target/'manifest.json').write_text(json.dumps(raw,indent=2),encoding='utf-8')
            from core.models.qwen_image_21.artifact import load_manifest
            load_manifest(str(target))
        else:
            from core.models.ming_image_01.artifact import write_manifest
            artifact = source['artifact']
            for name,path in artifact.components.items():
                if name == 'transformer':continue
                _copy_asset(path,target/name,cancelled)
            transformer = target/'transformer'; transformer.mkdir()
            config,record = _write_component(model,teacher,source,plan,transformer/'diffusion_pytorch_model.safetensors',cancelled)
            (transformer/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
            for path in source['external'].values():_copy_asset(path,target/path.name,cancelled)
            if (artifact.root/'partition_global').is_dir():
                _copy_asset(artifact.root/'partition_global',target/'partition_global',cancelled)
            for name in ('LICENSE','LICENSE.md','LICENSE.txt','NOTICE','training.json'):
                if (artifact.root/name).is_file():_copy_asset(artifact.root/name,target/name,cancelled)
            write_manifest(target,source=artifact.source)
        if plan['architecture']=='moss_image':
            locator=target/(output_name+'.components.json')
            locator.write_text(json.dumps(dict(format='moss-components-v2',**source['moss_components']),indent=2),encoding='utf-8')
        if sidecars is not None:
            sidecars(staging)
        if cancelled():
            from core.rewiring.fitting import InitializationCancelled
            raise InitializationCancelled('Depth publication cancelled')
        verify_source(source)
        if os.path.lexists(output):raise FileExistsError(output)
        os.rename(staging,output)
    return dict(model_path=str(output/output_name),artifact_directory=str(output),record=record)


def _copy_asset(source, target, cancelled):
    from core.rewiring.fitting import InitializationCancelled
    if source.is_symlink() or getattr(source.lstat(),'st_file_attributes',0) & 1024:
        raise ValueError('Depth package assets must be owned files without links')
    if source.is_dir():
        target.mkdir()
        for path in sorted(source.iterdir()):_copy_asset(path,target/path.name,cancelled)
    else:
        before = _identity(source.stat())
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            while chunk := incoming.read(8*1024*1024):
                if cancelled():raise InitializationCancelled('Depth package copy cancelled')
                outgoing.write(chunk)
        if _identity(source.stat()) != before:
            raise ValueError('Depth source asset changed during copy')
