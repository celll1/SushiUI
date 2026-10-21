"""Explicit weights-only adapter transfer across a proven decoder-only rebind."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .decoder_rebind import Cancelled,byte_equal

KEY='moss_decoder_adapter_rebind'
FORMAT='moss-decoder-adapter-rebind-v1'


def validate_paths(source_path,target_path,adapter_path,output_directory):
    paths=[Path(value).resolve() for value in (source_path,target_path,adapter_path,output_directory)]
    source,target,adapter,destination=paths
    if any(not value.is_file() for value in paths[:3]):raise ValueError('Select local source/target Full checkpoints and one adapter file')
    if source==target or adapter in (source,target):raise ValueError('Source, target and adapter must be different artifacts')
    if destination.exists() or Path(output_directory).is_symlink():raise FileExistsError('Adapter rebind destination already exists')
    if not destination.parent.is_dir():raise ValueError('Adapter rebind output parent must exist')
    from core.models.common.single_file_format import read_metadata
    for path in (source,target,adapter):
        if read_metadata(str(path)).get('model_type')!='moss_image':raise ValueError('Decoder adapter rebind requires declared MOSS artifacts')
    from .schedule_free_export import read_record
    record=read_record(read_metadata(str(adapter)))
    if record and record['weight_mode']=='training_y':raise ValueError('Select the Schedule-Free evaluation-x adapter for decoder rebind')
    return dict(zip(('source_path','target_path','adapter_path','output_directory'),paths))


def _latent(path):
    from core.models.common.single_file_format import read_metadata
    from core.models.common.vae_source import read_vae_declaration,latent_space_hash
    from core.adapters.base_identity import BaseLatentIdentity
    codec=read_vae_declaration(read_metadata(str(path)))
    if not codec:
        from .vae_training import load_training_vae
        module,facts=load_training_vae(path);del module
        if (facts['vae_class'],facts['scale_factor'],facts['norm'],facts['norm_pack'],facts['ndim'])!=('AutoencoderKLFlux2',8,'batchnorm',2,4):
            raise ValueError('Undeclared MOSS source must use its native FLUX.2 codec')
        return BaseLatentIdentity(latent_channels=facts['latent_channels'])
    if codec['identity_native']:return BaseLatentIdentity(latent_channels=int(codec['channels']))
    return BaseLatentIdentity(latent_channels=int(codec['channels']),vae_type=codec['type'],
        vae_hash=latent_space_hash(codec['hash'],codec['config']),struct_native=codec['struct_native'],identity_native=False)


def _text_owner(path):
    from .loader import component_paths
    return SimpleNamespace(model_path=str(path),moss_image_component_paths=component_paths(path,require_native_vae=False))


def _text_model(path):
    from .text import build_text_encoder
    from .full_text import read_record
    record=read_record(path)
    config=record['config'] if record else json.loads((_text_owner(path).moss_image_component_paths['text_encoder']/'config.json').read_text(encoding='utf-8-sig'))
    return build_text_encoder(config)


def _validate(path,model,latent,*,text_model=None):
    from .control import MossImageControl,FORMAT as CONTROL,UNET_FORMAT,CODEC_FORMAT,OUTPAINT_FORMAT
    from .vae_alignment import codec_contract
    from .control_text import split,payload_digest,PAYLOAD,UPDATE
    from .control_global import bind,strip_text_metadata
    from .fp8_base import prepare_generation
    from .lora import make_session,component
    from .text_adapters import component as text_component
    from .topology_adapter import load_session
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata() or {};values={key:handle.get_tensor(key) for key in handle.keys()}
    if not values or any(value.is_floating_point() and not torch.isfinite(value).all() for value in values.values()):
        raise ValueError('Adapter rebind requires finite tensors')
    control=metadata.get('format') in (CONTROL,UNET_FORMAT,CODEC_FORMAT,OUTPAINT_FORMAT)
    if control:
        module=MossImageControl.load(path,model.config,codec_geometry=codec_contract(model),topology=getattr(model,'_residual_unet_spec',None))
        bind(module,model)
        prepare_generation([SimpleNamespace(metadata=metadata)],model)
        _,text=split(values,metadata)
        if text and (PAYLOAD in metadata or metadata.get(UPDATE)=='frozen'):
            if metadata.get(PAYLOAD)!=payload_digest(text,metadata):raise ValueError('Control text payload digest differs')
        if not text:return 'control'
    session=make_session(lambda value:value,lambda *a:None,base_latent=lambda:latent)
    try:
        if control:
            from .control_text import KEY,BRIDGE_FORMAT
            if metadata.get(KEY)==BRIDGE_FORMAT:
                extras=[] if text_model is None else [text_component(text_model)]
                load_session(session,[dict(path=str(path),apply_to_unet=True)],model,component(model),extras)
            else:
                files=session.parse([dict(path=str(path),apply_to_unet=False)])
                for file in files:file.tensors=text;file.metadata=strip_text_metadata(metadata)
                session.load(files,[text_component(text_model)])
        else:
            extras=[] if text_model is None else [text_component(text_model)]
            load_session(session,[dict(path=str(path))],model,component(model),extras)
    finally:session.release()
    return 'control' if control else 'lora'


def _parent_hash(value,source,target,old_model,new_model):
    from .relora import parent_source_digest
    from .model import load_transformer
    if value==parent_source_digest(old_model):return parent_source_digest(new_model)
    for dtype in (torch.bfloat16,torch.float16):
        a=load_transformer(source,dtype=dtype)
        matched=value==parent_source_digest(a);del a
        if matched:
            b=load_transformer(target,dtype=dtype);result=parent_source_digest(b);del b
            return result
    raise ValueError('Adapter Parent base fingerprint differs from the source checkpoint')


def _metadata(metadata,source,target,old_model,new_model,*,has_text):
    from core.adapters.base_identity import BASE_LATENT_METADATA_KEYS,BaseLatentIdentity
    from .native_io_adapters import KEY as NATIVE,validate_metadata,metadata as native_metadata
    from .partition_global import PAYLOAD_KEY,payload_record,codec_identity
    from .control_global import KEY as CONTROL_GLOBAL
    from .control import CODEC_FORMAT,OUTPAINT_FORMAT
    from .vae_alignment import codec_contract
    updated=dict(metadata);old_latent,new_latent=_latent(source),_latent(target)
    from .frozen_refiner import KEY as REFINER,read as read_refiner,validate_metadata as validate_refiner,declaration
    frozen=read_refiner(metadata)
    if frozen is not None:
        validate_refiner(metadata,old_model)
        rebound=declaration(new_model)
        if frozen['weights_sha256']!=rebound['weights_sha256']:
            raise ValueError('Decoder adapter rebind cannot change frozen refiner weights')
        updated[REFINER]=json.dumps(rebound,sort_keys=True)
    if any(key in metadata for key in BASE_LATENT_METADATA_KEYS):
        if BaseLatentIdentity.from_metadata(metadata)!=old_latent:raise ValueError('Adapter declares a different source latent identity')
        for key in BASE_LATENT_METADATA_KEYS:updated.pop(key,None)
        updated.update(new_latent.to_metadata())
    elif 'moss_control_codec' not in metadata:raise ValueError('LoRA rebind requires a declared source latent identity')
    from .control_text import KEY as CONDITIONING,BRIDGE_FORMAT
    if metadata.get('moss_dit_lora')!='false' and ('moss_control_codec' not in metadata or metadata.get(CONDITIONING)==BRIDGE_FORMAT):
        validate_metadata(metadata,old_model)
        updated.pop(NATIVE,None);updated.update(native_metadata(new_model,dit=True))
    if 'moss_control_codec' in metadata:
        if json.loads(metadata['moss_control_codec'])!=codec_contract(old_model):raise ValueError('Control source codec differs')
        updated['moss_control_codec']=json.dumps(codec_contract(new_model),sort_keys=True)
        if updated['format']!=OUTPAINT_FORMAT:updated['format']=CODEC_FORMAT
    for key in (PAYLOAD_KEY,CONTROL_GLOBAL):
        if key not in metadata:continue
        record=json.loads(metadata[key])
        if record.get('codec')!=codec_identity(old_model):raise ValueError('Global payload source codec differs')
        updated[key]=json.dumps(payload_record(record['source'],codec_identity(new_model)),sort_keys=True)
    if metadata.get('moss_parent_lora_base_sha256'):
        updated['moss_parent_lora_base_sha256']=_parent_hash(metadata['moss_parent_lora_base_sha256'],source,target,old_model,new_model)
    material=json.loads(metadata['moss_relora_materialization']) if 'moss_relora_materialization' in metadata else None
    from .text_adapters import frozen_identity_members
    a,b=frozen_identity_members(_text_owner(source)),frozen_identity_members(_text_owner(target))
    if [x for x in a if x[0]!='transformer']!=[x for x in b if x[0]!='transformer']:
        raise ValueError('Decoder adapter rebind requires unchanged Qwen and tokenizer components')
    digest=lambda entries:hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
    old_hash,new_hash=digest(a),digest(b)
    if has_text:
        if metadata.get('moss_text_base_sha256')!=old_hash:raise ValueError('Text adapter source fingerprint differs')
        updated['moss_text_base_sha256']=new_hash
    if material is not None:
        if material.get('source_sha256')!=old_hash:raise ValueError('Materialized ReLoRA source fingerprint differs')
        material['source_sha256']=new_hash;updated['moss_relora_materialization']=json.dumps(material,sort_keys=True)
    return updated


def export_adapter(source_path,target_path,adapter_path,output_directory,*,cancel_check=None,progress=None):
    with torch.device('cpu'),torch.no_grad():
        return _export_adapter(source_path,target_path,adapter_path,output_directory,cancel_check=cancel_check,progress=progress)


def _export_adapter(source_path,target_path,adapter_path,output_directory,*,cancel_check=None,progress=None):
    cancel_check=(lambda:None) if cancel_check is None else cancel_check
    progress=(lambda value:None) if progress is None else progress
    paths=validate_paths(source_path,target_path,adapter_path,output_directory)
    source,target,adapter,destination=(paths[key] for key in ('source_path','target_path','adapter_path','output_directory'))
    from .decoder_rebind_verification import verify_pair
    from .model import load_transformer
    from .relora import file_digest
    from core.training.moss_full_export import inventory
    members={adapter,source,target}
    for path in (source,target):
        members.update(inventory(path)[1].values())
        sidecar=path.with_name(path.name+'.components.json')
        if sidecar.is_file():members.add(sidecar)
        owner=_text_owner(path)
        for key in ('text_encoder','tokenizer'):
            members.update(file for file in Path(owner.moss_image_component_paths[key]).rglob('*') if file.is_file())
    snapshot={path:(path.stat().st_size,path.stat().st_mtime_ns) for path in members}
    proof=verify_pair(source,target,cancel_check=cancel_check,progress=progress)
    cancel_check();progress(dict(phase='validating_source_adapter'))
    with safe_open(str(adapter),framework='pt',device='cpu') as handle:
        metadata=handle.metadata() or {};values={key:handle.get_tensor(key) for key in handle.keys()}
    has_text=any(key.startswith('lora_unet_text_encoder__') for key in values)
    old_model=load_transformer(source,dtype=torch.float32)
    text=_text_model(source) if has_text else None
    kind=_validate(adapter,old_model,_latent(source),text_model=text)
    cancel_check();new_model=load_transformer(target,dtype=torch.float32)
    updated=_metadata(metadata,source,target,old_model,new_model,has_text=has_text)
    source_hash=file_digest(adapter)
    receipt=dict(format=FORMAT,source=str(source),target=str(target),adapter=str(adapter),source_adapter_sha256=source_hash,
        optimizer='fresh-run-required',runtime='not-migrated',kind=kind,pair_proof=proof)
    from .frozen_refiner import read as read_refiner
    frozen=read_refiner(metadata)
    if frozen is not None:receipt['frozen_refiner']=dict(source=frozen,target=read_refiner(updated),weights='unchanged')
    if KEY in metadata:receipt['previous_rebind']=json.loads(metadata[KEY])
    updated[KEY]=json.dumps(receipt,sort_keys=True)
    cancel_check();stage=Path(tempfile.mkdtemp(prefix='.'+destination.name+'-',dir=destination.parent))
    try:
        path=stage/'moss_image_adapter.safetensors'
        save_file(values,str(path),metadata=updated)
        progress(dict(phase='validating_target_adapter'))
        _validate(path,new_model,_latent(target),text_model=text)
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            if set(handle.keys())!=set(values) or handle.metadata()!=updated:raise ValueError('Adapter rebind readback differs')
            for name,value in values.items():
                cancel_check()
                if not byte_equal(value,handle.get_tensor(name)):raise ValueError('Adapter rebind tensor bytes differ: '+name)
        for member,stamp in snapshot.items():
            current=member.stat()
            if (current.st_size,current.st_mtime_ns)!=stamp:raise ValueError('Adapter rebind source or target changed during conversion')
        receipt['output_sha256']=file_digest(path);receipt['tensors']=len(values)
        (stage/'adapter_rebind.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        cancel_check()
        if destination.exists():raise FileExistsError('Adapter rebind destination appeared during export')
        stage.rename(destination)
        return destination/path.name,receipt
    except BaseException:
        if stage.exists():
            if stage.resolve().parent!=destination.parent or not stage.name.startswith('.'+destination.name+'-'):
                raise RuntimeError('Adapter rebind cleanup escaped owned staging directory')
            shutil.rmtree(stage)
        raise
