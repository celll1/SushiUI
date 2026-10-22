"""Explicit resident SigLIP2 selection for MOSS reference generation."""
import hashlib
import json
from pathlib import Path
from core.models.common.single_file_format import read_metadata
from core.models.common.vision_processor_artifact import describe
from core.rewiring.fitting import state_digest
from .external_vision import FORMAT,PREFIX,read_record,load_payload


def source_stamp(path):
    path=Path(path)
    stat=path.stat()
    stamp=(stat.st_size,stat.st_mtime_ns)
    if not path.name.endswith('.index.json'):return stamp
    from core.models.common.vision_processor_artifact import _unique
    index=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=_unique)
    mapping=index.get('weight_map') if isinstance(index,dict) else None
    if not isinstance(mapping,dict):raise ValueError('Invalid MOSS external vision index')
    names={name for key,name in mapping.items() if key.startswith(PREFIX)}
    if not names or any(not isinstance(name,str) or Path(name).name!=name or ':' in name for name in names):
        raise ValueError('MOSS external vision shards must use local basenames')
    shards=[]
    for name in sorted(names):
        part=(path.parent/name).stat();shards.append((name,part.st_size,part.st_mtime_ns))
    return (stamp,tuple(shards))


def load_source(path,*,target_dim):
    from core.vision_encoder import SigLIP2VisionEncoderWrapper
    from .relora import file_digest
    before=source_stamp(path)
    metadata=read_metadata(str(path))
    record=read_record(metadata)
    if record is not None:
        vision=load_payload(path,target_dim=target_dim)
    else:
        vision=SigLIP2VisionEncoderWrapper(str(path),local_files_only=True)
        if type(target_dim) is not int or target_dim<vision.hidden_size:
            raise ValueError('MOSS external vision features cannot be truncated')
        processor=describe(vision.processor,vision.model.config.patch_size)
        record=dict(format=FORMAT,target_dim=target_dim,source_sha256=file_digest(path),
            state_sha256=state_digest(vision.state_dict_for_save()),processor_sha256=processor['sha256'])
        vision._moss_external_record=record
    if source_stamp(path)!=before:raise ValueError('MOSS external vision source changed during loading')
    vision._moss_external_source_stamp=before
    return vision


def reusable(vision,path,*,target_dim):
    record=getattr(vision,'_moss_external_record',None)
    if record is None or record['target_dim']!=target_dim:return False
    stamp=source_stamp(path)
    return stamp is not None and stamp==getattr(vision,'_moss_external_source_stamp',None)


def receipt(vision,*,target_dim,path):
    record=getattr(vision,'_moss_external_record',None)
    if record is None or record['target_dim']!=target_dim or vision.hidden_size>target_dim:
        raise ValueError('MOSS external reference encoder must be loaded for the active Qwen width')
    effective=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    return dict(record,effective_sha256=effective,source_name=Path(path).name,
        hidden_size=vision.hidden_size,max_num_patches=getattr(vision.processor,'image_processor',vision.processor).max_num_patches)
