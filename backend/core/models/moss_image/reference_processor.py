"""Verified local Qwen reference-image processor assets; never downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

FORMAT='moss-reference-processor-v1'
RECORD='moss_reference_processor.json'
VISION_FIELDS=('model_type','depth','hidden_size','intermediate_size','out_hidden_size','num_heads',
    'num_position_embeddings','in_channels','patch_size','spatial_merge_size','temporal_patch_size','hidden_act')


def _vision(config):
    return {key:getattr(config.vision_config,key) for key in VISION_FIELDS}


def _digest(data):return hashlib.sha256(data).hexdigest()


def _read(folder):
    folder=Path(folder)
    raw=(folder/'preprocessor_config.json').read_bytes()
    record=json.loads((folder/RECORD).read_text(encoding='utf-8'))
    if (not isinstance(record,dict) or set(record)!={'format','vision_config','processor_sha256','source'}
            or record['format']!=FORMAT or not isinstance(record['source'],dict) or record['processor_sha256']!=_digest(raw)):
        raise ValueError('MOSS reference processor bundle identity differs')
    json.dumps(record,allow_nan=False)
    return json.loads(raw),record


def bundle_path(paths):
    return Path(paths['tokenizer']).parent/'reference_processor'


def build(config,tokenizer,folder):
    from transformers import Qwen2VLImageProcessor,Qwen3VLProcessor,Qwen3VLVideoProcessor
    from .vision_conditioning import validate_processor
    data,record=_read(folder)
    if record['vision_config']!=_vision(config):raise ValueError('MOSS reference processor source vision config differs')
    image_processor=Qwen2VLImageProcessor.from_dict(data)
    video=Qwen3VLVideoProcessor(patch_size=config.vision_config.patch_size,
        temporal_patch_size=config.vision_config.temporal_patch_size,merge_size=config.vision_config.spatial_merge_size)
    processor=Qwen3VLProcessor(image_processor=image_processor,tokenizer=tokenizer,video_processor=video)
    validate_processor(SimpleNamespace(config=config),tokenizer,processor)
    effective=image_processor.to_dict()
    receipt=dict(format=FORMAT,processor_sha256=record['processor_sha256'],
        effective_sha256=_digest(json.dumps(effective,sort_keys=True,allow_nan=False).encode()),source=record['source'])
    return processor,receipt


def load(components):
    folder=bundle_path(components['component_paths'])
    if not folder.is_dir():raise ValueError('MOSS native references require a local reference_processor bundle; run tools/install_moss_reference_processor.py')
    return build(components['text_encoder'].config,components['tokenizer'],folder)


def inspect(model_path,*,text_encoder_path=None):
    from transformers import AutoTokenizer
    from .text import text_config
    from .component_locators import component_paths
    from .full_text import read_record
    paths=component_paths(model_path,text_encoder_path=text_encoder_path,require_native_vae=False)
    bundled=read_record(model_path)
    config=bundled['config'] if bundled is not None else json.loads((paths['text_encoder']/'config.json').read_text(encoding='utf-8-sig'))
    tokenizer=AutoTokenizer.from_pretrained(str(paths['tokenizer']),local_files_only=True,trust_remote_code=False)
    return build(text_config(config),tokenizer,bundle_path(paths))[1]


def install(model_path,source,*,destination=None,source_info=None):
    from transformers import AutoTokenizer,Qwen3_5Config,Qwen2VLImageProcessor
    from .component_locators import component_paths
    from .full_text import read_record
    paths=component_paths(model_path,require_native_vae=False)
    bundled=read_record(model_path)
    value=bundled['config'] if bundled is not None else json.loads((paths['text_encoder']/'config.json').read_text(encoding='utf-8-sig'))
    target=Qwen3_5Config.from_dict(value)
    source=Path(source);source_config=source/'config.json';source_processor=source/'preprocessor_config.json'
    original=json.loads(source_config.read_text(encoding='utf-8-sig'))
    if original.get('model_type')!='qwen3_5':raise ValueError('MOSS reference source must declare Qwen3.5')
    if _vision(Qwen3_5Config.from_dict(original))!=_vision(target):raise ValueError('MOSS reference source vision config differs')
    tokenizer=AutoTokenizer.from_pretrained(str(paths['tokenizer']),local_files_only=True,trust_remote_code=False)
    processor=Qwen2VLImageProcessor.from_dict(json.loads(source_processor.read_text(encoding='utf-8-sig')))
    folder=Path(destination).resolve() if destination is not None else bundle_path(paths).resolve()
    folder.parent.mkdir(parents=True,exist_ok=True)
    provenance=dict(source_info or {},config_sha256=_digest(source_config.read_bytes()),preprocessor_sha256=_digest(source_processor.read_bytes()))
    with tempfile.TemporaryDirectory(prefix='.moss-reference-',dir=folder.parent) as temporary:
        staging=Path(temporary)
        processor.save_pretrained(staging)
        record=dict(format=FORMAT,vision_config=_vision(target),
            processor_sha256=_digest((staging/'preprocessor_config.json').read_bytes()),source=provenance)
        (staging/RECORD).write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
        build(target,tokenizer,staging)
        if folder.exists():
            _,existing=_read(folder)
            if existing!=record:raise ValueError('MOSS reference processor destination already has a different bundle')
        else:staging.rename(folder)
    return folder,record


def snapshot_images(images):
    from PIL import Image
    if not isinstance(images,(list,tuple)) or any(not isinstance(image,Image.Image) for image in images):
        raise ValueError('MOSS references must be decoded PIL images')
    copies=[image.convert('RGB') for image in images]
    rows=[]
    for image in copies:
        pixels=json.dumps(image.size).encode()+image.tobytes()
        rows.append(dict(width=image.width,height=image.height,sha256=_digest(pixels),identity='rgb-pixels-v1'))
    return copies,rows