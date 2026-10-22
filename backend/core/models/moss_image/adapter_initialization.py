"""Weights-only LoRA initialization lineage survives self-contained continuation."""
import hashlib
import json
from pathlib import Path

KEY='moss_lora_initialization'
FORMAT='moss-lora-init-v1'
ATTR='_moss_lora_initialization'
FIELDS={'format','mode','source','source_sha256','source_step','source_epoch','decoder_rebind','parent_source_sha256'}


def _digest(value,size):
    return isinstance(value,str) and len(value)==size and all(c in '0123456789abcdef' for c in value)


def validate(value):
    if not isinstance(value,dict) or set(value)!=FIELDS or value.get('format')!=FORMAT or value.get('mode')!='weights-only':
        raise ValueError('Invalid MOSS LoRA initialization receipt')
    if not isinstance(value['source'],str) or not value['source'] or not _digest(value['source_sha256'],64):
        raise ValueError('Invalid MOSS LoRA initialization source')
    if any(type(value[key]) is not int or value[key]<0 for key in ('source_step','source_epoch')):
        raise ValueError('Invalid MOSS LoRA initialization counters')
    if value['parent_source_sha256'] is not None and not _digest(value['parent_source_sha256'],64):
        raise ValueError('Invalid MOSS LoRA initialization parent')
    decoder=value['decoder_rebind']
    if decoder is not None:
        fields={'format','source_adapter_sha256','target_codec_hash','target_latent_hash','shared_sha256'}
        if not isinstance(decoder,dict) or set(decoder)!=fields or decoder.get('format')!='moss-decoder-adapter-rebind-v1':
            raise ValueError('Invalid MOSS LoRA decoder initialization lineage')
        if any(not _digest(decoder[key],size) for key,size in (('source_adapter_sha256',64),('target_codec_hash',16),('target_latent_hash',16),('shared_sha256',64))):
            raise ValueError('Invalid MOSS LoRA decoder initialization digest')
    encoded=json.dumps(value,sort_keys=True,allow_nan=False)
    if len(encoded.encode('utf-8'))>16384:raise ValueError('MOSS LoRA initialization receipt is too large')
    return json.loads(encoded)


def read(metadata):
    raw=metadata.get(KEY)
    if raw is None:return None
    if not isinstance(raw,str) or len(raw.encode('utf-8'))>16384:raise ValueError('Invalid MOSS LoRA initialization metadata')
    return validate(json.loads(raw))


def prepare(metadata,path,*,resuming):
    from .decoder_adapter_rebind import KEY as REBIND_KEY,FORMAT as REBIND_FORMAT
    previous=read(metadata)
    if resuming:
        if REBIND_KEY in metadata:raise ValueError('Decoder-rebound LoRA supplies weights-only initialization; use moss_adapter_initialization_path in a new run')
        return previous
    decoder=None if previous is None else previous['decoder_rebind']
    if REBIND_KEY in metadata:
        receipt=json.loads(metadata[REBIND_KEY])
        if not isinstance(receipt,dict) or not isinstance(receipt.get('pair_proof'),dict):raise ValueError('Invalid decoder LoRA initialization proof')
        proof=receipt['pair_proof']
        from core.adapters.base_identity import BaseLatentIdentity
        latent=BaseLatentIdentity.from_metadata(metadata)
        if proof.get('format')!='moss-decoder-pair-proof-v1' or latent is None or latent.vae_hash!=proof.get('target_latent_hash'):
            raise ValueError('Decoder LoRA initialization proof identity differs')
        if receipt.get('format')!=REBIND_FORMAT or receipt.get('kind')!='lora' or receipt.get('optimizer')!='fresh-run-required' or receipt.get('runtime')!='not-migrated':
            raise ValueError('Invalid decoder-rebound LoRA initialization receipt')
        decoder=dict(format=REBIND_FORMAT,source_adapter_sha256=receipt.get('source_adapter_sha256'),
            **{key:proof.get(key) for key in ('target_codec_hash','target_latent_hash','shared_sha256')})
    path=Path(path).resolve()
    with path.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
    return validate(dict(format=FORMAT,mode='weights-only',source=str(path),source_sha256=digest,
        source_step=int(metadata.get('step','0')),source_epoch=int(metadata.get('epoch','0')),decoder_rebind=decoder,
        parent_source_sha256=None if previous is None else previous['source_sha256']))


def install(adapter,record):
    setattr(adapter,ATTR,None if record is None else validate(record))


def metadata(adapter):
    value=getattr(adapter,ATTR,None)
    return {} if value is None else {KEY:json.dumps(validate(value),sort_keys=True)}


def effective_metadata(metadata):
    """Cumulative factors seed weights; their old merge history is not resumed."""
    result=dict(metadata)
    merges=int(result.get('moss_relora_merges','0'))
    if merges<0 or (merges and result.get('moss_relora_export')!='cumulative_fp32_v1'):
        raise ValueError('Invalid MOSS cumulative initializer export')
    result.update(step='0',epoch='0',moss_relora_merges='0')
    return result


def snapshot(path):
    stat=Path(path).stat()
    return stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


def validate_source(trainer,metadata):
    from core.adapters.spec import AdapterSpec,OPTION_BASE_LATENT
    from core.adapters.base_identity import BaseLatentIdentity
    from core.training.adapters.base_adapter import base_latent_metadata
    if metadata.get('model_type')!='moss_image' or metadata.get('moss_lora_layout') not in ('paths-v1','paths-v2'):
        raise ValueError('MOSS initialization requires a declared MOSS LoRA artifact')
    if any(key not in metadata for key in ('lora_rank','lora_alpha')):
        raise ValueError('MOSS initialization requires declared rank and alpha')
    from .schedule_free_export import read_record
    read_record(metadata)
    actual=AdapterSpec.from_metadata(metadata)
    expected=trainer.adapter.adapter_spec
    if (actual.algorithm!=expected.algorithm or actual.weight_decompose!=expected.weight_decompose
            or {k:v for k,v in actual.options.items() if k!=OPTION_BASE_LATENT}!=dict(expected.options)):
        raise ValueError('MOSS initialization adapter algebra differs')
    if BaseLatentIdentity.from_metadata(metadata)!=BaseLatentIdentity.from_metadata(base_latent_metadata(trainer)):
        raise ValueError('MOSS initialization latent identity differs')
    old=json.loads(metadata.get('moss_relora_materialization','null'))
    current=getattr(trainer,'_moss_relora_materialization',None)
    if old!=current:
        raise ValueError('MOSS initialization materialized-base execution differs')
