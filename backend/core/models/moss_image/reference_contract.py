"""Reference artifact recipes can be inspected without importing training."""
import json

KEY='moss_reference_training'
CONDITIONING_KEY='moss_reference_conditioning'
FORMAT='moss-native-reference-training-v1'
EXTERNAL_FORMAT='moss-siglip2-reference-training-v1'
MUTABLE_FORMAT='moss-siglip2-trainable-reference-v1'
POLICY='external-siglip2-prefix-v1'
FIELDS={'format','processor_sha256','effective_sha256','null_policy','reference_policy'}


def read(metadata,*,key=KEY):
    raw=metadata.get(key)
    if raw is None:return None
    try:value=json.loads(raw)
    except (ValueError,TypeError) as exc:raise ValueError('Invalid MOSS reference training metadata') from exc
    policies={FORMAT:'native-full-image-v1',EXTERNAL_FORMAT:POLICY,MUTABLE_FORMAT:POLICY}
    if (not isinstance(value,dict) or set(value)!=FIELDS or not isinstance(value.get('format'),str) or value.get('format') not in policies
            or value.get('null_policy')!='drop-caption-and-references-v1' or value.get('reference_policy')!=policies.get(value.get('format'))):
        raise ValueError('Invalid MOSS reference training metadata')
    for key in ('processor_sha256','effective_sha256'):
        digest=value[key]
        if not isinstance(digest,str) or len(digest)!=64 or any(char not in '0123456789abcdef' for char in digest):
            raise ValueError('Invalid MOSS reference processor digest')
    return value


def read_conditioning(metadata):
    current=read(metadata);inherited=read(metadata,key=CONDITIONING_KEY)
    if current is not None and inherited not in (None,current):
        raise ValueError('Conflicting MOSS reference conditioning metadata')
    return current if current is not None else inherited


def lineage_effective(record):
    if not isinstance(record,dict) or not {'format','source_sha256','processor_sha256','target_dim'}<=record.keys():
        raise ValueError('MOSS reference conditioning requires its external VE provider')
    import hashlib
    return hashlib.sha256(json.dumps({key:record[key] for key in ('format','source_sha256','processor_sha256','target_dim')},sort_keys=True).encode()).hexdigest()
