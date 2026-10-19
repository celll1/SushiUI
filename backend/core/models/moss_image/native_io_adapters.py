"""Bind latent-space adapters to the plain codec they were trained against."""
import json
from core.models.components.native_codec_io import declaration,validate

KEY='moss_lora_native_io'


def metadata(model,*,dit):
    record=declaration(model) if dit else None
    return {} if record is None else {KEY:json.dumps(record,sort_keys=True,allow_nan=False)}


def validate_metadata(metadata,model):
    raw=metadata.get(KEY)
    expected=declaration(model)
    if raw is None and expected is None:return
    if not isinstance(raw,str) or len(raw.encode('utf-8'))>65536:
        raise ValueError('MOSS adapter requires its plain native codec identity')
    record=validate(json.loads(raw))
    if record!=expected:raise ValueError('MOSS adapter plain native codec identity differs')
