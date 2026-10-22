"""Lightweight MOSS native package/signature discovery."""
import json
from pathlib import Path
from safetensors import safe_open

from .model import is_moss_signature


def is_moss_artifact(path):
    path=Path(path)
    try:
        if path.is_dir():
            config=path/'transformer/config.json'
            if not config.is_file():config=path/'config.json'
            value=json.loads(config.read_text(encoding='utf-8-sig'))
            return value.get('_class_name')=='MOSSImageTransformer'
        if path.name.endswith('.safetensors.index.json'):
            value=json.loads(path.read_text(encoding='utf-8-sig'))
            return value.get('metadata',{}).get('model_type')=='moss_image' or is_moss_signature(value.get('weight_map',{}))
        if path.suffix=='.safetensors':
            with safe_open(str(path),framework='pt',device='cpu') as handle:
                return (handle.metadata() or {}).get('model_type')=='moss_image' or is_moss_signature(handle.keys())
    except (OSError,ValueError,TypeError):
        return False
    return False
