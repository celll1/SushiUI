"""Keep MOSS initialization paths inside their architecture before dispatch."""
from api.param_defaults import TRAINING_DEFAULTS as D

FIELDS=('moss_optimizer_warmstart_path','moss_adapter_initialization_path')


def validate(config,*,model_path=None,arch=None):
    values={key:config.get(key,D[key]) for key in FIELDS}
    for key,value in values.items():
        if not isinstance(value,str):raise ValueError(f'{key} must be a string')
    if not any(values.values()):return
    if arch is None:
        from .discovery import is_moss_artifact
        arch='moss_image' if model_path and is_moss_artifact(model_path) else None
    if arch!='moss_image':
        active=', '.join(key for key,value in values.items() if value)
        raise ValueError(f'{active} requires a MOSS-Image base artifact')
