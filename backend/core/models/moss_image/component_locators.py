"""Saved component paths can be resolved without loading the other components."""
import json
from pathlib import Path


def read_saved_locators(path):
    path=Path(path).resolve()
    sidecar=path.with_name(path.name+'.components.json')
    if not path.is_file() or not sidecar.is_file():return {}
    values=json.loads(sidecar.read_text(encoding='utf-8-sig'))
    if not isinstance(values,dict):raise ValueError('Invalid MOSS saved component locator schema')
    expected={'format','text_encoder','vae'} if values.get('format')=='moss-components-v1' else {'format','text_encoder','vae','tokenizer'}
    if set(values)!=expected or values['format'] not in ('moss-components-v1','moss-components-v2'):
        raise ValueError('Invalid MOSS saved component locator schema')
    result={}
    for key,value in values.items():
        if key=='format':continue
        if not isinstance(value,str) or not value:raise ValueError('Invalid MOSS component locator')
        locator=Path(value)
        result[key]=locator if locator.is_absolute() else path.parent/locator
    return result
