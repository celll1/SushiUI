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


def component_paths(path, *, text_encoder_path=None, vae_path=None,require_native_vae=True):
    path=Path(path).resolve()
    root=path if path.is_dir() else path.parent
    if root.name=='transformer' and (root.parent/'transformer/config.json').is_file():root=root.parent
    if not (root/'transformer/config.json').is_file() and not path.is_file():
        raise ValueError('Select a MOSS Base/SFT package, not the shared model container')
    from .full_text import read_record
    full_text=read_record(path)
    sidecar=path.with_name(path.name+'.components.json')
    saved_tokenizer=None
    if full_text is not None and text_encoder_path is not None:raise ValueError('A saved MOSS text encoder cannot be overridden')
    if path.is_file() and sidecar.is_file():
        locators=read_saved_locators(path)
        if text_encoder_path is None:text_encoder_path=locators['text_encoder']
        if vae_path is None:vae_path=locators['vae']
        saved_tokenizer=locators.get('tokenizer')
    local_te=root/'text_encoder'
    shared=root.parent/'shared'
    te=Path(text_encoder_path).resolve() if text_encoder_path else (local_te if local_te.is_dir() else shared/'text_encoder')
    tokenizer=te/'tokenizer'
    if not tokenizer.is_dir():tokenizer=te.parent/'tokenizer'
    if saved_tokenizer is not None:tokenizer=saved_tokenizer
    local_vae=root/'vae'
    vae=Path(vae_path).resolve() if vae_path else (local_vae if local_vae.is_dir() else shared/'vae')
    for label,directory in (('text encoder',te),)*int(full_text is None)+(('tokenizer',tokenizer),)+(('VAE',vae),)*require_native_vae:
        if not directory.is_dir():raise ValueError(f'MOSS local {label} is missing: {directory}')
    if full_text is None and not (te/'config.json').is_file():raise ValueError('MOSS text encoder config is missing')
    if require_native_vae and not (vae/'config.json').is_file():raise ValueError('MOSS VAE config is missing')
    return dict(root=root,transformer=path,text_encoder=te,tokenizer=tokenizer,vae=vae)
