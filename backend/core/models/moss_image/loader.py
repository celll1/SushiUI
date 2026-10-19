"""Local MOSS Base/SFT component assembly; never downloads or executes remote code."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2
from transformers import AutoTokenizer

from .model import load_transformer, MOSSImageScheduler
from .text import load_text_encoder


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
        locators=json.loads(sidecar.read_text(encoding='utf-8-sig'))
        expected={'format','text_encoder','vae'} if locators.get('format')=='moss-components-v1' else {'format','text_encoder','vae','tokenizer'}
        if set(locators)!=expected or locators['format'] not in ('moss-components-v1','moss-components-v2'):
            raise ValueError('Invalid MOSS saved component locator schema')
        def resolve(value):
            if not isinstance(value,str) or not value:raise ValueError('Invalid MOSS component locator')
            locator=Path(value)
            return locator if locator.is_absolute() else path.parent/locator
        if text_encoder_path is None:text_encoder_path=resolve(locators['text_encoder'])
        if vae_path is None:vae_path=resolve(locators['vae'])
        if 'tokenizer' in locators:saved_tokenizer=resolve(locators['tokenizer'])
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


def load_components(path, *, torch_dtype=torch.bfloat16, text_encoder_path=None, vae_path=None):
    from core.models.common.vae_source import load_declared_latent_io
    declared=load_declared_latent_io(str(path),arch='moss_image',download=False) if Path(path).is_file() else None
    from core.models.common.single_file_format import read_metadata
    from core.models.common.vae_source import read_vae_declaration
    from .codec_artifact import is_native_bundle,load_native_bundle
    metadata=read_metadata(str(path)) if Path(path).is_file() else {}
    codec=read_vae_declaration(metadata)
    from core.models.components import native_codec_io
    native_io=native_codec_io.read(metadata)
    if native_io is not None and declared is None:raise ValueError('Native MOSS IO requires a declared target codec')
    native_bundle=is_native_bundle(codec)
    if (declared is not None or native_bundle) and vae_path is not None:raise ValueError('A saved MOSS codec cannot be overridden')
    paths=component_paths(path,text_encoder_path=text_encoder_path,vae_path=vae_path,require_native_vae=declared is None and not native_bundle)
    transformer=load_transformer(paths['transformer'],dtype=torch_dtype)
    from .full_text import read_record,load_encoder,validate_tokenizer
    full_text=read_record(path)
    validate_tokenizer(full_text,paths['tokenizer'])
    text_encoder=load_encoder(full_text,torch_dtype) if full_text is not None else load_text_encoder(paths['text_encoder'],dtype=torch_dtype)
    tokenizer=AutoTokenizer.from_pretrained(str(paths['tokenizer']),local_files_only=True,trust_remote_code=False)
    pair=getattr(transformer,'vae_latent_bridge',None)
    native_identity=None
    if declared is not None:
        module=declared.load_module(torch_dtype=torch.float32)
        if native_io is not None:
            vae,declared=native_codec_io.restore_codec(module,declared,native_io)
        else:
            if pair is None:raise ValueError('Saved MOSS codec is missing its alignment')
            from core.models.components.spatial_swap import restored_image_codec
            vae,declared=restored_image_codec(module,declared,pair.declaration)
    else:
        if pair is not None:raise ValueError('MOSS alignment is missing its saved codec')
        if native_bundle:vae,native_identity=load_native_bundle(path,codec)
        else:vae=AutoencoderKLFlux2.from_pretrained(str(paths['vae']),torch_dtype=torch.float32,local_files_only=True).eval()
    if text_encoder.config.text_config.hidden_size!=transformer.config.text_dim:
        raise ValueError('MOSS text hidden width does not match the transformer')
    if declared is None and (vae.config.latent_channels*4!=transformer.config.latent_channels or len(vae.config.block_out_channels)!=4):
        raise ValueError('MOSS requires an 8x FLUX.2 codec matching its packed channel width')
    manifest=paths['root']/'conversion_manifest.json'
    provenance=json.loads(manifest.read_text())['provenance'] if manifest.is_file() else None
    if provenance is None and Path(path).is_file():
        metadata=read_metadata(str(path))
        if metadata.get('moss_training_export')=='int8-convrot-v1':
            provenance=dict(kind='training_export',format='int8_convrot',source=metadata.get('moss_export_source'),
                step=metadata.get('step'),epoch=metadata.get('epoch'))
    if Path(path).is_file():
        from .schedule_free_export import read_record
        sf_record=read_record(read_metadata(str(path)))
        if sf_record is not None:provenance=dict(provenance or {},schedule_free=sf_record)
    from .native_io_conversion import migration_summary
    from .depth_conversion import describe as describe_depth
    depth=describe_depth(transformer)
    if depth is not None:provenance=dict(provenance or {},depth_conversion=depth)
    migration=migration_summary(metadata)
    if migration is not None:provenance=dict(provenance or {},native_codec_io=migration)
    from .clean_io_conversion import summary as clean_summary
    clean=clean_summary(metadata)
    if clean is not None:provenance=dict(provenance or {},clean_codec_io=clean)
    from .optimizer_warmstart import ATTR as warmstart_attr
    warmstart=getattr(transformer,warmstart_attr,None)
    if warmstart is not None:provenance=dict(provenance or {},optimizer_warmstart=warmstart)
    return dict(model_type='moss_image',transformer=transformer.eval(),text_encoder=text_encoder,
                tokenizer=tokenizer,vae=vae,scheduler=MOSSImageScheduler(),provenance=provenance,declared_vae=declared,codec_identity=declared or native_identity,
                full_text_record=full_text,component_paths={key:str(value) for key,value in paths.items()})
