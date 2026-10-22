"""Local MOSS Base/SFT component assembly; never downloads or executes remote code."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2
from transformers import AutoTokenizer

from .model import load_transformer, MOSSImageScheduler
from .text import load_text_encoder


from .component_locators import component_paths


def load_components(path, *, torch_dtype=torch.bfloat16, text_encoder_path=None, vae_path=None):
    from core.models.common.vae_source import load_declared_latent_io
    declared=load_declared_latent_io(str(path),arch='moss_image',download=False) if Path(path).is_file() else None
    from core.models.common.single_file_format import read_metadata
    from core.models.common.vae_source import read_vae_declaration
    from .codec_artifact import is_native_bundle,load_native_bundle
    metadata=read_metadata(str(path)) if Path(path).is_file() else {}
    from .reference_training import read_conditioning as read_references
    reference_recipe=read_references(metadata)
    codec=read_vae_declaration(metadata)
    from core.models.components import native_codec_io
    native_io=native_codec_io.read(metadata)
    if native_io is not None and declared is None:raise ValueError('Native MOSS IO requires a declared target codec')
    native_bundle=is_native_bundle(codec)
    if (declared is not None or native_bundle) and vae_path is not None:raise ValueError('A saved MOSS codec cannot be overridden')
    paths=component_paths(path,text_encoder_path=text_encoder_path,vae_path=vae_path,require_native_vae=declared is None and not native_bundle)
    transformer=load_transformer(paths['transformer'],dtype=torch_dtype)
    from .external_artifact import inspect_source,entry
    external_record=inspect_source(paths['transformer'])
    if external_record is not None and external_record['target_dim']!=transformer.config.text_dim:
        raise ValueError('MOSS external vision target width differs from the model')
    from .full_text import read_record,load_encoder,validate_tokenizer
    full_text=read_record(path)
    validate_tokenizer(full_text,paths['tokenizer'])
    text_encoder=load_encoder(full_text,torch_dtype) if full_text is not None else load_text_encoder(paths['text_encoder'],dtype=torch_dtype)
    tokenizer=AutoTokenizer.from_pretrained(str(paths['tokenizer']),local_files_only=True,trust_remote_code=False)
    pair=getattr(transformer,'vae_latent_bridge',None)
    native_identity=None
    if native_bundle and pair is not None:
        from core.models.common.vae_source import resolve_vae_source
        declared=resolve_vae_source('model:'+str(path),arch='moss_image',download=False,require_backbone=False)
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
    from .decoder_rebind import summary as decoder_summary
    rebound=decoder_summary(metadata)
    if rebound is not None:provenance=dict(provenance or {},vae_decoder_rebind=rebound)
    from .materialization import summary as materialization_summary
    materialization=materialization_summary(metadata)
    if materialization is not None:provenance=dict(provenance or {},weight_materialization=materialization)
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
    transformer._moss_source_context=dict(model_path=str(path),moss_image_component_paths={key:str(value) for key,value in paths.items()})
    return dict(model_type='moss_image',transformer=transformer.eval(),text_encoder=text_encoder,
                tokenizer=tokenizer,vae=vae,scheduler=MOSSImageScheduler(),provenance=provenance,declared_vae=declared,codec_identity=declared or native_identity,
                external_vision_source=str(entry(paths['transformer'])) if external_record is not None else None,external_vision_record=external_record,
                reference_training_recipe=reference_recipe,full_text_record=full_text,component_paths={key:str(value) for key,value in paths.items()})
