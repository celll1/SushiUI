"""Resolve the raw image codec for standalone VAE training, without DiT or Qwen."""
from pathlib import Path
import torch

from core.models.common.single_file_format import read_metadata
from core.models.common.vae_source import load_declared_latent_io, read_vae_declaration, resolve_vae_source
from .codec_artifact import is_native_bundle, load_native_bundle
from .component_locators import read_saved_locators


def load_training_vae(path):
    path=Path(path).resolve()
    declared=load_declared_latent_io(str(path),arch='moss_image',download=False) if path.is_file() else None
    codec=read_vae_declaration(read_metadata(str(path))) if path.is_file() else {}
    if declared is not None:
        resolved=declared
        module=None
    elif is_native_bundle(codec):
        module,resolved=load_native_bundle(path,codec)
    else:
        root=path if path.is_dir() else path.parent
        if root.name=='transformer':root=root.parent
        local=root/'vae'
        source=read_saved_locators(path).get('vae',local if local.is_dir() else root.parent/'shared/vae')
        resolved=resolve_vae_source('file:'+str(source),arch='moss_image',download=False,require_backbone=False)
        module=None
    facts=resolved.facts()
    if resolved.ndim!=4 or facts['pixel_channels']!=3 or facts['output_channels']!=3:
        raise ValueError('MOSS standalone VAE training requires a 2D RGB codec; video/RGBA supervision is not connected')
    if module is None:module=resolved.load_module(torch_dtype=torch.float32)
    return module,dict(format='moss_model',model_path=str(path),**facts)
