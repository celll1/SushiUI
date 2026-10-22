"""Codec identity and geometry without a computational latent bridge."""
import json
from dataclasses import replace

from .latent_adapter import ImageCodecContract, NormalizedImageVAE, validate_declaration

META_KEY = 'component.vae.native_io'
ATTR = '_native_codec_io'
FIELDS = {'version', 'channels', 'scale', 'ndim', 'norm', 'norm_pack',
          'input_channels', 'source', 'target_identity'}


def validate(value):
    if not isinstance(value, dict) or set(value) != FIELDS or type(value.get('version')) is not int or value['version'] != 1:
        raise ValueError('Unsupported native codec IO declaration')
    d = dict(value)
    if (any(type(d[k]) is not int or d[k] < 1 for k in ('channels', 'scale', 'norm_pack'))
            or type(d['ndim']) is not int or d['ndim'] not in (4, 5)
            or type(d['input_channels']) is not int or d['input_channels'] not in (3, 4)
            or not isinstance(d['source'], str) or not d['source']
            or not isinstance(d['target_identity'], str) or len(d['target_identity']) not in (16, 64)
            or any(c not in '0123456789abcdef' for c in d['target_identity'])):
        raise ValueError('Invalid native codec IO geometry or identity')
    identity_declaration(d)
    return d


def identity_declaration(d):
    return dict(validate_declaration(dict(version=1, method='paired_spatial', token_policy='target_native',
        old_channels=d['channels'], new_channels=d['channels'], old_scale=d['scale'], new_scale=d['scale'],
        ndim=d['ndim'], norm=d['norm'], norm_pack=d['norm_pack'], input_channels=d['input_channels'],
        source=d['source'], source_identity=d['target_identity'], target_identity=d['target_identity'])))


def from_alignment(d):
    if not d.get('target_identity'):
        raise ValueError('Native IO migration requires the target VAE latent identity')
    return validate(dict(version=1, channels=d['new_channels'], scale=d['new_scale'], ndim=d['ndim'],
        norm=d['norm'], norm_pack=d['norm_pack'], input_channels=d['input_channels'],
        source=d['source'], target_identity=d['target_identity']))


def read(metadata):
    raw = (metadata or {}).get(META_KEY)
    if raw is None:
        return None
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > 65536:
        raise ValueError('Invalid native codec IO metadata')
    if 'component.vae.alignment' in metadata:
        raise ValueError('Native codec IO cannot carry a spatial bridge declaration')
    return validate(json.loads(raw))


def declaration(model):
    value = getattr(model, ATTR, None)
    return None if value is None else validate(value)


def install(model, value):
    if value is None:
        return
    d = validate(value)
    if getattr(model, 'vae_latent_bridge', None) is not None:
        raise ValueError('Native codec IO cannot coexist with a latent bridge')
    geometry = getattr(model, '_native_codec_channel_geometry', None)
    channels = geometry() if geometry is not None else (model.in_channels, model.out_channels)
    if channels != (d['channels'], d['channels']):
        raise ValueError('Native codec IO disagrees with model channel geometry')
    setattr(model, ATTR, d)


def metadata(model):
    d = declaration(model)
    if d is None:
        return {}
    install(model, d)
    return {META_KEY: json.dumps(d, sort_keys=True, allow_nan=False)}


def validate_codec(resolved, d):
    c = ImageCodecContract.from_resolved(resolved)
    if (c.latent_channels, c.spatial_scale, c.latent_rank, c.normalization,
            c.normalization_pack, c.pixel_channels, resolved.latent_hash) != (
            d['channels'], d['scale'], d['ndim'], d['norm'], d['norm_pack'],
            d['input_channels'], d['target_identity']):
        raise ValueError('Native codec IO disagrees with the declared VAE identity or geometry')


def restore_codec(module, resolved, d):
    validate_codec(resolved, d)
    if isinstance(module, NormalizedImageVAE):
        module = module.inner
    return NormalizedImageVAE(module, identity_declaration(d)), replace(resolved, state_dict=None)
