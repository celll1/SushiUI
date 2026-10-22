"""Verified ports retain native modulation, text updates, positions and FFNs."""
from copy import deepcopy
import json

import torch
from torch import nn

from api.param_defaults import BLOCK_OPERATOR_DEFAULTS as DEFAULTS
from core.rewiring.spec import canonical_json, digest
from .modules import SpatialOperator

PORTS = {'anima': ('blocks', 'self_attn'), 'krea2': ('transformer_blocks', 'attn'), 'moss_image': ('layers', '')}
META = 'sushi.block_operators'
HASH = META + '_sha256'


def normalize(items, architecture, count):
    if not isinstance(items, list) or len(items) > 128:
        raise ValueError('Block replacements require a bounded list')
    if items and architecture not in PORTS:
        raise ValueError(f'Block operator conversion is unsupported for {architecture}')
    result, used = [], set()
    for raw in items:
        if not isinstance(raw, dict) or set(raw)-{'block','kind','factor','rank'} or not {'block','kind'} <= set(raw):
            raise ValueError('Replacement requires block, kind and optional factor/rank')
        item = {**DEFAULTS, **raw}
        if (type(item['block']) is not int or not 0 <= item['block'] < count or item['block'] in used
                or item['kind'] not in ('packed_attention', 'cnn_attention', 'phase_cnn_attention')
                or type(item['factor']) is not int or not 2 <= item['factor'] <= 4
                or type(item['rank']) is not int or not 1 <= item['rank'] <= 1024):
            raise ValueError('Invalid or duplicate block operator specification')
        used.add(item['block']); result.append(item)
    return sorted(result, key=lambda item: item['block'])


def install(model, architecture, specifications):
    body, attention = PORTS[architecture]
    blocks = getattr(model, body)
    specifications = normalize(specifications, architecture, len(blocks))
    previous = getattr(model, '_block_operators', [])
    if any(item not in specifications for item in previous):
        raise ValueError('Changing an installed operator requires an explicit conversion')
    for spec in specifications:
        native = blocks[spec['block']].get_submodule(attention)
        if getattr(native, '_style_ctx', None) is not None:
            raise ValueError('Block operators do not support reference-style injection')
        projection = native.proj['o'] if architecture == 'moss_image' else native.output_proj if architecture == 'anima' else native.to_out[0]
        if not isinstance(projection, nn.Linear) or projection.weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError('Block operator conversion requires dense floating projections')
        reference = projection.weight
        existing = getattr(native, 'spatial_operator', None)
        if existing is not None:
            if (existing.kind != spec['kind'] or existing.factor != spec['factor']
                    or existing.rank != min(spec['rank'], projection.in_features)):
                raise ValueError('Installed operator differs from its declaration')
            continue
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            native.spatial_operator = SpatialOperator(projection.in_features, spec).to(device=reference.device, dtype=reference.dtype)
        if architecture == 'anima' and spec['kind'].endswith('cnn_attention'):
            for name in ('q_proj', 'k_proj', 'q_norm', 'k_norm'):
                delattr(native, name)
    model._block_operators = deepcopy(specifications)
    model._block_operator_architecture = architecture


def metadata(model, architecture):
    specs = getattr(model, '_block_operators', [])
    if not specs:
        return {}
    count = len(getattr(model, PORTS[architecture][0]))
    record = dict(version=1, architecture=architecture, count=count, replacements=normalize(specs, architecture, count))
    return {META: canonical_json(record), HASH: digest(record)}


def read(metadata_, architecture):
    if not {META, HASH}.intersection(metadata_):
        return []
    if ({META, HASH}.intersection(metadata_) != {META, HASH}
            or not all(isinstance(metadata_[key], str) for key in (META,HASH))
            or len(metadata_[META].encode()) > 65536):
        raise ValueError('Incomplete or oversized block operator metadata')
    from core.rewiring.spec import _unique_object
    record = json.loads(metadata_[META], object_pairs_hook=_unique_object)
    if (not isinstance(record, dict) or set(record) != {'version','architecture','count','replacements'}
            or type(record['version']) is not int or record['version'] != 1
            or record['architecture'] != architecture or digest(record) != metadata_[HASH]
            or type(record['count']) is not int or not 1 <= record['count'] <= 4096):
        raise ValueError('Invalid block operator identity')
    return normalize(record['replacements'], architecture, record['count'])


def restore(model, architecture, metadata_):
    specs = read(metadata_, architecture)
    if specs:
        record = json.loads(metadata_[META])
        if record['count'] != len(getattr(model, PORTS[architecture][0])):
            raise ValueError('Block operator count differs from native model')
        install(model, architecture, specs)


def validate_loaded(model, missing, unexpected):
    declared = getattr(model, '_block_operators', [])
    if any('spatial_operator.' in key for key in (*missing, *unexpected)):
        raise ValueError('Block operator weights are missing or unexpected')
    if declared and (missing or unexpected):
        raise ValueError('Operator-bound native checkpoint has missing or unexpected weights')
    for module in model.modules():
        if isinstance(module, SpatialOperator) and any(not torch.isfinite(p).all() for p in module.parameters()):
            raise ValueError('Block operator parameters must be finite')


def validate_binding(metadata_,model):
    if not {META,HASH}.intersection(metadata_):return
    specs=read(metadata_,'moss_image')
    record=json.loads(metadata_[META])
    if record['count']!=len(model.layers) or specs!=getattr(model,'_block_operators',[]):
        raise ValueError('MOSS operator-bound adapter requires its matching converted base')
