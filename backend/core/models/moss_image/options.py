"""Strict schema-owned MOSS generation options."""
from copy import deepcopy
import json
import math


def normalize_options(value, *, depth=None):
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    if isinstance(value,str):
        try:value=json.loads(value)
        except (ValueError,TypeError) as exc:raise ValueError('MOSS options must be valid JSON') from exc
    if value is None:value={}
    if not isinstance(value,dict):raise ValueError('MOSS options must be an object')
    if set(value)-set(MOSS_IMAGE_OPTIONS):raise ValueError('Unknown MOSS option fields')
    result={**deepcopy(MOSS_IMAGE_OPTIONS),**value}
    if type(result['fuse_qkv']) is not bool:raise ValueError('MOSS fuse_qkv must be boolean')
    length=result['max_sequence_length']
    if type(length) is not int or not 1<=length<=4096:raise ValueError('MOSS text budget must be in [1,4096]')
    for name in ('shift','slg_scale','slg_start','slg_stop'):
        number=result[name]
        if isinstance(number,bool) or not isinstance(number,(int,float)) or not math.isfinite(number):
            raise ValueError(f'MOSS {name} must be finite')
    if result['shift']<=0 or result['slg_scale']<0 or not 0<=result['slg_start']<=result['slg_stop']<=1:
        raise ValueError('Invalid MOSS shift or skip-guidance range')
    for name in ('uncond_skip_layers','slg_layers'):
        layers=result[name]
        if not isinstance(layers,list) or any(type(index) is not int or index<0 for index in layers):
            raise ValueError(f'MOSS {name} must contain valid zero-based block indices')
        if len(set(layers))!=len(layers):raise ValueError(f'MOSS {name} must not contain duplicate indices')
        # API expansion erases omission; serialized schema lists follow model depth.
        if depth is not None and layers == MOSS_IMAGE_OPTIONS[name]:
            layers=[index for index in layers if index<depth]
            result[name]=layers
        if depth is not None and any(index>=depth for index in layers):
            raise ValueError(f'MOSS {name} must contain valid zero-based block indices')
    return result
