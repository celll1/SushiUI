"""Native CPU ConvRot generation conversion with per-component continuation."""
from copy import deepcopy
import time

import torch
from torch import nn

from core.models.common.convrot_int8_linear import ConvRotInt8Linear
from core.models.common.int8_runtime_quantize import (
    already_weight_only_quantized, float8_weight_linear_count, lora_wrapped_count,
)
from .conversion import eligible_linears, quantize_verified_weight
from .model import CONFIG_FIELDS

FORMAT = 'moss-runtime-convrot-v1'
ATTRIBUTE = '_moss_runtime_quantization'
COMPONENTS = {'transformer': 'unet_quantization', 'text_encoder': 'text_encoder_quantization'}


def _record(module):
    value = getattr(module, ATTRIBUTE, None)
    if value is not None and (not isinstance(value, dict) or value.get('format') != FORMAT):
        raise ValueError('Invalid MOSS runtime quantization state')
    return value


def canonical_params(components, values):
    result = dict(values)
    for name, key in COMPONENTS.items():
        saved = _record(components[name])
        if saved and saved['layers']:
            result[key] = 'int8'
    return result


def _inventory(module, component):
    # Qwen meta construction may initialize real rotary buffers; preserve CPU RNG.
    with torch.random.fork_rng(devices=[]):
        if component == 'transformer':
            return eligible_linears({key: getattr(module.config, key) for key in CONFIG_FIELDS})
        from .text import eligible_text_linears
        return eligible_text_linears(module.config.to_dict())


def _preflight(module, component):
    if lora_wrapped_count(module):
        raise ValueError(f'{component}: live adapter wrappers require removal before conversion')
    saved = _record(module)
    packed = already_weight_only_quantized(module) + float8_weight_linear_count(module)
    if saved is None and (packed or getattr(module, '_moss_fp8_record', None)):
        return 'checkpoint_owned', [], None
    shapes = _inventory(module, component)
    done = {row['name'] for row in saved['layers']} if saved else set()
    if packed != len(done) or done - set(shapes):
        raise ValueError(f'{component}: runtime quantization ownership differs from loaded layers')
    pending = []
    for path, shape in shapes.items():
        try:
            layer = module.get_submodule(path)
        except AttributeError as error:
            raise ValueError(f'{component}: native conversion target missing: {path}') from error
        if path in done:
            if not isinstance(layer, ConvRotInt8Linear) or tuple(layer.weight.shape) != shape:
                raise ValueError(f'{component}: converted target changed: {path}')
            continue
        if (type(layer) is not nn.Linear or tuple(layer.weight.shape) != shape
                or layer.weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or 'forward' in layer.__dict__ or layer._forward_hooks
                or layer._forward_pre_hooks or layer._backward_hooks):
            raise ValueError(f'{component}: native floating Linear required: {path}')
        if layer.bias is not None and (layer.bias.shape != (shape[0],)
                or layer.bias.dtype != layer.weight.dtype or not torch.isfinite(layer.bias).all()):
            raise ValueError(f'{component}: invalid Linear bias: {path}')
        pending.append(path)
    return 'ready' if pending else 'complete' if done else 'no_targets', pending, saved


def _replacement(layer, name):
    from core.models.common.quantized_checkpoint_guard import encode_comfy_quant_marker
    codes, scale, relative = quantize_verified_weight(layer.weight.detach(), name=name)
    marker = encode_comfy_quant_marker(dict(format='int8_tensorwise', convrot=True, convrot_groupsize=256))
    result = ConvRotInt8Linear(layer.in_features, layer.out_features, layer.bias is not None,
        layer.weight.dtype, convrot_groupsize=256, marker_numel=marker.numel(), device='cpu')
    result.weight = codes.contiguous()
    result.weight_scale = scale.reshape(-1).contiguous()
    result.comfy_quant = marker.clone()
    if layer.bias is not None: result.bias = layer.bias.detach().clone()
    result.requires_grad_(False).eval()
    saved_bytes = layer.weight.numel()*layer.weight.element_size() - sum(
        value.numel()*value.element_size() for value in (result.weight, result.weight_scale, result.comfy_quant))
    return result, dict(name=name, shape=list(codes.shape), rel_l2=relative, saved_bytes=saved_bytes)


def _receipt(module, requested, status, reason=None):
    saved = _record(module)
    convrot = [layer for layer in module.modules() if isinstance(layer, ConvRotInt8Linear)]
    layout = dict(convrot_linears=len(convrot), decoded_convrot_linears=sum(
        bool(layer._force_dequant) for layer in convrot),
        float8_linears=float8_weight_linear_count(module),
        other_quantized_linears=already_weight_only_quantized(module)-len(convrot))
    return dict(requested=requested, status=status, reason=reason, layout=layout,
        actual=deepcopy(saved), converted_layers=len(saved['layers']) if saved else 0)


def describe(components, values):
    return dict(format=FORMAT, components={name: _receipt(components[name], values.get(key), 'not_applied')
        for name, key in COMPONENTS.items()})


@torch.no_grad()
def apply(manager, values, *, warn, cancel, progress=None):
    components = manager.moss_image_components
    result = dict(format=FORMAT, components={})
    plans = []
    preflight_error = None
    for name, key in COMPONENTS.items():
        module = components[name]; requested = values.get(key)
        saved = _record(module)
        if requested != 'int8':
            if saved and saved['layers']:
                warn(f'MOSS {name} retains its runtime ConvRot layers; force reload to restore floating weights',
                     'runtime_quantization_persistent')
            elif requested not in (None, 'none'):
                warn(f'MOSS {name} supports native int8 ConvRot only', 'quantization_fallback')
            result['components'][name] = _receipt(module, requested, 'persistent' if saved and saved['layers'] else 'disabled')
            continue
        try:
            status, pending, saved = _preflight(module, name)
            plans.append((name, pending, saved))
            result['components'][name] = _receipt(module, requested, status)
            if status == 'checkpoint_owned':
                warn(f'MOSS {name} checkpoint already owns its quantized layout; no runtime conversion applied',
                     'quantization_superseded')
        except (ValueError, AttributeError, TypeError) as error:
            preflight_error = str(error)
            result['components'][name] = _receipt(module, requested, 'refused', preflight_error)
    if preflight_error is not None:
        warn(f'MOSS runtime conversion refused before mutation: {preflight_error}', 'quantization_fallback')
        for name, pending, saved in plans:
            if pending: result['components'][name] = _receipt(components[name], values[COMPONENTS[name]], 'refused', preflight_error)
        return result
    if not any(pending for _, pending, _ in plans): return result
    cancel()
    from .generation_residency import evict
    evict(manager)
    last_progress = 0.
    for name, pending, saved in plans:
        if not pending: continue
        module = components[name]
        if saved is None:
            saved = dict(format=FORMAT, status='partial', layers=[], error=None)
            setattr(module, ATTRIBUTE, saved)
        saved.update(status='partial', error=None)
        try:
            for index, path in enumerate(pending):
                cancel()
                try:
                    layer = module.get_submodule(path)
                    candidate, audit = _replacement(layer, path)
                except Exception as error:
                    saved.update(status='partial' if saved['layers'] else 'failed', error=f'{type(error).__name__}: {error}')
                    warn(f'MOSS {name} conversion stopped after {len(saved["layers"])} layers: {error}',
                         'quantization_partial' if saved['layers'] else 'quantization_fallback')
                    break
                cancel()
                parent_path, slot = path.rsplit('.', 1)
                setattr(module.get_submodule(parent_path), slot, candidate)
                saved['layers'].append(audit)
                now = time.monotonic()
                if progress is not None and (index == len(pending)-1 or now-last_progress >= .5):
                    last_progress = now
                    try:
                        progress(index+1, len(pending), None, phase_label=f'Quantizing MOSS {name} (INT8 ConvRot, CPU)')
                    except Exception:
                        pass
            else: saved['status'] = 'complete'
        except BaseException as error:
            saved.update(status='partial' if saved['layers'] else 'failed', error=f'{type(error).__name__}: {error}')
            raise
        result['components'][name] = _receipt(module, 'int8', saved['status'])
    return result
