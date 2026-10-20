"""Finite ConvRot acceptance and atomic DiT/Qwen publication on CPU."""
import math

import pytest
import torch
from safetensors.torch import save_file

from core.models.common import convrot_export
from core.models.moss_image.conversion import (
    convert_shard, eligible_linears, quantize_verified_weight, sha256_file,
)
from moss_image_native_test import CONFIG
from moss_image_text_test import config as qwen_config


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('magnitude', [0., 1., 1e-3, 1e3])
def test_actual_codes_match_existing_converter(dtype, magnitude):
    weight = (torch.randn(8, 256, generator=torch.Generator().manual_seed(41))*magnitude).to(dtype)
    expected_codes, expected_scale = convrot_export.rotate_and_quantize(weight)
    codes, scale, relative = quantize_verified_weight(weight, name='actual')
    assert torch.equal(codes, expected_codes) and torch.equal(scale, expected_scale)
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    decoded = dequantize_int8_convrot_weight(codes, scale, 256).double()
    norm = weight.double().norm()
    expected = float((decoded-weight.double()).norm()/norm) if norm else 0.
    assert relative == pytest.approx(expected, rel=2e-6, abs=1e-12)
    assert math.isfinite(relative) and relative <= .05


def test_large_finite_source_does_not_publish_nan_error():
    weight = torch.randn(8, 256, generator=torch.Generator().manual_seed(42))*1e20
    codes, scale, relative = quantize_verified_weight(weight, name='large')
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    decoded = dequantize_int8_convrot_weight(codes, scale, 256)
    assert math.isnan(float((decoded-weight).norm()/weight.norm()))
    expected = float((decoded.double()-weight.double()).norm()/weight.double().norm())
    assert math.isfinite(relative) and relative == pytest.approx(expected, rel=2e-6)


@pytest.mark.parametrize('bad', [torch.zeros(2, 255), torch.zeros(0, 256),
    torch.zeros(2, 256, dtype=torch.int8), torch.zeros(2, 256, dtype=torch.float64),
    torch.full((2, 256), float('nan')), torch.full((2, 256), float('inf'))])
def test_invalid_source_is_rejected_before_quantization(monkeypatch, bad):
    def forbidden(*args, **kwargs):
        pytest.fail('Invalid source reached quantizer')
    monkeypatch.setattr(convrot_export, 'rotate_and_quantize', forbidden)
    with pytest.raises(ValueError, match='source'):
        quantize_verified_weight(bad, name='bad-source')


@pytest.mark.parametrize('kind', ['code_dtype', 'code_shape', 'scale_dtype', 'scale_shape',
    'scale_nan', 'scale_inf', 'scale_zero', 'scale_negative'])
def test_bad_payload_cannot_reach_decoder(monkeypatch, kind):
    import comfy_kitchen.backends.eager.quantization as eager
    codes, scale = torch.zeros(2, 256, dtype=torch.int8), torch.ones(2, 1)
    if kind == 'code_dtype': codes = codes.float()
    if kind == 'code_shape': codes = codes[:, :128]
    if kind == 'scale_dtype': scale = scale.double()
    if kind == 'scale_shape': scale = scale.flatten()
    if kind.startswith('scale_') and kind.removeprefix('scale_') in ('nan', 'inf', 'zero', 'negative'):
        scale.fill_({'nan': math.nan, 'inf': math.inf, 'zero': 0., 'negative': -1.}[kind[6:]])
    monkeypatch.setattr(convrot_export, 'rotate_and_quantize', lambda *a, **k: (codes, scale))
    monkeypatch.setattr(eager, 'dequantize_int8_convrot_weight', lambda *a: pytest.fail('Invalid payload reached decoder'))
    with pytest.raises(ValueError, match='payload'):
        quantize_verified_weight(torch.ones(2, 256), name=kind)


@pytest.mark.parametrize('kind', ['nan', 'inf', 'shape', 'dtype', 'excessive', 'zero_source', 'tiny_source'])
def test_bad_reconstruction_cannot_pass_gate(monkeypatch, kind):
    import comfy_kitchen.backends.eager.quantization as eager
    weight = torch.ones(2, 256)
    recovered = weight.clone()
    if kind == 'nan': recovered[0, 0] = math.nan
    if kind == 'inf': recovered[0, 0] = math.inf
    if kind == 'shape': recovered = recovered[:, :128]
    if kind == 'dtype': recovered = recovered.double()
    if kind == 'excessive': recovered.mul_(1.1)
    if kind == 'zero_source': weight.zero_()
    if kind == 'tiny_source': weight.fill_(1e-30); recovered.zero_()
    monkeypatch.setattr(eager, 'dequantize_int8_convrot_weight', lambda *a: recovered)
    with pytest.raises(ValueError, match='reconstruction'):
        quantize_verified_weight(weight, name=kind)


@pytest.mark.parametrize('component', ['transformer', 'text_encoder'])
@pytest.mark.parametrize('bad_layer', [False, True])
def test_shard_publication_is_atomic_and_source_is_unchanged(tmp_path, monkeypatch, component, bad_layer):
    import comfy_kitchen.backends.eager.quantization as eager
    if component == 'transformer':
        config = {**CONFIG, 'dim': 256, 'ffn_dim': 256, 'num_heads': 4, 'num_layers': 1}
        candidates = eligible_linears(config)
    else:
        from core.models.moss_image.text import eligible_text_linears
        config = qwen_config(); candidates = eligible_text_linears(config)
    names = sorted(candidates)[:2]
    state = {name+'.weight': torch.randn(*candidates[name], generator=torch.Generator().manual_seed(i))
             for i, name in enumerate(names)}
    state['protected.weight'] = torch.ones(3, 7)
    source, target = tmp_path/'source.safetensors', tmp_path/'output.safetensors'
    save_file(state, str(source)); before = sha256_file(source)
    decode = eager.dequantize_int8_convrot_weight
    calls = []
    def candidate(*args):
        result = decode(*args); calls.append(1)
        if bad_layer and len(calls) == 2: result.fill_(math.nan)
        return result
    monkeypatch.setattr(eager, 'dequantize_int8_convrot_weight', candidate)
    if bad_layer:
        with pytest.raises(ValueError, match='reconstruction'):
            convert_shard(source, target, config, expected_keys=state, provenance={'test': True}, component=component)
        assert not target.exists() and not target.with_name(target.name+'.partial').exists()
    else:
        from safetensors.torch import load_file
        row = convert_shard(source, target, config, expected_keys=state, provenance={'test': True}, component=component)
        assert len(row['layers']) == 2 and all(math.isfinite(layer['rel_l2']) for layer in row['layers'])
        assert torch.equal(load_file(str(target))['protected.weight'], state['protected.weight'])
        target_before = sha256_file(target)
        with pytest.raises(FileExistsError):
            convert_shard(source, target, config, expected_keys=state, provenance={}, component=component)
        assert sha256_file(target) == target_before
    assert sha256_file(source) == before
    assert not torch.cuda.is_initialized()


def test_actual_tiny_source_does_not_use_absolute_error_floor():
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    weight = torch.randn(2, 256, generator=torch.Generator().manual_seed(43))*1e-20
    codes, scale, relative = quantize_verified_weight(weight, name='tiny')
    decoded = dequantize_int8_convrot_weight(codes, scale, 256).double()
    expected = float((decoded-weight.double()).norm()/weight.double().norm())
    assert relative > 0 and relative == pytest.approx(expected, rel=2e-6)


def test_large_finite_corruption_is_rejected_instead_of_nan_comparison(monkeypatch):
    import comfy_kitchen.backends.eager.quantization as eager
    weight = torch.full((2, 256), 1e20)
    monkeypatch.setattr(eager, 'dequantize_int8_convrot_weight', lambda *a: -weight)
    with pytest.raises(ValueError, match='reconstruction check failed'):
        quantize_verified_weight(weight, name='large-corruption')
