"""Registry-wide ownership, real multipart parsing and native default resolution."""
import ast
import asyncio
import inspect
import io
import json
from pathlib import Path

from fastapi import FastAPI
import httpx
from PIL import Image
import pytest

from api.image_parameter_scope import (
    IMAGE_ARCHITECTURES, MEDIA_ARCHITECTURES, GENERATION_PARAMETER_ARCHITECTURES,
    _IMAGE_FEATURE_FIELDS, prune_generation_parameters,
)

ROOT = Path(__file__).resolve().parents[2]


def test_all_generation_architectures_match_the_authoritative_registry_and_transport_fixture():
    from typing import get_args
    from core.model_loader import ModelType
    expected = set(get_args(ModelType))
    actual = set(IMAGE_ARCHITECTURES) | set(MEDIA_ARCHITECTURES['video']) | set(MEDIA_ARCHITECTURES['audio'])
    assert actual == expected and len(expected) == 20
    fixture = json.loads((ROOT/'frontend/tests/fixtures/generation-parameter-architectures.json').read_text())
    assert fixture['policy'] == json.loads(json.dumps(GENERATION_PARAMETER_ARCHITECTURES))
    assert fixture['architectures'] == json.loads(json.dumps(dict(image=IMAGE_ARCHITECTURES, **MEDIA_ARCHITECTURES)))


@pytest.mark.parametrize('modality,arch', [('image', a) for a in IMAGE_ARCHITECTURES]
    + [(m, a) for m, values in MEDIA_ARCHITECTURES.items() for a in values])
def test_each_architecture_retains_its_explicit_fields_and_drops_foreign_ones(modality, arch):
    policy = GENERATION_PARAMETER_ARCHITECTURES[modality]
    params = dict.fromkeys(policy, False)
    params.update(seed=0, prompt='synthetic', codec_dependent_override='retained')
    prune_generation_parameters(params, arch, modality)
    assert {k for k in policy if k in params} == {k for k, owners in policy.items() if arch in owners}
    assert all(value is False for key, value in params.items() if key in policy)
    assert params['seed'] == 0 and params['codec_dependent_override'] == 'retained'


def test_feature_ownership_keeps_partial_value_support_and_matches_advertised_capabilities():
    from api.arch_capabilities import ARCH_UNSUPPORTED, ARCH_SUPPORTED_VALUES
    policy = GENERATION_PARAMETER_ARCHITECTURES['image']
    for feature, fields in _IMAGE_FEATURE_FIELDS.items():
        for arch in IMAGE_ARCHITECTURES:
            expected = feature not in ARCH_UNSUPPORTED.get(arch, {}) or feature in ARCH_SUPPORTED_VALUES.get(arch, {})
            assert all((arch in policy[key]) == expected for key in fields)
    assert 'moss_image' in policy['text_encoder_quantization']
    assert policy['timestep_shift'] == ('anima', 'sensenova', 'sensenova_sdxl_chimera')
    assert policy['original_size_w'] == ('sdxl',)


def test_outpaint_multipart_parses_flow_and_zero_values_and_wires_them_to_params():
    from api import routes
    from api.param_defaults import OUTPAINT_DEFAULTS
    fields = dict(timestep_shift='2.4', img_cfg_scale='0', cfg_norm='channel',
                  sensenova_mot_phase_eviction='false', sensenova_kv_cache_streaming='true', seed='0',
                  ancestral_seed='0', denoising_strength='0', mask_blur='0')
    # Exercise FastAPI's actual Form/File contract without a model or GPU slot.
    async def capture(**kwargs):
        return {key: kwargs[key] for key in fields}
    signature = inspect.signature(routes.generate_outpaint)
    capture.__signature__ = signature.replace(parameters=[p for p in signature.parameters.values() if p.name in fields or p.name == 'image'])
    app = FastAPI()
    app.post('/capture')(capture)
    image = io.BytesIO()
    Image.new('RGB', (8, 8)).save(image, 'PNG')
    async def submit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            return await client.post('/capture', data=fields, files={'image': ('synthetic.png', image.getvalue(), 'image/png')})
    response = asyncio.run(submit())
    assert response.status_code == 200
    result = response.json()
    assert result['timestep_shift'] == 2.4 and result['cfg_norm'] == 'channel'
    assert result['sensenova_mot_phase_eviction'] is False and result['sensenova_kv_cache_streaming'] is True
    assert all(result[key] == 0 for key in ('img_cfg_scale', 'seed', 'ancestral_seed', 'denoising_strength', 'mask_blur'))
    node = ast.parse(inspect.getsource(inspect.unwrap(routes.generate_outpaint)))
    for key in fields:
        assert any(isinstance(item, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == key
            and isinstance(v, ast.Name) and v.id == key for k, v in zip(item.keys, item.values)) for item in ast.walk(node)), key
    for key in fields:
        assert signature.parameters[key].default.default == OUTPAINT_DEFAULTS[key]


def test_every_media_route_prunes_only_after_validation_and_before_logging():
    from api import routes
    for name in ('generate_txt2vid', 'generate_img2vid', 'generate_ref2vid', 'generate_outpaint_video',
                 'generate_inpaint_video', 'generate_txt2aud', 'generate_aud2aud', 'generate_outpaint_audio'):
        source = inspect.getsource(inspect.unwrap(getattr(routes, name)))
        assert source.index('check_arch_capabilities(params,') < source.index('prune_generation_parameters(params,')
        assert source.index('prune_generation_parameters(params,') < source.index('generation params:')
