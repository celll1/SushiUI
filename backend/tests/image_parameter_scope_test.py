"""One served ownership map drives transport and post-validation cleanup."""
import asyncio
import inspect
import json
from pathlib import Path

import pytest

from api.image_parameter_scope import IMAGE_PARAMETER_ARCHITECTURES, prune_image_parameters


@pytest.mark.parametrize('arch', ['anima', 'qwen_image_21', 'ming_image_01', 'moss_image', 'sensenova',
                                'sensenova_sdxl_chimera', 'sd15', 'sdxl', 'iris_3b'])
def test_only_matching_fields_survive_with_values_intact(arch):
    from api.param_defaults import GENERATION_DEFAULTS
    params = dict(GENERATION_DEFAULTS, prompt='a lantern', seed=0, cfg_scale=0., cross_attention_kv_cache=False)
    original = dict(params)
    prune_image_parameters(params, arch)
    for key, owners in IMAGE_PARAMETER_ARCHITECTURES.items():
        assert (key in params) == (arch in owners)
        if key in params:
            assert params[key] == original[key]
    assert params['seed'] == params['cfg_scale'] == 0
    if arch in ('sd15', 'sdxl', 'anima'):
        assert params['cross_attention_kv_cache'] is False


def test_public_scope_fixture_and_four_routes_validate_before_removal():
    from api import routes
    root = Path(__file__).resolve().parents[2]
    fixture = json.loads((root/'frontend/tests/fixtures/image-parameter-architectures.json').read_text())
    assert fixture == {key: list(value) for key, value in IMAGE_PARAMETER_ARCHITECTURES.items()}
    for route in (routes.generate_txt2img, routes.generate_img2img, routes.generate_inpaint, routes.generate_outpaint):
        source = inspect.getsource(inspect.unwrap(route))
        assert source.index('_parse_anima_partition(params.get(') < source.index('prune_image_parameters(params,')
        assert source.index('check_arch_capabilities(params,') < source.index('prune_image_parameters(params,')
        assert source.index('prune_image_parameters(params,') < source.index('generation params:')


def test_current_model_serves_real_geometry_and_parameter_policy(monkeypatch):
    from api import routes
    from api.image_parameter_scope import GENERATION_PARAMETER_ARCHITECTURES
    from anima_partition_admission_test import cnn28_model
    manager = routes.pipeline_manager
    monkeypatch.setattr(manager, 'current_model_info', dict(type='anima', source='synthetic.safetensors'))
    monkeypatch.setattr(manager, 'anima_components', dict(transformer=cnn28_model()))
    result = asyncio.run(routes.get_current_model())['model_info']
    assert result['image_parameter_architectures'] == IMAGE_PARAMETER_ARCHITECTURES
    assert result['generation_parameter_architectures'] == GENERATION_PARAMETER_ARCHITECTURES
    assert result['anima_partition_geometry']['minimum_halo_tokens'] == 80
