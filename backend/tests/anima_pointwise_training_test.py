"""Public/YAML admission and logical-batch ownership of CNN fusion."""
from types import SimpleNamespace

import pytest
import torch
import yaml

from core.models.anima.training_optimization import pointwise_batch, validate
from core.rewiring import pointwise as P


def test_public_default_opt_in_and_yaml_restore_require_no_objective_reference(monkeypatch):
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    monkeypatch.setattr('core.training.training_config._detect_arch', lambda path: 'anima')
    assert TRAINING_DEFAULTS['anima_fuse_pointwise'] is False
    default = TrainingRunCreateRequest(training_method='full_finetune', base_model_path='synthetic.safetensors')
    assert default.anima_fuse_pointwise is False
    assert default.anima_fusion_mode == TRAINING_DEFAULTS['anima_fusion_mode'] == 'native_norm'
    request = default.model_copy(update=dict(anima_fuse_pointwise=True, anima_fusion_mode='fused_norm', total_steps=2))
    config = yaml.safe_load(TrainingConfigGenerator.generate_full_finetune_config(request.model_dump(),
        run_name='pointwise', base_model_path='synthetic.safetensors', output_dir='synthetic-output', dataset_path='synthetic-data'))
    process = config['config']['process'][0]
    assert process['train']['anima_fuse_pointwise'] is True
    restored = _extract_request_params_from_yaml(process, 'full_finetune')
    assert restored['anima_fuse_pointwise'] is True
    assert process['train']['anima_fusion_mode'] == restored['anima_fusion_mode'] == 'fused_norm'
    assert TrainingRunCreateRequest(training_method='full_finetune', **restored).anima_fuse_pointwise is True


@pytest.mark.parametrize('value', [None, 0, 1, 'false', 'true'])
def test_invalid_public_switch_is_refused(value):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(training_method='full_finetune', anima_fuse_pointwise=value)
    with pytest.raises(ValueError):
        validate(dict(anima_fuse_pointwise=value))


@pytest.mark.parametrize('options', [dict(arch='moss_image'), dict(full=False)])
def test_other_training_paths_are_refused(options):
    with pytest.raises(ValueError, match='Anima Full FT'):
        validate(dict(anima_fuse_pointwise=True), **options)


def test_whole_model_compile_cannot_silently_compose():
    with pytest.raises(ValueError, match='whole-model'):
        validate(dict(anima_fuse_pointwise=True, torch_compile='default'))


@pytest.mark.parametrize('value', [None, '', 'auto', 1])
def test_unknown_fusion_mode_is_rejected(value):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(training_method='full_finetune', anima_fusion_mode=value)
    with pytest.raises(ValueError):
        validate(dict(anima_fuse_pointwise=True, anima_fusion_mode=value))


def test_batch_scope_covers_backward_and_restores_after_an_exception(monkeypatch):
    monkeypatch.setattr(P, '_compiled', lambda kind: P.FUNCTIONS[kind])
    original_scope = P.fusion_scope
    monkeypatch.setattr(P, 'fusion_scope', lambda record: original_scope(record, device_types=('cpu',)))
    metrics = {}
    current = SimpleNamespace(config=dict(anima_fuse_pointwise=True), is_anima=True,
        trains_base_weights=True, log_prefix='[fusion test]', log_extra_metric=metrics.__setitem__)
    @pointwise_batch
    def step(trainer, fail=False):
        assert P._ACTIVE.get() is not None
        value = torch.ones(1, 2, 4, 6, requires_grad=True)
        low = torch.ones(1, 2, 2, 3, requires_grad=True)
        output = P.detail(value, low)
        output.square().sum().backward()
        if fail: raise RuntimeError('synthetic interruption')
        return output
    step(current)
    assert metrics.pop('anima_fusion_signatures') >= 0
    assert metrics.pop('anima_fusion_graphs_compiled') == 0
    assert metrics == dict(anima_fusion_calls=1., anima_fusion_dit_calls=0.,
                           anima_fusion_dit_backward_calls=0., anima_fusion_disabled_kernels=0.)
    assert P._ACTIVE.get() is None
    with pytest.raises(RuntimeError, match='interruption'): step(current, fail=True)
    assert P._ACTIVE.get() is None
    assert current._anima_pointwise_record['rewiring_calls'] == 2


def test_disabled_training_does_not_enter_a_fusion_scope(monkeypatch):
    monkeypatch.setattr(P, 'fusion_scope', lambda *a: pytest.fail('disabled scope'))
    assert pointwise_batch(lambda owner: 3)(SimpleNamespace(config={})) == 3


def test_activation_admission_profiles_are_separate_for_each_fusion_mode():
    from core.models.anima.partition_training import activation_workload
    net = SimpleNamespace(blocks=[], parameters=lambda: (), model_channels=24)
    owner = SimpleNamespace(config={}, transformer=net, training_dtype=torch.bfloat16)
    clean = torch.zeros(2, 2, 8, 8)
    original = activation_workload(owner, clean).scope
    owner.config.update(anima_fuse_pointwise=False, anima_fusion_mode='fused_norm')
    assert activation_workload(owner, clean).scope == original
    owner.config.update(anima_fuse_pointwise=True, anima_fusion_mode='native_norm')
    native = activation_workload(owner, clean).scope
    owner.config['anima_fusion_mode'] = 'fused_norm'
    fused = activation_workload(owner, clean).scope
    assert len({original, native, fused}) == 3


@pytest.mark.parametrize('arch,method,overrides,wanted', [
    ('anima', 'full_finetune', {}, (True, 'fused_norm')),
    ('anima', 'full_finetune', {'anima_fuse_pointwise': False}, (False, 'fused_norm')),
    ('anima', 'full_finetune', {'anima_fusion_mode': 'native_norm'}, (True, 'native_norm')),
    ('sdxl', 'full_finetune', {}, (False, 'native_norm')),
    ('anima', 'lora', {}, (False, 'native_norm')),
])
def test_new_run_defaults_are_scoped_and_explicit_false_wins(monkeypatch, arch, method, overrides, wanted):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    monkeypatch.setattr('core.training.training_config._detect_arch', lambda path: arch)
    request = TrainingRunCreateRequest(training_method=method, base_model_path='synthetic.safetensors', total_steps=2, **overrides)
    params = dict(request.model_dump(), _explicit_fields=sorted(request.model_fields_set))
    generate = (TrainingConfigGenerator.generate_full_finetune_config if method == 'full_finetune'
                else TrainingConfigGenerator.generate_lora_config)
    config = yaml.safe_load(generate(params, run_name='synthetic', base_model_path='synthetic.safetensors',
                                    output_dir='synthetic-output', dataset_path='synthetic-data'))
    train = config['config']['process'][0]['train']
    assert (train['anima_fuse_pointwise'], train['anima_fusion_mode']) == wanted


def test_legacy_yaml_preserves_disabled_fusion_and_original_mode(monkeypatch):
    from api.routes import _extract_request_params_from_yaml
    from api.param_defaults import resolve_anima_full_fusion_defaults, ANIMA_FULL_FUSION_DEFAULTS
    from api.schema_routes import get_training_defaults
    import asyncio
    for fields, wanted in (({}, False), ({'anima_fuse_pointwise': True}, True)):
        restored = _extract_request_params_from_yaml({'train': fields}, 'full_finetune')
        resolved = resolve_anima_full_fusion_defaults(restored, restored.keys(), 'anima')
        assert resolved['anima_fuse_pointwise'] is wanted and resolved['anima_fusion_mode'] == 'native_norm'
    assert asyncio.run(get_training_defaults())['_anima_full_fusion_defaults'] == ANIMA_FULL_FUSION_DEFAULTS
    from pathlib import Path
    spec = yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    schema = spec['paths']['/schema/training-defaults']['get']['responses']['200']['content']['application/json']['schema']
    assert schema['properties']['_anima_full_fusion_defaults']['example'] == ANIMA_FULL_FUSION_DEFAULTS
