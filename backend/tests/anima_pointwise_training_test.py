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
    request = default.model_copy(update=dict(anima_fuse_pointwise=True, total_steps=2))
    config = yaml.safe_load(TrainingConfigGenerator.generate_full_finetune_config(request.model_dump(),
        run_name='pointwise', base_model_path='synthetic.safetensors', output_dir='synthetic-output', dataset_path='synthetic-data'))
    process = config['config']['process'][0]
    assert process['train']['anima_fuse_pointwise'] is True
    restored = _extract_request_params_from_yaml(process, 'full_finetune')
    assert restored['anima_fuse_pointwise'] is True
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
    assert metrics == dict(anima_fusion_calls=1., anima_fusion_disabled_kernels=0.)
    assert P._ACTIVE.get() is None
    with pytest.raises(RuntimeError, match='interruption'): step(current, fail=True)
    assert P._ACTIVE.get() is None
    assert current._anima_pointwise_record['rewiring_calls'] == 2


def test_disabled_training_does_not_enter_a_fusion_scope(monkeypatch):
    monkeypatch.setattr(P, 'fusion_scope', lambda *a: pytest.fail('disabled scope'))
    assert pointwise_batch(lambda owner: 3)(SimpleNamespace(config={})) == 3
