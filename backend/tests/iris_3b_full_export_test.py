"""Native Iris inference exports preserve floating resume assets and recover publication."""
import hashlib
import json
from pathlib import Path
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_quantization_test import fixture
from core.models.iris_3b.loader import save_model, load_model
from core.training.iris_full_export import export_iris_full_checkpoint
from api.training_export_job import export_run, export_status, job_is_running


def checkpoint(tmp_path, sharded=False):
    model, cfg = fixture()
    source = Path(save_model(model, cfg, tmp_path / 'run_step_000001.safetensors',
                            max_shard_bytes=100000 if sharded else None))
    (tmp_path / 'run_step_000001_state.json').write_text('{}')
    (tmp_path / 'run_step_000001_optimizer.pt').write_bytes(b'optimizer fixture')
    return source


def snapshot(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}


@pytest.mark.parametrize('sharded', [False, True])
def test_real_shared_export_reload_preserves_resume_assets(tmp_path, sharded):
    source = checkpoint(tmp_path, sharded)
    before = snapshot(tmp_path)
    status = export_run(700, 'run', tmp_path)
    assert status['state'] == 'completed' and status['source'] == source.name
    assert not job_is_running(700)
    assert export_status(tmp_path, 700) == status
    published = Path(status['path'])
    report = json.loads((published / 'conversion.json').read_text())
    assert report['converted'] > 0
    assert max(row['relative_weight_rms_error'] for row in report['layers']) < .08
    model, cfg = load_model(published / 'iris_3b_int8_convrot.safetensors', dtype=torch.float32)
    assert any(value.dtype == torch.int8 for value in model.state_dict().values())
    with torch.no_grad():
        pred = model(torch.randn(1,3,8,12),torch.tensor([500.]),torch.randn(1,8,2,32),
                     y_mask=torch.ones(1,8,dtype=torch.long)).x
    assert torch.isfinite(pred).all()
    assert snapshot(tmp_path) == before
    with pytest.raises(FileExistsError):
        export_iris_full_checkpoint(source, tmp_path)
    assert export_iris_full_checkpoint(source, tmp_path, overwrite=True) == published
    assert not (published.parent / '.int8_convrot_previous').exists()


def test_publication_failure_restores_previous_export(tmp_path, monkeypatch):
    import core.training.iris_full_export as module
    source = checkpoint(tmp_path)
    published = export_iris_full_checkpoint(source, tmp_path)
    previous = snapshot(published)
    replace = module.os.replace
    def fail_staging(origin, destination):
        if Path(origin).name == 'package':
            raise OSError('publish failure')
        return replace(origin, destination)
    monkeypatch.setattr(module.os, 'replace', fail_staging)
    with pytest.raises(OSError, match='publish failure'):
        export_iris_full_checkpoint(source, tmp_path, overwrite=True)
    assert snapshot(published) == previous
    assert list(published.parent.iterdir()) == [published]


def test_refuses_external_and_packed_sources(tmp_path):
    from core.models.iris_3b.quantization import convert_model
    source = checkpoint(tmp_path)
    foreign = tmp_path / 'other'
    foreign.mkdir()
    with pytest.raises(ValueError, match='inside this run'):
        export_iris_full_checkpoint(source, foreign)
    model, cfg = fixture()
    convert_model(model, 'int8_convrot')
    packed = save_model(model, cfg, tmp_path / 'packed.safetensors')
    with pytest.raises(ValueError, match='floating full checkpoint'):
        export_iris_full_checkpoint(packed, tmp_path)


@pytest.mark.parametrize('method', ['lora', 'full_finetune'])
def test_export_preflight_and_yaml_option(tmp_path, method):
    import yaml
    from api.routes import TrainingRunCreateRequest, _check_qwen_full_finetune_params
    from core.training.training_config import TrainingConfigGenerator
    from fastapi import HTTPException
    source = checkpoint(tmp_path)
    request = TrainingRunCreateRequest(base_model_path=str(source), training_method=method,
        training_export_format='int8_convrot', total_steps=1)
    if method == 'lora':
        with pytest.raises(HTTPException, match='Iris full fine-tuning'):
            _check_qwen_full_finetune_params(request)
    else:
        _check_qwen_full_finetune_params(request)
        config = TrainingConfigGenerator().generate_full_finetune_config(request.model_dump(),
            run_name='export',base_model_path=str(source),output_dir=str(tmp_path / 'out'),
            dataset_configs=[dict(dataset_id=1,path=str(tmp_path))])
        assert yaml.safe_load(config)['config']['process'][0]['train']['training_export_format'] == 'int8_convrot'



def test_export_schema_and_central_default_agree():
    import yaml
    from api.routes import TrainingRunCreateRequest
    from api.param_defaults import TRAINING_DEFAULTS
    schema = yaml.safe_load((Path(__file__).parents[2] / 'openapi.yaml').read_text(encoding='utf-8'))
    published = schema['components']['schemas']['TrainingRunCreateRequest']['properties']['training_export_format']
    runtime = TrainingRunCreateRequest.model_json_schema()['properties']['training_export_format']
    for key in ['enum', 'default', 'description']:
        assert published[key] == runtime[key]
    assert runtime['default'] == TRAINING_DEFAULTS['training_export_format']
