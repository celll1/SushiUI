"""Run-owned preview uploads survive temp cleanup and fail atomically."""
import hashlib
from pathlib import Path
import pytest
from PIL import Image
from api.training_sample_images import resolve_training_sample_images


def upload(tmp_path):
    temp = tmp_path / 'temp'
    temp.mkdir()
    source = temp / 'image.PNG'
    Image.new('RGB', (32, 32), (100, 80, 60)).save(source)
    return temp, source


def test_both_fields_deduplicate_and_survive_temp_cleanup(tmp_path):
    temp, source = upload(tmp_path)
    content = source.read_bytes()
    original = [dict(positive='fox', negative='', condition_image_path='temp_img://image.PNG',
                     reference_image_path='temp_img://image.PNG'),
                dict(positive='other', reference_image_path='/external/reference.png')]
    resolved = resolve_training_sample_images(original, temp, tmp_path / 'run')
    saved = Path(resolved[0]['reference_image_path'])
    assert saved == Path(resolved[0]['condition_image_path'])
    assert saved.name == hashlib.sha256(content).hexdigest() + '.png'
    assert saved.is_absolute() and saved.parent == tmp_path / 'run/sample_inputs'
    assert original[0]['reference_image_path'] == 'temp_img://image.PNG'
    assert resolved[1] == original[1]
    assert resolve_training_sample_images(original, temp, tmp_path / 'run') == resolved
    assert list(saved.parent.iterdir()) == [saved]
    source.unlink()
    assert saved.read_bytes() == content
    with Image.open(saved) as image:
        assert image.getpixel((0, 0)) == (100, 80, 60)


def test_missing_reference_does_not_discard_valid_condition(tmp_path, capsys):
    temp, source = upload(tmp_path)
    result = resolve_training_sample_images([dict(condition_image_path='temp_img://image.PNG',
        reference_image_path='temp_img://missing.png')], temp, tmp_path / 'run')[0]
    assert Path(result['condition_image_path']).is_file()
    assert result['reference_image_path'] == ''
    assert 'reference_image_path' in capsys.readouterr().out


def test_failed_publish_keeps_existing_asset_and_cleans_scratch(tmp_path, monkeypatch):
    import api.training_sample_images as module
    temp, source = upload(tmp_path)
    prompts = [dict(reference_image_path='temp_img://image.PNG')]
    saved = Path(resolve_training_sample_images(prompts, temp, tmp_path / 'run')[0]['reference_image_path'])
    previous = saved.read_bytes()
    def fail(*args):
        raise OSError('publish failed')
    monkeypatch.setattr(module.os, 'replace', fail)
    with pytest.raises(OSError, match='publish failed'):
        resolve_training_sample_images(prompts, temp, tmp_path / 'run')
    assert saved.read_bytes() == previous
    assert list(saved.parent.iterdir()) == [saved]


def test_saved_upload_feeds_real_iris_rgb_diagnostics(tmp_path, monkeypatch):
    import torch
    from iris_3b_full_trainer_test import setup
    owner, data, _ = setup(tmp_path, monkeypatch, 'pre_encoded_cache')
    temp, source = upload(tmp_path)
    try:
        prompts = resolve_training_sample_images([dict(positive='fox', negative='',
            reference_image_path='temp_img://image.PNG')], temp, owner.output_dir)
        source.unlink()
        owner.convergence_diagnostics_enable = True
        owner._sample_prompts = prompts
        owner._diag_gt_img = None
        owner._diag_gt_latent = None
        metrics = {}
        owner.log_extra_metric = lambda key, value: metrics.__setitem__(key, value)
        owner.capture_predicted_latent(torch.zeros(1, 3, 32, 32))
        owner._run_convergence_diagnostics(1, Image.new('RGB', (32, 32)), prompts[0]['reference_image_path'])
        assert (owner.output_dir / 'samples/step_000001_diag_gt_roundtrip.png').is_file()
        expected = torch.tensor([100, 80, 60]).view(1, 3, 1, 1) / 127.5 - 1
        torch.testing.assert_close(owner._diag_gt_latent, expected.expand(1, 3, 32, 32))
        assert 'diag_latent_mean_err' in metrics
    finally:
        owner.cleanup()


def test_sample_prompt_openapi_runtime_contract():
    import yaml
    from api.routes import TrainingRunCreateRequest
    root = Path(__file__).resolve().parents[2]
    schema = yaml.safe_load((root / 'openapi.yaml').read_text(encoding='utf-8'))
    published = schema['components']['schemas']['TrainingRunCreateRequest']['properties']['sample_prompts']
    runtime = TrainingRunCreateRequest.model_json_schema()['properties']['sample_prompts']
    assert published['description'] == runtime['description']
    assert published['default'] == TrainingRunCreateRequest.model_fields['sample_prompts'].default_factory()


@pytest.mark.parametrize('method', ['lora', 'full_finetune'])
def test_real_create_update_http_persist_reference(tmp_path, monkeypatch, method):
    import asyncio
    import httpx
    import yaml
    from fastapi import FastAPI
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from api import routes
    from database import get_training_db, get_datasets_db
    from database.models import TrainingBase, DatasetBase, Dataset, TrainingRun
    from core.training import training_utils
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    model, cfg, _, _ = fixture_model()
    root = save_model(model, cfg, tmp_path / 'iris.safetensors')
    temp, source = upload(tmp_path)
    monkeypatch.setattr(routes, 'TEMP_DIR', str(temp))
    monkeypatch.setattr(training_utils, 'get_training_base_dir', lambda: str(tmp_path / 'runs'))
    engine = create_engine('sqlite://', poolclass=StaticPool,
                           connect_args={'check_same_thread': False})
    TrainingBase.metadata.create_all(engine)
    DatasetBase.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions() as db:
        db.add(Dataset(id=1, name='test', path=str(tmp_path)))
        db.commit()
    def session():
        with sessions() as db:
            yield db
    app = FastAPI()
    app.include_router(routes.router, prefix='/api/v1')
    app.dependency_overrides[get_training_db] = session
    app.dependency_overrides[get_datasets_db] = session
    def request(verb, path, **kwargs):
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                        base_url='http://test') as connection:
                return await connection.request(verb, '/api/v1' + path, **kwargs)
        return asyncio.run(send())
    values = dict(run_name='reference', base_model_path=str(root), training_method=method,
        dataset_configs=[dict(dataset_id=1)], total_steps=2,
        convergence_diagnostics_enable=True, sample_prompts=[dict(positive='fox', negative='',
            reference_image_path='temp_img://image.PNG')])
    try:
        created = request('POST', '/training/runs', json=values)
        assert created.status_code == 201, created.text
        run = created.json()
        output = Path(run['output_dir'])
        def reference():
            with sessions() as db:
                process = yaml.safe_load(db.get(TrainingRun, run['id']).config_yaml)['config']['process'][0]
            return Path(process['sample']['prompts'][0]['reference_image_path'])
        first = reference()
        assert first.is_file() and first.parent == output / 'sample_inputs'
        source.unlink()
        restored = request('GET', f"/training/runs/{run['id']}/params")
        assert restored.status_code == 200, restored.text
        assert restored.json()['sample_prompts'][0]['reference_image_path'] == str(first)
        second = temp / 'second.png'
        Image.new('RGB', (32, 32), (20, 40, 60)).save(second)
        values['sample_prompts'][0]['reference_image_path'] = 'temp_img://second.png'
        updated = request('PUT', f"/training/runs/{run['id']}", json=values)
        assert updated.status_code == 200, updated.text
        saved = reference()
        assert saved != first and saved.parent == first.parent
        second.unlink()
        with Image.open(saved) as image:
            assert image.getpixel((0, 0)) == (20, 40, 60)
        disk = yaml.safe_load((output / 'reference_config.yaml').read_text(encoding='utf-8'))
        assert disk['config']['process'][0]['sample']['prompts'][0]['reference_image_path'] == str(saved)
        with sessions() as db:
            record = db.get(TrainingRun, run['id'])
            record.status = 'running'
            db.commit()
        values['sample_prompts'][0]['reference_image_path'] = 'temp_img://blocked.png'
        denied = request('PUT', f"/training/runs/{run['id']}", json=values)
        assert denied.status_code == 400
        assert reference() == saved
        if method == 'full_finetune':
            import time
            from iris_3b_quantization_test import fixture
            from api.training_export_job import job_is_running
            exported_model, exported_cfg = fixture()
            save_model(exported_model, exported_cfg, output / 'reference_step_000001.safetensors')
            (output / 'reference_step_000001_state.json').write_text('{}')
            (output / 'reference_step_000001_optimizer.pt').write_bytes(b'optimizer fixture')
            with sessions() as db:
                record = db.get(TrainingRun, run['id'])
                record.status = 'completed'
                db.commit()
            started = request('POST', f"/training/runs/{run['id']}/export", json={'overwrite':False})
            assert started.status_code == 200, started.text
            deadline = time.monotonic() + 10
            while job_is_running(run['id']) and time.monotonic() < deadline:
                time.sleep(.02)
            assert not job_is_running(run['id'])
            status = request('GET', f"/training/runs/{run['id']}/export")
            assert status.status_code == 200, status.text
            result = status.json()
            assert result['state'] == 'completed', result
            assert (Path(result['path']) / 'iris_3b_int8_convrot.safetensors').is_file()
    finally:
        engine.dispose()
