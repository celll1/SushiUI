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
