"""MOSS initializer scope refuses before persistence or model loading."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path
import pytest
import torch
from core.models.moss_image.initialization_scope import FIELDS,validate
from moss_image_native_io_api_test import api


def foreign_base(root):
    path=root/'moss-in-name-only';path.mkdir()
    (path/'config.json').write_text(json.dumps({'_class_name':'UNet2DConditionModel'}))
    return path


@pytest.mark.parametrize('field',FIELDS)
@pytest.mark.parametrize('value',[None,False,0,[],{}])
def test_direct_scope_rejects_nonstring_paths(field,value):
    with pytest.raises(ValueError,match=field+' must be a string'):
        validate({field:value},arch='moss_image')


def test_inactive_scope_never_inspects_source(monkeypatch):
    from core.models.moss_image import discovery
    def forbidden(*a,**k):raise AssertionError('source inspected')
    monkeypatch.setattr(discovery,'is_moss_artifact',forbidden)
    validate({},model_path='not-present')
    validate({key:'' for key in FIELDS},model_path='not-present')


@pytest.mark.parametrize('field',FIELDS)
def test_foreign_api_create_and_edit_refuse_without_mutating_run(tmp_path,api,field):
    from database.models import TrainingRun
    request,factory=api
    body=dict(base_model_path=str(foreign_base(tmp_path)),training_method='full_finetune' if 'warmstart' in field else 'lora',
        run_name='foreign-initializer',dataset_configs=[],total_steps=1,epochs=None,optimizer='adamw',**{field:'seed.pt'})
    for verb,path in [('POST','/training/runs'),('PUT','/training/runs/1810')]:
        response=asyncio.run(request(verb,path,json=body))
        assert response.status_code==422,response.text
        assert field in response.text and 'requires a MOSS-Image base artifact' in response.text
        with factory() as db:
            assert db.query(TrainingRun).count()==1
            row=db.query(TrainingRun).filter_by(id=1810).one()
            assert row.run_name=='run' and row.config_yaml=='original' and row.status=='completed'
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('field',FIELDS)
def test_config_builder_and_direct_yaml_refuse_before_model_or_dataset_work(tmp_path,monkeypatch,field):
    from core.training.training_config import _build_train_section
    from core.training.train_runner import _prepare_training_process_config
    from core.model_loader import ModelLoader
    def forbidden(*a,**k):raise AssertionError('architecture/model/dataset work started')
    monkeypatch.setattr(ModelLoader,'detect_model_type',forbidden)
    values={field:'seed.pt'}
    with pytest.raises(ValueError,match='requires a MOSS-Image base artifact'):
        _build_train_section(values,total_steps=1,epochs=None,train_unet=True,train_text_encoder=False,arch='sdxl')
    method='full_finetune' if 'warmstart' in field else 'lora'
    config=dict(config=dict(process=[dict(train=values,network=dict(type=method),sample={})]))
    with pytest.raises(ValueError,match='requires a MOSS-Image base artifact'):
        _prepare_training_process_config(config,str(foreign_base(tmp_path)))
    assert not torch.cuda.is_initialized()


def test_valid_moss_package_is_recognized_without_reading_seed_or_loading_weights(tmp_path):
    path=tmp_path/'moss';(path/'transformer').mkdir(parents=True)
    (path/'transformer/config.json').write_text(json.dumps({'_class_name':'MOSSImageTransformer'}))
    for field in FIELDS:validate({field:'not-yet-read.pt'},model_path=str(path))
    assert not torch.cuda.is_initialized()


def test_training_census_is_reproducible_from_current_sources(tmp_path):
    root=Path(__file__).resolve().parents[2]
    generated=tmp_path/'census.json'
    result=subprocess.run([sys.executable,str(root/'tools/audit_moss_image_training_options.py'),'--output',str(generated)],
        cwd=root,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    tracked=root/'docs/reference/validation/moss_training_options_2026-10.json'
    assert json.loads(generated.read_text(encoding='utf-8'))==json.loads(tracked.read_text(encoding='utf-8'))
    assert generated.with_suffix('.md').read_text(encoding='utf-8')==tracked.with_suffix('.md').read_text(encoding='utf-8')
