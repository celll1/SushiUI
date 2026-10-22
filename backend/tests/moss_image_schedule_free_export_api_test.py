"""Offline HTTP contract for MOSS evaluation bundle listing and download."""
from types import SimpleNamespace
from urllib.parse import quote
import asyncio,io,json,zipfile,inspect
import pytest
import torch
from fastapi import FastAPI
import httpx
from safetensors.torch import save_file
from moss_image_schedule_free_export_test import fixture
from core.models.moss_image import schedule_free_export as export


def client_fixture(tmp_path,monkeypatch):
    from api import routes
    from database import get_training_db
    import database.training_detail_store as detail
    own,p=fixture(monkeypatch);output=tmp_path/'out';output.mkdir();source=output/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write)
    run=SimpleNamespace(id=1,output_dir=str(output))
    checkpoint=SimpleNamespace(step=4,epoch=0,file_path=str(source),file_size=source.stat().st_size,created_at=None)
    class Query:
        def __init__(self,model):self.model=model
        def filter(self,*a):return self
        def order_by(self,*a):return self
        def first(self):return run
        def all(self):return [checkpoint]
    db=SimpleNamespace(query=lambda model:Query(model))
    monkeypatch.setattr(detail,'detail_store_kind',lambda run:'central')
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[get_training_db]=lambda:db
    app.dependency_overrides[routes.require_auth]=lambda:True
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test'),source


async def _test_http_listing_training_default_and_complete_evaluation_zip(tmp_path,monkeypatch):
    client,source=client_fixture(tmp_path,monkeypatch)
    base='/api/v1/training/runs/1/checkpoints'
    async with client:
        listed=await client.get(base);assert listed.status_code==200
        entry=listed.json()['checkpoints'][0]
        assert entry['evaluation']['weight_mode']=='evaluation_x'
        training=await client.get(f'{base}/{source.name}');assert training.status_code==200 and training.content==source.read_bytes()
        evaluation=await client.get(f'{base}/{source.name}?variant=evaluation');assert evaluation.status_code==200
        assert evaluation.headers['content-type']=='application/zip'
        with zipfile.ZipFile(io.BytesIO(evaluation.content)) as z:
            manifest=json.loads(z.read('evaluation.json'));assert manifest['entry'] in z.namelist()
            assert set(z.namelist())==set(manifest['files'])|{'evaluation.json'}
        assert (await client.get(f'{base}/{source.name}?variant=unknown')).status_code==422


async def _test_http_invalid_bundle_is_hidden_and_refused(tmp_path,monkeypatch):
    client,source=client_fixture(tmp_path,monkeypatch)
    root=source.parent/'inference'/source.stem
    (root/'unlisted.txt').write_text('not in export')
    async with client:
        base='/api/v1/training/runs/1/checkpoints'
        assert (await client.get(base)).json()['checkpoints'][0]['evaluation'] is None
        assert (await client.get(f'{base}/{source.name}?variant=evaluation')).status_code==404
        assert (await client.get(f'{base}/{source.name}')).status_code==200


async def _test_http_prefix_sibling_traversal_is_refused(tmp_path,monkeypatch):
    client,source=client_fixture(tmp_path,monkeypatch)
    sibling=source.parent.with_name('out-other');sibling.mkdir();(sibling/'private.safetensors').write_bytes(b'private')
    filename=quote('..\\out-other\\private.safetensors',safe='')
    async with client:assert (await client.get(f'/api/v1/training/runs/1/checkpoints/{filename}')).status_code==403


def test_variant_default_and_openapi_match_ssot():
    from api.param_defaults import CHECKPOINT_DOWNLOAD_DEFAULTS as defaults
    from api.routes import download_checkpoint
    import yaml
    from pathlib import Path
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    path=spec['paths']['/training/runs/{run_id}/checkpoints/{checkpoint_filename}']['get']
    field=next(p for p in path['parameters'] if p['name']=='variant')
    assert field['schema']['default']==defaults['variant']
    assert inspect.signature(download_checkpoint).parameters['variant'].default.default==defaults['variant']


def test_http_listing_training_default_and_complete_evaluation_zip(tmp_path,monkeypatch):
    asyncio.run(_test_http_listing_training_default_and_complete_evaluation_zip(tmp_path,monkeypatch))


def test_http_invalid_bundle_is_hidden_and_refused(tmp_path,monkeypatch):
    asyncio.run(_test_http_invalid_bundle_is_hidden_and_refused(tmp_path,monkeypatch))


def test_http_prefix_sibling_traversal_is_refused(tmp_path,monkeypatch):
    asyncio.run(_test_http_prefix_sibling_traversal_is_refused(tmp_path,monkeypatch))


@pytest.mark.parametrize('member',['training','manifest'])
def test_http_stale_checkpoint_pair_is_hidden_and_refused(tmp_path,monkeypatch,member):
    from core.models.common.single_file_format import read_metadata
    from safetensors.torch import load_file
    client,source=client_fixture(tmp_path,monkeypatch)
    if member=='training':
        metadata=read_metadata(str(source));record=export.read_record(metadata);record['checkpoint_pair']='0'*32
        metadata[export.KEY]=json.dumps(record);save_file(load_file(str(source)),str(source),metadata=metadata)
    else:
        marker=source.parent/'inference'/source.stem/'evaluation.json'
        record=json.loads(marker.read_text());record['checkpoint_pair']='0'*32;marker.write_text(json.dumps(record))
    async def exercise():
        async with client:
            base='/api/v1/training/runs/1/checkpoints'
            assert (await client.get(base)).json()['checkpoints'][0]['evaluation'] is None
            assert (await client.get(f'{base}/{source.name}?variant=evaluation')).status_code==404
            assert (await client.get(f'{base}/{source.name}')).status_code==200
    asyncio.run(exercise())
