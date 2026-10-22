"""Saved RGB summary inspection uses headers, including packed shard indices."""
import json
from pathlib import Path
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from iris_3b_rewiring_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.partition_global import NAME, METADATA_KEY, install, declaration
from core.models.iris_3b.loader import save_model
from core.models.iris_3b.quantization import convert_model
from core.rewiring.inspect import inspect_model


def forbid_payloads(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Inspection materialized checkpoint weights')
    class HeaderOnly:
        def __init__(self, *args, **kwargs):
            self.handle = safe_open(*args, **kwargs)
        def __enter__(self):
            self.handle.__enter__()
            return self
        def __exit__(self, *args):
            return self.handle.__exit__(*args)
        def keys(self): return self.handle.keys()
        def metadata(self): return self.handle.metadata()
        def get_slice(self, key): return self.handle.get_slice(key)
        get_tensor = forbidden
    for target in ('safetensors.safe_open', 'core.models.iris_3b.loader.safe_open',
                   'core.rewiring.inspect.safe_open', 'core.rewiring.artifacts.safe_open',
                   'core.models.common.single_file_format.safe_open'):
        monkeypatch.setattr(target, HeaderOnly)
    monkeypatch.setattr('safetensors.torch.load_file', forbidden)
    monkeypatch.setattr('core.models.iris_3b.loader.load_model', forbidden)


@pytest.mark.parametrize('format', ['float32', 'bfloat16', 'int8', 'int8_convrot', 'fp8', 'fp8_e5m2'])
@pytest.mark.parametrize('sharded', [False, True])
def test_saved_summary_header_inspection(tmp_path, monkeypatch, format, sharded):
    model, cfg, _ = fixture()
    module = install(model, declaration(model, rank=256, summary_tokens=2))
    count = sum(p.numel() for p in module.parameters())
    if format == 'bfloat16': model.to(torch.bfloat16)
    elif format != 'float32': convert_model(model, format)
    storage = sum(t.numel() * t.element_size() for t in module.state_dict().values())
    path = save_model(model, cfg, tmp_path/'model.safetensors', max_shard_bytes=200000 if sharded else None)
    assert str(path).endswith('.index.json') == sharded
    forbid_payloads(monkeypatch)
    info = inspect_model(path)['iris_partition_global']
    assert info == dict(metadata=module.metadata(), parameters=count, storage_bytes=storage,
                       loaded_in_model=False, packed_output=format not in ('float32', 'bfloat16'))
    if sharded:
        assert inspect_model(tmp_path/'model.safetensors')['iris_partition_global'] == info
    assert not torch.cuda.is_initialized()


def test_no_saved_summary(tmp_path, monkeypatch):
    model, cfg, _ = fixture()
    path = save_model(model, cfg, tmp_path/'plain.safetensors')
    forbid_payloads(monkeypatch)
    assert inspect_model(path)['iris_partition_global'] is None


@pytest.mark.parametrize('fault', ['no_declaration', 'no_tensor', 'geometry', 'null', 'wrong_rank',
                                 'extra', 'packed_scale'])
def test_invalid_saved_headers_refused(tmp_path, monkeypatch, fault):
    model, cfg, _ = fixture()
    install(model, declaration(model, rank=256, summary_tokens=2))
    convert_model(model, 'int8')
    path = save_model(model, cfg, tmp_path/'invalid.safetensors')
    state = load_file(str(path))
    with safe_open(str(path), framework='pt') as handle: metadata = handle.metadata()
    prefix = 'transformer.' + NAME + '.'
    if fault == 'no_declaration': del metadata[METADATA_KEY]
    elif fault == 'no_tensor': del state[prefix+'key.weight']
    elif fault == 'geometry': state[prefix+'key.weight'] = state[prefix+'key.weight'][:1]
    elif fault == 'null': metadata[METADATA_KEY] = 'null'
    elif fault == 'wrong_rank':
        value = json.loads(metadata[METADATA_KEY]); value['rank'] = 3
        metadata[METADATA_KEY] = json.dumps(value)
    elif fault == 'extra': state[prefix+'unexpected'] = torch.ones(1)
    elif fault == 'packed_scale': state[prefix+'out.weight_scale'] = torch.ones(1)
    save_file(state, str(path), metadata=metadata)
    forbid_payloads(monkeypatch)
    with pytest.raises(ValueError): inspect_model(path)


def test_public_inspection_response(tmp_path, monkeypatch):
    import asyncio
    import httpx
    from fastapi import FastAPI
    from api.rewiring_routes import router
    model, cfg, _ = fixture()
    module = install(model, declaration(model, rank=3, summary_tokens=2))
    path = save_model(model, cfg, tmp_path/'public.safetensors')
    forbid_payloads(monkeypatch)
    app = FastAPI(); app.include_router(router, prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            return await client.post('/api/v1/models/rewiring/inspect', json={'model_path': str(path)})
    response = asyncio.run(request())
    assert response.status_code == 200, response.text
    assert response.json()['iris_partition_global']['metadata'] == module.metadata()


@pytest.mark.parametrize('fault', ['escape', 'unindexed', 'missing', 'shard_metadata'])
def test_invalid_summary_index_refused(tmp_path, monkeypatch, fault):
    model, cfg, _ = fixture()
    install(model, declaration(model, rank=256, summary_tokens=2))
    path = Path(save_model(model, cfg, tmp_path/'sharded.safetensors', max_shard_bytes=200000))
    value = json.loads(path.read_text(encoding='utf-8'))
    key = next(key for key in value['weight_map'] if key.startswith('transformer.'+NAME+'.'))
    shard = path.parent/value['weight_map'][key]
    if fault == 'escape': value['weight_map'][key] = '../escape.safetensors'
    elif fault == 'unindexed': del value['weight_map'][key]
    elif fault == 'missing': value['weight_map']['transformer.'+NAME+'.missing'] = value['weight_map'][key]
    else:
        state = load_file(str(shard))
        with safe_open(str(shard), framework='pt') as handle: metadata = handle.metadata()
        metadata.pop(METADATA_KEY)
        save_file(state, str(shard), metadata=metadata)
    path.write_text(json.dumps(value), encoding='utf-8')
    forbid_payloads(monkeypatch)
    with pytest.raises(ValueError): inspect_model(path)
