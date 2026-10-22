"""Valid short Iris trunks remain inspectable through the public header route."""


def _shared_repo_path(relative):
    from pathlib import Path
    import subprocess
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists())
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=checkout, text=True,
    ).strip()
    return str(Path(common).parent / relative)

import asyncio
import json
import os
from pathlib import Path
import subprocess
import yaml
import pytest
import torch
import httpx
from fastapi import FastAPI
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize('depth',[1,2,3])
@pytest.mark.parametrize('pixel',[False,True])
def test_short_valid_model_inspection_and_initial_topology(tmp_path,monkeypatch,depth,pixel):
    from iris_3b_native_test import tiny_config
    from iris_3b_global_inspection_test import forbid_payloads
    from core.models.iris_3b.vendor.models import IrisDiT
    from core.models.iris_3b.loader import save_model,load_model
    from core.models.iris_3b.training_memory import block_layers
    from api.rewiring_routes import router
    cfg=tiny_config();cfg.model.depth=depth;cfg.model.pixel.enabled=pixel
    model=IrisDiT(cfg.model);path=save_model(model,cfg,tmp_path/'tiny.safetensors')
    restored,_=load_model(path,dtype=torch.float32)
    assert len(block_layers(restored))==depth+(cfg.model.pixel.depth if pixel else 0)
    for name,value in model.state_dict().items():torch.testing.assert_close(value,restored.state_dict()[name],rtol=0,atol=0)
    forbid_payloads(monkeypatch)
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/models/rewiring/inspect',json={'model_path':str(path)})
    response=asyncio.run(request())
    assert response.status_code==200,response.text
    info=response.json()
    assert sum(stream['block_count'] for stream in info['streams'])==len(block_layers(model))
    assert info['default_spec'] is None
    if any(stream['block_count']<3 for stream in info['streams']):
        assert info['initial_spec'] is None and info['hybrid_default_spec'] is None
    else:
        region=info['initial_spec']['regions'][0]
        assert 0<=region['start_block']<region['end_block']<=depth
        assert info['hybrid_default_spec']['streams']==info['streams']
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    schema=spec['paths']['/models/rewiring/inspect']['post']['responses']['200']['content']['application/json']['schema']
    assert schema['properties']['initial_spec']['nullable']
    fixture=tmp_path/'info.json';fixture.write_text(json.dumps(info),encoding='utf-8')
    result=subprocess.run(['C:/Program Files/nodejs/node.exe','--test','frontend/tests/iris-small-inspection.test.cjs'],
        env=dict(os.environ,SUSHIUI_SMALL_IRIS_JSON=str(fixture),
            SUSHIUI_TEST_TYPESCRIPT_PATH=_shared_repo_path('frontend/node_modules/typescript')),
        text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert '# pass 4' in result.stdout and '# skipped 0' in result.stdout
    assert not torch.cuda.is_initialized()
