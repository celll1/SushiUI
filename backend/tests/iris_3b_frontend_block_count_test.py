"""Header-only Iris inspection streams reach the actual training form count logic."""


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
from types import SimpleNamespace
import pytest
import httpx
from fastapi import FastAPI
from iris_3b_full_trainer_test import cpu_threads


def test_header_streams_drive_frontend_block_swap_count(tmp_path,monkeypatch):
    from iris_3b_rewiring_test import fixture
    from iris_3b_global_inspection_test import forbid_payloads
    from core.models.iris_3b.vendor.models import IrisDiT
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.loader import save_model
    from api.rewiring_routes import router
    packages=[]
    for pixel in (False,True):
        for format in (None,'int8_convrot','fp8_e5m2'):
            _,cfg,_=fixture();cfg.model.hidden_size=256;cfg.model.num_heads=8;cfg.model.num_kv_heads=2
            if not pixel:cfg.model.depth=6;cfg.model.pixel.enabled=False
            model=IrisDiT(cfg.model)
            from core.models.iris_3b.training_memory import block_layers,validate_configuration
            from core.models.iris_3b.residual_unet import stream_widths
            expected=7 if pixel else 6
            assert len(block_layers(model))==expected
            assert set(stream_widths(cfg.model))==({'main','pixel'} if pixel else {'main'})
            owner=SimpleNamespace(blocks_to_swap=expected-1,device='cuda',gradient_checkpointing=True,config={})
            validate_configuration(owner,cfg.model)
            owner.blocks_to_swap=expected
            with pytest.raises(ValueError,match='between'):validate_configuration(owner,cfg.model)
            if format:assert convert_model(model,format)['converted']>0
            path=save_model(model,cfg,tmp_path/f'{pixel}-{format}.safetensors',max_shard_bytes=2000000 if format else None)
            assert str(path).endswith('.index.json')==bool(format)
            packages.append((path,7 if pixel else 6))
    forbid_payloads(monkeypatch)
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    async def request():
        records=[]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            for path,expected in packages:
                response=await client.post('/api/v1/models/rewiring/inspect',json={'model_path':str(path)})
                assert response.status_code==200,response.text
                records.append(dict(modelPath=str(path),expected=expected,info=response.json()))
        return records
    records=asyncio.run(request())
    fixture_path=tmp_path/'blocks.json';fixture_path.write_text(json.dumps(records),encoding='utf-8')
    typescript=Path(_shared_repo_path('frontend/node_modules/typescript'))
    result=subprocess.run(['C:/Program Files/nodejs/node.exe','--test','frontend/tests/iris-block-count.test.cjs'],
        env=dict(os.environ,SUSHIUI_IRIS_BLOCKS_JSON=str(fixture_path),SUSHIUI_TEST_TYPESCRIPT_PATH=str(typescript)),
        text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert '# pass 6' in result.stdout and '# skipped 0' in result.stdout


def test_disabled_pixel_stage_cannot_select_the_release_pixel_preset():
    from iris_3b_rewiring_test import fixture
    from api.param_defaults import DIT_REWIRING_PRESETS
    from core.models.iris_3b.residual_unet import default_topology,streams
    _,cfg,_=fixture()
    preset=DIT_REWIRING_PRESETS['iris_3b']
    cfg.model.depth=preset['block_count'];cfg.model.pixel.depth=preset['pixel_block_count']
    cfg.model.pixel.enabled=False
    assert streams(cfg.model)==[dict(name='main',block_count=cfg.model.depth)]
    assert default_topology(cfg.model) is None
    cfg.model.pixel.enabled=True
    assert default_topology(cfg.model) is not None
