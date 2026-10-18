"""Actual UI-built preview requests match independent CPU schedule arithmetic."""
import asyncio
import json
from pathlib import Path
import httpx
import pytest
import torch
from fastapi import FastAPI
from api.routes import router
from api.param_defaults import LR_PREVIEW_DEFAULTS,TRAINING_DEFAULTS
from moss_image_learning_rates_test import independent_multiplier

FIXTURE=json.loads((Path(__file__).resolve().parents[2]/'frontend'/'tests'/'fixtures'/'learning-rate-preview.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('case',FIXTURE['cases'],ids=lambda case:case['name'])
def test_frontend_derived_queries_over_real_http(case):
    for key,value in FIXTURE['defaults'].items():assert TRAINING_DEFAULTS[key]==value,key
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            for entry in case['requests']:
                query=entry['query'];assert 'n_points' not in query
                response=await client.get('/api/v1/training/lr-schedule/preview',params=query)
                assert response.status_code==200,response.text
                data=response.json();assert data['scheduler_total_steps']==4 and data['warmup_steps']==1
                assert data['floor_ratio']==query['lr_floor_ratio'] and data['floor_defaulted'] is False
                assert data['n_points']==min(LR_PREVIEW_DEFAULTS['n_points'],5)
                for step,actual in data['points']:
                    if step<1:expected=float(step)
                    else:
                        shape=(independent_multiplier(query['lr_scheduler'],step)-.2)/.8
                        expected=query['lr_floor_ratio']+(1-query['lr_floor_ratio'])*shape
                    assert actual==pytest.approx(expected,rel=1e-12,abs=1e-15)
    asyncio.run(request());assert not torch.cuda.is_initialized()
