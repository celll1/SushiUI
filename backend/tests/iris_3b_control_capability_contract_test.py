"""Served Control capabilities through the actual frontend contract adjustment."""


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
import shutil
import subprocess
import httpx
import yaml
from fastapi import FastAPI
from api.schema_routes import router
from api.arch_capabilities import training_required_values


def test_served_iris_control_capabilities_reach_frontend_without_stale_pins(tmp_path):
    app=FastAPI();app.include_router(router,prefix="/api/v1")
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            response=await client.get("/api/v1/schema/arch-capabilities")
            assert response.status_code==200
            defaults=await client.get("/api/v1/schema/training-defaults")
            assert defaults.status_code==200
            return response.json(),defaults.json()
    payload,defaults=asyncio.run(request())
    assert "guidance_loss" not in payload["training_feature_unsupported"]["iris_3b"]
    entries=payload["training_required_values"]["iris_3b"]
    spec=yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8"))
    assert spec["components"]["schemas"]["ArchCapabilities"]["properties"]["training_required_values"]["example"]["iris_3b"]==entries
    native=training_required_values("iris_3b","controlnet")
    assert "crop_augment_enable" not in entries
    assert set(entries["bucket_strategy"]["values"])=={"resize","crop","random_crop"}
    for key in ("torch_compile","tread_enable","blocks_to_swap","num_optimizer_groups","dit_partition_training_enabled","qwen_partition_training_enabled"):
        assert key not in entries and key not in native
    assert set(entries["latent_encoding_mode"]["values"])=={"swap_onthefly","onthefly_gpu","pre_encoded_cache"}
    fixture=tmp_path/"capabilities.json";fixture.write_text(json.dumps(payload),encoding="utf-8")
    default_fixture=tmp_path/"defaults.json";default_fixture.write_text(json.dumps(defaults),encoding="utf-8")
    assert defaults["block_swap_h2d_only"] is False
    assert defaults["num_optimizer_groups"] == 0
    assert defaults["gradient_checkpointing"] is True
    node=shutil.which("node") or "C:/Program Files/nodejs/node.exe"
    assert Path(node).is_file(),"Node runtime is required for cross-surface contract acceptance"
    typescript=Path("frontend/node_modules/typescript")
    if not typescript.is_dir():typescript=Path(_shared_repo_path('frontend/node_modules/typescript'))
    assert typescript.is_dir()
    environment=dict(os.environ,SUSHIUI_IRIS_CAPABILITIES_JSON=str(fixture),SUSHIUI_TEST_TYPESCRIPT_PATH=str(typescript.resolve()),SUSHIUI_IRIS_DEFAULTS_JSON=str(default_fixture))
    frontend_tests=sorted(str(path) for path in Path("frontend/tests").glob("iris-*.test.cjs"))
    assert frontend_tests
    result=subprocess.run([node,"--test",*frontend_tests],
        env=environment,text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert "# fail 0" in result.stdout and "# skipped 0" in result.stdout
    assert "served Iris Control schema preserves supported recipe" in result.stdout
    assert "Iris inherited H2D-only recovery" in result.stdout
