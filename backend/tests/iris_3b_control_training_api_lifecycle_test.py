"""Public CRUD/start/stop routes with the real manager, worker and SQL databases."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import httpx
import pytest
import torch
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_worker_test import setup_worker


@pytest.mark.parametrize("kind", ["standard", "lllite"])
@pytest.mark.parametrize("te", [False, True])
@pytest.mark.parametrize("reference", [False, True])
def test_public_create_start_stop_resume_manager(tmp_path, monkeypatch, kind, te, reference):
    from api import routes
    from api.error_handlers import register_error_handlers
    import database
    from core.training.training_process import TrainingProcessManager
    from core.model_state_coordinator import ModelStateCoordinator
    from core.pipeline import pipeline_manager
    root=tmp_path/"worker"
    base,dataset_id,_=setup_worker(root,kind,"outpaint",real_text_encoder=te,reference=reference,priority_items=True)
    engines={name:create_engine(f"sqlite:///{root/name}.db") for name in ["training","datasets"]}
    sessions={name:sessionmaker(bind=engine) for name,engine in engines.items()}
    monkeypatch.setattr(database,"TrainingSessionLocal",sessions["training"])
    monkeypatch.setattr(database,"DatasetsSessionLocal",sessions["datasets"])
    monkeypatch.setattr("core.training.training_utils.get_training_base_dir",lambda:str(root/"training"))
    coordinator=ModelStateCoordinator()
    monkeypatch.setattr("core.model_state_coordinator.model_state_coordinator",coordinator)
    monkeypatch.setattr(pipeline_manager,"release_gpu_memory",lambda **kw:dict(components=[],freed_bytes=0,keep_hot_cleared=[]))
    processes=TrainingProcessManager()
    monkeypatch.setattr(routes,"training_process_manager",processes)
    monkeypatch.setattr("core.training.training_process.resolve_venv_python",lambda:sys.executable)
    pool=ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(routes,"executor",pool)
    monkeypatch.setattr(routes.manager,"send_training_log",lambda *a,**kw:None)
    actual_spawn=asyncio.create_subprocess_exec
    pause={"step":0}
    spawned=[]
    async def spawn(*cmd,**kwargs):
        assert Path(cmd[1]).name=="train_runner.py"
        env=dict(kwargs["env"],ROOT_DIR=str(root),IRIS_WORKER_STOP_AFTER_STEP="0",
                 IRIS_WORKER_PAUSE_AFTER_STEP=str(pause["step"]),IRIS_WORKER_REAL_TEXT_ENCODER="1" if te or reference else "0",
                 IRIS_WORKER_REFERENCE="1" if reference else "0",IRIS_WORKER_OPTIONS="1",
                 IRIS_WORKER_REFERENCE_EXPECTED="0" if pause["step"]==0 and len(spawned)==2 else "1")
        for name in ["CACHE_DIR","OUTPUTS_DIR","THUMBNAILS_DIR","TRAINING_DIR"]:
            env[name]=str(root/name.lower())
        kwargs["env"]=env
        bootstrap=Path(__file__).with_name("iris_3b_control_worker_bootstrap.py")
        child=await actual_spawn(cmd[0],str(bootstrap),*cmd[2:],**kwargs)
        spawned.append(child)
        return child
    monkeypatch.setattr(asyncio,"create_subprocess_exec",spawn)
    def dependency(name):
        def get():
            with sessions[name]() as db:yield db
        return get
    app=FastAPI();app.include_router(routes.router,prefix="/api/v1");register_error_handlers(app)
    app.dependency_overrides[database.get_training_db]=dependency("training")
    app.dependency_overrides[database.get_datasets_db]=dependency("datasets")
    payload=dict(run_name="api_control",training_method="controlnet",base_model_path=str(base),
        controlnet_type=kind,controlnet_init_from_unet=True,lllite_conditioning_channels=5,lllite_rank=3,
        conditioning_mode="outpaint",bucket_strategy="resize",base_resolutions=[32],seed=17,
        train_text_encoder=te,text_encoder_lr=.0002,text_encoder_1_lr=.0003,weight_dtype="fp32",training_dtype="fp32",output_dtype="fp32",
        mixed_precision=False,optimizer="adamw",attention_backend="native",attention_impl="conduit",
        text_encoding_mode="cpu_prefetch",latent_encoding_mode="swap_onthefly",total_steps=2,
        multi_noise_timesteps=2,gradient_accumulation_steps=2,save_every_n_steps=1,
        sample_every_n_steps=0,sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",
        dataset_configs=[dict(dataset_id=dataset_id,caption_types=["caption"],filters={})])
    payload.update(param_tracking=True,param_tracking_interval=2,priority_training=dict(entries=[dict(caption_contains='red fox')],multiplier=2,timing='epoch_start'))
    if reference:
        payload.update(use_reference_images=True,train_vision_encoder=False,iris_reference_max_tokens=8,
            use_ema=True,ema_decay=.7,sample_prompts=[dict(positive='red fox',negative='blue dog',
                reference_image_paths=[str(root/'reference_1.png'),str(root/'reference_0.png')])])
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            created=await client.post("/api/v1/training/runs",json=payload)
            assert created.status_code==201,created.text
            run_id=created.json()["id"]
            prefix=f"/api/v1/training/runs/{run_id}"
            async def finish():
                process=processes.get_process(run_id)
                assert process is not None and process._monitor_task is not None
                await asyncio.wait_for(asyncio.shield(process._monitor_task),timeout=150)
                await asyncio.to_thread(lambda:pool.submit(lambda:None).result())
                assert not process.is_running and not processes.is_live(run_id)
                assert coordinator.snapshot()["activities"]==[]
                return process
            start=await client.post(prefix+"/start")
            assert start.status_code==200,start.text
            duplicate=await client.post(prefix+"/start")
            assert duplicate.status_code in [400,409]
            assert len(spawned)==1
            first=await finish();assert first.process.returncode==0
            import json
            output=Path(start.json()['run']['output_dir'])
            assert json.loads((output/'worker_option_receipt.json').read_text(encoding='utf-8'))['pixels']==[100,100]
            state=await client.get(prefix)
            assert state.json()["status"]=="completed" and state.json()["current_step"]==2
            updated=await client.put(prefix,json=payload|dict(total_steps=6,resume_from_checkpoint="latest"))
            assert updated.status_code==200,updated.text
            pause["step"]=4
            start=await client.post(prefix+"/start")
            assert start.status_code==200,start.text
            output=Path(start.json()["run"]["output_dir"])
            async def ready():
                while not (output/".worker_step_ready").is_file():
                    process=processes.get_process(run_id)
                    assert process.process.returncode is None
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(ready(),timeout=120)
            process=processes.get_process(run_id)
            stopped=await client.post(prefix+"/stop")
            assert stopped.status_code==200,stopped.text
            await asyncio.wait_for(asyncio.shield(process._monitor_task),timeout=30)
            await asyncio.to_thread(lambda:pool.submit(lambda:None).result())
            assert process.process.returncode==2 and process.is_user_stopped
            assert json.loads((output/'worker_option_receipt.json').read_text(encoding='utf-8'))['pixels']==[100,100]
            assert not processes.is_live(run_id) and coordinator.snapshot()["activities"]==[]
            state=await client.get(prefix)
            assert state.json()["status"]=="stopped" and state.json()["current_step"]==4
            assert (output/"api_control_step_000004.safetensors").is_file()
            pause["step"]=0
            resumed=await client.post(prefix+"/start")
            assert resumed.status_code==200,resumed.text
            final=await finish();assert final.process.returncode==0
            receipt=json.loads((output/'worker_option_receipt.json').read_text(encoding='utf-8'))
            assert receipt['pixels']==[60,60]
            assert receipt['tracking_interval']==2
            assert set(receipt['tracking_components'])==({'controlnet','te1'} if te else {'controlnet'})
            state=await client.get(prefix)
            assert state.json()["status"]=="completed" and state.json()["current_step"]==6
            assert state.json()["resumed_from_step"]==4 and state.json()["last_resumed_at"]
            metrics=await client.get(prefix+"/metrics_db")
            samples=await client.get(prefix+"/samples")
            assert metrics.status_code==200
            assert [row["step"] for row in metrics.json()["loss"]]==[1,2,3,4,5,6]
            assert samples.status_code==200 and samples.json()["samples"]
            values=metrics.json()
            assert not values['param_update_norm_unet'] and not values['param_cumulative_drift_unet']
            for key,group in [('param_update_norm_controlnet','param_update'),('param_cumulative_drift_controlnet','param_drift')]:
                series=values['extra_metrics'][key]
                assert [point['step'] for point in series]==[2,4,6]
                assert all(point['value']>0 for point in series)
                assert values['extra_metric_defs'][key]['family']=='param_change'
                assert values['extra_metric_defs'][key]['scale_group']==group
            assert bool(values['param_update_norm_te1']) is te
            final_checkpoint=output/"api_control_step_000006.safetensors"
            assert final_checkpoint.is_file()
            if reference:
                import json
                from safetensors import safe_open
                from core.models.iris_3b.reference_adapters import METADATA_KEY,read
                from core.models.iris_3b.reference_resume import STATE_KEY
                receipt=json.loads((output/'api_control_step_000006_control_bundle.json').read_text(encoding='utf-8'))
                assert receipt['schema_version']==4 and receipt['reference_images'] is True
                assert receipt['train_text_encoder'] is te and receipt['ema'] is True
                state=json.loads(final_checkpoint.with_name(final_checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
                assert state[STATE_KEY]['method']=='controlnet'
                with safe_open(str(final_checkpoint),framework='pt',device='cpu') as handle:
                    contract=read(handle.metadata())
                    assert contract['recipe']['max_reference_tokens']==8
                    assert METADATA_KEY in handle.metadata()
                assert any(row['step']==4 for row in metrics.json()['loss'])
                import io
                from PIL import Image
                sample=samples.json()['samples'][0]['images'][0]
                response=await client.get(sample['path']);assert response.status_code==200,response.text
                with Image.open(io.BytesIO(response.content)) as image:
                    assert image.size==(32,32)
                    assert json.loads(image.info['reference_image_paths'])==payload['sample_prompts'][0]['reference_image_paths']
            if te:
                from safetensors import safe_open
                from core.models.iris_3b.control_artifacts import inspect_control
                assert inspect_control(final_checkpoint,include_components=True)['has_text_encoder']
                assert (output/"api_control_step_000006_control_bundle.json").is_file()
                with safe_open(str(final_checkpoint),framework='pt',device='cpu') as handle:
                    assert any(name.startswith('text_encoder.') for name in handle.keys())
    async def run():
        try:await scenario()
        finally:
            for process in list(processes.processes.values()):
                if process.is_running:
                    await process.stop()
                if process._monitor_task is not None:
                    await asyncio.shield(process._monitor_task)
            await asyncio.to_thread(lambda:pool.submit(lambda:None).result())
    try:asyncio.run(run())
    finally:
        pool.shutdown(wait=True)
        for engine in engines.values():engine.dispose()
    assert not torch.cuda.is_initialized()
