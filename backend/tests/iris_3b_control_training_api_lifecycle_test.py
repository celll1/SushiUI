"""Public CRUD/start/stop routes with the real manager, worker and SQL databases."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import httpx
from api.training_media import _params_from_xmp as sample_metadata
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
def test_public_create_start_stop_resume_manager(tmp_path, monkeypatch, kind, te, reference, transform=None, routing=False, method="controlnet", vision_source=False, dense_vision=False, vision_only=False, tamper_source=False, restore_source=False):
    from api import routes
    from api.error_handlers import register_error_handlers
    import database
    from core.training.training_process import TrainingProcessManager
    from core.model_state_coordinator import ModelStateCoordinator
    from core.pipeline import pipeline_manager
    root=tmp_path/"worker"
    base,dataset_id,_=setup_worker(root,kind,"outpaint",real_text_encoder=te,reference=reference,priority_items=True)
    source_path = None
    if vision_source:
        import shutil
        from safetensors.torch import load_file, save_file
        source_path = root/'selected_qwen'
        shutil.copytree(root/'encoder', source_path)
        weights = load_file(str(source_path/'model.safetensors'))
        for name, value in weights.items():
            value.add_(.002 if name.startswith('model.visual.') else .4)
        save_file(weights, str(source_path/'model.safetensors'))

    if vision_only:
        from database.models import DatasetItem
        engine=create_engine(f"sqlite:///{root/'datasets.db'}")
        with sessionmaker(bind=engine)() as db:
            for item in db.query(DatasetItem):
                if item.base_name=='normal':item.related_images={'reference':[str(root/'reference_0.png'),str(root/'reference_1.png')]}
            db.commit()
        engine.dispose()
    if transform:
        from dataclasses import replace
        from core.models.iris_3b.loader import load_model,save_model
        from core.models.iris_3b.vendor.models import IrisDiT
        from database.models import DatasetItem
        from PIL import Image
        _,cfg=load_model(base,dtype=torch.float32)
        cfg.model=replace(cfg.model,patch_size=16)
        model=IrisDiT(cfg.model)
        torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
        save_model(model,cfg,base)
        for filename,color in [('image.png',(100,80,60)),('normal.png',(60,100,80))]:
            Image.new('RGB',(128,128),color).save(root/'dataset'/filename)
        engine=create_engine(f"sqlite:///{root/'datasets.db'}")
        with sessionmaker(bind=engine)() as db:
            for item in db.query(DatasetItem):item.width=item.height=128
            db.commit()
        engine.dispose()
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
    resume_step={"step":2}
    spawned=[]
    async def spawn(*cmd,**kwargs):
        assert Path(cmd[1]).name=="train_runner.py"
        env=dict(kwargs["env"],ROOT_DIR=str(root),IRIS_WORKER_STOP_AFTER_STEP="2" if transform and not spawned else "0",
                 IRIS_WORKER_PAUSE_AFTER_STEP=str(pause["step"]),IRIS_WORKER_REAL_TEXT_ENCODER="1" if te or reference else "0",
                 IRIS_WORKER_REFERENCE="1" if reference else "0",IRIS_WORKER_OPTIONS="1",
                 IRIS_WORKER_METHOD=method, IRIS_WORKER_TRANSFORM=transform or "", IRIS_WORKER_ROUTING="1" if routing else "0",
                 IRIS_WORKER_VISION_SOURCE=str(source_path) if source_path else "", IRIS_WORKER_FIRST_START="1" if not spawned else "0",
                 IRIS_WORKER_DENSE_VISION="1" if dense_vision else "0", IRIS_WORKER_RESUME_STEP=str(resume_step["step"]),
                 IRIS_WORKER_SOURCE_TAMPER="1" if tamper_source else "0",
                 IRIS_WORKER_REFERENCE_EXPECTED="0" if not vision_only and pause["step"]==0 and resume_step["step"]==4 else "1")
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
    payload=dict(run_name="api_control",training_method=method,base_model_path=str(base),
        controlnet_type=kind,controlnet_init_from_unet=True,lllite_conditioning_channels=5,lllite_rank=3,
        conditioning_mode="outpaint",bucket_strategy="resize",base_resolutions=[32],seed=17,
        train_text_encoder=te,text_encoder_lr=.0002,text_encoder_1_lr=.0003,weight_dtype="fp32",training_dtype="fp32",output_dtype="fp32",
        mixed_precision=False,optimizer="adamw",attention_backend="native",attention_impl="conduit",
        text_encoding_mode="cpu_prefetch",latent_encoding_mode="swap_onthefly",total_steps=2,
        multi_noise_timesteps=2,gradient_accumulation_steps=2,save_every_n_steps=1,
        sample_every_n_steps=0,sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",
        dataset_configs=[dict(dataset_id=dataset_id,caption_types=["caption"],filters={})])
    payload.update(param_tracking=True,param_tracking_interval=2,priority_training=dict(entries=[dict(caption_contains='red fox')],multiplier=2,timing='epoch_start'))
    final_total=12 if transform else 6
    if transform=='crop':
        from iris_3b_crop_test import options
        payload.update(options(0,0), crop_min_short_side_px=64, crop_min_area_ratio=.25,
            enable_bucketing=True, base_resolutions=[64,128])
    elif transform=='curriculum':
        payload.update(enable_bucketing=True, base_resolutions=[128], res_curriculum_enable=True,
            res_curriculum_warmup_steps=5, res_curriculum_warmup_scale=.5)
    if reference:
        payload.update(use_reference_images=True,train_vision_encoder=False,iris_reference_max_tokens=8,
            use_ema=True,ema_decay=.7,sample_prompts=[dict(positive='red fox',negative='blue dog',
                reference_image_paths=[str(root/'reference_1.png'),str(root/'reference_0.png')])])
    if source_path:
        payload["vision_encoder_path"] = str(source_path)
    if dense_vision:
        payload.update(train_vision_encoder=True,vision_encoder_lr=.003,gradient_checkpointing=True)
    if routing:
        payload.update(gradient_routing_ve=True,cfg_uncond_drop_rate=0.)
    if method!="controlnet":
        payload.update(train_unet=not vision_only,lora_rank=4,lora_alpha=6,relora_merge_every=6,restart_warmup_steps=1)
        if method!='relora':payload['train_adapter']=False
    if transform:
        payload["total_steps"]=final_total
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
            first=await finish();assert first.process.returncode==(2 if transform else 0)
            import json
            output=Path(start.json()['run']['output_dir'])
            initial_receipt=json.loads((output/'worker_option_receipt.json').read_text(encoding='utf-8'))
            if source_path:assert initial_receipt["vision_source"] == str(source_path.resolve())
            assert initial_receipt['pixels']==[100,100]
            if routing:
                assert initial_receipt['routing'] and initial_receipt['decoder_unchanged']
            state=await client.get(prefix)
            assert state.json()["status"]==("stopped" if transform else "completed") and state.json()["current_step"]==2
            updated=await client.put(prefix,json=payload|dict(total_steps=final_total,resume_from_checkpoint="latest"))
            assert updated.status_code==200,updated.text
            saved_artifacts={}
            if tamper_source:
                from hashlib import sha256
                from safetensors.torch import load_file,save_file
                saved_artifacts={path.name:sha256(path.read_bytes()).hexdigest() for path in output.glob('api_control*step_000002*') if path.is_file()}
                original_source=(source_path/'model.safetensors').read_bytes()
                weights=load_file(str(source_path/'model.safetensors'))
                for name,value in weights.items():
                    if name.startswith('model.visual.'):value.add_(.01)
                save_file(weights,str(source_path/'model.safetensors'))
            pause["step"]=0 if tamper_source and method!='full_finetune' else 4
            start=await client.post(prefix+"/start")
            assert start.status_code==200,start.text
            output=Path(start.json()["run"]["output_dir"])
            if tamper_source and method!='full_finetune':
                failed=await finish()
                assert failed.process.returncode==1
                state=await client.get(prefix)
                assert state.json()['status']=='failed'
                message=state.json()['error_message']
                assert 'frozen Vision identity disagrees' in message or 'ownership changed on resume' in message
                status=await client.get(prefix+'/status')
                assert status.json()['status']=='failed' and status.json()['error_message']==message
                metrics=await client.get(prefix+'/metrics_db')
                assert [row['step'] for row in metrics.json()['loss']]==[1,2]
                from hashlib import sha256
                assert saved_artifacts and all(sha256((output/name).read_bytes()).hexdigest()==digest for name,digest in saved_artifacts.items())
                assert not (output/'api_control_step_000004.safetensors').exists()
                if not restore_source:return
                (source_path/'model.safetensors').write_bytes(original_source)
                pause['step']=4
                start=await client.post(prefix+'/start')
                assert start.status_code==200,start.text
                assert start.json()['run']['error_message'] is None
                status=await client.get(prefix+'/status')
                assert status.json()['error_message'] is None
                assert len(spawned)==3
                assert all(sha256((output/name).read_bytes()).hexdigest()==digest for name,digest in saved_artifacts.items())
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
            stop_receipt=json.loads((output/'worker_option_receipt.json').read_text(encoding='utf-8'))
            if source_path:assert stop_receipt["vision_source"] == str(source_path.resolve())
            assert stop_receipt['pixels']==[100,100]
            if routing:assert stop_receipt['routing'] and stop_receipt['decoder_unchanged']
            assert not processes.is_live(run_id) and coordinator.snapshot()["activities"]==[]
            state=await client.get(prefix)
            assert state.json()["status"]=="stopped" and state.json()["current_step"]==4
            assert (output/"api_control_step_000004.safetensors").is_file()
            pause["step"]=0
            resume_step["step"]=4
            resumed=await client.post(prefix+"/start")
            assert resumed.status_code==200,resumed.text
            final=await finish();assert final.process.returncode==0
            receipt=json.loads((output/'worker_option_receipt.json').read_text(encoding='utf-8'))
            if source_path:assert receipt["vision_source"] == str(source_path.resolve())
            assert receipt['pixels']==([60,60,100,100,100,100,60,60] if transform else [60,60])
            if transform=='curriculum':
                assert receipt['phases']==['warmup']*2+['normal']*6
                assert receipt['shapes']==[[1,3,64,64]]*2+[[1,3,128,128]]*6
            if transform=='crop':
                assert receipt['crop_windows'] and all(window is not None for window in receipt['crop_windows'])
                assert any(window[2]<128 or window[3]<128 for window in receipt['crop_windows'])
            if routing:assert receipt['routing'] and receipt['decoder_unchanged'] is vision_only
            assert receipt['tracking_interval']==2
            expected_components = {'unet','te1'} if vision_only else ({('controlnet' if method=='controlnet' else 'unet'),'te1'} if te else {'controlnet'})
            if dense_vision:expected_components.add('ve')
            assert set(receipt['tracking_components'])==expected_components
            state=await client.get(prefix)
            assert state.json()["status"]=="completed" and state.json()["current_step"]==final_total
            if restore_source:
                assert state.json()["error_message"] is None
                status=await client.get(prefix+"/status")
                assert status.json()["status"]=="completed" and status.json()["error_message"] is None
                assert len(spawned)==4
            assert state.json()["resumed_from_step"]==4 and state.json()["last_resumed_at"]
            metrics=await client.get(prefix+"/metrics_db")
            samples=await client.get(prefix+"/samples")
            assert metrics.status_code==200
            assert [row["step"] for row in metrics.json()["loss"]]==list(range(1,final_total+1))
            assert samples.status_code==200 and samples.json()["samples"]
            values=metrics.json()
            if method=='controlnet':
                assert not values['param_update_norm_unet'] and not values['param_cumulative_drift_unet']
            else:
                assert [point['step'] for point in values['param_update_norm_unet']]==[2,4,6]
                assert all((point['value']>0) is (not vision_only) for point in values['param_update_norm_unet'])
            for key,group in ([('param_update_norm_controlnet','param_update'),('param_cumulative_drift_controlnet','param_drift')] if method=='controlnet' else []):
                series=values['extra_metrics'][key]
                assert [point['step'] for point in series]==list(range(2,final_total+1,2))
                assert all(point['value']>0 for point in series)
                assert values['extra_metric_defs'][key]['family']=='param_change'
                assert values['extra_metric_defs'][key]['scale_group']==group
            if vision_only:
                assert values['param_update_norm_te1'] and all(point['value']==0. for point in values['param_update_norm_te1'])
            else:
                assert bool(values['param_update_norm_te1']) is te
            if dense_vision:
                points=values['param_update_norm_ve']
                assert [point['step'] for point in points]==[2,4,6]
                assert all(point['value']>0 for point in points[:2]) and (points[-1]['value']>0) is vision_only
                drift=values['param_cumulative_drift_ve']
                assert [point['step'] for point in drift]==[2,4,6]
                assert all(point['value']>0 for point in drift[:2]) and (drift[-1]['value']>0) is vision_only
            if routing:
                points=values['param_update_norm_te1']
                assert [point['step'] for point in points]==[2,4,6]
                assert [point['value'] for point in points[:2]]==[0.,0.] and (points[-1]['value']>0) is (not vision_only)
            final_checkpoint=output/f"api_control_step_{final_total:06d}.safetensors"
            assert final_checkpoint.is_file()
            if dense_vision:
                from safetensors.torch import load_file
                from core.models.iris_3b.loader import load_reference_components
                previous=load_file(str(output/'api_control_step_000004.safetensors'))
                components=load_reference_components(final_checkpoint,dtype=torch.float32)
                restored=components['text_encoder']
                selected=load_file(str(source_path/'model.safetensors'))
                if vision_only:
                    assert any(not torch.equal(value,previous['vision_encoder.'+name])
                        for name,value in restored.vision.state_dict().items())
                else:
                    for name,value in restored.vision.state_dict().items():
                        assert torch.equal(value,previous['vision_encoder.'+name])
                assert any(not torch.equal(value,selected['model.visual.'+name])
                    for name,value in restored.vision.state_dict().items())
                from iris_3b_encoder_override_test import owner
                from iris_3b_generation_test import request
                from PIL import Image
                generation=owner();generation.iris_3b_components=components
                calls=[]
                hook=restored.vision.register_forward_hook(lambda *args:calls.append(True))
                try:
                    with Image.open(root/'reference_1.png') as first_image, Image.open(root/'reference_0.png') as second_image:
                        result=generation._generate_txt2img_iris_3b(request() | dict(width=32,height=32,steps=2,
                            ref_images=[first_image,second_image]))
                    assert result[0].size==(32,32) and calls
                    result[0].close()
                finally:hook.remove()


            if reference and method=='controlnet':
                import json
                from safetensors import safe_open
                from core.models.iris_3b.reference_adapters import METADATA_KEY,read
                from core.models.iris_3b.reference_resume import STATE_KEY
                receipt=json.loads((output/'api_control_step_000006_control_bundle.json').read_text(encoding='utf-8'))
                assert receipt['schema_version']==4 and receipt['reference_images'] is True
                assert receipt['train_text_encoder'] is te and receipt['ema'] is True
                state=json.loads(final_checkpoint.with_name(final_checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
                assert state[STATE_KEY]['method']=='controlnet'
                if routing:
                    assert state[STATE_KEY]['schema_version']==2 and state[STATE_KEY]['gradient_routing_ve'] is True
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
                    assert json.loads(sample_metadata(image.info.get("xmp"))['reference_image_paths'])==payload['sample_prompts'][0]['reference_image_paths']
            if te and method=="controlnet":
                from safetensors import safe_open
                from core.models.iris_3b.control_artifacts import inspect_control
                assert inspect_control(final_checkpoint,include_components=True)['has_text_encoder']
                assert (output/"api_control_step_000006_control_bundle.json").is_file()
                with safe_open(str(final_checkpoint),framework='pt',device='cpu') as handle:
                    assert any(name.startswith('text_encoder.') for name in handle.keys())
            if method!='controlnet':
                from core.models.iris_3b.reference_resume import STATE_KEY
                state=json.loads(final_checkpoint.with_name(final_checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
                assert state[STATE_KEY]['method']==method
                assert state[STATE_KEY]['schema_version']==2 and state[STATE_KEY]['gradient_routing_ve'] is True
                if method=='relora':
                    assert state['merge_count']==1
                    assert list(output.glob('*_relora_base.safetensors'))
                import io
                from PIL import Image
                sample=samples.json()['samples'][0]['images'][0]
                response=await client.get(sample['path']);assert response.status_code==200,response.text
                with Image.open(io.BytesIO(response.content)) as image:
                    assert image.size==(32,32)
                    assert json.loads(sample_metadata(image.info.get("xmp"))['reference_image_paths'])==payload['sample_prompts'][0]['reference_image_paths']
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


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('transform',['crop','curriculum'])
def test_public_priority_transforms_stop_resume_worker(tmp_path,monkeypatch,kind,transform):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,kind,False,False,transform)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_public_reference_routing_priority_stop_resume_worker(tmp_path,monkeypatch,kind):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,kind,True,True,routing=True)


@pytest.mark.parametrize('method',['full_finetune','lora','relora'])
def test_public_reference_routing_denoiser_stop_resume_worker(tmp_path,monkeypatch,method):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,'standard',True,True,routing=True,method=method)


@pytest.mark.parametrize('method,kind', [('full_finetune','standard'), ('lora','standard'),
    ('relora','standard'), ('controlnet','standard'), ('controlnet','lllite')])
def test_public_selected_vision_stop_resume_worker(tmp_path,monkeypatch,method,kind):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,kind,True,True,
        routing=True,method=method,vision_source=True)


def test_public_dense_selected_vision_stop_resume_worker(tmp_path,monkeypatch):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,'standard',True,True,
        routing=True,method='full_finetune',vision_source=True,dense_vision=True)


def test_public_vision_only_selected_source_stop_resume_worker(tmp_path,monkeypatch):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,'standard',False,True,
        routing=True,method='full_finetune',vision_source=True,dense_vision=True,vision_only=True)


@pytest.mark.parametrize('method,kind',[('lora','standard'),('relora','standard'),
    ('controlnet','standard'),('controlnet','lllite'),('full_finetune','standard')])
def test_public_changed_source_resume_policy_worker(tmp_path,monkeypatch,method,kind):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,kind,True,True,
        routing=True,method=method,vision_source=True,tamper_source=True)


@pytest.mark.parametrize('method,kind',[('lora','standard'),('relora','standard'),
    ('controlnet','standard'),('controlnet','lllite')])
def test_public_restored_source_retry_worker(tmp_path,monkeypatch,method,kind):
    test_public_create_start_stop_resume_manager(tmp_path,monkeypatch,kind,True,True,
        routing=True,method=method,vision_source=True,tamper_source=True,restore_source=True)
