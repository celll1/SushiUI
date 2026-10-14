"""Isolated databases and real runner subprocess updates/artifacts/continuation."""
import json
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
import yaml
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from api.routes import TrainingRunCreateRequest
from core.training.training_config import TrainingConfigGenerator
from core.models.iris_3b.loader import save_model
from database.models import GalleryBase,DatasetBase,TrainingBase,Dataset,DatasetItem,TrainingRun,TrainingMetrics,TrainingCheckpoint,DatasetCaption
from iris_3b_native_test import fixture_model
from iris_3b_full_trainer_test import cpu_threads


def setup_worker(root,kind,mode,real_text_encoder=False,reference=False,priority_items=False):
    root.mkdir()
    if reference:
        from iris_3b_reference_artifacts_test import fixture
        model,cfg,_=fixture(root)
    elif real_text_encoder:
        from iris_3b_text_artifacts_test import fixture
        model,cfg,_=fixture(root)
    else:
        (root/"text_encoder").mkdir();(root/"text_encoder"/"config.json").write_text("{}")
        model,cfg,*_=fixture_model()
    base=save_model(model,cfg,root/"base.safetensors")
    data=root/"dataset";data.mkdir()
    Image.new("RGB",(32,32),(100,80,60)).save(data/"image.png")
    (data/"image.txt").write_text("red fox",encoding="utf-8")
    references=[]
    if reference:
        for index,color in enumerate(('red','blue')):
            path=root/f'reference_{index}.png'
            Image.new('RGB',(8,8),color).save(path);references.append(str(path))
    if priority_items:
        Image.new('RGB',(32,32),(60,100,80)).save(data/'normal.png')
        (data/'normal.txt').write_text('blue dog',encoding='utf-8')
    engines=[];sessions=[]
    for name,metadata in [("gallery",GalleryBase.metadata),("datasets",DatasetBase.metadata),("training",TrainingBase.metadata)]:
        engine=create_engine(f"sqlite:///{root/name}.db");metadata.create_all(engine);engines.append(engine);sessions.append(sessionmaker(bind=engine))
    with sessions[1]() as db:
        dataset=Dataset(name="native",path=str(data),unique_id="native-worker")
        db.add(dataset);db.flush()
        item=DatasetItem(dataset_id=dataset.id,base_name="image",image_path=str(data/"image.png"),width=32,height=32,related_images={"reference":references})
        db.add(item);db.flush()
        if priority_items:
            db.add(DatasetCaption(item_id=item.id,caption_type='caption',content='red fox'))
            normal=DatasetItem(dataset_id=dataset.id,base_name='normal',image_path=str(data/'normal.png'),width=32,height=32,related_images={'reference':[]})
            db.add(normal);db.flush()
            db.add(DatasetCaption(item_id=normal.id,caption_type='caption',content='blue dog'))
        dataset_id=dataset.id;db.commit()
    output=root/"run";output.mkdir()
    with sessions[2]() as db:
        run=TrainingRun(run_name="worker",training_method="controlnet",base_model_path=str(base),output_dir=str(output),
            total_steps=2,dataset_configs=[dict(dataset_id=dataset_id,caption_types=[],filters={})])
        db.add(run);db.commit();run_id=run.id
    for engine in engines:engine.dispose()
    return base,dataset_id,run_id


def config(root,base,dataset_id,kind,mode,resume=None,total_steps=None):
    req=TrainingRunCreateRequest(training_method="controlnet",base_model_path=str(base),controlnet_type=kind,
        controlnet_init_from_unet=True,lllite_conditioning_channels=5,lllite_rank=3,
        conditioning_mode=mode,condition_preprocessors=["invert"] if mode=="preprocessor" else [],bucket_strategy="resize",base_resolutions=[32],
        train_text_encoder=False,weight_dtype="fp32",training_dtype="fp32",output_dtype="fp32",mixed_precision=False,
        optimizer="adamw",attention_backend="native",attention_impl="conduit",text_encoding_mode="cpu_prefetch",
        latent_encoding_mode="swap_onthefly",total_steps=total_steps or (4 if resume else 2),multi_noise_timesteps=2,gradient_accumulation_steps=2,
        save_every_n_steps=1,sample_every_n_steps=0,sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",resume_from_checkpoint=resume,
        dataset_configs=[dict(dataset_id=dataset_id,caption_types=[],filters={})])
    payload=req.model_dump();payload["_explicit_fields"]=sorted(req.model_fields_set)
    raw=TrainingConfigGenerator.generate_controlnet_config(payload,run_name="worker",base_model_path=str(base),output_dir=str(root/"run"))
    path=root/"config.yaml";path.write_text(raw,encoding="utf-8")
    return path


def invoke(root,path,run_id,*,expected_returncode=0,stop_after_step=0):
    env=os.environ.copy()
    env["ROOT_DIR"]=str(root)
    env["IRIS_WORKER_STOP_AFTER_STEP"]=str(stop_after_step)
    for name in ["CACHE_DIR","OUTPUTS_DIR","THUMBNAILS_DIR","TRAINING_DIR"]:env[name]=str(root/name.lower())
    command=[sys.executable,str(Path(__file__).with_name("iris_3b_control_worker_bootstrap.py")),str(path),str(run_id)]
    process=subprocess.Popen(command,cwd=Path(__file__).resolve().parents[2],env=env,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
    try:stdout,stderr=process.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        if os.name=="nt":subprocess.run(["taskkill","/PID",str(process.pid),"/T","/F"],capture_output=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
        else:process.kill()
        stdout,stderr=process.communicate(timeout=10)
        (root/"worker-timeout.log").write_text(stdout+stderr,encoding="utf-8")
        pytest.fail("Isolated worker timed out; its own process tree was terminated")
    result=subprocess.CompletedProcess(command,process.returncode,stdout,stderr)
    (root/f"worker-{run_id}-{'resume' if 'resume_from_checkpoint: latest' in path.read_text() else 'initial'}.log").write_text(stdout+stderr,encoding="utf-8")
    assert result.returncode==expected_returncode,(stdout+stderr)[-12000:]
    return result


@pytest.mark.parametrize("kind",["standard","lllite"])
@pytest.mark.parametrize("mode",["outpaint","preprocessor"])
def test_real_worker_db_training_save_and_resume(tmp_path,kind,mode):
    root=tmp_path/"worker";base,dataset_id,run_id=setup_worker(root,kind,mode)
    base_hash=sha256(Path(base).read_bytes()).hexdigest()
    invoke(root,config(root,base,dataset_id,kind,mode),run_id)
    engine=create_engine(f"sqlite:///{root/'training.db'}");sessions=sessionmaker(bind=engine)
    with sessions() as db:
        run=db.get(TrainingRun,run_id)
        assert run.status=="completed" and run.current_step==2
        assert run.loss is not None and run.completed_at is not None
    checkpoint=root/"run"/"worker_step_000002.safetensors"
    assert checkpoint.is_file() and checkpoint.with_name(checkpoint.stem+"_optimizer.pt").is_file()
    from safetensors.torch import load_file
    weights=load_file(str(checkpoint))
    with Image.open(root/"run"/"samples"/"step_000000_sample_0.webp") as sample:assert sample.size==(32,32)
    invoke(root,config(root,base,dataset_id,kind,mode,"latest"),run_id)
    with sessions() as db:
        run=db.get(TrainingRun,run_id)
        assert run.status=="completed" and run.current_step==4 and run.total_steps==4
        assert run.error_message is None
        assert db.query(TrainingMetrics).filter_by(run_id=run_id).count()==4
        assert db.query(TrainingCheckpoint).filter_by(run_id=run_id).count()>=2
    final=root/"run"/"worker_step_000004.safetensors"
    assert final.is_file()
    final_weights=load_file(str(final))
    assert any(not torch.equal(value,final_weights[name]) for name,value in weights.items())
    assert sha256(Path(base).read_bytes()).hexdigest()==base_hash
    engine.dispose()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("failure",["invalid_type","initial_stop"])
def test_real_worker_preload_failure_or_stop_is_persisted(tmp_path,failure):
    root=tmp_path/"worker";base,dataset_id,run_id=setup_worker(root,"standard","outpaint")
    path=config(root,base,dataset_id,"standard","outpaint")
    if failure=="invalid_type":
        raw=yaml.safe_load(path.read_text(encoding="utf-8"))
        raw["config"]["process"][0]["network"]["controlnet"]["type"]="unknown"
        path.write_text(yaml.safe_dump(raw),encoding="utf-8")
    else:(root/"run"/".stop_training").touch()
    invoke(root,path,run_id,expected_returncode=1 if failure=="invalid_type" else 2)
    engine=create_engine(f"sqlite:///{root/'training.db'}");sessions=sessionmaker(bind=engine)
    with sessions() as db:
        run=db.get(TrainingRun,run_id)
        assert run.status==("failed" if failure=="invalid_type" else "stopped")
        assert run.current_step==0
        if failure=="invalid_type":assert "control" in run.error_message.lower()
    assert not list((root/"run").glob("*.safetensors"))
    engine.dispose()


@pytest.mark.parametrize("kind",["standard","lllite"])
def test_real_worker_training_stop_then_resume(tmp_path,kind):
    root=tmp_path/"worker";base,dataset_id,run_id=setup_worker(root,kind,"outpaint")
    invoke(root,config(root,base,dataset_id,kind,"outpaint",total_steps=6),run_id,
        expected_returncode=2,stop_after_step=2)
    engine=create_engine(f"sqlite:///{root/'training.db'}");sessions=sessionmaker(bind=engine)
    with sessions() as db:
        run=db.get(TrainingRun,run_id)
        assert run.status=="stopped" and run.current_step==2
        assert run.phase_detail=="Stopped by user"
    assert (root/"run"/"worker_step_000002_optimizer.pt").is_file()
    assert not (root/"run"/".stop_training").exists()
    invoke(root,config(root,base,dataset_id,kind,"outpaint","latest",total_steps=6),run_id)
    with sessions() as db:
        run=db.get(TrainingRun,run_id)
        assert run.status=="completed" and run.current_step==6
    assert (root/"run"/"worker_step_000006.safetensors").is_file()
    engine.dispose()



def test_real_worker_outputs_are_readable_through_public_api(tmp_path):
    import asyncio
    import io
    import httpx
    from fastapi import FastAPI
    from api import routes
    from api.error_handlers import register_error_handlers
    from database import get_training_db
    root=tmp_path/"worker";base,dataset_id,run_id=setup_worker(root,"standard","outpaint")
    invoke(root,config(root,base,dataset_id,"standard","outpaint"),run_id)
    engine=create_engine(f"sqlite:///{root/'training.db'}");sessions=sessionmaker(bind=engine)
    def session():
        with sessions() as db:yield db
    app=FastAPI();app.include_router(routes.router,prefix="/api/v1");register_error_handlers(app)
    app.dependency_overrides[get_training_db]=session
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            prefix=f"/api/v1/training/runs/{run_id}"
            run=await client.get(prefix);status=await client.get(prefix+"/status")
            metrics=await client.get(prefix+"/metrics_db");samples=await client.get(prefix+"/samples")
            for response in [run,status,metrics,samples]:assert response.status_code==200,response.text
            assert run.json()["status"]=="completed" and run.json()["checkpoint_paths"]
            assert status.json()["status"]=="completed" and status.json()["current_step"]==2
            assert len(metrics.json()["loss"])==2 and metrics.json()["learning_rate"]
            sample=samples.json()["samples"][0]
            assert sample["step"]==0 and sample["images"]
            image=await client.get(sample["images"][0]["path"])
            assert image.status_code==200,image.text
            with Image.open(io.BytesIO(image.content)) as decoded:assert decoded.size==(32,32)
    try:asyncio.run(request())
    finally:engine.dispose()
