"""Gallery-backed Iris downstream inference using the shared generation lifecycle."""
import asyncio
import io
from pathlib import Path
from typing import Literal
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.orm import Session

from api.generation_status import client_request_dependency
from api.param_defaults import IRIS_DOWNSTREAM_DEFAULTS as DEFAULTS
from database import get_gallery_db
from database.models import GeneratedImage

router=APIRouter()


@router.get("/schema/iris-downstream-defaults")
def downstream_defaults():
    return dict(DEFAULTS)


def _depth_path(filename):
    from config.settings import settings
    root=Path(settings.outputs_dir).resolve()
    path=(root/filename).with_suffix(".depth.npy").resolve()
    if not path.is_relative_to(root):raise HTTPException(403,"Depth artifact escapes output directory")
    return path


@router.get("/images/{image_id}/iris-depth")
def download_depth(image_id:int,db:Session=Depends(get_gallery_db)):
    record=db.query(GeneratedImage).filter(GeneratedImage.id==image_id).first()
    if record is None or record.generation_type!="iris_depth":raise HTTPException(404,"Iris depth image not found")
    path=_depth_path(record.filename)
    if not path.is_file():raise HTTPException(404,"Iris depth array not found")
    return FileResponse(path,media_type="application/octet-stream",filename=path.name)


@router.post("/generate/iris-downstream", dependencies=[Depends(client_request_dependency)])
async def generate_downstream(
    model_path:str=Form(...),
    task:Literal["depth","restoration"]=Form(DEFAULTS["task"]),
    max_side:int=Form(DEFAULTS["max_side"],ge=0,le=4096),
    scale:float=Form(DEFAULTS["scale"],ge=.25,le=4),
    color_fix:bool=Form(DEFAULTS["color_fix"]),
    attention_type:str=Form(DEFAULTS["attention_type"]),
    input_short_side:int=Form(DEFAULTS["input_short_side"],ge=64,le=512),
    input_long_side:int=Form(DEFAULTS["input_long_side"],ge=64,le=1024),
    image:UploadFile=File(...),
    db:Session=Depends(get_gallery_db),
):
    from api import routes as shared
    from api.generation_status import start_generation,complete_generation,fail_generation,get_warnings,update_progress,add_warning
    from core.gpu_coordinator import gpu_coordinator
    from core.models.iris_3b.attention import validate_selection
    from core.models.iris_3b.downstream import DownstreamModel
    from core.models.iris_3b.runtime import IrisCancelled
    from core.models.iris_3b.vendor.downstream.restoration import fit_budget
    from api.generation_utils import create_db_image_record
    from utils import calculate_image_hash,save_image_with_metadata,create_thumbnail
    from config.settings import settings
    attention_type=shared._validated_attention_type(attention_type)
    generation_id=start_generation(f"iris_{task}")
    created=[]
    shared.pipeline_manager.reset_cancel_flag()
    try:
        try:
            attention_type=validate_selection(attention_type)
            payload=await image.read(64*1024*1024+1)
            if len(payload)>64*1024*1024:raise ValueError("Input image exceeds 64 MiB")
            with Image.open(io.BytesIO(payload)) as source:
                source=ImageOps.exif_transpose(source).convert("RGB")
            input_image=source if task=="depth" else fit_budget(source,input_short_side,input_long_side)
        except (ValueError,OSError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
            raise HTTPException(400,str(exc)) from exc
        if input_image.size!=source.size:
            add_warning(f"Restoration input resized from {source.width}×{source.height} to {input_image.width}×{input_image.height}","iris_input_budget")
        params=dict(task=task,model_path=model_path,max_side=max_side,scale=scale,color_fix=color_fix,
            attention_type=attention_type,input_short_side=input_short_side,input_long_side=input_long_side,
            source_width=source.width,source_height=source.height,input_width=input_image.width,input_height=input_image.height,
            source_image_hash=calculate_image_hash(source),seed=0,steps=1,cfg_scale=0,
            sampler="one_pass",schedule_type="native",prompt="",negative_prompt="")
        def progress(step,total):
            update_progress(step,total,generation_id=generation_id)
            shared.manager.send_progress_sync(step,total,f"Iris {task}: {step}/{total}",generation_id=generation_id)
        def work():
            if shared.pipeline_manager.cancel_requested:raise IrisCancelled("Iris operation cancelled")
            runner=DownstreamModel(model_path,task,device=shared.pipeline_manager.device)
            try:
                options=dict(attention_type=attention_type,progress=progress,
                    cancelled=lambda:shared.pipeline_manager.cancel_requested)
                return runner.depth(input_image,max_side=max_side,**options) if task=="depth" else runner.restore(
                    input_image,scale=scale,color_fix=color_fix,**options)
            finally:
                runner.predictor.to("cpu")
                del runner
                import torch
                if torch.device(shared.pipeline_manager.device).type=="cuda":torch.cuda.empty_cache()
        async with gpu_coordinator.generation_slot(estimated_peak_gb=40,timeout=120.):
            worker=asyncio.create_task(shared._run_generation_in_executor(asyncio.get_running_loop(),shared.executor,work))
            try:result=await asyncio.shield(worker)
            except asyncio.CancelledError:
                shared.pipeline_manager.cancel_generation()
                try:await asyncio.shield(worker)
                except Exception:pass
                raise
        params.update(width=result.image.width,height=result.image.height)
        filename=f"iris_{task}_{uuid.uuid4().hex}.png"
        target=Path(settings.outputs_dir)/filename
        created.append(target)
        save_image_with_metadata(result.image,params,f"iris_{task}",generation_id=generation_id,output_filename=filename)
        if result.relative_log_depth is not None:
            depth_path=_depth_path(filename)
            temporary=depth_path.with_suffix(".npy.tmp")
            created.extend([temporary,depth_path])
            with temporary.open("wb") as stream:np.save(stream,result.relative_log_depth.astype(np.float32),allow_pickle=False)
            temporary.replace(depth_path)
        record=create_db_image_record(GeneratedImage,filename=filename,params=params,actual_seed=0,
            generation_type=f"iris_{task}",image_hash=calculate_image_hash(result.image),lora_names=None,
            model_name=model_path,model_hash="",result_image=result.image,source_image_hash=params["source_image_hash"])
        db.add(record);db.commit()
        created.clear()
        db.refresh(record)
        try:create_thumbnail(str(target))
        except OSError as exc:add_warning(f"Iris thumbnail unavailable: {exc}","thumbnail_unavailable")
        response=dict(success=True,image=record.to_dict(),actual_seed=0,
            depth_image_id=record.id if task=="depth" else None,warnings=get_warnings(generation_id))
        complete_generation({"image_id":record.id,"filename":filename,"seed":0},generation_id=generation_id)
        return response
    except BaseException as exc:
        try:
            db.rollback()
            for path in created:
                try:path.unlink(missing_ok=True)
                except OSError as cleanup:add_warning(f"Iris artifact cleanup failed: {cleanup}","artifact_cleanup")
        finally:fail_generation(str(exc),generation_id=generation_id)
        if isinstance(exc,HTTPException):raise
        if isinstance(exc,IrisCancelled):raise HTTPException(409,"Iris operation cancelled") from exc
        if isinstance(exc,ValueError):raise HTTPException(400,str(exc)) from exc
        if isinstance(exc,asyncio.CancelledError):raise
        raise HTTPException(500,f"Iris {task} failed: {exc}") from exc
