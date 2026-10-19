"""Explicit offline decoder replacement, separate from generation overrides."""
from fastapi import APIRouter,HTTPException
from pydantic import BaseModel,ConfigDict,Field
from safetensors import SafetensorError

router=APIRouter()


class DecoderRebindRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    source_path:str=Field(min_length=1)
    vae_path:str=Field(min_length=1)
    output_directory:str=Field(min_length=1)


@router.get('/models/moss-image/vae-decoder/rebind')
def status():
    from .moss_decoder_rebind_job import status
    return status()


@router.post('/models/moss-image/vae-decoder/rebind',status_code=202)
def start(request:DecoderRebindRequest):
    from .moss_decoder_rebind_job import start
    try:return start(request.model_dump())
    except (RuntimeError,FileExistsError) as error:raise HTTPException(status_code=409,detail=str(error)) from error
    except (ValueError,OSError,SafetensorError) as error:raise HTTPException(status_code=422,detail=str(error)) from error


@router.delete('/models/moss-image/vae-decoder/rebind/{job_id}')
def cancel(job_id:str):
    from .moss_decoder_rebind_job import cancel
    try:return cancel(job_id)
    except (RuntimeError,OSError,ValueError) as error:raise HTTPException(status_code=409,detail=str(error)) from error


class DecoderAdapterRebindRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    source_path:str=Field(min_length=1)
    target_path:str=Field(min_length=1)
    adapter_path:str=Field(min_length=1)
    output_directory:str=Field(min_length=1)


@router.get('/models/moss-image/vae-decoder/rebind-adapter')
def adapter_status():
    from .moss_decoder_adapter_rebind_job import status
    return status()


@router.post('/models/moss-image/vae-decoder/rebind-adapter',status_code=202)
def adapter_start(request:DecoderAdapterRebindRequest):
    from .moss_decoder_adapter_rebind_job import start
    try:return start(request.model_dump())
    except (RuntimeError,FileExistsError) as error:raise HTTPException(status_code=409,detail=str(error)) from error
    except (ValueError,OSError,SafetensorError) as error:raise HTTPException(status_code=422,detail=str(error)) from error


@router.delete('/models/moss-image/vae-decoder/rebind-adapter/{job_id}')
def adapter_cancel(job_id:str):
    from .moss_decoder_adapter_rebind_job import cancel
    try:return cancel(job_id)
    except (RuntimeError,OSError,ValueError) as error:raise HTTPException(status_code=409,detail=str(error)) from error
