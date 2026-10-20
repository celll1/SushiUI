"""Native depth conversion schema, preview and cancellable offline jobs."""
from copy import deepcopy
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from safetensors import SafetensorError

from api.param_defaults import DEPTH_CONVERSION_DEFAULTS as DEFAULTS
from api.param_defaults import BLOCK_OPERATOR_DEFAULTS, MULTISCALE_REGION_DEFAULTS

router = APIRouter()


class DepthInsertion(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    before: int = Field(ge=0)
    donor: int = Field(ge=0)
    count: int = Field(ge=1,le=32)


class BlockOperatorReplacement(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    block: int = Field(ge=0)
    kind: Literal['packed_attention', 'cnn_attention', 'phase_cnn_attention']
    factor: int = Field(default=BLOCK_OPERATOR_DEFAULTS['factor'], ge=2, le=4)
    rank: int = Field(default=BLOCK_OPERATOR_DEFAULTS['rank'], ge=1, le=1024)


class MultiscaleRegion(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    region: str = Field(min_length=1)
    width: int = Field(default=MULTISCALE_REGION_DEFAULTS['width'],ge=1,le=16384)
    start_block: int | None = Field(default=MULTISCALE_REGION_DEFAULTS['start_block'],ge=1)
    end_block: int | None = Field(default=MULTISCALE_REGION_DEFAULTS['end_block'],ge=2)


class DepthPreviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    model_path: str = Field(min_length=1)
    remove: list[int] = Field(default_factory=lambda:deepcopy(DEFAULTS['remove']),max_length=4096)
    insert: list[DepthInsertion] = Field(default_factory=lambda:deepcopy(DEFAULTS['insert']),max_length=128)
    replace: list[BlockOperatorReplacement] = Field(default_factory=lambda:deepcopy(DEFAULTS['replace']),max_length=128)
    phase_regions: list[str] = Field(default_factory=lambda:deepcopy(DEFAULTS['phase_regions']),max_length=64)
    multiscale_regions: list[MultiscaleRegion] = Field(default_factory=lambda:deepcopy(DEFAULTS['multiscale_regions']),max_length=64)


class DepthConversionRequest(DepthPreviewRequest):
    output_name: str = Field(min_length=1)
    output_directory: str | None = DEFAULTS['output_directory']
    prompts: list[str] = Field(default_factory=lambda:deepcopy(DEFAULTS['prompts']),min_length=2,max_length=16)
    holdout_prompts: int = Field(default=DEFAULTS['holdout_prompts'],ge=1,le=15)
    negative_prompt: str = DEFAULTS['negative_prompt']
    seed: int = Field(default=DEFAULTS['seed'],ge=0,le=2147483647)
    width: int = Field(default=DEFAULTS['width'],ge=64,le=2048)
    height: int = Field(default=DEFAULTS['height'],ge=64,le=2048)
    teacher_steps: int = Field(default=DEFAULTS['teacher_steps'],ge=4,le=100)
    cfg_scale: float = Field(default=DEFAULTS['cfg_scale'],ge=1,le=20)
    examples_per_prompt: int = Field(default=DEFAULTS['examples_per_prompt'],ge=3,le=128)
    max_cache_bytes: int = Field(default=DEFAULTS['max_cache_bytes'],ge=1048576,le=8589934592)
    local_updates: int = Field(default=DEFAULTS['local_updates'],ge=0,le=10000)
    global_updates: int = Field(default=DEFAULTS['global_updates'],ge=0,le=10000)
    global_scope: Literal['local','all'] = DEFAULTS['global_scope']
    keep_best: bool = DEFAULTS['keep_best']
    selection_interval: int = Field(default=DEFAULTS['selection_interval'],ge=1,le=10000)
    operator_linear: bool = DEFAULTS['operator_linear']
    compensation: Literal['neighbor','linear_fold','none'] = DEFAULTS['compensation']
    linear_rank: int = Field(default=DEFAULTS['linear_rank'],ge=1,le=1024)
    linear_ridge: float = Field(default=DEFAULTS['linear_ridge'],gt=0,le=100)
    linear_max_delta_norm: float = Field(default=DEFAULTS['linear_max_delta_norm'],gt=0,le=100)
    linear_tokens_per_example: int = Field(default=DEFAULTS['linear_tokens_per_example'],ge=16,le=8192)
    linear_following: bool = DEFAULTS['linear_following']
    learning_rate: float = Field(default=DEFAULTS['learning_rate'],gt=0,le=1)
    weight_decay: float = Field(default=DEFAULTS['weight_decay'],ge=0,le=1)
    clip_norm: float = Field(default=DEFAULTS['clip_norm'],gt=0,le=100)
    stochastic_rounding: bool = DEFAULTS['stochastic_rounding']
    precision: Literal['fp32','bf16'] = DEFAULTS['precision']
    max_relative_rms: float = Field(default=DEFAULTS['max_relative_rms'],ge=0,le=1)
    student_rollouts: bool = DEFAULTS['student_rollouts']
    resume_prefix: str = DEFAULTS['resume_prefix']
    resume_optimizer: str | None = DEFAULTS['resume_optimizer']
    resume_ema: str | None = DEFAULTS['resume_ema']
    resume_state: str | None = DEFAULTS['resume_state']
    resume_reset_fitted: bool = DEFAULTS['resume_reset_fitted']

    @model_validator(mode='after')
    def validate_recipe(self):
        self.prompts=[p.strip() for p in self.prompts]
        if (len(set(self.prompts))!=len(self.prompts) or any(not p for p in self.prompts)
                or self.holdout_prompts>=len(self.prompts)):
            raise ValueError('Depth fitting requires distinct nonempty fit and holdout prompts')
        if self.width%64 or self.height%64:
            raise ValueError('Depth calibration dimensions must be divisible by 64')
        if self.remove and self.compensation=='neighbor' and self.global_updates<1:
            raise ValueError('Layer removal requires end-to-end native prediction fitting')
        if self.replace and self.compensation != 'neighbor':
            raise ValueError('Operator replacement uses neighbor distillation with optional operator_linear initialization')
        if self.phase_regions and self.compensation != 'neighbor':
            raise ValueError('Phase-region conversion uses native prediction distillation')
        if self.multiscale_regions and self.compensation != 'neighbor':
            raise ValueError('Multiscale conversion uses native prediction distillation')
        if not self.resume_state and (self.resume_optimizer or self.resume_ema):
            raise ValueError('Depth optimizer/EMA continuation requires training state JSON')
        return self


@router.get('/schema/depth-conversion')
def schema():
    from core.depth.ports import PORTS
    from core.block_ops.ports import PORTS as OPERATOR_PORTS
    from core.rewiring.capability import PHASE_REGION_ARCHITECTURES
    from core.rewiring.multiscale_spec import ARCHITECTURES as MULTISCALE_ARCHITECTURES
    return dict(architectures=list(PORTS),operator_architectures=list(OPERATOR_PORTS),
        phase_region_architectures=list(PHASE_REGION_ARCHITECTURES),
        multiscale_architectures=list(MULTISCALE_ARCHITECTURES),
        multiscale_defaults=deepcopy(MULTISCALE_REGION_DEFAULTS),
        operator_defaults=deepcopy(BLOCK_OPERATOR_DEFAULTS),defaults=deepcopy(DEFAULTS))


def _run(operation):
    from core.model_state_coordinator import ModelStateBusyError
    try:
        return operation()
    except (ModelStateBusyError,FileExistsError) as exc:
        raise HTTPException(status_code=409,detail=str(exc)) from exc
    except (ValueError,OSError,SafetensorError) as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc


@router.post('/models/depth/preview')
def preview(request: DepthPreviewRequest):
    from api.depth_job import preview as perform
    from core.pipeline import pipeline_manager
    return _run(lambda:perform(pipeline_manager,request.model_dump()))


@router.get('/models/depth/convert')
def status():
    from api.depth_job import status as perform
    return perform()


@router.post('/models/depth/convert',status_code=202)
def start(request: DepthConversionRequest):
    from api.depth_job import start as perform
    from core.pipeline import pipeline_manager
    return _run(lambda:perform(pipeline_manager,request.model_dump()))


@router.delete('/models/depth/convert/{job_id}')
def cancel(job_id: str):
    from api.depth_job import cancel as perform
    return _run(lambda:perform(job_id))
