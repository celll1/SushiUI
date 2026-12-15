"""Read-only API schemas backed by the canonical default and capability tables."""

import hashlib
import json
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import get_gallery_db
from database.models import UserSettings

from api.param_defaults import (
    AUDIO_GEN_ARCH_OVERLAYS,
    AUD2AUD_DEFAULTS,
    AUD2AUD_GEN_ARCH_OVERLAYS,
    BUNDLE_VAE_DEFAULTS_BY_ARCH,
    CFG_UNCOND_DROP_DEFAULTS_BY_ARCH,
    IMAGE_GEN_ARCH_OVERLAYS,
    IMG2VID_DEFAULTS,
    IMG2IMG_DEFAULTS,
    IMG2TXT_DEFAULTS,
    INPAINT_DEFAULTS,
    INPAINT_VIDEO_ARCH_OVERLAYS,
    INPAINT_VIDEO_DEFAULTS,
    LORA_ITEM_DEFAULTS,
    CONTROLNET_ITEM_DEFAULTS,
    CONTROLNET_PREPROCESSOR_DEFAULTS, CONTROLNET_PREPROCESSOR_UI_DEFAULTS,
    LR_PREVIEW_DEFAULTS,
    LR_RETARGET_DEFAULTS,
    LR_TRIGGER_DEFAULTS,
    MEDIA_ANALYSIS_DEFAULTS,
    MEDIA_ANALYSIS_LIMITS,
    MUSIC_LYRICS_ASSIST_DEFAULTS,
    MUSIC_PROMPT_ASSIST_DEFAULTS,
    OUTPAINT_AUDIO_ARCH_OVERLAYS,
    OUTPAINT_AUDIO_DEFAULTS,
    OUTPAINT_DEFAULTS,
    OUTPAINT_VIDEO_ARCH_OVERLAYS,
    OUTPAINT_VIDEO_DEFAULTS,
    PARAM_BOUNDS,
    PROMPT_ASSIST_DEFAULTS,
    CONTROLNET_ITEM_DEFAULTS, REFERENCE_GUIDE_DEFAULTS, STYLE_TRANSFER_UI_DEFAULTS,
    QWEN_IMAGE_21_PROMPT_UPSAMPLE_DEFAULTS,
    MING_IMAGE_01_PROMPT_UPSAMPLE_DEFAULTS,
    MOSS_NATIVE_IO_DEFAULTS,
    REF2VID_DEFAULTS,
    STUDIO_RENDER_DEFAULTS,
    STYLE_TRAINING_DEFAULTS,
    TAGGER_TRAINING_DEFAULTS,
    TIMESTEP_SAMPLING_DEFAULTS_BY_ARCH,
    TRAINING_DEFAULTS,
    ANIMA_FULL_FUSION_DEFAULTS,
    TRAINING_GUIDANCE_LOSS_DEFAULTS_BY_ARCH,
    TRAINING_SAMPLE_DEFAULTS_BY_ARCH,
    TXT2AUD_DEFAULTS,
    TXT2IMG_DEFAULTS,
    GENERATION_TRANSPORT_DEFAULTS,
    TXT2VID_DEFAULTS,
    UPSCALE_DEFAULTS,
    VAE_TRAINING_DEFAULTS,
    VIDEO_GEN_ARCH_OVERLAYS,
)

router = APIRouter()


class GuidancePreviewRequest(BaseModel):
    steps: int = Field(default=TXT2IMG_DEFAULTS["steps"], ge=1, le=1000)
    cfg_scale: float = Field(default=TXT2IMG_DEFAULTS["cfg_scale"], ge=0, le=100, allow_inf_nan=False)
    timestep_shift: float = Field(default=TXT2IMG_DEFAULTS["timestep_shift"], gt=0, le=100, allow_inf_nan=False)
    schedule_type: str = TXT2IMG_DEFAULTS["schedule_type"]
    width: int = Field(default=TXT2IMG_DEFAULTS["width"], ge=64, le=16384)
    height: int = Field(default=TXT2IMG_DEFAULTS["height"], ge=64, le=16384)
    cfg_schedule_type: str = TXT2IMG_DEFAULTS["cfg_schedule_type"]
    cfg_schedule_min: float = Field(default=TXT2IMG_DEFAULTS["cfg_schedule_min"], ge=0, le=100, allow_inf_nan=False)
    cfg_schedule_max: float | None = Field(default=TXT2IMG_DEFAULTS["cfg_schedule_max"], ge=0, le=100, allow_inf_nan=False)
    cfg_schedule_power: float = Field(default=TXT2IMG_DEFAULTS["cfg_schedule_power"], gt=0, le=100, allow_inf_nan=False)
    cfg_initial_update_sigma_min: float = Field(default=TXT2IMG_DEFAULTS["cfg_initial_update_sigma_min"], ge=0, le=1, allow_inf_nan=False)
    cfg_guidance_interval_enabled: bool = TXT2IMG_DEFAULTS["cfg_guidance_interval_enabled"]
    cfg_guidance_interval_sigma_max: float = Field(default=TXT2IMG_DEFAULTS["cfg_guidance_interval_sigma_max"], gt=0, le=1, allow_inf_nan=False)


@router.post("/schema/guidance-preview")
async def preview_guidance(request: GuidancePreviewRequest):
    """Nominal Anima Euler grid; adaptive scales require actual branch predictions."""
    import torch
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.inference.custom_sampling import calculate_dynamic_cfg
    scheduler = AnimaFlowMatchScheduler()
    tokens = max(1, (request.width // 16) * (request.height // 16))
    try:
        scheduler.set_timesteps(
            request.steps, device=torch.device("cpu"), shift=request.timestep_shift,
            schedule_type=request.schedule_type, tokens=tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    sigmas = scheduler.sigmas.tolist()
    points = []
    for i, sigma in enumerate(sigmas[:-1]):
        scale = calculate_dynamic_cfg(sigma=sigma, sigma_max=sigmas[0], cfg_base=request.cfg_scale,
            cfg_schedule_type=request.cfg_schedule_type, cfg_schedule_min=request.cfg_schedule_min,
            cfg_schedule_max=request.cfg_schedule_max, cfg_schedule_power=request.cfg_schedule_power)
        guidance_off = request.cfg_guidance_interval_enabled and sigma > request.cfg_guidance_interval_sigma_max
        points.append({"sigma": sigma, "dt": sigmas[i+1]-sigma, "cfg": 1.0 if guidance_off else scale,
                       "limit_window": sigma >= request.cfg_initial_update_sigma_min, "guidance_off": guidance_off})
    return {"architecture": "anima", "sampler": "euler",
            "schedule_type": scheduler.effective_schedule_type,
            "effective_shift": round(float(scheduler.effective_shift), 4),
            "points": points,
            "note": "Nominal CFG only; branch-ratio adaptation and the update limit depend on predictions."}


@router.get("/schema/generation-defaults")
async def get_generation_defaults():
    """Return canonical defaults and per-architecture generation overlays."""
    return {
        "request_identity": GENERATION_TRANSPORT_DEFAULTS,
        "video_arch_overlays": VIDEO_GEN_ARCH_OVERLAYS,
        "outpaint_video_arch_overlays": OUTPAINT_VIDEO_ARCH_OVERLAYS,
        "inpaint_video_arch_overlays": INPAINT_VIDEO_ARCH_OVERLAYS,
        "audio_arch_overlays": AUDIO_GEN_ARCH_OVERLAYS,
        "aud2aud_arch_overlays": AUD2AUD_GEN_ARCH_OVERLAYS,
        "outpaint_audio_arch_overlays": OUTPAINT_AUDIO_ARCH_OVERLAYS,
        "image_arch_overlays": IMAGE_GEN_ARCH_OVERLAYS,
        "img2txt": IMG2TXT_DEFAULTS,
        "txt2img": TXT2IMG_DEFAULTS,
        "img2img": IMG2IMG_DEFAULTS,
        "inpaint": INPAINT_DEFAULTS,
        "outpaint": OUTPAINT_DEFAULTS,
        "upscale": UPSCALE_DEFAULTS,
        "txt2vid": TXT2VID_DEFAULTS,
        "img2vid": IMG2VID_DEFAULTS,
        "ref2vid": REF2VID_DEFAULTS,
        "outpaint_vid": OUTPAINT_VIDEO_DEFAULTS,
        "inpaint_vid": INPAINT_VIDEO_DEFAULTS,
        "txt2aud": TXT2AUD_DEFAULTS,
        "aud2aud": AUD2AUD_DEFAULTS,
        "outpaint_aud": OUTPAINT_AUDIO_DEFAULTS,
        "studio_render": STUDIO_RENDER_DEFAULTS,
        "lora_item": LORA_ITEM_DEFAULTS,
        "controlnet_item": CONTROLNET_ITEM_DEFAULTS,
        "controlnet_preprocessor": CONTROLNET_PREPROCESSOR_DEFAULTS,
        "controlnet_preprocessor_ui": CONTROLNET_PREPROCESSOR_UI_DEFAULTS,
        "reference_guide": REFERENCE_GUIDE_DEFAULTS,
        "style_transfer": STYLE_TRANSFER_UI_DEFAULTS,
        "param_bounds": PARAM_BOUNDS,
    }


@router.get("/schema/prompt-assist-defaults")
async def get_prompt_assist_defaults():
    return PROMPT_ASSIST_DEFAULTS


@router.get("/schema/qwen-image-21-prompt-upsample-defaults")
async def get_qwen_image_21_prompt_upsample_defaults():
    return QWEN_IMAGE_21_PROMPT_UPSAMPLE_DEFAULTS


@router.get("/schema/prompt-assist-music-defaults")
async def get_prompt_assist_music_defaults():
    return MUSIC_PROMPT_ASSIST_DEFAULTS


@router.get("/schema/prompt-assist-music-lyrics-defaults")
async def get_prompt_assist_music_lyrics_defaults():
    return MUSIC_LYRICS_ASSIST_DEFAULTS


@router.get("/schema/training-defaults")
async def get_training_defaults():
    return {
        **TRAINING_DEFAULTS,
        "_sample_defaults_by_arch": TRAINING_SAMPLE_DEFAULTS_BY_ARCH,
        "_guidance_loss_defaults_by_arch": TRAINING_GUIDANCE_LOSS_DEFAULTS_BY_ARCH,
        "_anima_full_fusion_defaults": ANIMA_FULL_FUSION_DEFAULTS,
    }


@router.get("/schema/tagger-training-defaults")
async def get_tagger_training_defaults():
    return TAGGER_TRAINING_DEFAULTS


@router.get("/schema/style-training-defaults")
async def get_style_training_defaults():
    return STYLE_TRAINING_DEFAULTS


@router.get("/schema/vae-training-defaults")
async def get_vae_training_defaults():
    return VAE_TRAINING_DEFAULTS


@router.get("/schema/lr-retarget-defaults")
async def get_lr_retarget_defaults():
    return {**LR_RETARGET_DEFAULTS, "n_points": LR_PREVIEW_DEFAULTS["n_points"]}


@router.get("/schema/lr-trigger-defaults")
async def get_lr_trigger_defaults():
    return dict(LR_TRIGGER_DEFAULTS)


@router.get("/schema/media-analysis-defaults")
async def get_media_analysis_defaults():
    return {"defaults": dict(MEDIA_ANALYSIS_DEFAULTS), "limits": dict(MEDIA_ANALYSIS_LIMITS)}


@router.get("/schema/timestep-defaults-by-arch")
async def get_timestep_defaults_by_arch():
    return TIMESTEP_SAMPLING_DEFAULTS_BY_ARCH


@router.get("/schema/bundle-vae-defaults-by-arch")
async def get_bundle_vae_defaults_by_arch():
    return BUNDLE_VAE_DEFAULTS_BY_ARCH


@router.get("/schema/arch-capabilities")
async def get_arch_capabilities():
    """Return the canonical generation and training capability matrices."""
    from api.arch_capabilities import (
        ARCH_DISPLAY_NAMES,
        ARCH_SUPPORTED_VALUES,
        ARCH_UNSUPPORTED,
        AUDIO_OUTPAINT_PLACEMENTS,
        AUD2AUD_MUSIC3_REPAINT_MODES,
        CFG_NULL_STAGE_BY_ARCH,
        FEATURE_LABELS,
        FEATURE_PARAMS,
        QUANTIZED_LINEAR_ARCHS,
        runtime_int8_archs,
        TEXT_OUTPUT_MODES,
        TRAINING_FEATURE_ADVISORY,
        TRAINING_FEATURE_LABELS,
        TRAINING_FEATURE_PARAMS,
        TRAINING_FEATURE_UNSUPPORTED,
        TRAINING_REQUIRED_VALUES,
        TRAINING_SAMPLE_NOTES,
        TRAINING_SAMPLE_CHOICES,
        TRAINING_SAMPLE_SUPPORTED_PARAMS,
        TRAINING_UNSUPPORTED,
        adapter_families_payload,
        chain_context_payload,
        video_constraints_payload,
    )

    return {
        "unsupported": ARCH_UNSUPPORTED,
        "text_output_modes": {key: list(value) for key, value in TEXT_OUTPUT_MODES.items()},
        "supported_values": ARCH_SUPPORTED_VALUES,
        "feature_params": FEATURE_PARAMS,
        "feature_labels": FEATURE_LABELS,
        "training_unsupported": TRAINING_UNSUPPORTED,
        "training_feature_unsupported": TRAINING_FEATURE_UNSUPPORTED,
        "training_feature_params": TRAINING_FEATURE_PARAMS,
        "training_feature_labels": TRAINING_FEATURE_LABELS,
        "training_required_values": TRAINING_REQUIRED_VALUES,
        "training_feature_advisory": TRAINING_FEATURE_ADVISORY,
        "training_sample_supported_params": TRAINING_SAMPLE_SUPPORTED_PARAMS,
        "training_sample_notes": TRAINING_SAMPLE_NOTES,
        "training_sample_choices": TRAINING_SAMPLE_CHOICES,
        "adapter_families": adapter_families_payload(),
        "arch_display_names": ARCH_DISPLAY_NAMES,
        "cfg_null_stage": CFG_NULL_STAGE_BY_ARCH,
        "cfg_uncond_drop_defaults": CFG_UNCOND_DROP_DEFAULTS_BY_ARCH,
        "video_constraints": video_constraints_payload(),
        "chain_context": chain_context_payload(),
        "runtime_int8_archs": list(runtime_int8_archs()),
        "quantized_linear_archs": list(QUANTIZED_LINEAR_ARCHS),
        "audio_outpaint_placements": {
            key: list(value) for key, value in AUDIO_OUTPAINT_PLACEMENTS.items()
        },
        "aud2aud_music3_repaint_modes": {
            key: list(value) for key, value in AUD2AUD_MUSIC3_REPAINT_MODES.items()
        },
    }


@router.get("/schema/ming-image-01-prompt-upsample-defaults")
def get_ming_image_01_prompt_upsample_defaults():
    return MING_IMAGE_01_PROMPT_UPSAMPLE_DEFAULTS


@router.get("/schema/moss-native-io-defaults")
async def get_moss_native_io_defaults():
    return MOSS_NATIVE_IO_DEFAULTS


@router.get("/schema/moss-materialization-defaults")
async def get_moss_materialization_defaults():
    from api.param_defaults import MOSS_MATERIALIZATION_DEFAULTS
    return MOSS_MATERIALIZATION_DEFAULTS


# Static portion of /schema/bootstrap is invariant for the process lifetime.
_BOOTSTRAP_STATIC_CACHE: Optional[Tuple[Dict[str, Any], str]] = None


async def _get_bootstrap_static() -> Tuple[Dict[str, Any], str]:
    global _BOOTSTRAP_STATIC_CACHE
    if _BOOTSTRAP_STATIC_CACHE is not None:
        return _BOOTSTRAP_STATIC_CACHE
    payload = {
        "generation_defaults": await get_generation_defaults(),
        "training_defaults": await get_training_defaults(),
        "tagger_training_defaults": await get_tagger_training_defaults(),
        "style_training_defaults": await get_style_training_defaults(),
        "vae_training_defaults": await get_vae_training_defaults(),
        "lr_retarget_defaults": await get_lr_retarget_defaults(),
        "lr_trigger_defaults": await get_lr_trigger_defaults(),
        "timestep_defaults_by_arch": await get_timestep_defaults_by_arch(),
        "bundle_vae_defaults_by_arch": await get_bundle_vae_defaults_by_arch(),
        "arch_capabilities": await get_arch_capabilities(),
        "media_analysis_defaults": await get_media_analysis_defaults(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()[:16]
    _BOOTSTRAP_STATIC_CACHE = (payload, digest)
    return _BOOTSTRAP_STATIC_CACHE


@router.get("/schema/bootstrap")
async def get_schema_bootstrap(
    request: Request,
    response: Response,
    db: Session = Depends(get_gallery_db),
):
    """Single-request bundle of all startup schema defaults plus user generation settings."""
    static_payload, static_hash = await _get_bootstrap_static()
    settings_record = db.query(UserSettings).first()
    if settings_record is None:
        gen_settings = {
            "inpaint_use_dedicated_model": False,
            "video_frame_slider_max": None,
            "slider_bounds": {},
        }
    else:
        gen_settings = {
            "inpaint_use_dedicated_model": (
                settings_record.inpaint_use_dedicated_model
                if settings_record.inpaint_use_dedicated_model is not None
                else False
            ),
            "video_frame_slider_max": settings_record.video_frame_slider_max,
            "slider_bounds": settings_record.slider_bounds or {},
        }
    settings_hash = hashlib.sha256(
        json.dumps(gen_settings, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    etag = f'"{static_hash}-{settings_hash}"'
    headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    response.headers["ETag"] = etag
    response.headers["Cache-Control"] = "private, no-cache"
    return {**static_payload, "generation_settings": gen_settings}
