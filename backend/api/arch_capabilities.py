"""Architecture-owned generation warnings and client feature gates.

Missing entries mean supported; value-specific exceptions live in
ARCH_SUPPORTED_VALUES. Generation routes and the schema endpoint share this table.
"""
from typing import Any, Dict, List, Optional, Tuple

from api.param_defaults import GENERATION_DEFAULTS, TRAINING_DEFAULTS, OUTPAINT_DEFAULTS
from core.training.concept_support import CONCEPT_ORDER_SUPPORT

# Text-result generation is a positive capability axis. It cannot live in
# ARCH_UNSUPPORTED, whose missing entries mean a parameter is honored.
TEXT_OUTPUT_MODES: Dict[str, Tuple[str, ...]] = {
    "sensenova": ("img2txt",),
    "sensenova_sdxl_chimera": ("img2txt",),
}
# API metadata shares the conversion catalog without importing model kernels.
from core.models.common.quantization_catalog import (
    ARCH_DISPLAY_NAMES, QUANTIZED_LINEAR_ARCHS, RUNTIME_INT8_ARCHS, arch_names, runtime_int8_archs,
)

# ---------------------------------------------------------------------------
# Feature -> the parameter keys that "arm" it. When any of these keys is set
# to a non-default value the feature is considered requested by the user.
# For enable-gated features only the enable flag is used as the trigger, so
# tweaking a sub-parameter without enabling the feature does not warn.
# ---------------------------------------------------------------------------
FEATURE_PARAMS: Dict[str, List[str]] = {
    "cfg_initial_update": ["cfg_initial_update_enabled"],
    "cfg_guidance_interval": ["cfg_guidance_interval_enabled"],
    "use_torch_compile": ["use_torch_compile"],
    "cfg_schedule": [
        "cfg_schedule_type", "cfg_schedule_min", "cfg_schedule_max", "cfg_schedule_power",
    ],
    "advanced_cfg": [
        "cfg_rescale_snr_alpha",
        "dynamic_threshold_percentile", "dynamic_threshold_mimic_scale",
    ],
    "spectrum": ["spectrum_enable"],
    "fbcache": ["fbcache_enable"],
    "nag": ["nag_enable"],
    "controlnets": ["controlnets"],
    # Reference style transfer: an is_style_transfer=True entry in the same
    # controlnets[] array (see ControlNetConfig in routes.py). NOT armed by
    # the generic per-key check above -- see check_arch_capabilities, which
    # special-cases this feature to use _is_style_transfer_set() instead.
    "style_transfer": ["controlnets"],
    "unet_quantization": ["unet_quantization"],
    "quantized_gemm": ["quantized_gemm_mode"],
    "text_encoder_quantization": ["text_encoder_quantization"],
    "cpu_text_encoding": ["cpu_text_encoding"],
    "attention_impl": ["attention_impl"],
    # Which attention BACKEND runs the kernel (native/flash/sage/tq). Every
    # image architecture honors it, and so does MiniMax-H3 (its vendored
    # transformer routes attention through the unified conduit); an architecture
    # that drives diffusers' own attention dispatch instead declares it below.
    "attention_type": ["attention_type"],
    "attention_method": [
        "attention_method",
        "h3_attention_temporal_radius",
        "h3_attention_spatial_radius",
        "h3_sol_attention_tau",
        "h3_sol_attention_threshold_type",
        "h3_sol_attention_dense_steps",
        "h3_sol_attention_dense_layers",
        "h3_sol_attention_kv_splits",
    ],
    "vae_drift_correction": ["vae_drift_correction"],
    "inpaint_fill": ["inpaint_fill_mode", "inpaint_fill_strength", "inpaint_blur_strength"],
    "inpaint_soft_edge": ["inpaint_soft_edge"],
    "initial_noise_lowfreq": ["initial_noise_lowfreq_strength"],
    "outpaint_reference": ["outpaint_reference_strength"],
    "outpaint_commit_front": ["outpaint_commit_strength","outpaint_commit_near","outpaint_commit_far","outpaint_commit_distance"],
    "outpaint_resampling": ["outpaint_resample_count","outpaint_jump_length"],
    "outpaint_continuity": ["outpaint_boundary_color_strength","outpaint_preview_unpinned_x0"],
    "outpaint_reconciliation": ["outpaint_seam_fix","outpaint_seam_membrane","outpaint_seam_membrane_band","outpaint_seam_tone_strength","outpaint_seam_tone_band","outpaint_seam_offset_prop","outpaint_paste_feather_px","outpaint_preserve_mode"],
    "boundary_relax": ["boundary_relax_strength"],
    "seam_structure": ["seam_structure_strength"],
    "regional_prompt": ["region_prompt", "region_negative_prompt", "region_prompt_strength", "region_prompt_method", "region_mask_feather"],
    "flatten_in_loop": ["flatten_in_loop"],
    "te_override": ["text_encoder_path"],
    "vae_override": ["vae_path"],
    # Guidance. Split from the image CFG schedule and advanced post-processing
    # because a guidance-DISTILLED architecture ignores the guidance scale
    # itself, not just its schedule.
    "cfg": ["guidance_scale", "cfg_scale"],
    "negative_prompt": ["negative_prompt"],
    # POST /generate/img2vid's optional SECOND keyframe (the last frame).
    # Meaningful only on an architecture that conditions on both ends of the
    # clip; the value carried in `params` is the uploaded filename.
    "last_frame_image": ["last_frame_image"],
    # POST /generate/img2vid's keyframe PLACEMENT fields: which frame the
    # uploaded image anchors, and any additional anchors with their own frames.
    # Separate from `last_frame_image` because they are a different claim -- one
    # says "there is a second anchor at the end", the other says "an anchor can
    # name any frame" -- and an architecture can honor the first without the
    # second. The frontend gates its keyframe timeline on this key.
    "keyframe_placement": ["input_image_frame_index", "keyframe_images",
                           "keyframe_frame_indices"],
    # POST /generate/img2vid's `input_audio`: an uploaded track the video is
    # generated AGAINST, pinned clean across the whole clip. A separate claim
    # again -- an architecture can place image keyframes without being able to
    # condition on audio at all -- and the frontend gates its audio lane on it.
    # The value carried in `params` is the uploaded filename.
    "audio_conditioning": ["input_audio"],
    # POST /generate/inpaint/video: regenerate one time range of a clip and
    # preserve the rest. A different claim again from `keyframe_placement` -- an
    # anchor is one conditioning frame outside the clip, this pins frames OF the
    # clip at their own positions -- and the frontend gates its video inpaint
    # surface on it.
    "temporal_inpaint": ["regenerate_start_frame", "regenerate_end_frame",
                         "inpaint_video_audio_mode"],
    # Generation-time LoRA on the video routes (txt2vid/img2vid/ref2vid/
    # outpaint/video/inpaint/video). Every image/audio architecture has its own
    # LoRA loader and is never listed here; this key exists for the video archs,
    # where only MiniMax-H3 has one.
    "lora": ["loras"],
    # Output-tail head fusion (AP3). MiniMax-H3 only -- see
    # `core.models.minimax_h3.adaln_chunking`'s "Head fusion" note.
    "fuse_output_proj": ["fuse_output_proj"],
    # Reference audio conditioning the autoregressive stage (voice/timbre/
    # instrument), i.e. an aud2aud "cover" request. The AUDIO_GEN_DEFAULTS
    # stub keys below predate any route that sends them (aud2aud instead
    # takes an uploaded reference clip, not a JSON path/flag), so this is
    # defensive/documentation only today -- same status as the ACE-Step
    # entries just below, which are unreachable because their routes reject
    # ACE-Step on the image endpoints outright.
    "audio_reference_conditioning": ["reference_audio_path", "reference_audio_enable", "is_cover"],
    # SenseNova and Chimera's flow-matching time-shift.
    "timestep_shift": ["timestep_shift"],
    # SenseNova U1.5's second CFG scale for reference-image editing. No other
    # architecture has an equivalent knob at the API layer.
    "img_cfg_scale": ["img_cfg_scale"],
    # SenseNova and Chimera's CFG-overshoot clamp.
    "cfg_norm": ["cfg_norm"],
    # SenseNova U1.5's per-phase weight-half CPU eviction. No other
    # architecture has an equivalent knob at the API layer.
    "sensenova_mot_phase_eviction": ["sensenova_mot_phase_eviction"],
    # SenseNova U1.5's per-layer prefix KV cache CPU streaming. No other
    # architecture has an equivalent knob at the API layer.
    "sensenova_kv_cache_streaming": ["sensenova_kv_cache_streaming"],
    "cross_attention_kv_cache": ["cross_attention_kv_cache", "cross_attention_kv_cache_max_mb"],
    "negative_attention_routing": ["negative_attention_routing"],
    "yue2_nar_kv_cache": ["yue2_nar_kv_cache"],
    "qwen_image_21_kv_cache": ["qwen_image_21_kv_cache"],
    "moss_image_options": ["moss_image_options"],
    "ming_image_01_partition": ["ming_image_01_partition"],
    "qwen_image_21_partition": ["qwen_image_21_partition"],
    # Per-block CPU offload swap count. Enable-gated (see the file-header
    # convention above): the image routes (txt2img/img2img/inpaint/outpaint)
    # carry a separate `enable_block_swap` flag and only consult
    # `blocks_to_swap` when it is set, so `enable_block_swap` is the trigger,
    # not the count itself.
    "block_swap": ["enable_block_swap"],
    "vae_tiling": ["vae_tiling"],
    # Block-swap SUB-OPTIONS: pinned-memory staging, H2D-only mode and the
    # ring-buffer slot count. A different axis from `block_swap` above -- an
    # architecture can support block swap itself while an arch-specific reason
    # fixes how it is staged, so these are armed independently.
    "block_swap_pinned_memory": ["use_pinned_memory"],
    "block_swap_h2d_only": ["block_swap_h2d_only"],
    "block_swap_ring_size": ["block_swap_ring_size"],
}

# Human-readable label used in the warning message for each feature.
FEATURE_LABELS: Dict[str, str] = {
    "cfg_initial_update": "Initial CFG update limit",
    "cfg_guidance_interval": "CFG guidance interval",
    "use_torch_compile": "use_torch_compile",
    "cfg_schedule": "CFG schedule (cfg_schedule_*)",
    "advanced_cfg": "advanced CFG (dynamic_threshold_*/cfg_rescale_snr_alpha)",
    "spectrum": "spectrum_* (Spectral Feature Forecasting)",
    "fbcache": "fbcache_* (First Block Cache)",
    "nag": "nag_* (Normalized Attention Guidance)",
    "controlnets": "controlnets",
    "style_transfer": "reference style transfer (controlnets[].is_style_transfer)",
    "unet_quantization": "unet_quantization",
    "quantized_gemm": "quantized_gemm_mode (quantized GEMM path)",
    "text_encoder_quantization": "text_encoder_quantization",
    "cpu_text_encoding": "cpu_text_encoding",
    "attention_impl": "attention_impl",
    "attention_type": "attention_type (attention backend)",
    "attention_method": "attention_method (semantic connectivity)",
    "vae_drift_correction": "vae_drift_correction (VAE DC-drift correction)",
    "inpaint_fill": "masked latent initialization (inpaint_fill_*)",
    "outpaint_reconciliation": "outpaint pixel reconciliation",
    "outpaint_continuity": "outpaint B1 and raw clean preview",
    "outpaint_resampling": "outpaint B2 RePaint",
    "outpaint_commit_front": "outpaint commitment front",
    "outpaint_reference": "outpaint B3 known-image reference",
    "boundary_relax": "boundary determinism relaxation",
    "initial_noise_lowfreq": "low-frequency starting-noise field (initial_noise_lowfreq_*)",
    "seam_structure": "seam structure continuity",
    "regional_prompt": "generated-region additional prompts (region_*)",
    "flatten_in_loop": "flatten_in_loop (in-loop hard background flatten)",
    "te_override": "text_encoder_path (text-encoder override)",
    "vae_override": "vae_path (VAE override)",
    "cfg": "guidance_scale/cfg_scale (classifier-free guidance)",
    "negative_prompt": "negative_prompt",
    "last_frame_image": "last_frame_image (last-frame keyframe)",
    "keyframe_placement": "input_image_frame_index/keyframe_images/keyframe_frame_indices (keyframe placement)",
    "audio_conditioning": "input_audio (audio-conditioned video)",
    "temporal_inpaint": "regenerate_start_frame/regenerate_end_frame (temporal inpaint)",
    "lora": "loras (LoRA)",
    "fuse_output_proj": "fuse_output_proj (output-tail head fusion)",
    "audio_reference_conditioning": "reference_audio_path/reference_audio_enable/is_cover (reference-audio conditioning)",
    "timestep_shift": "timestep_shift (Anima/SenseNova/Chimera flow-matching time-shift)",
    "img_cfg_scale": "img_cfg_scale (SenseNova U1.5 reference-image editing second CFG scale)",
    "cfg_norm": "cfg_norm (SenseNova/Chimera CFG-overshoot clamp)",
    "sensenova_mot_phase_eviction": "sensenova_mot_phase_eviction (SenseNova U1.5 per-phase weight-half CPU eviction)",
    "sensenova_kv_cache_streaming": "sensenova_kv_cache_streaming (SenseNova U1.5 per-layer prefix KV cache CPU streaming)",
    "cross_attention_kv_cache": "fixed cross-attention K/V cache (SD1.5/SDXL/Anima)",
    "negative_attention_routing": "negative_attention_routing (negative prompt as attention subtraction)",
    "yue2_nar_kv_cache": "YuE2 NAR fixed AR-prefix cache",
    "qwen_image_21_kv_cache": "qwen_image_21_kv_cache (Qwen-Image 2.1 condition KV cache)",
    "moss_image_options": "MOSS-Image native sampling",
    "ming_image_01_partition": "Ming-Image 0.1 partition generation",
    "qwen_image_21_partition": "Qwen-Image 2.1 partition generation",
    "block_swap": "enable_block_swap/blocks_to_swap (per-block CPU offload)",
    "vae_tiling": "vae_tiling (VAE decode tiling)",
    "block_swap_pinned_memory": "use_pinned_memory (block-swap pinned-memory staging)",
    "block_swap_h2d_only": "block_swap_h2d_only (block-swap H2D-only mode)",
    "block_swap_ring_size": "block_swap_ring_size (block-swap GPU weight-buffer ring size)",
}

# ---------------------------------------------------------------------------
# ARCH_UNSUPPORTED[arch][feature] = short factual reason the feature has no
# effect on that architecture.
# ---------------------------------------------------------------------------
_DIT_ARCHS = ["iris_3b", "moss_image", "zimage", "flux2", "ideogram4", "lens", "minit2i", "anima", "krea2", "qwen_image_21", "ming_image_01", "ltx2", "acestep",
              "minimax_h3", "minimax_music3", "sensenova", "yue2"]
# Both Spectrum and FBCache are wired for every image DiT arch through the
# same shared pattern (spectrum_params=params -> build_output_forecaster() /
# fbcache_active()+build_fbcache() inside each arch's *_pipeline_ops.py denoise
# loop): zimage, flux2, ideogram4, lens, minit2i, anima all genuinely consume
# spectrum_enable/fbcache_enable. ltx2 was wired in 444ebde5
# (_ltx2_build_spectrum / _ltx2_build_fbcache in
# core/pipeline_backends/ltx2.py). Only krea2, acestep and minimax_music3
# have no such codepath at all. MiniMax-H3 implements paired video/audio
# final-output forecasting and guarded whole-state FBCache.
_SPECTRUM_UNSUPPORTED = ["krea2", "qwen_image_21", "ming_image_01", "acestep", "minimax_music3", "sensenova"]
_FBCACHE_UNSUPPORTED = ["krea2", "qwen_image_21", "ming_image_01", "acestep", "minimax_music3", "sensenova"]

ARCH_UNSUPPORTED: Dict[str, Dict[str, str]] = {}

# ---------------------------------------------------------------------------
# TRAINING_UNSUPPORTED[arch][training_method] = the factual reason that method
# cannot be run for that architecture.
#
# A DIFFERENT axis from ARCH_UNSUPPORTED, which is about generation parameters
# that are accepted and ignored. An entry here is a REFUSAL: the trainer raises
# rather than warns, and the table exists so the UI can filter its method
# dropdown from the same source instead of discovering the refusal after a run
# has been queued. Served as `training_unsupported` by
# GET /schema/arch-capabilities.
# ---------------------------------------------------------------------------
TRAINING_UNSUPPORTED: Dict[str, Dict[str, str]] = {}


def _add_training_unsupported(arch: str, method: str, reason: str) -> None:
    TRAINING_UNSUPPORTED.setdefault(arch, {})[method] = reason


# The training methods `training_method` can name (the vae_decoder form is a
# separate config surface and is not filtered from these tables).
TRAINING_METHODS = ("lora", "relora", "full_finetune", "controlnet")

for _method in ("relora", "controlnet"):
    _add_training_unsupported("ming_image_01", _method,
        "Ming adapter training integration is pending")


# Every architecture with a training arch handler. Mirrors
# `core.training.arch.ARCH_REGISTRY`, which cannot be imported here (it pulls
# the whole trainer stack into the API process); `training_capability_test.py`
# asserts the two sets are equal, in the same style as that module's own
# `_EXPECTED_ARCH_KEYS`.
TRAINING_DECLARED_ARCHS = frozenset({
    "iris_3b", "sd15", "sdxl", "zimage", "anima", "lens", "ideogram4", "minit2i",
    "krea2", "qwen_image_21", "flux2", "ltx2", "minimax_h3", "acestep", "sensenova",
    "sensenova_sdxl_chimera", "yue2", "ming_image_01", "moss_image",
})

# ---------------------------------------------------------------------------
# TRAINING_FEATURE_UNSUPPORTED[arch][feature] = {"reason": ..., "methods": [...]}
#
# A THIRD axis, next to ARCH_UNSUPPORTED (generation parameters accepted and
# ignored) and TRAINING_UNSUPPORTED (whole training methods that are refused):
# a training-config FEATURE the trainer cannot run on that architecture. The
# declaration lives here, in the backend, because the fact it records is a
# property of the trainer -- whether an arch handler implements the mechanism at
# all -- and a copy of it in the UI is a copy that goes stale the next time an
# architecture is added. The training form reads this table and hides/disables
# the section instead of carrying `arch === "..."` checks.
#
# ABSENT MEANS SUPPORTED. An unknown or newly added architecture therefore keeps
# every control: an extra control that the backend then refuses is recoverable,
# a control that silently disappears is not.
#
# "methods" narrows the claim to those `training_method` values; omitted, the
# feature is unavailable for every method.
# ---------------------------------------------------------------------------
TRAINING_FEATURE_PARAMS: Dict[str, List[str]] = {
    "hf_checkpoint_upload": [key for key in TRAINING_DEFAULTS if key.startswith("hf_upload_")],
    "concept_batch_order": ["concept_batch_order"],
    "stochastic_depth": ["block_skip_rate", "block_skip_protect_start", "block_skip_protect_end"],
    "token_routing": ["tread_enable", "tread_drop_ratio", "tread_start_block", "tread_end_block"],
    "folded_blockskip": ["blockskip_enable", "blockskip_front", "blockskip_back"],
    "dit_blockskip": ["blockskip_enable"],
    "block_swap": ["blocks_to_swap", "use_pinned_memory", "block_swap_h2d_only",
                   "block_swap_ring_size"],
    "fused_optimizer_groups": ["num_optimizer_groups"],
    "reference_images": ["use_reference_images"],
    "text_encoder_training": ["train_text_encoder"],
    "training_samples": ["sample_every", "sample_prompts"],
    "vae": ["vae_dtype", "bundle_vae"],
    # Train into ANOTHER VAE's latent space: the swap resizes the backbone's
    # latent-facing layers, so it needs both a LatentIOSpec for the architecture
    # and an arch handler that applies it (VAE_SWAP_MIGRATION_DESIGN.md §8.1).
    "vae_swap": ["vae_swap_source"],
    # ONE feature, two keys, because they are one interlocked setting rather
    # than two: `sensenova_four_phase_eviction` is only ever legal on top of
    # `sensenova_mot_phase_eviction`, and only then to keep a TRAINED
    # understanding half evictable (train_runner._apply_sensenova_training_
    # contract). Splitting them into two features would let a client offer the
    # split on its own, which is refused before the model loads.
    # The shared-prefix pair rides the same feature: both are only legal on top
    # of sensenova_four_phase_eviction, which is only legal on top of the
    # eviction flag, so an arch without the mechanism must lose all four.
    "sensenova_mot_eviction": ["sensenova_mot_phase_eviction",
                               "sensenova_four_phase_eviction",
                               "sensenova_four_phase_shared_prefix",
                               "sensenova_four_phase_grad_reduction"],
    # Independent of sensenova_mot_eviction: the streamer replaces the
    # per-layer resident KV cache during a training-time SAMPLE only, never
    # during train_step, and does not touch MoT weight-half placement.
    "sensenova_sample_kv_streaming": ["sensenova_sample_kv_cache_streaming"],
    # A staging-mode sub-option of sensenova_mot_eviction, declared separately
    # so it does not disturb sensenova_four_phase_ui_exposure_test's exact-list
    # pin. Refused without the eviction flag, but not required by it -- unlike
    # the four-phase pair, "eviction, pinned" and "eviction, pageable" are both
    # legal independently.
    "sensenova_mot_pageable_staging": ["sensenova_mot_pageable_staging"],
    # A transfer-mode sub-option of sensenova_mot_eviction, declared separately
    # for the same reason as the staging-mode one above. Mutually exclusive with
    # it, but that is a per-run refusal, not a capability fact.
    "sensenova_mot_overlap_transfer": ["sensenova_mot_overlap_transfer"],
    # Widens a SenseNova full fine-tune's scope past the decoder Linears; no
    # relation to the eviction keys above.
    "sensenova_train_fm_modules": ["sensenova_train_fm_modules"],
    "sensenova_train_generation_norms": ["sensenova_train_generation_norms"],
    "latent_refiner": ["latent_refiner", "latent_refiner_profile",
                       "latent_refiner_width", "latent_refiner_resize_policy",
                       "latent_refiner_training_mode", "latent_refiner_lr_factor"],
    "sensenova_latent_refiner": [
        "sensenova_latent_refiner", "sensenova_refiner_width",
        "sensenova_refiner_depth", "sensenova_refiner_training_mode",
        "sensenova_refiner_lr_factor", "sensenova_refiner_detach_mode",
        "sensenova_refiner_detach_steps",
    ],
    # Aligned CFG null-condition training. The deprecated MiniT2I-only
    # `minit2i_label_drop_rate` is deliberately NOT an arming key: an
    # architecture without the mechanism has always accepted and ignored it,
    # and listing it here would newly hide a control on runs that carry it.
    "cfg_uncond_drop": ["cfg_uncond_drop_rate"],
    # Guidance-target loss (core/training/guidance_loss.py). Each arch wires the
    # no-gradient null-condition forward into its own training step.
    "guidance_loss": ["guidance_loss_weight", "guidance_loss_weight_schedule"],
    # Layer-wise LR decay. Its depth axis is ArchHandler.depth_blocks, which
    # only exists where the blocks have a forward order to be deep in.
    "lr_layer_decay": ["lr_layer_decay"],
    # REPA. Armed by repa_enable; the rest configure the encoder, the tap and
    # the loss and are inert without it. Offered where the arch handler answers
    # ArchHandler.repa_tap (core/training/repa.py refuses everywhere else).
    "repa": ["repa_enable", "repa_encoder_source", "repa_tagger_model_dir",
             "repa_siglip2_repo", "repa_align_depth", "repa_weight",
             "repa_proj_lr_factor", "repa_encoder_resolution", "repa_profile_steps"],
}

TRAINING_FEATURE_LABELS: Dict[str, str] = {
    "hf_checkpoint_upload": "Asynchronous Hugging Face checkpoints",
    "dit_blockskip": "DiT-BlockSkip",
    "concept_batch_order": "Concept batch order and sample exposure multiplier",
    "stochastic_depth": "training-only patch-trunk stochastic depth",
    "token_routing": "TREAD image-token routing",
    "folded_blockskip": "Folded BlockSkip",
    "block_swap": "Block Swap (per-block CPU offload during training)",
    "fused_optimizer_groups": "Fused Optimizer Groups",
    "reference_images": "reference image conditioning",
    "text_encoder_training": "text encoder training",
    "training_samples": "sample generation during training",
    "vae": "VAE settings",
    "vae_swap": "VAE swap (training into another VAE's latent space)",
    "sensenova_mot_eviction": "SenseNova MoT phase eviction (with the four-phase backward split)",
    "sensenova_sample_kv_streaming": "SenseNova training-time sample KV cache streaming",
    "sensenova_mot_pageable_staging": "SenseNova MoT phase eviction pageable host staging",
    "sensenova_mot_overlap_transfer": "SenseNova MoT phase eviction overlapped half swap",
    "sensenova_train_fm_modules": "SenseNova flow-matching module training (fm_modules)",
    "sensenova_train_generation_norms": "SenseNova generation RMSNorm training",
    "latent_refiner": "Target-grid local latent refiner",
    "sensenova_latent_refiner": "SenseNova latent-grid refiner",
    "cfg_uncond_drop": "aligned CFG unconditional (null-condition) training",
    "guidance_loss": "guidance-target loss (train toward a CFG-extrapolated target)",
    "lr_layer_decay": "layer-wise learning-rate decay",
    "repa": "REPA (representation alignment with a frozen vision encoder)",
}

TRAINING_FEATURE_UNSUPPORTED: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _add_training_feature_unsupported(arch: str, feature: str, reason: str,
                                      methods: Optional[List[str]] = None) -> None:
    entry: Dict[str, Any] = {"reason": reason}
    if methods:
        entry["methods"] = list(methods)
    TRAINING_FEATURE_UNSUPPORTED.setdefault(arch, {})[feature] = entry


for _fold_arch in TRAINING_DECLARED_ARCHS - {"anima", "ltx2", "iris_3b", "moss_image"}:
    _add_training_feature_unsupported(_fold_arch, "folded_blockskip",
        "This architecture does not consume folded BlockSkip settings")


for _fold_arch in {"anima", "ltx2", "iris_3b"}:
    _add_training_feature_unsupported(_fold_arch, "folded_blockskip",
        "Folded BlockSkip supports LoRA and full fine-tune only",
        methods=["relora"] if _fold_arch=="iris_3b" else ["relora", "controlnet"])


_add_training_feature_unsupported("iris_3b", "vae", "Iris trains native RGB pixels without a VAE")
_add_training_feature_unsupported("iris_3b", "vae_swap", "Iris pixel/codec migration is not implemented")

for _feature, _wired in (("token_routing", {"anima","ltx2","moss_image","iris_3b"}),
                         ("stochastic_depth", {"anima","moss_image","iris_3b"}),
                         ("dit_blockskip", {"anima","ltx2","moss_image","iris_3b"})):
    for _arch in TRAINING_DECLARED_ARCHS - _wired:
        _add_training_feature_unsupported(_arch,_feature,"This architecture has no training block-loop consumer for this feature")
for _arch in ('anima','ltx2'):
    _add_training_feature_unsupported(_arch,'dit_blockskip','DiT-BlockSkip ReLoRA is supported only for MOSS',methods=['relora'])


assert set(CONCEPT_ORDER_SUPPORT) == set(TRAINING_DECLARED_ARCHS), (
    "Every declared training architecture needs a concept-order contract"
)
for _concept_arch, _concept_support in CONCEPT_ORDER_SUPPORT.items():
    if not _concept_support.supported:
        _add_training_feature_unsupported(_concept_arch, "concept_batch_order", _concept_support.reason)


# Optional controls within the training-sample section are allowlisted here.
# Common prompt/size/steps/CFG/seed fields are not capability-gated. Config
# values remain accepted and serialized for compatibility when their controls
# are not offered for the selected architecture.
TRAINING_SAMPLE_SUPPORTED_PARAMS: Dict[str, List[str]] = {
    arch: [] for arch in TRAINING_DECLARED_ARCHS
}
from core.models.moss_image.sampling import SAMPLERS as MOSS_SAMPLERS,SCHEDULES as MOSS_SCHEDULES
TRAINING_SAMPLE_CHOICES={"moss_image":{"sample_sampler":list(MOSS_SAMPLERS),"sample_schedule_type":list(dict.fromkeys((TRAINING_DEFAULTS["sample_schedule_type"],*MOSS_SCHEDULES)))}}
TRAINING_SAMPLE_SUPPORTED_PARAMS["moss_image"]=["sample_sampler","sample_schedule_type",
    "sample_cfg_schedule_type","sample_cfg_schedule_min","sample_cfg_schedule_max",
    "sample_cfg_schedule_power","sample_cfg_rescale_snr_alpha",
    "sample_dynamic_threshold_percentile","sample_dynamic_threshold_mimic_scale",
    "sample_nag_enable","sample_nag_scale","sample_nag_tau","sample_nag_alpha","sample_nag_sigma_end","sample_nag_negative_prompt"]
for _arch in ("sd15", "sdxl"):
    TRAINING_SAMPLE_SUPPORTED_PARAMS[_arch] = [
        "sample_sampler", "sample_schedule_type",
        "sample_cfg_schedule_type", "sample_cfg_schedule_min", "sample_cfg_schedule_max",
        "sample_cfg_schedule_power", "sample_cfg_rescale_snr_alpha",
        "sample_dynamic_threshold_percentile", "sample_dynamic_threshold_mimic_scale",
        "sample_nag_enable", "sample_nag_scale", "sample_nag_tau", "sample_nag_alpha",
        "sample_nag_sigma_end", "sample_nag_negative_prompt",
    ]
for _arch in ("zimage", "flux2", "anima", "lens", "minit2i", "krea2"):
    TRAINING_SAMPLE_SUPPORTED_PARAMS[_arch] = [
        "sample_cfg_schedule_type", "sample_cfg_schedule_min",
        "sample_cfg_schedule_max", "sample_cfg_schedule_power",
    ]
TRAINING_SAMPLE_SUPPORTED_PARAMS["anima"].extend([
    "anima_sample_timestep_shift", "sample_cfg_initial_update_enabled",
    "sample_cfg_initial_update_max_rms", "sample_cfg_initial_update_sigma_min",
    "sample_cfg_guidance_interval_enabled", "sample_cfg_guidance_interval_sigma_max",
    "sample_cfg_rescale_snr_alpha", "sample_dynamic_threshold_percentile",
    "sample_dynamic_threshold_mimic_scale",
])
TRAINING_SAMPLE_SUPPORTED_PARAMS["iris_3b"] = [
    "sample_sampler", "sample_schedule_type", "sample_cfg_schedule_type", "sample_cfg_schedule_min",
    "sample_cfg_schedule_max", "sample_cfg_schedule_power", "sample_cfg_rescale_snr_alpha",
    "sample_dynamic_threshold_percentile", "sample_dynamic_threshold_mimic_scale",
    "sample_nag_enable", "sample_nag_scale", "sample_nag_tau", "sample_nag_alpha",
    "sample_nag_sigma_end", "sample_nag_negative_prompt",
]
TRAINING_SAMPLE_SUPPORTED_PARAMS["sensenova"] = [
    "sample_cfg_schedule_type",
    "sample_cfg_schedule_min",
    "sample_cfg_schedule_max",
    "sample_cfg_schedule_power",
    "sensenova_sample_timestep_shift",
    "sensenova_sample_img_cfg_scale",
    "sensenova_sample_cfg_norm",
]
TRAINING_SAMPLE_SUPPORTED_PARAMS["ideogram4"] = [
    "sample_cfg_schedule_type", "sample_cfg_schedule_min", "sample_cfg_schedule_max",
    "sample_cfg_schedule_power", "sample_cfg_rescale_snr_alpha",
    "sample_dynamic_threshold_percentile", "sample_dynamic_threshold_mimic_scale",
]
TRAINING_SAMPLE_SUPPORTED_PARAMS["sensenova_sdxl_chimera"] = [
    "sample_cfg_schedule_type",
    "sample_cfg_schedule_min",
    "sample_cfg_schedule_max",
    "sample_cfg_schedule_power",
    "sensenova_sample_timestep_shift",
    "sensenova_sample_cfg_norm",
]

# The same allowlist, keyed the way the YAML `process.sample` section and the
# sample PNG's metadata spell each control, which is the same spelling in both.
# A key ABSENT from this map is not gated at all (prompt, steps, seed, size…):
# every architecture's sample path reads those.
#
# This is what stops a control from being written where it is not read. The
# section is generated from it (training_config._build_sample_section) and the
# PNG metadata is filtered by it (BaseTrainer._save_sample_with_metadata) —
# an inert `sampler`/`schedule_type` in a SenseNova sample's metadata is not a
# harmless leftover, it is a false statement about how that image was made.
TRAINING_SAMPLE_KEY_PARAM: Dict[str, str] = {
    "sampler": "sample_sampler",
    "schedule_type": "sample_schedule_type",
    "cfg_schedule_type": "sample_cfg_schedule_type",
    "cfg_schedule_min": "sample_cfg_schedule_min",
    "cfg_schedule_max": "sample_cfg_schedule_max",
    "cfg_schedule_power": "sample_cfg_schedule_power",
    "cfg_initial_update_enabled": "sample_cfg_initial_update_enabled",
    "cfg_initial_update_max_rms": "sample_cfg_initial_update_max_rms",
    "cfg_initial_update_sigma_min": "sample_cfg_initial_update_sigma_min",
    "cfg_guidance_interval_enabled": "sample_cfg_guidance_interval_enabled",
    "cfg_guidance_interval_sigma_max": "sample_cfg_guidance_interval_sigma_max",
    "cfg_rescale_snr_alpha": "sample_cfg_rescale_snr_alpha",
    "dynamic_threshold_percentile": "sample_dynamic_threshold_percentile",
    "dynamic_threshold_mimic_scale": "sample_dynamic_threshold_mimic_scale",
    "nag_enable": "sample_nag_enable",
    "nag_scale": "sample_nag_scale",
    "nag_tau": "sample_nag_tau",
    "nag_alpha": "sample_nag_alpha",
    "nag_sigma_end": "sample_nag_sigma_end",
    "nag_negative_prompt": "sample_nag_negative_prompt",
    "anima_timestep_shift": "anima_sample_timestep_shift",
    "sensenova_timestep_shift": "sensenova_sample_timestep_shift",
    "sensenova_img_cfg_scale": "sensenova_sample_img_cfg_scale",
    "sensenova_cfg_norm": "sensenova_sample_cfg_norm",
}


def training_sample_key_supported(arch: Optional[str], key: str) -> bool:
    """Does ``arch``'s sample path read the control spelled ``key``?

    An UNDECLARED architecture answers True for everything. ``_detect_arch``
    returns "unknown" for a model it cannot identify, and stripping an
    unidentified model's controls would be a silent downgrade — absence from
    the table means "not described here", never "supports nothing".
    """
    param = TRAINING_SAMPLE_KEY_PARAM.get(key)
    if param is None:
        return True
    if arch not in TRAINING_SAMPLE_SUPPORTED_PARAMS:
        return True
    return param in TRAINING_SAMPLE_SUPPORTED_PARAMS[arch]

# Supported sample paths whose output contract is narrower than the image
# preview section suggests.
TRAINING_SAMPLE_NOTES: Dict[str, str] = {
    "moss_image": "All twelve shared samplers with explicit native-flow semantics; uniform/Karras/exponential grids (preview sgm_uniform aliases native uniform), CFG and negative-branch block skipping, native-sigma CFG curves and per-image SNR adaptation; final-velocity quantile clipping after CFG/SLG. Heun correctors use their actual sigma. NAG pairs independently refined positive/negative text with true per-branch rotary positions and guides joint image-attention outputs; sigma cutoff uses noise/signal sigma: cutoff3 maps to native0.75, zero keeps all stages active. CFG null remains unguided; positive SLG uses the same NAG. Control training previews consume paired condition images; LoRA/Full previews honor native U-Net gates. Equipped residual and parent-token U-Net Control require matching saved topology. All twelve shared sampler IDs have explicit native-flow semantics, including Euler-equivalent DDIM eta0, fixed-small DDPM and native PRK4/variable-PLMS PNDM. Training previews do not yet consume native reference-image tokens; standalone MOSS generation supports experimental native Qwen reference conditioning with a verified local processor. Generation Reference Guide uses active-codec post-step latent blending with independent guide seeds, inclusive local windows, protected pins and history/cache invalidation. Preview stochastic noise uses an independent generator derived from the sample seed. Preview restores residency, training modes and RNG. Native VAE executes in FP32.",
    "ideogram4": "Native resolution-aware logit-normal Euler sampling with separate conditional/unconditional DiTs. Negative prompts, NAG and reference/condition images are refused. Supports plain and weight-only FP8/NF4 components, including mixed-dtype LoRA. Small native GPU tests cover VAE swap, U-net and mutable block swap; official full-weight quality and throughput acceptance remain pending.",
    "ltx2": (
        "LTX-2.3 generates a fixed 9-frame validation clip, saves only its "
        "first frame as PNG, and discards the jointly generated audio."
    ),
}

# ---------------------------------------------------------------------------
# TRAINING_REQUIRED_VALUES[arch][param] = {"value": ..., "reason": ...,
#                                          "methods"?: [...], "unless"?: {...}}
#
# A FOURTH axis. The three above say what is missing; this one says what a
# parameter must BE. An architecture can implement a training method under a
# contract that fixes some of the config rather than widening it -- SenseNova
# full fine-tuning applies each update from that parameter's own
# post-accumulate-grad hook, which decides the optimizer, the batch size and the
# accumulation count outright.
#
# Enforced two ways, and BOTH belong here: `train_runner` REFUSES most of these
# before the model loads, but it OVERWRITES the two encoding modes instead. A
# client cannot tell the difference by looking at the parameter, and the failure
# an undeclared overwrite produces -- a control the user set that the run
# silently ignores -- is the one this axis exists to prevent. Each entry's
# `reason` says which of the two it is.
#
# ABSENT MEANS UNCONSTRAINED, same direction as the tables above. `methods`
# narrows the claim; omitted, it applies to every training method.
#
# `unless` makes a requirement CONDITIONAL on the rest of the config: the entry
# holds unless every parameter it names already equals the value it names. A
# client that knows the run's config resolves it; one that does not must not
# present the entry as an unconditional pin.
#
# This table does not restate `TRAINING_FEATURE_UNSUPPORTED`: a parameter whose
# whole mechanism is missing (blocks_to_swap on SenseNova) belongs there, and an
# entry here would be a second copy of it.
# ---------------------------------------------------------------------------
TRAINING_REQUIRED_VALUES: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _add_training_required_value(arch: str, param: str, value: Any, reason: str,
                                 methods: Optional[List[str]] = None,
                                 values: Optional[List[Any]] = None,
                                 unless: Optional[Dict[str, Any]] = None) -> None:
    """``value`` is what a client pins the control to; ``values``, when given, is
    the full admitted set and ``value`` is its default member. A client offers
    exactly ``values`` and leaves a current member alone -- pinning a run that
    already selected another admitted value would be a silent override of its own.

    ``unless`` is the config that LIFTS the requirement (all pairs must hold).
    """
    entry: Dict[str, Any] = {"value": value, "reason": reason}
    if values:
        entry["values"] = list(values)
    if methods:
        entry["methods"] = list(methods)
    if unless:
        entry["unless"] = dict(unless)
    TRAINING_REQUIRED_VALUES.setdefault(arch, {})[param] = entry

for _param,_value in (('weight_dtype','fp32'),('training_dtype','fp32'),('lora_dtype','fp32'),('mixed_precision',False)):
    _add_training_required_value('moss_image',_param,_value,
        'MOSS ReLoRA requires FP32 weights/computation/factors and no mixed precision; owned ConvRot targets need explicit materialization',methods=['relora'])

for _arch in TRAINING_DECLARED_ARCHS:
    _add_training_required_value(_arch,'moss_optimizer_warmstart_path',TRAINING_DEFAULTS['moss_optimizer_warmstart_path'],
        'Named plain-codec optimizer warmstart is available only for MOSS Full training',
        methods=['lora','relora','controlnet'] if _arch=='moss_image' else list(TRAINING_METHODS))

_add_training_required_value('moss_image','controlnet_type','lllite',
    'MOSS uses its native image-token Control module',methods=['controlnet'])
_add_training_required_value('moss_image','bucket_strategy',TRAINING_DEFAULTS['bucket_strategy'],
    'MOSS Control uses resize, aligned epoch crops, or ordinary center/random crop; offline resize/center fits also support versioned disk latents, while random-crop geometry follows live latent windows',
    methods=['controlnet'],values=['resize','crop','random_crop'])
_add_training_required_value('moss_image','conditioning_mode',TRAINING_DEFAULTS['conditioning_mode'],
    'MOSS Control accepts paired RGB or native crop-mask outpaint conditioning',methods=['controlnet'],
    values=['preprocessor','outpaint'])
_add_training_required_value('moss_image','latent_encoding_mode',TRAINING_DEFAULTS['latent_encoding_mode'],
    'MOSS Control disk latents support offline resize/center crops with reproducible transform-specific caches; online, epoch and random crops require on-the-fly latents',
    methods=['controlnet'],values=['swap_onthefly','onthefly_gpu','pre_encoded_cache'])

# ---------------------------------------------------------------------------
# TRAINING_FEATURE_ADVISORY[arch][feature] = {"level": ..., "reason": ...,
#                                             "methods"?: [...]}
#
# A FIFTH axis, and the only one that constrains nothing: the feature IS
# implemented and IS accepted, and the entry says what switching it on costs.
# The control stays VISIBLE and ENABLED and the client shows `reason` beside it;
# `level` (`high_memory` / `experimental`) is advice, never a gate. A pair
# declared here must not also be declared unsupported -- asserted below, because
# holding both is what this axis replaced (SENSENOVA_TRAINING_DESIGN.md 13.4
# U-2-2 item 7).
#
# INVARIANT: every figure in a `reason` is traceable to a measurement with its
# conditions, and every ratio names its denominator (the entry below quoted
# "94.5% of a 48 GB card" for what is 94.5% of the probe's gate and 68% of the
# card; `sensenova_capability_advisory_test.py` holds the arithmetic).
# ---------------------------------------------------------------------------
TRAINING_ADVISORY_LEVELS = ("experimental", "high_memory")

TRAINING_FEATURE_ADVISORY: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _add_training_feature_advisory(arch: str, feature: str, level: str,
                                   reason: str,
                                   methods: Optional[List[str]] = None) -> None:
    entry: Dict[str, Any] = {"level": level, "reason": reason}
    if methods:
        entry["methods"] = list(methods)
    TRAINING_FEATURE_ADVISORY.setdefault(arch, {})[feature] = entry


_add_training_feature_advisory("sensenova", "concept_batch_order", "experimental",
    "Ordinary image-generation training only. Explicit task_views are incompatible with "
    "occurrence captions and focus ordering. CPU prefix routing is verified; real-model GPU "
    "acceptance remains pending. Existing dataset-selection resume restrictions still apply.")

# ---------------------------------------------------------------------------
# ARCH_SUPPORTED_VALUES[arch][feature] = the VALUES of the feature's arming
# parameter that the architecture DOES honor, even though the feature is listed
# unsupported above.
#
# Needed because a feature is not always all-or-nothing per architecture:
# `unet_quantization` on Krea 2 ignores the FP8 values (its FP8 story is
# checkpoint-format-driven) but applies `"int8"`, which converts an unquantized
# transformer in place. Recording that as a value exemption keeps the
# unsupported reason accurate for the values it really does ignore, instead of
# either warning wrongly on `int8` or going silent on the FP8 values.
#
# Only meaningful for single-value (string) parameters.
# ---------------------------------------------------------------------------
ARCH_SUPPORTED_VALUES: Dict[str, Dict[str, List[str]]] = {}


def _add(arch: str, feature: str, reason: str) -> None:
    ARCH_UNSUPPORTED.setdefault(arch, {})[feature] = reason


def _add_supported_values(arch: str, feature: str, values: List[str]) -> None:
    ARCH_SUPPORTED_VALUES.setdefault(arch, {})[feature] = list(values)


_add_training_feature_advisory("iris_3b", "text_encoder_training", "high_memory",
    "Full and native Control train and bundle the dense Qwen3-VL language decoder; LoRA/ReLoRA train its attention/MLP adapters. ReLoRA also saves a companion merged base and uses dense FP32 EMA when enabled. Control keeps the RGB transformer frozen. Trainable encoding uses onthefly_gpu; retain matching tokenizer/config assets. Optimizer/EMA continuation adds memory and disk cost; official 4B GPU acceptance is pending.",
    methods=["full_finetune", "lora", "relora", "controlnet"])

# Internal Iris native paths are exposed incrementally after their runtime gates.
for _feature in ("vae_override", "vae_tiling"):
    _add("iris_3b", _feature, "Iris-3B integration of this control is pending")

_add_supported_values("iris_3b", "attention_type", ["normal", "native", "sdpa", "none", "flash", "sage", "tq"])
_add_supported_values("iris_3b", "attention_impl", ["conduit"])
from core.models.iris_3b.generation_quantization import RUNTIME_FORMATS as _IRIS_RUNTIME_FORMATS, TEXT_RUNTIME_FORMATS as _IRIS_TEXT_RUNTIME_FORMATS
_add("iris_3b", "unet_quantization", "Iris applies int8, fp8_e4m3fn and fp8_e5m2 once per model load; other runtime formats are unsupported")
_add_supported_values("iris_3b", "unet_quantization", list(_IRIS_RUNTIME_FORMATS))
_add("iris_3b", "text_encoder_quantization", "Iris Qwen3-VL decoder supports FP8 E4M3/E5M2 weight-only conversion once per load; reload original weights to change precision")
_add_supported_values("iris_3b", "text_encoder_quantization", list(_IRIS_TEXT_RUNTIME_FORMATS))

# MOSS compiles block math; other DiTs do not consult the generation flag.
for _a in [a for a in _DIT_ARCHS if a not in {"moss_image", "iris_3b"}]:
    _add(_a, "use_torch_compile",
         "generation torch.compile is not wired for this architecture")

# Dynamic thresholding and CFG rescale remain U-Net-only. CFG scheduling is a
# separate capability because classic cond/uncond guidance is also used by
# several flow samplers.
for _a in ["zimage", "flux2", "minit2i"]:
    _add(_a, "advanced_cfg",
         "dynamic thresholding and CFG-rescale run only in the U-Net sampling loop, not in this DiT sampler")

# Spectrum forecasting: implemented for the U-Net and every image/video DiT
# except krea2 and acestep (see _SPECTRUM_UNSUPPORTED above).
for _a in _SPECTRUM_UNSUPPORTED:
    _add(_a, "spectrum",
         "Spectral Feature Forecasting is not implemented for this architecture's sampler")

# First Block Cache remains unavailable on krea2/acestep.
for _a in _FBCACHE_UNSUPPORTED:
    _add(_a, "fbcache",
         "First Block Cache is not implemented for this architecture's sampler")

# NAG, ControlNet: not supported by Krea 2.
_add("krea2", "nag", "Normalized Attention Guidance is not implemented for Krea 2")
_add("krea2", "controlnets", "ControlNet is not supported for Krea 2")
_add("qwen_image_21", "nag", "Normalized Attention Guidance is not implemented for Qwen-Image 2.1")
_add("qwen_image_21", "controlnets", "ControlNet is not supported for Qwen-Image 2.1")
_add("qwen_image_21", "attention_type", "Qwen-Image 2.1 selects its exact block-causal attention processor internally")
_add("qwen_image_21", "attention_impl", "Qwen-Image 2.1 selects its exact block-causal attention processor internally")
for _feature, _reason in {
    "use_torch_compile": "the Qwen-Image 2.1 pipeline has no compile lifecycle integration",
    "cfg_schedule": "Qwen-Image 2.1 currently applies a constant true-CFG scale",
    "advanced_cfg": "dynamic thresholding and CFG rescale are not wired into the Qwen-Image 2.1 flow loop",
    "unet_quantization": "Qwen-Image 2.1 quantization is selected by the prepared Original or INT8 ConvRot artifact",
    "quantized_gemm": "Qwen-Image 2.1 ConvRot checkpoints use their fixed comfy-kitchen execution path",
    "text_encoder_quantization": "Qwen-Image 2.1 text-encoder precision is selected by the prepared artifact",
    "cpu_text_encoding": "Qwen-Image 2.1 component offload owns text-encoder placement",
    "vae_drift_correction": "VAE drift correction is not wired into the Qwen-Image 2.1 native-edit path",
    "flatten_in_loop": "in-loop flattening is not wired into the Qwen-Image 2.1 flow loop",
    "te_override": "Qwen-Image 2.1 requires the processor and Qwen3-VL component paired by its manifest",
    "vae_override": "Qwen-Image 2.1 requires its 64-channel RGBA VAE",
    "block_swap": "generation block swap is not implemented; component CPU offload is used instead",
    "vae_tiling": "Qwen-Image 2.1 VAE tiling is not exposed by the generation backend",
    "block_swap_pinned_memory": "generation block swap is not implemented for Qwen-Image 2.1",
    "block_swap_h2d_only": "generation block swap is not implemented for Qwen-Image 2.1",
    "block_swap_ring_size": "generation block swap is not implemented for Qwen-Image 2.1",
}.items():
    _add("qwen_image_21", _feature, _reason)

for _feature, _reason in {
    "negative_prompt": "Ming native guidance uses zero conditioning rather than a negative prompt",
    "nag": "NAG is not implemented by the native Ming flow sampler",
    "controlnets": "Ming has no compatible ControlNet module",
    "cfg_schedule": "Ming native generation applies constant native CFG",
    "advanced_cfg": "dynamic thresholding and CFG rescale are not wired into the native Ming loop",
    "attention_impl": "Ming DiT uses the common conduit; the legacy implementation is unavailable",
    "unet_quantization": "Ming supports runtime INT8 attention/FFN conversion; other runtime quantization formats are pending",
    "text_encoder_quantization": "Ming MLLM/connector/projection precision is selected by the prepared artifact; runtime re-quantization is not enabled",
    "vae_drift_correction": "VAE drift correction is not wired into native Ming editing",
    "flatten_in_loop": "in-loop flattening is not wired into the native Ming loop",
    "block_swap": "Ming currently uses sequential whole-component CPU offload",
    "block_swap_pinned_memory": "Ming generation block-swap staging is awaiting integration",
    "block_swap_h2d_only": "Ming generation block-swap staging is awaiting integration",
    "block_swap_ring_size": "Ming generation block-swap staging is awaiting integration",
    "te_override": "Ming requires its manifest-paired MLLM, connector, projections and processor",
    "vae_override": "Ming requires its native 16-latent-channel RGBA VAE",
}.items():
    _add("ming_image_01", _feature, _reason)

_add_supported_values("ming_image_01", "unet_quantization", ["int8"])

# LTX-2.3 is a video model with its own flow-matching sampler; the image-oriented
# guidance/conditioning features do not apply.
_add("ltx2", "advanced_cfg",
     "dynamic thresholding and CFG-rescale run only in the U-Net sampling loop, not in the LTX-2.3 video sampler")
_add("ltx2", "cfg_schedule",
     "the image CFG schedule control is not wired into the LTX-2.3 video pipeline")
_add("ltx2", "nag", "Normalized Attention Guidance is not implemented for the LTX-2.3 video model")
_add("ltx2", "controlnets", "ControlNet is not supported for the LTX-2.3 video model")
# The img2vid endpoint's optional SECOND keyframe. LTX-2.3's image-to-video
# pipeline pins the uploaded image as frame 0 and takes no last-frame condition,
# so a last frame sent here is accepted and dropped rather than refused (the
# endpoint serves two architectures and only one of them reads the field).
_add("ltx2", "last_frame_image",
     "LTX-2.3's image-to-video pipeline conditions on the first frame only, so a last-frame keyframe has nothing to attach to")
# Keyframe PLACEMENT on the same endpoint. LTX-2.3's img2vid pipeline pins the
# uploaded image as frame 0 and takes no frame index for it, so a placement is
# accepted and dropped rather than refused -- one endpoint, two architectures.
# (Its `LTX2VideoCondition.index` DOES address a latent frame, which is what
# /generate/outpaint/video's "free" placement uses; the img2vid pipeline simply
# does not expose it.)
_add("ltx2", "keyframe_placement",
     "LTX-2.3's image-to-video pipeline pins the uploaded image as frame 0 and takes no per-keyframe frame index, so a keyframe placement has nothing to apply to")
# Audio CONDITIONING on the same endpoint. LTX-2.3 generates a soundtrack
# jointly with the video, but its pipeline exposes no way to supply one: there
# is no audio conditioning input to pin an uploaded track to.
# Temporal inpaint (POST /generate/inpaint/video). Not a limitation discovered
# at the route: it is a permutation of MiniMax-H3's packed video rows, and
# LTX-2.3's conditions carry whole clips at latent indices rather than pinning
# frames of the target itself, so there is nothing here to implement it with.
_add("ltx2", "temporal_inpaint",
     "temporal inpaint is not implemented for LTX-2.3: it pins the kept frames' own latents inside one packed sequence, which is a MiniMax-H3 mechanism")
_add("ltx2", "audio_conditioning",
     "LTX-2.3 generates its soundtrack jointly with the video and its image-to-video pipeline takes no audio conditioning input, so an uploaded track has nothing to attach to")
# The video routes carry `attention_type` because MiniMax-H3 honors it; LTX-2.3
# runs the diffusers transformer's own attention dispatch and never consults it.
_add("ltx2", "attention_type",
     "LTX-2.3 runs diffusers' own attention dispatch rather than SushiUI's attention conduit, so the attention backend is not selectable per generation for this architecture")
_add("ltx2", "attention_method",
     "H3 sparse attention uses MiniMax-H3 packed modality and position metadata that LTX-2.3 does not expose")
_add("ltx2", "fuse_output_proj",
     "output-tail head fusion is a MiniMax-H3-specific chunking optimization (core.models.minimax_h3.adaln_chunking); LTX-2.3 has no equivalent output-head structure")

# ACE-Step 1.5 is an audio model (own DiT + flow-matching turbo sampler, driven
# through /generate/txt2aud); none of the image-oriented guidance/conditioning
# features apply. Image endpoints reject an ACE-Step model outright (see
# _reject_if_audio_model), so these entries are defensive/documentation only.
_add("acestep", "advanced_cfg",
     "dynamic thresholding and CFG-rescale run only in the U-Net sampling loop, not in the ACE-Step turbo sampler")
_add("acestep", "cfg_schedule",
     "the image CFG schedule control is not wired into the ACE-Step audio sampler")
_add("acestep", "nag", "Normalized Attention Guidance is not implemented for the ACE-Step audio model")
_add("acestep", "controlnets", "ControlNet is not supported for the ACE-Step audio model")
_add("acestep", "style_transfer", "reference style transfer is not implemented for the ACE-Step audio model, which has no image conditioning pathway at all")

# ---------------------------------------------------------------------------
# SenseNova-U1.5-8B-MoT: a Qwen3-8B LLM used directly as a flow-matching
# denoiser in pixel space (no VAE, no separate text encoder -- the prompt goes
# through the LLM's own tokenizer/chat template). txt2img, img2img (SDEdit),
# inpaint (RePaint) and reference-image editing (`ref_images`, capped at
# SENSENOVA_MAX_REFERENCE_IMAGES) are implemented in this integration. Spatial
# outpaint is refused at the route (routes.py's
# `_reject_if_sensenova_unsupported`), not warned here, because it is an
# absent capability rather than an ignored parameter. VQA (visual question
# answering) has no route in this codebase at all; that is a documentation
# fact, not a refusal.
# ---------------------------------------------------------------------------
_add("sensenova", "advanced_cfg",
     "dynamic thresholding and CFG-rescale are not implemented in SenseNova's flow sampler; it has its own native CFG-overshoot clamp instead (cfg_norm)")
# negative_prompt IS supported (see docs/guides/MODEL_FACTS.md's sensenova
# row) -- no entry here. The cfg_scale<=1 no-op case is warned at the point
# of use (sensenova_pipeline_ops.encode_prompt, code
# "sensenova_negative_prompt_no_cfg"), not as a blanket capability entry,
# since it depends on cfg_scale rather than the architecture as a whole.
_add("sensenova", "nag", "Normalized Attention Guidance is not implemented for SenseNova U1.5")
_add("sensenova", "controlnets", "ControlNet is not supported for SenseNova U1.5")
_add("sensenova", "vae_override",
     "VAE override is not supported on this pixel-space architecture, which has no VAE")
_add("sensenova", "text_encoder_quantization",
     "there is no separate text-encoder path to quantize; SenseNova's LLM is the denoiser itself and ships pre-quantized (this repo's own int8 conversion)")
_add("sensenova", "cpu_text_encoding",
     "CPU text encoding is not honored: prompt encoding is the LLM's own prefix-forward pass, which builds the KV cache the denoise loop consumes on-device")
_add("sensenova", "attention_impl",
     "attention_impl is only consumed by the FLUX.2 inference path; this architecture is conduit-only or ignores it")
_add("sensenova", "unet_quantization",
     "SenseNova quantization is selected by checkpoint format; native BF16 and converted int8 are supported, but per-generation conversion is not wired")
# Quantization. NOTE WHAT IS *NOT* DECLARED HERE: `quantized_gemm`, same
# reason as minimax_h3 above -- `sensenova` is in `QUANTIZED_LINEAR_ARCHS`
# (its loader really does swap 588 `nn.Linear` for `Int8Linear`), so an
# unsupported entry here would contradict that tuple and
# `quantized_capability_parity_test` would catch it. `"w8a8"` is accepted
# and always resolves to dequant: the loader pins every `Int8Linear` with
# `disable_int8_mm`, for a DIFFERENT reason than minimax_h3's declared-
# semantics mismatch -- an empirically re-verified W8A8 numerics regression
# with no isolated mechanism yet. See `ARCH_QUANT_POLICY["sensenova"]` and
# `models/sensenova/loader.py`'s QUANTIZATION section for the full account.

# ---------------------------------------------------------------------------
# MiniMax Music 3 (lyrics- and caption-conditioned music generation, driven
# through /generate/txt2aud alongside ACE-Step; see
# docs/guides/MINIMAX_MUSIC3_DESIGN.md "Capability verdict"). Image endpoints
# reject a MiniMax Music 3 model outright (see _reject_if_audio_model).
#
# REACHABILITY, entry by entry (audit finding F6): `check_arch_capabilities`
# only warns when one of a feature's TRIGGER PARAMS (`FEATURE_PARAMS`) is a
# key `params` actually carries with a non-default value, and the only route
# reachable for this architecture is `/generate/txt2aud`
# (`Txt2AudRequest`'s declared fields) -- so an entry's status depends on
# whether that model declares the trigger key at all:
#   - `cfg_schedule`/`advanced_cfg`/`nag`/`controlnets` are UNREACHABLE today:
#     `Txt2AudRequest` has no `cfg_schedule_type`/`nag_enable`/`controlnets`
#     field (same status as ACE-Step's identical three entries just above).
#     Kept for documentation and so the warning fires the moment any future
#     shared-audio-endpoint change adds one of those fields.
#   - `lora` IS REACHABLE: `Txt2AudRequest.loras` is a real, live field this
#     architecture's backend
#     (`core.pipeline_backends.minimax_music3.MiniMaxMusic3Mixin.
#     _generate_txt2aud_minimax_music3`) never reads at all -- so a request
#     that selects a LoRA got a clean 200 with an empty `warnings[]` before
#     this entry existed (audit finding F2), which reads as "the LoRA had no
#     audible effect" rather than "it was never loaded".
#   - `negative_prompt`/`audio_reference_conditioning` are UNREACHABLE on
#     `/generate/txt2aud` today (neither is a `Txt2AudRequest` field; the
#     latter's real surface, an aud2aud "cover" request, IS reachable now
#     (design doc phase plan item 8) but is refused for this architecture at
#     the mechanism layer, inside `MiniMaxMusic3Mixin._generate_aud2aud_
#     minimax_music3`, with the RVQ-tokenizer-encoder capability reason --
#     not by a route-level gate). Both are properties of the RELEASED MODEL,
#     not unimplemented features -- design doc "Capability verdict", first
#     three rows -- kept for documentation and ready the moment either
#     surface exists.
# ---------------------------------------------------------------------------
_add("minimax_music3", "advanced_cfg",
     "dynamic thresholding and CFG-rescale run only in the U-Net sampling loop, not in MiniMax Music 3's autoregressive + flow-matching samplers")
_add("minimax_music3", "cfg_schedule",
     "the image CFG schedule control is not wired into MiniMax Music 3's audio samplers")
_add("minimax_music3", "nag",
     "Normalized Attention Guidance is not implemented for MiniMax Music 3")
_add("minimax_music3", "controlnets",
     "ControlNet is not supported for MiniMax Music 3")
_add("minimax_music3", "style_transfer",
     "reference style transfer is not implemented for MiniMax Music 3, which has no image conditioning pathway at all")
_add("minimax_music3", "lora",
     "generation-time LoRA is not implemented for MiniMax Music 3's pipeline backend (core.pipeline_backends.minimax_music3.MiniMaxMusic3Mixin._generate_txt2aud_minimax_music3 never reads params['loras']); a LoRA selected for this generation has no effect")
_add("minimax_music3", "negative_prompt",
     "the flow-stage unconditional branch conditions on zeros and the autoregressive stage's unconditional branch is the token-masked prompt itself, so there is no negative prompt anywhere in this model")
_add("minimax_music3", "audio_reference_conditioning",
     "the RVQ tokenizer's encoder is not published in this release, so no audio can be turned into the semantic codes needed to condition the autoregressive stage, and the flow-stage DiT conditions on the language model's hidden states rather than on audio directly")

# U-Net/transformer quantization (per-generation unet_quantization parameter):
# not consumed by these architectures' pipeline backends. sd15/sdxl consume it
# via move_unet_to_gpu(); zimage/flux2/anima/lens consume it via their own
# transformer-quantization codepaths. FLUX.2 is absent from this table on
# purpose: it honours BOTH axes of the parameter -- the FP8 values through
# move_flux2_transformer_to_gpu, and "int8" through the in-place runtime
# conversion (Flux2Mixin._flux2_runtime_int8, RUNTIME_INT8_ARCHS) -- so there is
# nothing to warn about for any value.
_add("krea2", "unet_quantization",
     "FP8 quantization on this architecture is selected by checkpoint format at load time (bf16 or weight-only FP8 checkpoints); the only per-generation unet_quantization value applied is 'int8', which converts an unquantized transformer in place once per model load")
_add_supported_values("krea2", "unet_quantization", ["int8"])
_add("ideogram4", "unet_quantization",
     "FP8/nf4 quantization on this architecture is selected by checkpoint format at load time (FP8 or nf4 quantized checkpoints); the only per-generation unet_quantization value applied is 'int8', which converts an unquantized model's BOTH transformers in place once per model load")
_add_supported_values("ideogram4", "unet_quantization", ["int8"])
_add("minit2i", "unet_quantization",
     "unet_quantization is not implemented for this architecture")
_add("ltx2", "unet_quantization",
     "the FP8/nf4 values are not implemented for the LTX-2.3 video model; the only "
     "per-generation unet_quantization value applied is 'int8', which converts the "
     "unquantized video DiT (and only the DiT -- not the Gemma-3 text encoder or the text "
     "connectors) in place once per model load")
_add_supported_values("ltx2", "unet_quantization", ["int8"])
_add("acestep", "unet_quantization",
     "the FP8/nf4 values are not implemented for the ACE-Step audio model; the only "
     "per-generation unet_quantization value applied is 'int8', which converts the "
     "unquantized audio DiT (and only the DiT -- not the Oobleck VAE, which holds no "
     "2-D Linear weight at all, and not the Qwen3-Embedding text encoder) in place once "
     "per model load")
_add_supported_values("acestep", "unet_quantization", ["int8"])
_add("minimax_music3", "unet_quantization",
     "no per-generation unet_quantization value is implemented for MiniMax Music 3 -- there is "
     "no runtime converter that quantizes an unquantized load. The co-distributed INT8 ConvRot "
     "flat DiT and pruned text encoder are separate files the loader selects and loads "
     "pre-quantized (ConvRot INT8, comfy-kitchen), same as their BF16/FP16 siblings "
     "(docs/guides/MINIMAX_MUSIC3_DESIGN.md \"Quantization\")")

# Quantized GEMM path (per-generation quantized_gemm_mode): only the
# architectures whose loaders swap in the weight-only quantized Linear classes
# (Fp8Linear / Int8Linear) have any GEMM to select -- Ideogram 4 (FP8/nf4),
# Krea 2 (FP8 or INT8), Anima (INT8) and FLUX.2 (INT8). Every other architecture
# stores plain floating-point Linear weights, so the two process flags govern
# nothing there.
# This table is what the generation panels read (via
# GET /schema/arch-capabilities) to decide whether to show the control at all,
# so the arch set is declared HERE and nowhere else.
#
# NOTE this is a different axis from `unet_quantization`, which quantizes an
# unquantized model's weights at load time to reduce VRAM. The two must not be
# merged: krea2/ideogram4 are listed as NOT applying `unet_quantization` just
# above, while they are exactly the archs that DO consume `quantized_gemm`.
#
# DERIVED from QUANTIZED_LINEAR_ARCHS rather than written out, because the set
# grows: FLUX.2 left this list the moment its loader gained the
# Int8Linear/Fp8Linear swap and it joined RUNTIME_INT8_ARCHS, and the next arch
# to be wired must not need an edit here to stop lying to the panels.
_ALL_ARCHS = ["sd15", "sdxl", "sensenova_sdxl_chimera"] + _DIT_ARCHS

for _feature in FEATURE_PARAMS:
    if _feature not in {"outpaint_reference", "outpaint_commit_front", "outpaint_resampling", "outpaint_continuity", "outpaint_reconciliation", "boundary_relax", "seam_structure", "regional_prompt", "flatten_in_loop", "use_torch_compile", "moss_image_options", "cfg", "attention_type", "negative_prompt", "cpu_text_encoding", "vae_tiling", "lora", "controlnets", "block_swap", "block_swap_pinned_memory", "block_swap_ring_size", "cfg_schedule", "advanced_cfg", "nag", "spectrum", "fbcache", "style_transfer", "vae_override", "te_override", "vae_drift_correction", "inpaint_fill", "initial_noise_lowfreq", "negative_attention_routing"}:
        _add("moss_image", _feature, "MOSS native generation wiring for this feature is pending")
for _arch in _ALL_ARCHS:
    if _arch != "moss_image":
        _add(_arch, "moss_image_options", "MOSS native sampling options require MOSS-Image")

_QUANTIZED_GEMM_SUPPORTED = set(QUANTIZED_LINEAR_ARCHS)
for _a in [a for a in _ALL_ARCHS if a not in _QUANTIZED_GEMM_SUPPORTED]:
    _add(_a, "quantized_gemm",
         "this architecture's checkpoints hold plain floating-point Linear weights; the "
         "quantized-GEMM path selection applies only to the weight-only quantized Linear "
         f"layers used by {arch_names(QUANTIZED_LINEAR_ARCHS)}")

for _feature in ("unet_quantization", "text_encoder_quantization"):
    _add("moss_image", _feature, "MOSS runtime conversion supports int8 ConvRot only; other precision modes are checkpoint-owned")
    _add_supported_values("moss_image", _feature, ["int8"])
_add("moss_image", "quantized_gemm", "MOSS ConvRot uses its fixed native kernel or saved decoded execution contract; generic GEMM selection is not applied")

# Fixed flow shift is shared only by samplers that consume it.
for _a in [a for a in _ALL_ARCHS if a not in {"anima", "sensenova", "sensenova_sdxl_chimera"}]:
    _add(_a, "timestep_shift",
         "timestep_shift is an Anima/SenseNova/Chimera flow-matching time-shift parameter; this architecture's sampler does not consult it")

# Chimera has a dedicated U-Net sampler. Features inherited only by the legacy
# SD/SDXL sampling loop are not silently advertised for it.
for _feature, _reason in {
    "use_torch_compile": "torch.compile is not wired into the Chimera U-Net sampler",
    "advanced_cfg": "dynamic thresholding and CFG-rescale are not wired into the Chimera flow sampler",
    "spectrum": "Spectral Feature Forecasting is not implemented for the Chimera flow sampler",
    "fbcache": "First Block Cache is not implemented for the Chimera flow sampler",
    "nag": "Normalized Attention Guidance is not implemented for Chimera",
    "controlnets": "ControlNet is not supported for Chimera",
    "style_transfer": "training-free reference style transfer is not implemented for Chimera",
    "unet_quantization": "per-generation U-Net quantization is not implemented for Chimera",
    "text_encoder_quantization": "the hash-pinned SenseNova understanding source controls its own weight format",
    "cpu_text_encoding": "Chimera prefix encoding and bridge reduction currently run on the generation device",
    "attention_impl": "Chimera attention uses its checkpoint-fixed three-axis RoPE processor",
    "vae_drift_correction": "VAE DC-drift correction is not wired into Chimera image editing",
    "flatten_in_loop": "in-loop hard flattening is not implemented for the Chimera flow sampler",
    "te_override": "Chimera uses its hash-pinned SenseNova understanding source",
    "vae_override": "Chimera uses the VAE bundled and hash-pinned in its artifact",
    "lora": "generation-time LoRA is not implemented for Chimera",
    "block_swap": "per-block CPU offload is not implemented for Chimera",
    "vae_tiling": "VAE tiled decode is not wired into the Chimera decoder yet",
}.items():
    _add("sensenova_sdxl_chimera", _feature, _reason)

# img_cfg_scale: a SenseNova U1.5-specific second CFG scale for reference-image
# editing; every other architecture's sampler has no equivalent knob and
# ignores it.
for _a in [a for a in _ALL_ARCHS if a != "sensenova"]:
    _add(_a, "img_cfg_scale",
         "img_cfg_scale is a SenseNova U1.5-specific second CFG scale for reference-image editing; this architecture does not consult it")

# cfg_norm: SenseNova and Chimera cap flow velocity overshoot; every other
# architecture's sampler has no equivalent knob and ignores it.
for _a in [a for a in _ALL_ARCHS if a not in {"sensenova", "sensenova_sdxl_chimera"}]:
    _add(_a, "cfg_norm",
         "cfg_norm is a SenseNova/Chimera CFG-overshoot clamp; this architecture does not consult it")

# sensenova_mot_phase_eviction: a SenseNova U1.5-specific per-phase weight-half
# CPU eviction toggle; every other architecture's inference path has no
# equivalent knob and ignores it.
for _a in [a for a in _ALL_ARCHS if a != "sensenova"]:
    _add(_a, "sensenova_mot_phase_eviction",
         "sensenova_mot_phase_eviction is a SenseNova U1.5-specific per-phase weight-half CPU eviction parameter; this architecture does not consult it")

# sensenova_kv_cache_streaming: a SenseNova U1.5-specific per-layer prefix KV
# cache CPU streaming toggle; every other architecture's inference path has
# no equivalent knob and ignores it.
for _a in [a for a in _ALL_ARCHS if a != "sensenova"]:
    _add(_a, "sensenova_kv_cache_streaming",
         "sensenova_kv_cache_streaming is a SenseNova U1.5-specific per-layer prefix KV cache CPU streaming parameter; this architecture does not consult it")

for _a in [a for a in _ALL_ARCHS if a != "ming_image_01"]:
    _add(_a, "ming_image_01_partition", "Partition generation requires Ming-Image 0.1")


for _a in [a for a in _ALL_ARCHS if a not in ("sd15", "sdxl", "anima")]:
    _add(_a, "cross_attention_kv_cache", "Fixed cross-attention K/V reuse is implemented for SD1.5, SDXL and Anima only")
_NEGATIVE_ATTENTION_ARCHS = ("sd15", "sdxl", "anima", "qwen_image_21", "moss_image", "iris_3b", "krea2", "ideogram4",
                             "flux2", "lens", "zimage", "minit2i")
for _a in [a for a in _ALL_ARCHS if a not in _NEGATIVE_ATTENTION_ARCHS]:
    _add(_a, "negative_attention_routing",
         "Negative attention routing is implemented for SD1.5, SDXL, Anima, Qwen-Image 2.1, MOSS-Image, Iris-3B, "
         "Krea 2, Ideogram 4, FLUX.2, Lens, Z-Image and MiniT2I only")
for _a in [a for a in _ALL_ARCHS if a != "yue2"]:
    _add(_a, "yue2_nar_kv_cache", "NAR fixed AR-prefix caching is a YuE2 generation control")

for _a in [a for a in _ALL_ARCHS if a != "qwen_image_21"]:
    _add(_a, "qwen_image_21_partition", "Partition generation requires Qwen-Image 2.1")
    _add(_a, "qwen_image_21_kv_cache",
         "qwen_image_21_kv_cache is specific to Qwen-Image 2.1 condition-token attention; this architecture does not consult it")

# Wired block-offload backends use shared sequential/module conductors;
# architectures with only component offload declare their exception above.
_add("sensenova", "block_swap_ring_size",
     "SenseNova's two interleaved MoT branches require the conductor's fixed two-slot ring; other ring sizes are ignored")

# Text-encoder quantization: not applied on these architectures' text-encoder paths.
for _a in ["sd15", "sdxl", "ideogram4", "minit2i", "krea2", "ltx2", "acestep", "minimax_music3"]:
    _add(_a, "text_encoder_quantization",
         "text-encoder quantization is not applied on this architecture's text-encoder path")

# CPU text encoding: not honored by these architectures' encode paths.
for _a in ["zimage", "flux2", "ideogram4", "minit2i", "krea2", "ltx2", "acestep", "minimax_music3"]:
    _add(_a, "cpu_text_encoding",
         "CPU text encoding is not honored by this architecture's encode path")

# attention_impl (generation side): only the FLUX.2 inference path consumes it;
# every other arch is conduit-only or ignores the selector.
for _a in ["sd15", "sdxl", "zimage", "ideogram4", "lens", "minit2i", "anima", "krea2", "ltx2", "acestep",
           "minimax_music3"]:
    _add(_a, "attention_impl",
         "attention_impl is only consumed by the FLUX.2 inference path; this architecture is conduit-only or ignores it")

# SD/SDXL and MOSS measure source-codec RGB drift before protected composition.
for _a in [a for a in _DIT_ARCHS if a != "moss_image"]:
    _add(_a, "vae_drift_correction",
         "VAE DC-drift correction is only implemented for SD1.5/SDXL and MOSS image editing")

for _a in [a for a in _ALL_ARCHS if a not in {"sd15", "sdxl", "moss_image"}]:
    _add(_a, "inpaint_fill", "Masked latent initialization is only wired for SD1.5/SDXL and MOSS image editing")

for _a in [a for a in _ALL_ARCHS if a != "anima"]:
    _add(_a, "inpaint_soft_edge", "the inpaint soft edge is only wired for Anima")

for _a in ("ltx2", "acestep", "minimax_h3", "minimax_music3", "yue2"):
    _add(_a, "initial_noise_lowfreq", "the low-frequency starting-noise field is wired for image architectures only")

for _a in [a for a in _ALL_ARCHS if a not in {"sd15", "sdxl", "moss_image"}]:
    _add(_a, "regional_prompt", "generated-region additional prompts are not wired for this architecture")

for _a in [a for a in _ALL_ARCHS if a not in {"sd15", "sdxl", "moss_image", "anima"}]:
    _add(_a, "seam_structure", "seam structure continuity is not wired for this architecture")

for _a in [a for a in _ALL_ARCHS if a not in {"sd15", "sdxl", "moss_image", "anima"}]:
    _add(_a, "boundary_relax", "boundary relaxation is not wired for this architecture")

for _a in [a for a in _ALL_ARCHS if a not in ('sd15','sdxl','moss_image')]:
    _add(_a, 'outpaint_continuity', 'B1 and raw clean preview are not wired for this architecture')
    _add(_a, 'outpaint_resampling', 'B2 RePaint is not wired for this architecture')
    _add(_a, 'outpaint_commit_front', 'commit-front is not wired for this architecture')
    _add(_a, 'outpaint_reference', 'B3 known-image attention reference is not wired for this architecture')

for _a in ('ltx2','minimax_h3','acestep','minimax_music3','yue2'):
    _add(_a, 'outpaint_reconciliation', 'image outpaint reconciliation is not wired for this architecture')

# MOSS applies the shared pixel correction in its native flow coordinates.
for _a in [a for a in _DIT_ARCHS if a != "moss_image"]:
    _add(_a, "flatten_in_loop",
         "in-loop hard background flatten is not wired for this architecture")

# Iris validates local Qwen3-VL width and selected-layer availability.
# Other DiT encoders remain paired with their architecture-specific connectors.
for _a in _DIT_ARCHS:
    if _a in {"iris_3b", "moss_image"}:
        continue
    _add(_a, "te_override",
         "text-encoder override is only supported on SD1.5/SDXL; this architecture's text encoder feeds arch-specific fusion trained for that exact geometry")
# SenseNova has no separate text encoder AT ALL (the generic reason above talks
# about a fusion connector this arch does not have): the prompt is encoded by
# the same Qwen3-8B LLM that denoises, through its own tokenizer/chat template.
_add("sensenova", "te_override",
     "SenseNova U1.5 has no separate text encoder to override: the prompt is encoded by the same Qwen3-8B LLM that denoises, through its own tokenizer/chat template")

# VAE override: unsupported on LTX-2.3 (a component swap invalidates the cpu-offload
# hook chain and there is no compatible 5D VAE), on MiniT2I (pixel-space, no VAE),
# and on ACE-Step / MiniMax Music 3 (audio-specific autoencoders, not an image/video
# component override target).
_add("ltx2", "vae_override",
     "VAE override is not supported on the LTX-2.3 video model: a component swap invalidates the cpu-offload hook chain and there is no compatible 5D VAE")
_add("minit2i", "vae_override",
     "VAE override is not supported on this pixel-space architecture, which has no VAE")
_add("acestep", "vae_override",
     "VAE override is not supported on the ACE-Step audio model: its Oobleck VAE is audio-specific and not a per-generation image/video override target")
_add("minimax_music3", "vae_override",
     "VAE override is not supported on MiniMax Music 3: its vocoder is the decoder half of a music-specific autoencoder (the DAV), not a per-generation image/video override target")

# VAE decode tiling (per-generation vae_tiling): consulted only by
# PipelineManager._apply_vae_tiling's callers (sd15/sdxl, zimage, flux2, ideogram4,
# krea2, anima, lens, minit2i). Only the sensenova entry can actually fire: vae_tiling
# is a Form() param on the image routes only, and the four video/audio archs below are
# served by the video/audio routes -- those are documentation until the param spreads.
_add("sensenova", "vae_tiling",
     "VAE decode tiling is not supported on this pixel-space architecture, which has no VAE")
_add("ltx2", "vae_tiling",
     "the LTX-2.3 video VAE calls enable_tiling() unconditionally at pipeline setup "
     "(core.pipeline_backends.ltx2) and never reads the vae_tiling parameter, so tiling stays "
     "on regardless of this toggle's value")
_add("minimax_h3", "vae_tiling",
     "MiniMax-H3's video VAE runs a PINNED spatial tiling policy fixed at load time "
     "(models.minimax_h3.loader.MINIMAX_H3_VAE_TILING_POLICY -- flipping it changes the "
     "decoded output, not just VRAM), and core.pipeline_backends.minimax_h3 never reads the "
     "per-generation vae_tiling parameter")
_add("acestep", "vae_tiling",
     "VAE decode tiling is not supported on the ACE-Step audio model: its Oobleck VAE is an "
     "audio codec with no spatial dimension to tile, and core.pipeline_backends.acestep never "
     "reads the vae_tiling parameter")
_add("minimax_music3", "vae_tiling",
     "VAE decode tiling is not supported on MiniMax Music 3: its vocoder is the decoder half "
     "of a music-specific autoencoder (the DAV) with no spatial dimension to tile, and "
     "core.pipeline_backends.minimax_music3 never reads the vae_tiling parameter")

# Block-swap sub-options fixed by architecture-specific staging requirements. Block swap
# ITSELF remains supported on both -- only these three sub-options are pinned by the loop
# wrapper's own constructor call rather than threaded from the request. Documentation-only
# today: the arming params are Form() params on the image routes only, and neither video
# arch is served by those.
_add("ltx2", "block_swap_h2d_only",
     "LTX-2.3's block-swap wrapper hardcodes h2d_only=True (core.pipeline_backends.ltx2): "
     "generation weights are frozen, so the H2D-only path (no device->host eviction of "
     "read-only weights) is strictly better and the per-generation toggle is not consulted")
_add("ltx2", "block_swap_pinned_memory",
     "LTX-2.3's block-swap wrapper hardcodes use_pinned_memory=False at construction "
     "(core.pipeline_backends.ltx2), but its forced H2D-only mode allocates its own permanent "
     "pinned CPU weight masters unconditionally (TransformerBlockOffloader._h2d_setup); the "
     "per-generation toggle is superseded by that, not consulted")
_add("ltx2", "block_swap_ring_size",
     "LTX-2.3's block-swap wrapper never passes block_swap_ring_size to TransformerBlockOffloader "
     "(core.pipeline_backends.ltx2), so the offloader's default ring of 2 GPU weight-buffer slots "
     "is always used regardless of the request")
_add("minimax_h3", "block_swap_h2d_only",
     "MiniMax-H3's block-swap wrapper selects the shared frozen-weight transfer engine directly "
     "(core.pipeline_backends.minimax_h3). Read-only weights need no D2H writeback, and mixed FP8, "
     "FP32, and sidecar tensors use separate dtype planes; the legacy H2D-only toggle is not consulted")
_add("minimax_h3", "block_swap_pinned_memory",
     "MiniMax-H3's block-swap wrapper hardcodes use_pinned_memory=False at construction "
     "(core.pipeline_backends.minimax_h3); the shared engine owns permanent pinned CPU masters, "
     "so the legacy staging toggle is not consulted")

# ---------------------------------------------------------------------------
# MiniMax-H3 (joint video + audio DiT, driven through /generate/txt2vid).
# ---------------------------------------------------------------------------
# THE GUIDANCE PAIR. MiniMax-H3 is guidance-distilled: there is no guider, no
# unconditional branch and no guidance scale, so both the scale and the negative
# prompt are structurally absent rather than merely unused.
#
# WARNING CONTRACT (deliberate, not a limitation dodge): `_is_user_set` compares
# against the RESOLVED defaults, so an explicit `guidance_scale: 1.0` -- the
# default -- does not warn, while `guidance_scale: 5.0` does. The frontend
# always sends the full parameter object with defaults filled in, so a
# presence-based warning would fire on every UI-originated generation and mean
# nothing. The openapi descriptions state this contract.
_add("minimax_h3", "cfg",
     "guidance is distilled into the MiniMax-H3 weights: the sampler takes no guidance scale and runs exactly one forward pass per step")
_add("minimax_h3", "negative_prompt",
     "MiniMax-H3 is guidance-distilled and has no unconditional branch, so there is nothing for a negative prompt to steer away from")
_add("minimax_h3", "advanced_cfg",
     "dynamic thresholding and CFG-rescale run only in the image U-Net sampling loop, and MiniMax-H3 has no guidance to modify")
_add("minimax_h3", "cfg_schedule",
     "MiniMax-H3 is guidance-distilled and has no classifier-free guidance scale to schedule")
_add("minimax_h3", "nag",
     "Normalized Attention Guidance is not implemented for the MiniMax-H3 video model")
_add("minimax_h3", "controlnets",
     "ControlNet is not supported for the MiniMax-H3 video model")
_add("minimax_h3", "style_transfer",
     "reference style transfer is not implemented for the MiniMax-H3 video model")
# Quantization. NOTE WHAT IS *NOT* DECLARED HERE: `quantized_gemm`.
#
# `minimax_h3` is in `QUANTIZED_LINEAR_ARCHS` (its loader really does swap 200
# `nn.Linear` for `Fp8Linear`), and that tuple is what grants the capability, so
# an entry here would contradict it -- `quantized_capability_parity_test`
# enforces exactly that, because "the table says unsupported while the loader
# owns quantized Linears" is how an architecture's LoRA target predicate stops
# being checked against the isinstance(nn.Linear) trap.
#
# The honest statement about `quantized_gemm_mode` on this architecture is not
# "unsupported" but "accepted and always resolves to dequant": the loader pins
# all 300 of the DiT's Fp8Linear modules to the dequantized path with
# `disable_scaled_mm`, which outranks the request, so `"w8a8"` produces a
# `quantization_fallback` warning naming the resolved path
# (`report_quantized_gemm_outcome` reads the real label out of
# `extract_fp8_gemm_info`) rather than silence. The reason is recorded in
# `ARCH_QUANT_POLICY["minimax_h3"]` and in
# `models/minimax_h3/loader.py::_dit_quantization_policy`; both scale sidecars
# being per-tensor scalars and 50 of the file's 200 quantized tensors being
# marked `full_precision_matrix_mult` are what make it permanent for this file.
_add("minimax_h3", "unet_quantization",
     "the released MiniMax-H3 DiT already ships weight-only FP8-quantized, so there is no unquantized transformer for the per-generation converter to convert")
_add("minimax_h3", "text_encoder_quantization",
     "there is no per-generation converter for this architecture's text encoder; the co-distributed qwen3vl_32b_minimax_h3_int8_convrot.safetensors is a separate file the loader selects and loads pre-quantized (ConvRot INT8, comfy-kitchen), same as the bf16 file, streamed layer by layer from the memory-mapped weights either way")
_add("minimax_h3", "cpu_text_encoding",
     "CPU text encoding is not honored by this architecture's encode path, which streams each decoder layer to the GPU and keeps the CPU weights memory-mapped")
_add("minimax_h3", "attention_impl",
     "attention_impl is only consumed by the FLUX.2 inference path; this architecture is conduit-only or ignores it")
_add("minimax_h3", "vae_override",
     "VAE override is not supported on MiniMax-H3: it owns two autoencoders (a 24-channel causal video VAE and a separate 32-channel audio VAE), its video VAE takes ImageNet-normalised RGB rather than [-1, 1], and its tiling policy is pinned because changing it changes the output")

# Aligned Full is admitted by full_training_contract before model loading.
_add_training_unsupported(
    "minimax_h3", "relora",
    "MiniMax-H3 ReLoRA is not implemented; the supported training bases use weight-only FP8 or packed W4A8 Linears, which cannot accept dense LoRA merges without format-specific requantization. Use LoRA instead")

# No `full_finetune` entry: SenseNova full fine-tuning is accepted (U-2-2 step 3).
# The loader dequantizes the selected MoT half, SenseNovaFullParameterAdapter
# collects and saves it, and `sensenova_full_finetune_save_format` selects the
# on-disk format. The envelope it runs in is not a capability entry but a
# contract enforced per run: adafactor, bf16, batch 1, no accumulation, no EMA,
# and per-parameter rather than grouped optimizer hooks
# (ops/sensenova_ops.assert_full_finetune_contract).
_add_training_unsupported(
    "sensenova", "relora",
    "SenseNova ReLoRA cannot merge dense updates back into its weight-only INT8 base; use LoRA training")
_add_training_unsupported(
    "sensenova", "controlnet",
    "SenseNova ControlNet conditioning is not implemented; its training path currently supports only LoRA on the native prefix-conditioned denoiser")

for _method in ("lora", "relora", "controlnet"):
    _add_training_unsupported(
        "sensenova_sdxl_chimera", _method,
        "SenseNova SDXL Chimera's first training release supports only stage-aware full fine-tuning; adapter and ControlNet save/load contracts are not implemented")

# Full FT dispatches to the native dual-DiT adapter, which rejects quantized trained branches.
_add_training_unsupported(
    "ideogram4", "relora",
    "ReLoRA cannot merge dense updates back into Ideogram 4's quantized base")

_add_training_unsupported(
    "yue2", "relora",
    "YuE2 Phase A supports ordinary LoRA only; merging into its ConvRot INT8 base is not implemented")
_add_training_unsupported(
    "qwen_image_21", "relora",
    "Qwen-Image 2.1 ReLoRA merging is not implemented; use LoRA or full_finetune")

# Other DiTs must never fall through to an SD adapter; MOSS owns native Control.
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sd15", "sdxl", "sensenova", "iris_3b", "moss_image"}):
    _add_training_unsupported(
        _a, "controlnet",
        "ControlNet training implements SD1.5 and SDXL adapters only "
        "(controlnet_trainer._create_adapter selects ControlNetSDXLAdapter or "
        "ControlNetSD15Adapter and has no branch for this architecture)")

_add_training_required_value("iris_3b", "train_vision_encoder", TRAINING_DEFAULTS["train_vision_encoder"],
    "Iris reference LoRA/ReLoRA/Control keep dense Qwen Vision frozen", methods=["lora", "relora", "controlnet"])

_add_training_required_value("iris_3b", "bucket_strategy", TRAINING_DEFAULTS["bucket_strategy"],
    "Native Iris Control replays the target resize/crop transforms on its conditions",
    methods=["controlnet"], values=["resize", "crop", "random_crop"])
_add_training_required_value("iris_3b", "latent_encoding_mode", TRAINING_DEFAULTS["latent_encoding_mode"],
    "Native Iris resolves saved image encoding modes to live RGB without a VAE disk cache",
    methods=["controlnet"], values=["swap_onthefly", "onthefly_gpu", "pre_encoded_cache"])

# --- Block Swap -------------------------------------------------------------
_add_training_feature_advisory(
    "moss_image", "block_swap", "experimental",
    "MOSS legacy fused full-frame mutable joint-block swap requires CUDA, checkpointing, a fused-backward optimizer and GAS1. Native/parent/plain residual and hybrid grids support Full, LoRA/LoHa/LoKr and Control; native/parent FP32 ReLoRA is supported. Swapped tails always checkpoint. Hybrid corrections stay resident and GPU/CPU skips are supported. Hybrid ReLoRA, gated teacher replay, compressed-skip replay, EMA and fused optimizer groups remain refused on the mutable path. Tiny CUDA continuation/previews are verified; official-weight throughput is pending. Separately, LoRA/Control can select frozen H2D-only streaming with resident trainable leaves, conventional backward, partitions, accumulation and EMA. Frozen slots distinguish tile replay from block backward recomputation; GPU acceptance of this new mode is pending. Full partitions use CPU parameter/gradient masters and CPU-compatible AdamW/Adafactor; ReLoRA partitions keep factors resident and refresh CPU merges. These conventional routes support multi-use gated/encoder replay and accumulation, with Full EMA. They cost host RAM and synchronous gradient transfers; actual CUDA acceptance is pending. Full-frame Full/ReLoRA also select conventional transfer with AdamW, accumulation, EMA, depth transforms or a refiner. Full requires AdamW/Adafactor; ordinary unadorned fused requests retain their path. Full-frame depth/refiner composition and optional native full-canvas summaries retain strict source/codec continuation.")
# `blocks_to_swap` is consumed on the training path by the per-arch
# `ops/<arch>_ops.setup_block_swap` (anima, lens, ideogram4, krea2, minit2i,
# ltx2, acestep, minimax_h3, sensenova) or inside the loader (zimage, flux2).
# The two U-Net architectures below have no such consumer at all.
_add_training_feature_unsupported(
    "sd15", "block_swap",
    "the SD1.5 U-Net training path has no block-swap consumer (arch/sd15.py's setup_block_swap is a no-op and ops/sd_sdxl_ops.py defines none); its VRAM story is the sequential text-encoder/U-Net/VAE component offload")
_add_training_feature_unsupported(
    "sdxl", "block_swap",
    "the SDXL U-Net training path has no block-swap consumer (arch/sdxl.py's setup_block_swap is a no-op and ops/sd_sdxl_ops.py defines none); its VRAM story is the sequential text-encoder/U-Net/VAE component offload")
_add_training_feature_unsupported(
    "yue2", "block_swap",
    "YuE2 retains only the AR planner on the training device and has no training block-swap conductor")
# --- Fused optimizer groups -------------------------------------------------
# `num_optimizer_groups` is only read inside the `if self.blocks_to_swap > 0`
# branch of base_trainer.setup_optimizer, so it governs nothing wherever block
# swap itself is unavailable.
for _a in ["sd15", "sdxl"]:
    _add_training_feature_unsupported(
        _a, "fused_optimizer_groups",
        "fused optimizer groups are only set up when blocks_to_swap > 0 (base_trainer.setup_optimizer), and this architecture has no training block-swap path")
_add_training_feature_unsupported(
    "sensenova_sdxl_chimera", "block_swap",
    "Chimera uses an SDXL-shaped U-Net and has no training block-swap conductor")
_add_training_feature_unsupported(
    "sensenova_sdxl_chimera", "fused_optimizer_groups",
    "fused optimizer groups are only set up with training block swap, which Chimera does not implement")
_add_training_feature_unsupported(
    "yue2", "fused_optimizer_groups",
    "fused optimizer groups are only set up with training block swap, which YuE2 does not implement")
_add_training_feature_unsupported(
    "sensenova", "fused_optimizer_groups",
    "SenseNova full fine-tuning applies and releases each gradient through per-parameter optimizer hooks; batched fused optimizer groups would violate that memory contract",
    methods=["full_finetune"])

# --- Reference-image conditioning -------------------------------------------
# Native image contexts, latent concatenation and external SigLIP2 are separate paths.
for _a in sorted(TRAINING_DECLARED_ARCHS - {"flux2", "sensenova", "ming_image_01", "iris_3b", "moss_image", "sd15", "sdxl"}):
    _add_training_feature_unsupported(
        _a, "reference_images",
        "reference-image conditioning during training is implemented for FLUX.2, SenseNova, Ming native sidecars, and SD1.5/SDXL with a selected SigLIP2 vision encoder")

_add_training_feature_unsupported(
    "sensenova_sdxl_chimera", "text_encoder_training",
    "Chimera keeps the SenseNova understanding tower frozen; bridge_align and joint train the separate conditioning bridge")

_add_training_feature_advisory('moss_image','reference_images','experimental',
    'Native Qwen image references support LoRA/Full/FP32 ReLoRA/Control with live onthefly_gpu encoding or frozen-Qwen pre_encoded_cache/swap_onthefly/cpu_prefetch and static paired datasets. Full, LoRA, FP32 ReLoRA and Control may independently update native Qwen vision with train_image_encoder/image_encoder_lr and live references. Visual adapters own native Linear layers through the shared adapter factory and declare reversible decoded-base execution; patch convolution, position embeddings and norms remain frozen. Visual ReLoRA uses ordinary FP32 factors/computation/merge targets and exact merged-base companions; frozen packed language remains supported when unowned. Optional language training remains available. CFG null removes caption and image references together. Processor identity and decoded RGB contents bind exact continuation. Online collection records owned media/geometry/captions in epoch journals; collected items remain unpaired for native Qwen, while static explicit references stay bound. Dataset rebase remains restricted to collection-disabled runs. Dataset-selection rebase_remaining is supported from a checkpoint saved in that mode; retained/reselected datasets preserve ordered reference paths and decoded RGB identities through the shared batch ledger. Swap buffers bind exact occurrences; bounded CPU prefetch shares Qwen with serialized previews and propagates worker failures. Content-bound atomic reference caches preserve ordered images, caption/null labels and frozen conditioner identity. Tiny CPU training/continuation is verified; official GPU quality is pending.')

# --- Text-encoder training --------------------------------------------------
# Declared where the text encoder is frozen by the adapter regardless of the
# flag. Z-Image and SenseNova are the split cases, in opposite directions, and
# are declared with a method scope below rather than in this list.
for _a, _why in [
    ("anima", "AnimaLoRAAdapter/AnimaFullParameterAdapter keep the Qwen3 text encoder frozen; the trainable LLM adapter lives inside the DiT and is reached through the LoRA scope instead"),
    ("lens", "LensLoRAAdapter/LensFullParameterAdapter keep the GPT-OSS text encoder frozen"),
    ("ideogram4", "Ideogram4LoRAAdapter injects no text-encoder LoRA and the full-parameter adapter never unfreezes the Qwen3-VL encoder"),
    ("krea2", "Krea2FullParameterAdapter rejects train_text_encoder outright and Krea2LoRAAdapter injects no text-encoder LoRA (Qwen3-VL policy)"),
    ("ltx2", "Ltx2LoRAAdapter/Ltx2FullParameterAdapter keep the Gemma-3 text encoder and its connectors frozen"),
    ("acestep", "AceStepLoRAAdapter/AceStepFullParameterAdapter keep the Qwen3-Embedding-0.6B text encoder frozen"),
    ("minimax_h3", "the Qwen3-VL conditioner is read one decoder layer at a time off a memory-mapped 48 GiB file precisely so it never becomes resident; there is no configuration in which its weights and the DiT's are both on the GPU"),
    ("yue2", "YuE2 trains the embedded AR score planner; it has no separate trainable text encoder"),
]:
    _add_training_feature_unsupported(_a, "text_encoder_training", _why)
_add_training_feature_unsupported(
    "qwen_image_21", "text_encoder_training",
    "Qwen-Image 2.1 text-encoder training requires full-parameter training; LoRA targets the DiT and optional txt_in only",
    methods=["lora", "relora"],
)
_add_training_feature_unsupported(
    "zimage", "text_encoder_training",
    "ZImageLoRAAdapter injects no text-encoder LoRA (the Qwen3 encoder stays frozen); full fine-tuning does train it",
    methods=["lora", "relora"])
# SenseNova is Z-Image's mirror image: LoRA and full fine-tuning BOTH train the
# understanding branch, and nothing refuses either -- so the claim is a memory
# budget, not a missing mechanism, and it lives on the advisory axis instead
# (why: SENSENOVA_TRAINING_DESIGN.md 13.4 U-2-2 item 7).
_add_training_feature_advisory(
    "sensenova", "text_encoder_training", "high_memory",
    "SenseNova's prompt encoder is the understanding branch of the same LLM that denoises, so under full fine-tuning it is a second 294-Linear half rather than a separate encoder. It is implemented and accepted, not refused: the understanding-only and both-half branches were both run end to end on the real checkpoint (SENSENOVA_TRAINING_DESIGN.md, the U-2-5 measured footprint). Training BOTH halves measured a 32.66 GiB VRAM peak at 64px, 3 steps, adafactor, batch 1, bf16, gradient checkpointing on -- 94.5% of the probe's own 34.551 GiB cap (set_per_process_memory_fraction(0.72) of the ~47.99 GiB the 48 GB card reports), i.e. 68% of the card itself -- with a 51.97-61.67 GiB host RSS peak (two runs, see the design doc's non-reproduction box). The generation half alone peaked at 26.16 GiB under the same conditions. RESOLUTION, measured later under the same cap over 12 steps (see SENSENOVA_TRAINING_DESIGN.md; 64px is 4 image tokens, so the figures above carry almost no activation term): the generation half alone peaks at 26.24 GiB at 512px and 26.80 GiB at 1024px; both halves WITHOUT the four-phase split peak at 33.94 GiB at 512px, which is 98.2% of the cap and 0.61 GiB short of it, and do not fit at 1024px -- there the probe was refused 192 MiB at 34.04 GiB by its own cap with 9.95 GiB still free on the card, so all that is known is that the requirement exceeds 34.55 GiB. With the split, both halves settle at a 18.76 GiB step at 512px and 19.26 GiB at 1024px, while peak reserved stays at 33.9-34.4 GiB in every both-branch arm: the split lowers what a step needs, not what the process holds. Above 1024px, off-square, and the understanding half alone above 64px (it was measured at 64px, 26.26 GiB) are unmeasured, and the activation term is superlinear, so none of it extrapolates. HOST: a both-branch run's peak commit charge came out at 67.95 and 89.10 GiB on two identical runs whose working sets matched to three decimals, so the larger is the bound and neither should be quoted finer than tens of GiB; the host was 93.6 GiB. A saved both-halves checkpoint is 32.68 GiB in bf16; the 17.59 GiB int8 figure was measured on a GENERATION-branch save, and that it is the same for a both-halves save is an inference from an int8 file quantizing all 588 Linears either way, not a measurement. From those measurements, and as ADVICE rather than measurement, the review recommends a commit limit of at least 100 GiB and preferably 110-120 GiB, 96 GiB or more of physical RAM, 150-300 GiB free for checkpoints, and no competing GPU process at 1024px. No quality claim is attached to any of it",
    methods=["full_finetune"])

# --- SenseNova MoT phase eviction (with the four-phase split) ---------------
# The mechanism is SenseNova's alone: it evicts the MoT weight half the current
# phase does not use, which no other architecture has to evict.
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sensenova"}):
    _add_training_feature_unsupported(
        _a, "sensenova_mot_eviction",
        "per-phase MoT weight-half CPU eviction is specific to SenseNova's two-half decoder; this architecture has no idle weight half to evict and its training VRAM mechanism is block swap")
_add_training_feature_advisory(
    "sensenova", "sensenova_mot_eviction", "experimental",
    "One interlocked setting, not two toggles. sensenova_mot_phase_eviction keeps only the phase-active half resident. Under LoRA it stands alone, on any branch. Under full fine-tuning it is the MORE constrained of the two flags, not the freer one: it is refused before the model loads unless train_unet and train_text_encoder are BOTH set, because a single-branch full fine-tune materializes only the half it trains and leaves the other one quantized, and the evictor requires the two halves to hold the same kind of weight (measured in both directions on the real checkpoint; that campaign's own write-up was condensed out of SENSENOVA_TRAINING_DESIGN.md and is not tracked). Training both halves in turn requires sensenova_four_phase_eviction, which splits the single backward at the prefix KV cache so a TRAINED understanding half can still be evicted, and which is itself refused before the load unless train_text_encoder, sensenova_mot_phase_eviction and training_method=full_finetune all hold. So under full fine-tuning the only accepted shape is both halves plus the split; train_text_encoder together with sensenova_mot_phase_eviction WITHOUT the split is refused, because the three-state evictor moves the understanding half to CPU before its backward. Understanding training without eviction needs neither flag. Two costs, measured apart and not interchangeable. The SPLIT alone, at 1024px with a 467-token prefix and understanding gradients supplied by a rank-4 both-branch LoRA over int8 halves (n=25, p50; SENSENOVA_TRAINING_DESIGN.md, section 'What the four-phase split costs and buys'): a 0.190 s recomputed understanding forward against a 1.758 s generation forward+backward, i.e. a 1.09-1.10x step, and it adds no weight transfer beyond the three-phase form's. What a both-branch full fine-tune actually pays is that split PLUS the eviction transfers -- a 7.60 GiB int8 half staged to pinned host memory and back measured 0.666 s per round trip and the step makes two, and a bf16 half is 15.09 GiB, so the full-fine-tune route moves twice that volume. End to end the train loop went 42.67 s to 80.51 s over 12 steps at 512px, i.e. 1.89x with eviction included (SENSENOVA_TRAINING_DESIGN.md, section 'Measured resolution campaign'). What it buys: the steady step peak falls from 33.94 to 18.76 GiB at 512px, and at 1024px the both-branch step fits at 19.26 GiB where without it the probe OOMed against its 34.551 GiB cap",
    methods=["lora", "full_finetune"])

# --- SenseNova training-time sample KV cache streaming ----------------------
# Independent of sensenova_mot_eviction (disjoint tensors/hooks; see
# ops/sensenova_ops.py::_maybe_install_sample_kv_streaming). Accepted and
# inert on every other architecture -- it only fires inside SenseNova's own
# sample generation path -- so it is declared unsupported here rather than
# folded into an existing feature key.
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sensenova"}):
    _add_training_feature_unsupported(
        _a, "sensenova_sample_kv_streaming",
        "2-slot flash-KV prefix streaming for a training-time sample is specific to SenseNova's sample generation path (ops/sensenova_ops.py::_maybe_install_sample_kv_streaming); this architecture's training-time sampling has no equivalent mechanism")

# --- SenseNova MoT phase eviction pageable host staging ---------------------
# A staging-mode sub-option of sensenova_mot_eviction (see the FEATURE_PARAMS
# comment above for why it is its own key rather than folded into that list).
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sensenova"}):
    _add_training_feature_unsupported(
        _a, "sensenova_mot_pageable_staging",
        "pageable-vs-pinned host staging is a sub-option of SenseNova's per-phase MoT weight-half CPU eviction, which this architecture has no equivalent of")

# --- SenseNova MoT phase eviction overlapped half swap ----------------------
# A transfer-mode sub-option of sensenova_mot_eviction (same reason as above).
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sensenova"}):
    _add_training_feature_unsupported(
        _a, "sensenova_mot_overlap_transfer",
        "overlapping a swap's two directions on separate CUDA streams is a sub-option of SenseNova's per-phase MoT weight-half CPU eviction, which this architecture has no equivalent of")

# --- SenseNova fm_modules training ------------------------------------------
# `fm_modules` is SenseNova's own container (generation ViT embeddings, timestep
# and noise-scale embedders, fm_head); every other architecture trains its
# equivalents as part of the one module a full fine-tune already walks.
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sensenova"}):
    _add_training_feature_unsupported(
        _a, "sensenova_train_fm_modules",
        "transformer.fm_modules is SenseNova's flow-matching container; this architecture has no separately scoped equivalent and its full fine-tune already trains the whole model")
# LoRA wraps Linears rather than choosing a parameter scope, and none of the 16
# fm_modules tensors is a LoRA target, so the flag has nothing to act on.
_add_training_feature_unsupported(
    "sensenova", "sensenova_train_fm_modules",
    "fm_modules training is a full-fine-tune parameter-scope option; SenseNova LoRA wraps the 294 decoder Linears per branch and fm_modules holds none of them",
    methods=["lora", "relora", "controlnet"])

# --- SenseNova generation RMSNorm training ---------------------------------
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sensenova"}):
    _add_training_feature_unsupported(
        _a, "sensenova_train_generation_norms",
        "the _mot_gen decoder RMSNorms are specific to SenseNova's MoT generation half; this architecture has no equivalent separately scoped parameter set")
_add_training_feature_unsupported(
    "sensenova", "sensenova_train_generation_norms",
    "generation RMSNorm training is a full-fine-tune parameter-scope option; SenseNova LoRA wraps only Linear modules",
    methods=["lora", "relora", "controlnet"])

# --- SenseNova latent refiner ----------------------------------------------
_add_training_feature_advisory('moss_image','fused_optimizer_groups','experimental',
    'Mutable Block Swap with native AdamW/Adafactor, GAS1 and no EMA. Physical block boundaries preserve caption/Qwen learning rates and schedules; actual group count can be lower than requested. The live layout checks ring capacity. Every MNT backward updates weights. Frozen swap, partitions and depth transforms refuse. Block-math compile keeps residency eager and disables CUDA graphs/weight freezing. CPU transfer-stub continuation is separate from pending GPU memory/speed acceptance.')
_add_training_feature_advisory('moss_image','text_encoder_training','experimental','Qwen3.5 uses live prompt encoding and independent TE learning rate. LoRA/Control/ReLoRA own language Linear adapters with frozen vision/embeddings/norms. Control saves its TE adapters in the same artifact and generation applies them globally; explicit LoRA settings override the automatic TE application. ReLoRA supports ordinary FP32 targets with its exact resume companion; owned ConvRot targets accept explicit materialization, with increased memory and saved decoded-base execution scope. Full owns the language model including embeddings/norms, bundles Qwen weights and requires explicit materialization for owned ConvRot targets; vision is independently selectable for Full, LoRA, FP32 ReLoRA and Control using train_image_encoder with live image references; visual ReLoRA retains FP32 merge and exact-companion requirements.',methods=['lora','controlnet','relora','full_finetune'])
for _a in sorted(TRAINING_DECLARED_ARCHS - {"anima", "moss_image"}):
    _add_training_feature_unsupported(_a, "latent_refiner",
        "the common refiner's prediction/feature port is not integrated for this architecture")
_add_training_feature_unsupported("anima", "latent_refiner",
    "the initial target-grid refiner supports full-fine-tune only",
    methods=["lora", "relora", "controlnet"])
_add_training_feature_advisory("anima", "latent_refiner", "experimental",
    "Optional and off by default. Supports v2 full-passthrough and v3 source-grid swaps; matched quality acceptance remains pending.",
    methods=["full_finetune"])
_add_training_feature_advisory("moss_image", "latent_refiner", "experimental",
    "LoRA/ReLoRA/Control may inherit an equipped frozen refiner in base_only mode with a floating, declared decoded-weight ConvRot or source-bound frozen FP8 DiT. Gradients cross the frozen prediction branch; quantized storage stays frozen. Artifacts bind its manifest and exact weights; LoRA/Control may stream H2D-only and ReLoRA may use conventional merge-refresh; refiner and adapter leaves stay resident. Attach, resize, removal and refiner updates remain Full contracts. LoRA/Control also support explicit transient/cached/prefetched ConvRot BF16 under the existing CUDA/BF16 and cache-versus-swap requirements; artifacts bind the selected base function.",
    methods=["lora", "relora", "controlnet"])
_add_training_feature_advisory("moss_image", "latent_refiner", "experimental",
    "Floating Full FT with resident or CPU host-gradient masters; bundle_vae=true. Full refiner_only may retain packed ConvRot with explicit transient/cached/prefetched BF16 execution; CUDA/BF16 and cache-versus-swap gates apply. Full artifacts declare the selected kernel function, and Auto inherits it for compatible continuation. Other Full base ownership scopes require a separate conversion. Supports leak-free target-native codec swaps, restored-grid U-Net/parent/hybrid, all update modes and boundary width/removal changes. Codec/topology are immutable while equipped; partition training with optional global summaries applies the refiner across the whole canvas. NAG previews/generation and pixel REPA in joint/base_only mode are supported; refiner_only REPA is refused. Native flat TREAD, stochastic depth and folded BlockSkip compose with all refiner modes, full-frame or partitioned; refiner_only retains its depth plan with a frozen/evaluated DiT. U-Net TREAD, stochastic depth and folded BlockSkip support all refiner modes. Folded U-Net execution keeps dense teacher values, identity joint-block surrogate gradients and live structural gradients; corrected features feed the refiner once. Per-grid token plans restore complete grids before structural operators; native-block drop masks and token plans remain fixed across teacher/encoder replay. Full host-gradient streaming supports full-frame and partitioned refiner/depth execution with AdamW/Adafactor; other mutable updates, legacy source-grid views and reuse caches remain refused. Real CUDA and quality acceptance are pending.",
    methods=["full_finetune"])
for _a in sorted(TRAINING_DECLARED_ARCHS - {"sensenova"}):
    _add_training_feature_unsupported(
        _a, "sensenova_latent_refiner",
        "the latent-grid refiner is a SenseNova generation-head component")
_add_training_required_value(
    "sensenova", "sensenova_latent_refiner", "inherit",
    "non-full-fine-tune methods may use a checkpoint-declared refiner in the "
    "frozen forward but cannot attach or detach base-model tensors",
    methods=["lora", "relora", "controlnet"])

# --- Sample generation during training --------------------------------------
_add_training_feature_advisory(
    "ideogram4", "training_samples", "experimental",
    "Native dual-DiT text sampling, device restoration and training continuation are verified on small plain/FP8/NF4 models. Encoding and decoding park both DiTs, optimizer state and mutable transfer slots. Negative/reference conditioning and NAG remain refused. Official full-weight acceptance is pending.")
_add_training_feature_unsupported(
    "minimax_h3", "training_samples",
    "step-0 and periodic sampling are not implemented for MiniMax-H3; its training sample handler warns and returns None")
_add_training_feature_unsupported(
    "acestep", "training_samples",
    "step-0 and periodic audio previews are not wired for ACE-Step; its training sample handler warns and returns None")
_add_training_feature_unsupported(
    "yue2", "training_samples",
    "YuE2 training-time audio previews are not wired; generation remains available through the normal txt2aud endpoint")

# --- VAE --------------------------------------------------------------------
# --- VAE swap ---------------------------------------------------------------
# Evidence and remaining limits: VAE_SWAP_MIGRATION_DESIGN.md.
_add_training_feature_advisory(
    "moss_image", "vae_swap", "experimental",
    "MOSS paired Full VAE swaps require an unequipped native base and train_unet=true; packed weights need explicit materialization. Tiny CPU/CUDA tests cover calibration, parent IO, bundled/locator codec restoration, generation, continuation and inherited adapters. Legacy zero is refused. Official-weight swap quality and convergence remain unverified.",
    methods=["full_finetune"])
_add_training_feature_advisory(
    "ltx2", "vae_swap", "experimental",
    "LTX defaults to paired_spatial on the target spatial/temporal grid. Full fine-tuning requires an unquantized DiT, train_unet=true and a bundled RGB codec. Official full-weight training, optimizer continuation to step 5, codec/bridge and U-net restoration, and repeated API generation are verified. Image codecs use independent frames; supported video codecs have a causal first-frame contract. The audio codec is retained. The tested H3-codec swap produced a blue grid rather than recognizable objects; quality recovery and long-run throughput remain unverified.",
    methods=["full_finetune"])
_add_training_feature_advisory(
    "anima", "vae_swap", "experimental",
    "Anima paired_spatial uses the target-native grid and bundles its codec and bridges. Official 2.1B Full training, mid-epoch resume with 689 optimizer states, U-net coexistence, restoration and generation are verified with Qwen 2.1's 64ch/16x codec. Dense swapped generation retains coarse objects with blur; the default U-net initial output remains degraded. At 1024px/batch1/Adafactor without block swap, eight-update controls measured 1.789s native and 0.711s swap plus U-net. This does not establish convergence, quality recovery or long-buffer-refill throughput.",
    methods=["full_finetune"])
_add_training_feature_advisory(
    "ideogram4", "vae_swap", "experimental",
    "Ideogram defaults to paired_spatial on the target codec grid. Full fine-tuning requires ideogram4_train_uncond=true and plain dual-DiT Parameters. Both official FP8 DiTs were expanded to their native BF16 effective values, not recovered pre-quantization weights. Official Full training and step-2 resume restored 1060 optimizer states with none fresh; target-grid, codec/bridge and U-net restoration and API generation are verified. Initial dense and U-net swapped outputs lost recognizable objects. Quality recovery and sustained throughput remain unverified.",
    methods=["full_finetune"])
_add_training_feature_advisory(
    "minimax_h3", "vae_swap", "experimental",
    "H3 Full requires an unquantized DiT, train_unet=true, frozen text/image encoders, paired_spatial and a bundled target RGB codec. A fresh base must specify a VAE swap; native aligned Full checkpoints restore their codec and bridges. Official 20.1B Full API training, bundle restoration, target-native spatial/temporal grids, U-net coexistence and Adafactor GPU continuation to step 2 with 638 restored optimizer states (0 fresh) are verified. This does not establish other optimizers' GPU resume or quality recovery; unlearned H3-to-LTX generation does not yet preserve recognizable objects. The audio codec is retained.",
    methods=["full_finetune"])
_add_training_feature_advisory(
    "acestep", "vae_swap", "experimental",
    "ACE-Step defaults to paired_temporal on the replacement codec's native time grid. Unquantized full fine-tuning with train_unet=true and a bundled 48kHz stereo Oobleck codec is required. Calibration uses bounded audio windows from the run's dataset. RVQ, timbre and reference conditioning retain the original codec; decoder bridges and target codec identity are saved, restored and compatible with U-net topology. Small native-model integration is CPU-verified. The local official-derived 1.5 turbo DiT with author-released ScragVAE verifies two GPU Full updates, 480 optimizer states restored and 8-second API generation. ScragVAE retains 64 channels and hop1920, so this verifies codec replacement, not token reduction. Music quality, changed-hop official-codec training and long-run throughput remain unverified.",
    methods=["full_finetune"])
_add_training_feature_advisory(
    "sensenova", "vae_swap", "experimental",
    "SenseNova defaults to paired_spatial on the target-native grid, retaining the decoder, understanding tower and reference path. Full fine-tuning requires generation fm_modules enabled, including the learned bridges. Token width is checkpoint patch size times VAE scale. Official full-weight paired training, step-2 resume with 567 optimizer states and none fresh, bundled restoration, U-net coexistence and API generation are verified. Dense patched generation retains coarse objects with blur; U-net initial quality remains degraded. This does not establish quality recovery or sustained throughput. Legacy zero remains explicit; evidence is recorded in VAE_SWAP_MIGRATION_DESIGN.md.",
    methods=["full_finetune"])
for _a in ("sd15", "sdxl", "zimage", "krea2", "anima", "flux2", "lens", "minit2i", "sensenova", "ming_image_01", "qwen_image_21", "ideogram4", "sensenova_sdxl_chimera", "ltx2", "acestep", "minimax_h3", "moss_image"):
    _add_training_feature_unsupported(
        _a, "vae_swap",
        "a VAE swap resizes the backbone's latent input/output layers; LoRA trains neither and its save path persists neither, so the trained pieces would be lost (core/training/vae_swap.check_swap_method)",
        methods=["lora", "relora", "controlnet"])

# --- Required config values -------------------------------------------------
# SenseNova's training contract (SENSENOVA_TRAINING_DESIGN.md, "Full-parameter
# preflight contract" and "Packed batches"), applied by train_runner from the
# config alone before torch is imported. The first group is refused; the last
# two are overwritten, which is why they are declared -- an overwritten control
# is a user choice the run drops without saying so. None of them is a
# recommendation.
_add_training_required_value(
    "sensenova", "batch_size", 1,
    "a physical batch is one pixel tensor [B, 3, H, W] at one resolution and one noise scale, and only the bucket manager guarantees that every item in a batch shares a resolution, so batch_size > 1 is accepted ONLY with enable_bucketing. Without it the run is refused before the datasets are read. The prompts of a packed batch are not padded: each item's prefix is laid end to end along the sequence axis, so nothing about batch_size=1 is a limit of the encoder",
    unless={"enable_bucketing": True})
_add_training_required_value(
    "sensenova", "optimizer", "adafactor",
    "each update is applied from that parameter's own post-accumulate-grad hook, so the optimizer needs a per-parameter seam and state small enough to sit beside the dequantized bf16 half. Adafactor meets both unconditionally (0.002991 B/param, factored second moment). The two ring-buffer optimizers meet the second one only with optimizer_state_host_resident, which moves their 8-bit state to pinned host memory (measured 2.0 B/param for AdamW, 1.0 for Lion, i.e. 30.19 / 15.09 GiB pinned over both MoT halves) and leaves absmax on the GPU; without it they allocate a measured 2.031250 / 1.015625 B/param of GPU state (32.9 / 16.5 GB over both halves) beside the materialized bf16 weights, and the run is refused before the checkpoint loads. No step-wall comparison between them has been measured on this route",
    methods=["full_finetune"],
    values=["adafactor", "adamw8bit_ringbuffer", "lion8bit_ringbuffer"])
_add_training_required_value(
    "sensenova", "gradient_accumulation_steps", 1,
    "each gradient is freed as it is applied during backward, so none survives to be summed across backward passes",
    methods=["full_finetune"])
_add_training_required_value(
    "sensenova", "use_ema", False,
    "the EMA update is attached to the single optimizer.step() call site, which this route never reaches, so the shadow would never update",
    methods=["full_finetune"])
_add_training_required_value(
    "sensenova", "train_unet", True,
    "the generation branch is the artefact: SenseNovaLoRAAdapter refuses to save an understanding-only LoRA, since inference applies both branches from one file",
    methods=["lora"])
_add_training_required_value(
    "sensenova", "text_encoding_mode", "onthefly_gpu",
    "overwritten rather than refused: SenseNova's prompt encoder is the understanding branch of the same LLM that denoises, so the prompt prefix is built inside the training step and there is no separate encoder to swap or cache")
_add_training_required_value(
    "sensenova", "latent_encoding_mode", "onthefly_gpu",
    "overwritten rather than refused: natively the sample IS the [-1,1] RGB image and there is no VAE, so a disk cache or a swap buffer would only park full-resolution pixels. After a VAE swap there ARE latents to buffer, and the overwrite holds for a second reason instead: both buffered modes run their encode with the main model offloaded and then call _relocate_main_model_optimizer_state(device), which moves every optimizer state tensor of a trained parameter onto the GPU -- including the pinned host buffers optimizer_state_host_resident allocates, which is the condition the two ring-buffer optimizers are admitted under at all (a measured 15.09 / 30.19 GiB over both MoT halves) -- and, with sensenova_mot_phase_eviction off, would additionally move the 16.2B MoT model itself host-ward once per epoch and once per swap refill. Neither excursion has been measured on this route, and the run it would break is the only one that can carry a swap (vae_swap is full_finetune-only here)")

_add_training_required_value(
    "sensenova", "sensenova_train_fm_modules", True,
    "a VAE swap rebuilds the generation ViT's patch embed and the fm_head's output convolution, and both live in transformer.fm_modules -- which the default full fine-tune scope (the 294 decoder Linears per half) never optimises. Measured on two checkpoints of one run 4,960 steps apart, all 16 fm_modules tensors were byte-identical, so without this the two new layers would stay at their initialisation for the whole run",
    methods=["full_finetune"],
    unless={"vae_swap_source": ""})

_add_training_feature_unsupported(
    "sensenova", "vae",
    "SenseNova is pixel-space and has no VAE: there is nothing for the VAE dtype to apply to and nothing to bundle into a checkpoint")
_add_training_feature_unsupported(
    "yue2", "vae",
    "YuE2 trains only the AR score planner and keeps the frozen audio VAE off-device")
_add_training_feature_unsupported(
    "yue2", "vae_swap",
    "YuE2 ABC-planner training never enters the acoustic latent path, so replacing the audio VAE has no defined training effect")
_add_training_feature_advisory(
    "sensenova_sdxl_chimera", "vae_swap",
    "experimental",
    "Chimera uses paired_spatial on the target codec grid and bundles its RGB or RGBA codec, bridges and separate source/target flow statistics. RGB images enter RGBA codecs with opaque alpha. Full fine-tuning in the unet or joint stage is required. Polar v4 retains both coordinate tangent and time drift. Small native models verify calibration, generation, restoration and optimizer continuation. An official-source V4 warm-start verifies two GPU Full updates, optimizer restoration and API generation with a Qwen 2.1 codec. Conditioning remains unaligned; its initial output is noise-like, and quality recovery is unverified.",
    methods=["full_finetune"])

# --- Layer-wise LR decay ----------------------------------------------------
# `lr_layer_decay` scales a param group by the depth of the block its
# parameters sit in, and depth comes from ArchHandler.depth_blocks -- the same
# forward-ordered block list each DiT arch hands its block-swap conductor. The
# U-Net architectures return None there: their encoder blocks feed decoder
# blocks through skip connections, so "how deep is this block" has no single
# answer and any number assigned to it would be a choice, not a fact.
for _a in ("sd15", "sdxl", "sensenova_sdxl_chimera"):
    _add_training_feature_unsupported(
        _a, "lr_layer_decay",
        "layer-wise LR decay needs the blocks in one forward order to measure depth on; a U-Net's down blocks, mid block and up blocks are joined by skip connections, so its blocks have no total order by depth (arch/sd15.py and arch/sdxl.py leave ArchHandler.depth_blocks at its None default)")

# --- REPA (representation alignment) ----------------------------------------
# REPA needs a block whose output is a full image grid, exposed by
# `ArchHandler.repa_tap` and stashed by that architecture's own block loop (or,
# on the conv U-Nets, by a forward hook on the tapped block). The trainer
# refuses `repa_enable` for every architecture that does not answer it
# (core/training/repa.py::refuse_repa), and this table is what keeps the control
# from being offered in the first place. Every entry here has a REASON OF ITS
# OWN mirroring `repa.REPA_REFUSALS`; a future architecture with neither gets
# the generic "not wired yet" below.
# repa_anima_tap_test.py asserts this set and the handlers' say the same thing.
_REPA_UNSUPPORTED_REASONS = {
    "acestep": "ACE-Step is audio: its sequence is a 1-D time axis with no spatial token grid, so there is no grid to align an image encoder's per-patch features to. Undefined for it, not merely expensive",
    "ltx2": "REPA is held back for LTX-2.3: the frozen image teacher would have to encode every frame of every clip on every step, and the transformer trunk is shared with the audio stream, so the alignment term would also steer weights that produce audio",
    "minimax_h3": "REPA is held back for MiniMax-H3: per-frame teacher cost as for LTX-2.3, a trunk shared with audio, and a packed sequence that interleaves condition frames with the frames being generated, so a tap returns rows the image teacher has no target for",
    "zimage": "Z-Image's REPA tap is DEFERRED, not impossible: it needs a vendor edit to its block loop plus the text-prefix slice Krea 2 and Ideogram 4 took, and no base checkpoint is available here to measure the row order against. Held until there is demand for it",
    "flux2": "FLUX.2's REPA tap is DEFERRED, not impossible: its 8 dual-stream and 48 single-stream blocks are two different tap shapes in one depth axis, on top of a packed text+image sequence, and no base checkpoint is available here to measure the row order against. Held until there is demand for it",
}

# The phrase each reason above shares with `repa.REPA_REFUSALS`, whose own copy
# of this dict is checked the same way at import. Being a paraphrase is what the
# two are allowed to be; describing a DIFFERENT fact is what this forbids. Only
# a test can compare the two dicts: base_trainer imports THIS module, so
# importing core.training back would close the cycle -- repa_lens_tap_test.py
# pins them equal.
_REPA_REFUSAL_MARKERS = {
    "acestep": "1-D time axis",
    "ltx2": "shared with the audio stream",
    "minimax_h3": "packed sequence",
    "zimage": "DEFERRED, not impossible",
    "flux2": "two different tap shapes",
}
for _a, _marker in _REPA_REFUSAL_MARKERS.items():
    if _marker not in _REPA_UNSUPPORTED_REASONS[_a]:
        raise RuntimeError(
            f"_REPA_UNSUPPORTED_REASONS['{_a}'] no longer states {_marker!r}, "
            f"which is the phrase it shares with core/training/repa.py's "
            f"REPA_REFUSALS entry for the same architecture.")

for _a in sorted(TRAINING_DECLARED_ARCHS
                 - {"minit2i", "anima", "lens", "krea2", "ideogram4", "sensenova",
                    "sd15", "sdxl", "sensenova_sdxl_chimera", "iris_3b", "moss_image"}):
    _add_training_feature_unsupported(
        _a, "repa",
        _REPA_UNSUPPORTED_REASONS.get(_a) or
        "REPA reads a chosen block's image-token grid, which each architecture has to expose itself (ArchHandler.repa_tap plus a block loop that stashes the stream); this one is not wired yet, and the trainer refuses repa_enable rather than accepting it and ignoring it")


# ---------------------------------------------------------------------------
# CFG null-alignment stage, mirroring ArchHandler.cfg_null_stage
# ---------------------------------------------------------------------------
# Which stage an architecture's training path can construct its INFERENCE CFG
# uncond condition at: None (it cannot), "collated" (rewrite already-encoded,
# batched conditioning), "encode" (build a distinct prefix), or "caption"
# (encode an ordinary empty caption through the same prompt path).
#
# A restatement of `core.training.arch.base_arch.ArchHandler.cfg_null_stage`,
# for the same reason TRAINING_DECLARED_ARCHS restates ARCH_REGISTRY: this
# module cannot import the trainer package. `cfg_null_resolver_test.py` pins the
# two against each other.
#
# An architecture is enabled by its HANDLER declaring a stage, with this mirror
# and the unsupported entries below following it.
_CFG_NULL_STAGES: Dict[str, str] = {
    # These shared-model CFG branches encode an empty caption through the same
    # prompt path as a nonempty one. Distilled variants are refused at run start.
    **{arch: "caption" for arch in (
        "sd15", "sdxl", "zimage", "anima", "flux2", "krea2",
        "qwen_image_21", "ltx2", "iris_3b", "moss_image",
    )},
    # MiniT2I's inference uncond branch is `u_text=text, u_mask=zeros_like(mask)`
    # and MMJiT.forward replaces every masked text row with the learned
    # mask_token, so the aligned null is a rewrite of the collated text MASK
    # alone (core/models/minit2i/minit2i_pipeline_ops.py::_predict_x0_cfg).
    "minit2i": "collated",
    "ming_image_01": "collated",
    # Lens's inference uncond branch, when every negative is blank, is
    # `neg_features = [f.new_zeros(f.shape) for f in pos_features]` with
    # `neg_mask = torch.zeros_like(pos_mask, dtype=torch.bool)` at the POSITIVE's
    # own sequence length (core/models/lens/lens_pipeline_ops.py::encode_prompt),
    # so the aligned null is a rewrite of the collated features and mask.
    "lens": "collated",
    # SenseNova's inference uncond branch is a DIFFERENT PROMPT, not a rewrite
    # of an encoded one: `_build_t2i_query(negative_prompt, append_text="<img>")`
    # with no system_message (the neo1_0 template's own message is empty and its
    # MPT formatter emits no system block), against training's
    # SYSTEM_MESSAGE_FOR_GEN plus a think suffix. Its length also lands in every
    # image token's t coordinate via `_build_t2i_image_indexes`, so the null has
    # to be built while encoding the item
    # (core/models/sensenova/sensenova_pipeline_ops.py::encode_prompt).
    "sensenova": "encode",
    "sensenova_sdxl_chimera": "caption",
}
CFG_NULL_STAGE_BY_ARCH: Dict[str, Optional[str]] = {
    arch: _CFG_NULL_STAGES.get(arch) for arch in sorted(TRAINING_DECLARED_ARCHS)
}

_CFG_NULL_ABSENT_REASON = (
    "the trainer cannot build this architecture's inference CFG uncond "
    "condition, so a per-sample drop rate against it has no defined meaning "
    "here; whole-caption dropout on the dataset is a different mechanism and "
    "stays available")
for _a, _stage in CFG_NULL_STAGE_BY_ARCH.items():
    if _stage is None:
        _add_training_feature_unsupported(_a, "cfg_uncond_drop",
                                          _CFG_NULL_ABSENT_REASON)

GUIDANCE_LOSS_ARCHS = frozenset({"iris_3b", "moss_image", "qwen_image_21", "ming_image_01", "anima", "zimage", "krea2", "flux2",
                                 "sensenova_sdxl_chimera", "ltx2", "lens", "minit2i",
                                 "sd15", "sdxl", "ideogram4", "sensenova"})
_GUIDANCE_LOSS_REFUSALS = {
    "minimax_h3": "guidance-distilled: inference has no CFG uncond branch to extrapolate from",
    "acestep": "guidance-distilled: inference has no CFG uncond branch to extrapolate from",
    "yue2": "no diffusion CFG training path",
}
for _a in sorted(TRAINING_DECLARED_ARCHS - GUIDANCE_LOSS_ARCHS):
    _add_training_feature_unsupported(_a, "guidance_loss", _GUIDANCE_LOSS_REFUSALS.get(
        _a, "the guidance-target loss is not wired into this architecture's training step yet"))


# Coverage invariants (same style as core.training.arch's _EXPECTED_ARCH_KEYS):
# every declaration names a known architecture, a known feature/method, and a
# known training method in its scope. That ARCH_REGISTRY itself is fully covered
# by TRAINING_DECLARED_ARCHS is asserted in tests/training_capability_test.py,
# which can afford to import the trainer package.
assert set(TRAINING_UNSUPPORTED) <= TRAINING_DECLARED_ARCHS, (
    f"TRAINING_UNSUPPORTED names undeclared archs: "
    f"{set(TRAINING_UNSUPPORTED) - TRAINING_DECLARED_ARCHS}")
for _arch, _methods in TRAINING_UNSUPPORTED.items():
    assert set(_methods) <= set(TRAINING_METHODS), (
        f"TRAINING_UNSUPPORTED[{_arch}] names unknown training methods: "
        f"{set(_methods) - set(TRAINING_METHODS)}")
assert set(TRAINING_FEATURE_UNSUPPORTED) <= TRAINING_DECLARED_ARCHS, (
    f"TRAINING_FEATURE_UNSUPPORTED names undeclared archs: "
    f"{set(TRAINING_FEATURE_UNSUPPORTED) - TRAINING_DECLARED_ARCHS}")
assert set(TRAINING_FEATURE_LABELS) == set(TRAINING_FEATURE_PARAMS), (
    "every training feature needs both a label and its arming parameter keys")
for _arch, _features in TRAINING_FEATURE_UNSUPPORTED.items():
    for _feature, _entry in _features.items():
        assert _feature in TRAINING_FEATURE_PARAMS, (
            f"TRAINING_FEATURE_UNSUPPORTED[{_arch}] names unknown feature {_feature!r}")
        assert set(_entry.get("methods", TRAINING_METHODS)) <= set(TRAINING_METHODS), (
            f"TRAINING_FEATURE_UNSUPPORTED[{_arch}][{_feature}] scopes unknown "
            f"training methods")
assert set(TRAINING_SAMPLE_SUPPORTED_PARAMS) == set(TRAINING_DECLARED_ARCHS), (
    "TRAINING_SAMPLE_SUPPORTED_PARAMS must declare every training architecture")
assert set(TRAINING_SAMPLE_NOTES) <= TRAINING_DECLARED_ARCHS, (
    "TRAINING_SAMPLE_NOTES names an undeclared training architecture")
assert set(TRAINING_REQUIRED_VALUES) <= TRAINING_DECLARED_ARCHS, (
    f"TRAINING_REQUIRED_VALUES names undeclared archs: "
    f"{set(TRAINING_REQUIRED_VALUES) - TRAINING_DECLARED_ARCHS}")
for _arch, _params in TRAINING_REQUIRED_VALUES.items():
    for _param, _entry in _params.items():
        assert set(_entry.get("methods", TRAINING_METHODS)) <= set(TRAINING_METHODS), (
            f"TRAINING_REQUIRED_VALUES[{_arch}][{_param}] scopes unknown "
            f"training methods")
        # A lift condition a client cannot read off the run's config is one it
        # can never satisfy.
        for _lift in _entry.get("unless", {}):
            assert _lift in TRAINING_DEFAULTS, (
                f"TRAINING_REQUIRED_VALUES[{_arch}][{_param}]['unless'] names "
                f"{_lift!r}, which is not a training parameter")
            assert _lift != _param, (
                f"TRAINING_REQUIRED_VALUES[{_arch}][{_param}]['unless'] "
                f"conditions the parameter on itself")
        # A parameter whose whole mechanism is declared missing must not also be
        # given a required value: the two tables would then both own it. Asked
        # per METHOD, because both tables scope by method and disjoint scopes own
        # nothing in common -- SenseNova's fm_modules option is refused for LoRA
        # (nothing to act on) and required for a full fine-tune that swaps VAE.
        _req_methods = set(_entry.get("methods", TRAINING_METHODS))
        for _feature, _keys in TRAINING_FEATURE_PARAMS.items():
            _unsupported = TRAINING_FEATURE_UNSUPPORTED.get(_arch, {}).get(_feature)
            assert not (_param in _keys and _unsupported is not None
                        and _req_methods & set(_unsupported.get(
                            "methods", TRAINING_METHODS))), (
                f"TRAINING_REQUIRED_VALUES[{_arch}][{_param}] restates "
                f"TRAINING_FEATURE_UNSUPPORTED[{_arch}][{_feature}]")
            assert not (_param in _keys
                        and _feature in TRAINING_FEATURE_ADVISORY.get(_arch, {})), (
                f"TRAINING_REQUIRED_VALUES[{_arch}][{_param}] pins a parameter "
                f"TRAINING_FEATURE_ADVISORY[{_arch}][{_feature}] presents as a "
                f"choice")
assert set(TRAINING_FEATURE_ADVISORY) <= TRAINING_DECLARED_ARCHS, (
    f"TRAINING_FEATURE_ADVISORY names undeclared archs: "
    f"{set(TRAINING_FEATURE_ADVISORY) - TRAINING_DECLARED_ARCHS}")
for _arch, _features in TRAINING_FEATURE_ADVISORY.items():
    for _feature, _entry in _features.items():
        assert _feature in TRAINING_FEATURE_PARAMS, (
            f"TRAINING_FEATURE_ADVISORY[{_arch}] names unknown feature {_feature!r}")
        assert _entry["level"] in TRAINING_ADVISORY_LEVELS, (
            f"TRAINING_FEATURE_ADVISORY[{_arch}][{_feature}] has unknown level "
            f"{_entry['level']!r}")
        assert set(_entry.get("methods", TRAINING_METHODS)) <= set(TRAINING_METHODS), (
            f"TRAINING_FEATURE_ADVISORY[{_arch}][{_feature}] scopes unknown "
            f"training methods")
        # THE PARTITION. "the mechanism is absent" and "the mechanism is here,
        # and here is what it costs" are opposite claims about the same
        # question; holding both is the three-answers-to-one-question failure
        # this axis was added to end. Both tables scope by method, so the
        # question is (arch, feature, METHOD): sensenova's vae_swap is absent
        # under LoRA -- which trains and saves none of the layers it rebuilds --
        # and present-with-costs under a full fine-tune. The assertion fires
        # when the two scopes actually intersect.
        _unsupported = TRAINING_FEATURE_UNSUPPORTED.get(_arch, {}).get(_feature)
        if _unsupported is not None:
            _adv_methods = set(_entry.get("methods", TRAINING_METHODS))
            _uns_methods = set(_unsupported.get("methods", TRAINING_METHODS)
                               if isinstance(_unsupported, dict) else TRAINING_METHODS)
            assert not (_adv_methods & _uns_methods), (
                f"{_arch}/{_feature} is declared both unsupported and advisory "
                f"for {sorted(_adv_methods & _uns_methods)}")
assert set(CFG_NULL_STAGE_BY_ARCH) == set(TRAINING_DECLARED_ARCHS), (
    "CFG_NULL_STAGE_BY_ARCH must answer for every declared architecture: an "
    "arch missing from it would silently read as 'no stage' with no entry in "
    "TRAINING_FEATURE_UNSUPPORTED, i.e. a control the UI offers and the route "
    "refuses")
for _arch, _stage in CFG_NULL_STAGE_BY_ARCH.items():
    assert _stage in (None, "collated", "encode", "caption"), (
        f"CFG_NULL_STAGE_BY_ARCH[{_arch}] = {_stage!r} is not a stage")
    assert (_stage is None) == (
        "cfg_uncond_drop" in TRAINING_FEATURE_UNSUPPORTED.get(_arch, {})), (
        f"{_arch}: cfg_null_stage and the cfg_uncond_drop capability entry "
        f"disagree")


def training_feature_unsupported_reason(arch: Optional[str], feature: str,
                                        method: Optional[str] = None) -> Optional[str]:
    """Why ``feature`` cannot run for ``arch`` (under ``method``), else None.

    An unknown/None arch answers None -- absent means supported, so a newly
    added architecture keeps every control rather than losing it silently.
    """
    entry = (TRAINING_FEATURE_UNSUPPORTED.get(arch or "") or {}).get(feature)
    if not entry:
        return None
    methods = entry.get("methods")
    if methods and method is not None and method not in methods:
        return None
    return entry["reason"]


def training_feature_advisories(arch: Optional[str],
                                method: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """What ``arch`` says ABOUT features it does implement: feature -> entry.

    Never a refusal and never a hide: a caller shows the control and the
    ``reason`` beside it. Empty for an unknown/None arch.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for feature, entry in (TRAINING_FEATURE_ADVISORY.get(arch or "") or {}).items():
        methods = entry.get("methods")
        if methods and method is not None and method not in methods:
            continue
        out[feature] = {"level": entry["level"], "reason": entry["reason"]}
    return out


def _requirement_is_lifted(unless: Dict[str, Any], config: Dict[str, Any]) -> bool:
    """Every pair in ``unless`` holds in ``config``. Bools compare by identity:
    an unparsed ``"true"`` leaves the requirement standing rather than lifting
    it on a value the runner has not normalized yet."""
    for key, wanted in unless.items():
        current = config.get(key)
        if isinstance(wanted, bool):
            if current is not wanted:
                return False
        elif current != wanted:
            return False
    return True


def training_required_values(arch: Optional[str],
                             method: Optional[str] = None,
                             config: Optional[Dict[str, Any]] = None,
                             ) -> Dict[str, Dict[str, Any]]:
    """The config values ``arch`` requires under ``method``: param -> entry.

    "Requires" covers both enforcement shapes the runner uses -- refusing a
    different value, and overwriting it. Empty for an unknown/None arch: absent
    means unconstrained, so a newly added architecture keeps every control at
    its own default.

    ``config``, when given, resolves the conditional entries against a run: one
    whose ``unless`` already holds is dropped, because it constrains that run in
    no way. Without it they are returned carrying their ``unless``, and the
    caller decides -- presenting one as an unconditional pin is wrong.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for param, entry in (TRAINING_REQUIRED_VALUES.get(arch or "") or {}).items():
        methods = entry.get("methods")
        if methods and method is not None and method not in methods:
            continue
        unless = entry.get("unless")
        if unless and config is not None and _requirement_is_lifted(unless, config):
            continue
        out[param] = {"value": entry["value"], "reason": entry["reason"]}
        if entry.get("values"):
            out[param]["values"] = list(entry["values"])
        if unless:
            out[param]["unless"] = dict(unless)
    return out


# ---------------------------------------------------------------------------
# CHAIN_CONTEXT[arch] = what a long-form video CHAIN's continuation segments can
# receive from their predecessor on that architecture (design §7.1), plus a
# `variants` map for the facts that differ per loaded transformer variant.
#
# Served as `chain_context` by GET /schema/arch-capabilities and used by
# POST /video-chain/plan|validate to refuse an unadvertised mode with a 400
# (design §7.7). It is deliberately NOT part of `video_constraints`: that block
# is a verbatim serialisation of `TemporalSpec`, which has no variant dimension,
# while `chain_supports_reference_video` is true for MiniMax-H3's `ref2va`
# transformer and false for `fl2va` with the same `TemporalSpec`.
#
# `chain_context_min_frames`/`chain_context_max_frames` count PIXEL frames of
# the preceding segment that the advertised modes condition on, and they bound
# the `continuation_overlap_frames` a mode that PINS an overlap accepts. They do
# not describe `boundary_frame`: its shared anchor is a first-frame
# conditioning, not an overlap request, and it takes no length at all. A value
# is only meaningful on a video-VAE group boundary, i.e. it must be a cumulative
# sum of `video_constraints[arch].latent_chunk_pattern` -- for MiniMax-H3's
# (1, 4, 4, 4, 4) those are 1, 5, 9, 13, 17, 18, 22, ... (the pattern CYCLES).
# The pattern is already served next to this block and is the ONE enumerator;
# this module does not restate the list.

# The shortest `pinned_tail` overlap MiniMax-H3 serves. MEASURED (P-VC-1,
# design §7.2b): a 1-frame pin hands the model a motionless still as "observed
# video", and it can read that as a static scene -- the generated span froze
# outright on 1 seed in 4, and diverged systematically less than the anchor even
# when it did not (24.1 vs 31.0). The collapse is gone by 5 (32.1) and 17 (29.6).
# A 1-frame pin is therefore NOT a cheap equivalent of `boundary_frame`, which
# stays its own mode; asking for one is refused rather than snapped up.
MINIMAX_H3_PINNED_TAIL_MIN_FRAMES = 5

# The longest `pinned_tail` overlap MiniMax-H3 serves: one full cycle of its
# chunk pattern, and the top of the 5/17 comparison the mode exists to make.
# It is a REFUSAL bound, not a clamp -- a longer pin is unmeasured, and it also
# keeps every advertised overlap far below the shortest generated span (124), so
# a pin can never claim the whole clip.
MINIMAX_H3_PINNED_TAIL_MAX_FRAMES = 17

# --- `motion_preroll` (design §7.3) -----------------------------------------
# The pre-roll is REGENERATED and discarded, and the model reads it through
# sparse keyframe ANCHORS rather than through pinned rows, so none of the
# pinned-tail numbers above transfer to it and it carries its own bounds.
#
# The pre-roll needs no VAE-group alignment: an anchor addresses a pixel frame
# directly (`h3_pipeline_ops._anchor_rotary_time`: "There is no grid to snap an
# anchor to"), unlike a pin, which conditions a latent frame whole.
#
# FLOOR 2, and it is STRUCTURAL, not the measured 5 above: two anchors need two
# distinct frames (`generation_utils.plan_keyframe_placements` refuses two
# anchors on one frame). The 5-frame pin floor is a property of PINNING -- the
# same P-VC-1 run is what showed a 1-frame pin is not an anchor -- so importing
# it here would be borrowing a measurement made about the other mechanism.
MINIMAX_H3_MOTION_PREROLL_MIN_FRAMES = 2
# CEILING 17: a REFUSAL bound. It matches `pinned_tail`'s top so the two
# comparison arms can be run over the same context lengths, and it keeps the
# discarded pre-roll under 17 of the shortest generated span this arch has
# (`MINIMAX_H3_TEMPORAL.min_frames` = 124). Longer is unmeasured.
MINIMAX_H3_MOTION_PREROLL_MAX_FRAMES = 17
# Two anchors is the point of the mode: one anchor carries no direction, and a
# request for one is `boundary_frame` plus frames thrown away.
MINIMAX_H3_MOTION_PREROLL_MIN_ANCHORS = 2
# Four is where this integration stops. Each anchor reserves `rows_per_frame`
# conditioning rows carried on EVERY denoise step
# (`h3_pipeline_ops.build_packed_layout`: `num_condition_rows =
# len(keyframe_anchors) * rows_per_frame`), so the cost is linear in the count,
# and the model card documents at most two anchors -- `plan_keyframe_placements`
# already reports anything above 2 as an undocumented shape. More than 4 is
# refused rather than accepted untested.
MINIMAX_H3_MOTION_PREROLL_MAX_ANCHORS = 4

CHAIN_CONTEXT: Dict[str, Dict[str, Any]] = {
    # MiniMax-H3: a continuation is POST /generate/outpaint/video with
    # `extend_forward`, which hands the model the preserved clip's last frame as
    # the generated span's first-frame anchor and concatenates the preserved
    # frames back untouched (core/pipeline_backends/minimax_h3.py:866-876). That
    # is exactly one frame of visual context, and one frame is latent frame 0's
    # whole coverage, so it is VAE-aligned by construction.
    #
    # `pinned_tail` widens that to `continuation_overlap_frames` frames by
    # pinning the preserved tail as the generated clip's own leading latent
    # frames -- the temporal-inpaint mechanism, reused rather than rebuilt. It
    # rides the arch-level entry because the pin and a reference block claim the
    # same conditioning prefix, so it is fl2va's and not ref2va's. Its min/max
    # bound the pin, not the anchor: `boundary_frame` is a separate mode and
    # keeps its single anchor frame whatever these say.
    #
    # `motion_preroll` shares the same overlap arithmetic but conditions on it
    # differently: the overlap is regenerated with several of the predecessor's
    # frames placed on it as keyframe anchors, and then discarded. It rides the
    # arch-level entry for the same reason `pinned_tail` does -- an anchor and a
    # reference block claim the same conditioning prefix.
    "minimax_h3": {
        "chain_continuation_modes": ["boundary_frame", "pinned_tail", "motion_preroll"],
        "chain_context_min_frames": MINIMAX_H3_PINNED_TAIL_MIN_FRAMES,
        "chain_context_max_frames": MINIMAX_H3_PINNED_TAIL_MAX_FRAMES,
        # TRUE since the outpaint route gained `continuation_mode:
        # motion_preroll`, which places the anchors through the same
        # index-addressable keyframe conditioning /generate/img2vid uses
        # (`keyframe_placement` above). The mode is unmeasured and opt-in; this
        # flag says the placement EXISTS here, not that it is better.
        "chain_supports_sparse_motion_anchors": True,
        # The pre-roll's own bounds. Separate from `chain_context_min/max_frames`
        # because a pre-roll is not a pin: it needs no VAE-group alignment (any
        # integer in range is addressable) and its floor is structural rather
        # than measured. Null on an architecture/variant that does not advertise
        # the mode.
        "chain_motion_preroll_min_frames": MINIMAX_H3_MOTION_PREROLL_MIN_FRAMES,
        "chain_motion_preroll_max_frames": MINIMAX_H3_MOTION_PREROLL_MAX_FRAMES,
        "chain_motion_preroll_min_anchors": MINIMAX_H3_MOTION_PREROLL_MIN_ANCHORS,
        "chain_motion_preroll_max_anchors": MINIMAX_H3_MOTION_PREROLL_MAX_ANCHORS,
        "chain_supports_reference_video": False,
        "chain_supports_exact_prefix": True,
        "variants": {
            # ref2va only: the preserved clip's own trailing
            # min(preserved, generated_span) frames become an automatic video
            # reference on top of the boundary anchor
            # (`build_outpaint_references`, core/pipeline_backends/
            # minimax_h3.py:88-147; the route forces the 22-frame reference
            # floor). fl2va was never trained to read reference rows
            # (routes.py:4815-4822), so it stays on the arch-level entry.
            #
            # No `pinned_tail` here: NOT because the builder has no opening for
            # a pin -- `build_ref2va_packed_layout` gained `pinned_video_frames`
            # / `pinned_audio_latents` (h3_pipeline_ops.py, MiniMax-H3 inpaint x
            # reference design, Option B) and does return a permutation for
            # them now, AND `resolve_minimax_h3_inpaint_reference_gate`'s
            # `ref2va` row is OPEN as of phase B-3-open (opened at the repo
            # owner's instruction ahead of Gate registration (B)'s §6.2 GPU
            # arms, which have not run) -- so `/generate/inpaint/video` itself
            # no longer refuses this partition. What remains true, and what
            # actually keeps `pinned_tail` off this list, is that this
            # partition's interior-pin hold is UNMEASURED (fl2va's own pin is
            # measured: preserved-span RMS 3.12, VAE floor 3.15, control 75.69,
            # `minimax_h3_ti_probe_results.md`; ref2va's is not, and every
            # generation that reaches it carries a
            # `minimax_h3_undocumented_conditioning` warning saying so) AND no
            # chaining wiring for it exists on this outpaint continuation path
            # regardless -- the open endpoint is `/generate/inpaint/video`
            # directly, not this chain mode. No `motion_preroll` either, for
            # the same reason as before: this partition's continuation already
            # spends its conditioning prefix on the automatic tail reference
            # (`build_outpaint_references`), and a pre-roll's anchors on top
            # of it is a shape nothing has measured.
            "ref2va": {
                "chain_continuation_modes": ["boundary_frame"],
                "chain_context_min_frames": 1,
                "chain_context_max_frames": 1,
                "chain_supports_sparse_motion_anchors": False,
                "chain_motion_preroll_min_frames": None,
                "chain_motion_preroll_max_frames": None,
                "chain_motion_preroll_min_anchors": None,
                "chain_motion_preroll_max_anchors": None,
                "chain_supports_reference_video": True,
                "chain_supports_exact_prefix": True,
            },
            # hybrid: an fl2va base carrying ref2va AdaLN blocks. It generates
            # on /generate/txt2vid and nowhere else -- the A/B that released it
            # compared single prompt-only clips -- so nothing about chaining it
            # is measured. It needs an entry of its own
            # BECAUSE the fallback in `chain_context_for` is the arch-level
            # entry, which would advertise fl2va's `pinned_tail` and
            # `motion_preroll` to it. `boundary_frame` is the floor of what an
            # entry can say -- `chain_context_payload` refuses an entry that
            # advertises no implemented mode -- not a claim that a chain works.
            "hybrid": {
                "chain_continuation_modes": ["boundary_frame"],
                "chain_context_min_frames": 1,
                "chain_context_max_frames": 1,
                "chain_supports_sparse_motion_anchors": False,
                "chain_motion_preroll_min_frames": None,
                "chain_motion_preroll_max_frames": None,
                "chain_motion_preroll_min_anchors": None,
                "chain_motion_preroll_max_anchors": None,
                "chain_supports_reference_video": False,
                "chain_supports_exact_prefix": True,
            },
        },
    },
    # LTX-2.3: a continuation places the whole accumulated clip as one
    # `LTX2VideoCondition` (core/pipeline_backends/ltx2.py:1151) and pastes the
    # input back frame-exact afterwards (:1250). The chain's shared-anchor
    # arithmetic still subtracts one frame per segment, so `boundary_frame` is
    # the mode the manifest is planned under, but the model is conditioned on
    # the ENTIRE preserved prefix rather than on one frame -- which is what the
    # unbounded `chain_context_max_frames` records. It is not selectable: this
    # architecture has no way to hand it less.
    "ltx2": {
        "chain_continuation_modes": ["boundary_frame"],
        "chain_context_min_frames": 1,
        "chain_context_max_frames": None,
        "chain_supports_sparse_motion_anchors": False,
        "chain_motion_preroll_min_frames": None,
        "chain_motion_preroll_max_frames": None,
        "chain_motion_preroll_min_anchors": None,
        "chain_motion_preroll_max_anchors": None,
        "chain_supports_reference_video": False,
        "chain_supports_exact_prefix": True,
        "variants": {},
    },
}


def adapter_families_payload() -> Dict[str, Dict[str, Any]]:
    """The `adapter_families` block of GET /schema/arch-capabilities.

    Read from `core.adapters.capability` -- its two tables are the ONE place a
    family is enabled, and both the refusal text and the block-swap verdict come
    from the functions the engine refuses with, so this cannot advertise a
    family the engine would refuse. There is no mirrored table here to drift.

    TWO AXES. `supported`/`unsupported` are what GENERATES; `trainable`/
    `untrainable` are what a training run may construct and save. They differ,
    and a UI that offered the generation set as training choices would offer
    runs that are refused before the model loads.
    """
    from core.adapters.capability import (ADAPTER_PAIRS, AFTER_SPLIT,
                                          BEFORE_SPLIT,
                                          BLOCK_SWAP_ADAPTER_ORDER,
                                          BLOCK_SWAP_REFUSAL_CODE,
                                          BLOCK_SWAP_WARNING_CODE,
                                          PACKED_WITH_BLOCK,
                                          ENABLED_ADAPTER_PAIRS,
                                          TRAINABLE_ADAPTER_PAIRS,
                                          adapter_refusal_reason,
                                          adapter_training_refusal_reason,
                                          training_block_swap_moves_bare_parameters)
    from core.adapters.spec import FAMILY_NAMES

    # Legacy Linear-selective offloaders can strand bare LyCORIS factors; the
    # hook conductor instead packs every recursive parameter with its block.
    # This dict is POLICY, not a read: it restates the consequence
    # `AdapterSession` draws from each order (refuse vs advise). Pinned by
    # `adapter_type_api_cheap_test.test_block_swap_effect_follows_the_declared_install_order`.
    block_swap_effect = {
        AFTER_SPLIT: ("refused", BLOCK_SWAP_REFUSAL_CODE),
        BEFORE_SPLIT: ("not_offloaded", BLOCK_SWAP_WARNING_CODE),
        PACKED_WITH_BLOCK: ("offloaded", None),
    }

    payload: Dict[str, Dict[str, Any]] = {}
    for arch, supported in ENABLED_ADAPTER_PAIRS.items():
        entry: Dict[str, Any] = {
            "training_block_swap_bare_parameters": training_block_swap_moves_bare_parameters(arch),
            "supported": [FAMILY_NAMES[pair] for pair in ADAPTER_PAIRS
                          if pair in supported],
            "unsupported": {
                FAMILY_NAMES[pair]: adapter_refusal_reason(arch, *pair)
                for pair in ADAPTER_PAIRS if pair not in supported
            },
            "trainable": [FAMILY_NAMES[pair] for pair in ADAPTER_PAIRS
                          if pair in TRAINABLE_ADAPTER_PAIRS.get(arch, ())],
            "untrainable": {
                FAMILY_NAMES[pair]: adapter_training_refusal_reason(arch, *pair)
                for pair in ADAPTER_PAIRS
                if pair not in TRAINABLE_ADAPTER_PAIRS.get(arch, ())
            },
        }
        order = BLOCK_SWAP_ADAPTER_ORDER.get(arch)
        if order is not None:
            effect, code = block_swap_effect.get(order, ("not_applicable", None))
            entry["block_swap"] = {"order": order, "effect": effect, "code": code}
        payload[arch] = entry
    return payload


def chain_context_payload() -> Dict[str, Dict[str, Any]]:
    """The `chain_context` block of GET /schema/arch-capabilities.

    `chain_default_continuation_mode` is filled in here rather than written into
    the table: the default lives in `VIDEO_CHAIN_DEFAULTS["continuation_mode"]`
    (the single source of truth for API defaults), and an architecture that does
    not advertise it falls back to its own first advertised mode.
    """
    from api.param_defaults import VIDEO_CHAIN_DEFAULTS
    # The set of modes that EXIST. An architecture may advertise a subset of it
    # and never a value outside it -- `openapi.yaml`'s `continuation_mode` enum
    # is the wider wire vocabulary (it names the Phase-B candidates so they can
    # be refused by name), and advertising one of those here would be promising
    # a mode no code implements.
    from core.inference.video_chain_context import CONTINUATION_MODES

    requested_default = VIDEO_CHAIN_DEFAULTS["continuation_mode"]

    def _entry(spec: Dict[str, Any]) -> Dict[str, Any]:
        modes = [m for m in spec["chain_continuation_modes"] if m in CONTINUATION_MODES]
        if not modes:
            raise RuntimeError(
                "chain_context advertises no implemented continuation mode; "
                f"CHAIN_CONTEXT lists {spec['chain_continuation_modes']}, implemented: {CONTINUATION_MODES}"
            )
        out = {k: v for k, v in spec.items() if k != "variants"}
        out["chain_continuation_modes"] = modes
        out["chain_default_continuation_mode"] = (
            requested_default if requested_default in modes else modes[0]
        )
        return out

    payload: Dict[str, Dict[str, Any]] = {}
    for arch, spec in CHAIN_CONTEXT.items():
        entry = _entry(spec)
        entry["variants"] = {
            name: _entry(vspec) for name, vspec in (spec.get("variants") or {}).items()
        }
        payload[arch] = entry
    return payload


def chain_context_for(arch: Optional[str],
                      variant: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The chain-context capability of ``arch`` (``variant`` where it differs).

    None for an architecture that cannot be chained at all. A variant with no
    entry of its own answers with the ARCHITECTURE-LEVEL entry -- which is the
    widest one this architecture advertises, not a conservative default. A
    variant that serves less than the architecture (MiniMax-H3's `ref2va` and
    `hybrid`) must therefore carry its own entry; leaving it out advertises
    capabilities it does not have.
    """
    entry = chain_context_payload().get(arch or "")
    if entry is None:
        return None
    key = (variant or "").strip().lower()
    return entry["variants"].get(key, entry)


def video_constraints_payload(*, codec_contracts=None) -> Dict[str, Dict[str, Any]]:
    """The `video_constraints` block of GET /schema/arch-capabilities.

    Serialises each video architecture's ``TemporalSpec`` (the same table route
    validation snaps against) so a client can build a valid clip-length list
    from the backend's own rule instead of hardcoding one. Non-video
    architectures are absent from the map rather than present with nulls.
    """
    from core.models.components.wiring import TEMPORAL_SPECS

    payload: Dict[str, Dict[str, Any]] = {}
    for arch, spec in TEMPORAL_SPECS.items():
        contract = (codec_contracts or {}).get(arch)
        if contract is not None:
            from core.models.components.video_latent_adapter import temporal_spec_for_codec
            spec = temporal_spec_for_codec(spec,contract)
        payload[arch] = {
            "frame_multiple": spec.frame_multiple,
            "frame_offset": spec.frame_offset,
            "min_frames": spec.min_frames,
            "max_frames": spec.max_frames,
            # ADVISORY top of the arch's DOCUMENTED trained range, distinct
            # from `max_frames` (the ENFORCED ceiling, which may be None --
            # no enforced top at all). MiniMax-H3: 362, `max_frames` is None
            # (RoPE is computed on the fly, so nothing structural stops a
            # longer clip); a request past this is accepted and warned as
            # untested, never refused or clamped. None when the arch has
            # nothing narrower than `max_frames` to document (LTX-2.3).
            "trained_max_frames": spec.trained_max_frames,
            "min_decodable_frames": spec.min_decodable_frames,
            "fps_fixed": spec.fps_fixed,
            # ORIENTATION-AGNOSTIC `[short_edge, long_edge]`, NOT `[height,
            # width]`: route validation compares min(w, h) against the first
            # entry and max(w, h) against the second, so a client that read it
            # as height/width would build wrong portrait options.
            "max_pixel_hw": list(spec.max_pixel_hw) if spec.max_pixel_hw else None,
            "pixel_align": spec.pixel_align,
            # What an off-grid / out-of-range clip length does. The two video
            # archs differ on exactly this (LTX-2.3 answers 400, MiniMax-H3
            # snaps up and warns), and it cannot be derived from the fields
            # above, so a client cannot get it right without this flag.
            "snap_invalid_length": spec.snap_invalid_length,
            # Whether `num_frames=1` is a still-image special case, exempt
            # from `min_frames` entirely rather than snapped/refused like any
            # other invalid length (MiniMax-H3: true; LTX-2.3: false, but only
            # because 1 is already a normal on-grid length there and needs no
            # exemption -- see `TemporalSpec.allows_single_frame`).
            "allows_single_frame": spec.allows_single_frame,
            # 16, not the default 8: a client builds its clip-length control
            # from this list, and 8 entries stopped LTX-2.3's list at 65 --
            # dropping 81/97/121, all valid `8k+1` lengths that were offered
            # before this payload existed (121 is LTX-2.3's own default). 16
            # covers that and is the whole of MiniMax-H3's DOCUMENTED range
            # (124..362, stopping at `trained_max_frames` even though
            # `max_frames` no longer bounds it, is 15 lengths), so neither
            # arch's list is truncated.
            "suggested_frames": spec.suggested_lengths(16),
            # Step-count contract, for a client building a step-count control.
            # Neither value is derivable from the fields above and the two
            # video archs differ on both: LTX-2.3 runs N evaluations for N
            # steps (minimum 1), MiniMax-H3 counts sigma grid points and runs
            # N-1 (minimum 2). Below the minimum the route answers 400.
            "min_inference_steps": spec.min_inference_steps,
            "steps_are_sigma_grid_points": spec.steps_are_sigma_grid_points,
            # Which temporal-outpaint placements the arch's CONDITIONING can
            # serve. A client builds its placement control from this instead of
            # hardcoding an arch check: "free" means any offset (LTX-2.3),
            # while MiniMax-H3 lists only the boundary placements it can
            # actually anchor.
            "outpaint_placements": list(spec.outpaint_placements),
            # The video VAE's temporal chunking: pixel frames per latent frame,
            # cycled. It is the addressable unit of POST /generate/inpaint/video
            # (a requested range is expanded outward to these boundaries), so a
            # client that offers a range control needs it to show the range the
            # server will actually run. Empty = the arch declares none.
            "latent_chunk_pattern": list(spec.latent_chunk_pattern),
        }
        if contract is not None:
            payload[arch].update(latent_frame_policy=contract.temporal_policy,temporal_scale=contract.temporal_scale)
            if contract.temporal_policy != "minimax_h3_chunks_v1":
                payload[arch]["latent_chunk_pattern"] = [1] if contract.temporal_policy == "independent_frames_v1" else []
    return payload


# ---------------------------------------------------------------------------
# Audio temporal-outpaint placements (POST /generate/outpaint/audio, design
# doc phase plan item 7 "Extend"). Mirrors video's
# `TEMPORAL_SPECS[...].outpaint_placements` (served via
# `video_constraints_payload`), but audio has no per-architecture
# `TemporalSpec` registry of its own -- only two audio architectures exist,
# and ACE-Step's placement is a continuous `total_duration`/`input_offset_sec`
# timeline offset, not an enumerated set at all -- so this is declared
# directly here rather than growing a second wiring registry for one entry.
# ---------------------------------------------------------------------------
AUDIO_OUTPAINT_PLACEMENTS: Dict[str, Tuple[str, ...]] = {
    # MiniMax Music 3's autoregressive stage is a causal language model: it
    # can only continue a song forward from its existing end
    # (`core.pipeline_backends.minimax_music3.MiniMaxMusic3Mixin.
    # _generate_audoutpaint_minimax_music3`'s "Placement" docstring). Backward
    # extension and mid-song infill are refused as a property of the released
    # model, not an unimplemented feature -- design doc
    # (docs/guides/MINIMAX_MUSIC3_DESIGN.md) "Capability verdict": "Mid-song
    # infill with a preserved tail -- No -- the global LM is causal; there is
    # no infilling contract."
    "minimax_music3": ("extend_forward",),
    # ACE-Step has no entry: its placement is a continuous offset a client
    # picks freely inside `total_duration`, not a value from an enumerated
    # set, so a single-entry tuple here would misrepresent it as one.
}


def audio_outpaint_placements(arch: Optional[str]) -> Tuple[str, ...]:
    """Placements `/generate/outpaint/audio`'s mechanism can serve for `arch`.

    Empty for an architecture with no entry (ACE-Step: a continuous offset,
    not an enum) or an unrecognized/None arch -- a client sees "no enumerated
    placement" and falls back to whatever free-offset UI it already has.
    """
    return AUDIO_OUTPAINT_PLACEMENTS.get(arch or "", ())


# ---------------------------------------------------------------------------
# MiniMax Music 3 aud2aud "repaint" sub-modes (POST /generate/aud2aud with
# mode=repaint, design doc phase plan item 8). Same rationale as
# AUDIO_OUTPAINT_PLACEMENTS just above -- a client builds its repaint-mode
# control from this instead of hardcoding an arch check. ACE-Step has no
# entry: its own aud2aud has no music3_repaint_mode concept at all (it uses
# mode=cover/repaint directly, with no further sub-mode).
# ---------------------------------------------------------------------------
AUD2AUD_MUSIC3_REPAINT_MODES: Dict[str, Tuple[str, ...]] = {
    "minimax_music3": ("regenerate", "rerender"),
}


def aud2aud_music3_repaint_modes(arch: Optional[str]) -> Tuple[str, ...]:
    """`music3_repaint_mode` values `/generate/aud2aud`'s mechanism can serve for `arch` (repaint mode only).

    Empty for an architecture with no entry (ACE-Step: no such sub-mode) or an unrecognized/None arch.
    """
    return AUD2AUD_MUSIC3_REPAINT_MODES.get(arch or "", ())


def arch_supports_feature(arch: Optional[str], feature: str,
                          value: Any = None) -> bool:
    """True when ``arch`` honors ``feature`` (i.e. it is NOT in the unsupported
    table). An unknown/None arch is treated as supporting the feature so the
    override path is not silently dropped for an unrecognized model.

    ``value`` — when given, a value listed in ``ARCH_SUPPORTED_VALUES`` counts as
    supported even though the feature is otherwise unsupported on that arch
    (e.g. ``unet_quantization="int8"`` on Krea 2)."""
    if not arch:
        return True
    if feature not in ARCH_UNSUPPORTED.get(arch, {}):
        return True
    if value is None:
        return False
    return value in ARCH_SUPPORTED_VALUES.get(arch, {}).get(feature, [])


def _is_user_set(params: Dict[str, Any], key: str,
                 defaults: Optional[Dict[str, Any]] = None) -> bool:
    """True when the user set ``key`` to a non-default value.

    ``defaults`` overrides ``GENERATION_DEFAULTS`` for the keys it carries, and
    is how a non-image route supplies the defaults its own parameters were
    resolved against. Without it a video-only key (``num_frames``,
    ``frame_rate``, ``guidance_scale`` at the VIDEO default, ...) is compared
    against an IMAGE default it has nothing to do with -- usually absent
    entirely, which makes the default ``None`` and every value "user-set".
    """
    if defaults is not None and key in defaults:
        default = defaults.get(key)
    else:
        default = GENERATION_DEFAULTS.get(key, None)
    val = params.get(key, default)
    if isinstance(val, (list, tuple)):
        if key == "controlnets":
            # Reference Guide and Style Transfer entries ride the same array
            # but are not ControlNet modules. They have independent execution
            # paths and must not arm an architecture's ControlNet refusal.
            def _is_real_controlnet(entry: Any) -> bool:
                if isinstance(entry, dict):
                    return not (
                        entry.get("is_style_transfer")
                        or entry.get("is_reference_guide")
                    )
                return not (
                    getattr(entry, "is_style_transfer", False)
                    or getattr(entry, "is_reference_guide", False)
                )
            return any(_is_real_controlnet(e) for e in val)
        # Non-empty list (e.g. loras) counts as user-set.
        return bool(val)
    return val is not None and val != default


def _is_style_transfer_set(params: Dict[str, Any]) -> bool:
    """True when ``params["controlnets"]`` carries at least one
    ``is_style_transfer`` entry (the mirror image of ``_is_user_set``'s
    ``controlnets`` case, which counts only the REAL ControlNet entries)."""
    val = params.get("controlnets")
    if not isinstance(val, (list, tuple)):
        return False
    def _is_style_entry(entry: Any) -> bool:
        if isinstance(entry, dict):
            return bool(entry.get("is_style_transfer"))
        return bool(getattr(entry, "is_style_transfer", False))
    return any(_is_style_entry(e) for e in val)


# YuE2 has native semantic CFG; its VAE controls are a separate audio surface.
for _feature in FEATURE_PARAMS:
    if _feature != "cfg":
        _add("yue2", _feature, "YuE2 does not implement this shared generation control")
_add("yue2", "quantized_gemm",
     "YuE2 ConvRot checkpoints use a fixed packed kernel; the per-request GEMM selector is not supported")
_add("yue2", "negative_prompt",
     "YuE2 semantic CFG uses protocol-defined conditioning, not a caller-provided negative prompt")
_add("yue2", "block_swap",
     "YuE2 uses stage-aware offload; block swapping is not implemented")
_add("yue2", "vae_tiling",
     "YuE2 uses vae_decode_mode and vae_tile_frames instead of image VAE tiling controls")


for _initial_arch in ARCH_UNSUPPORTED:
    if _initial_arch != "anima":
        _add(_initial_arch, "cfg_initial_update", "Initial CFG update limit supports Anima Euler only")
        _add(_initial_arch, "cfg_guidance_interval", "CFG guidance interval supports Anima only")


def check_arch_capabilities(params: Dict[str, Any], arch: str,
                            defaults: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Warn for each feature the loaded architecture ignores but the user set.

    Emits at most one warning per feature via ``add_warning`` and returns the
    list of warning dicts (for testing). Best-effort: never raises.

    ``defaults`` is the parameter-default map this request's values were
    resolved against -- the video routes pass the RESOLVED per-arch video
    defaults, so "non-default" means non-default for the loaded architecture.
    Omitted (the image routes) it falls back to ``GENERATION_DEFAULTS``, which
    is the historical behaviour.
    """
    emitted: List[Dict[str, Any]] = []
    if not arch:
        return emitted
    unsupported = ARCH_UNSUPPORTED.get(arch)
    if not unsupported:
        return emitted

    try:
        from api.generation_status import add_warning
    except ImportError:
        add_warning = None

    exempt = ARCH_SUPPORTED_VALUES.get(arch, {})
    for feature, reason in unsupported.items():
        trigger_keys = FEATURE_PARAMS.get(feature, [feature])
        if feature == "style_transfer":
            # Rides the same controlnets[] array as the "controlnets" feature
            # but is armed by the OPPOSITE entries (is_style_transfer=True),
            # so it cannot use the generic per-key _is_user_set check.
            if not _is_style_transfer_set(params):
                continue
        elif feature == "regional_prompt":
            region = {**GENERATION_DEFAULTS, **(defaults or {}), **params}
            if not (region['region_prompt_strength'] > 0 and any(
                    isinstance(region[key], str) and region[key].strip() for key in ('region_prompt', 'region_negative_prompt'))):
                continue
        elif feature == "inpaint_fill":
            fill = {**GENERATION_DEFAULTS, **(defaults or {}), **params}
            if (fill["inpaint_fill_mode"] == "original" or fill["inpaint_fill_strength"] == 0
                    or fill["inpaint_fill_mode"] == "blur" and fill["inpaint_blur_strength"] == 0
                    or not any(_is_user_set(params, k, defaults) for k in trigger_keys)):
                continue
        elif feature == "outpaint_commit_front":
            key="outpaint_commit_strength"
            if params.get(key,(defaults or {}).get(key,OUTPAINT_DEFAULTS[key]))==0:
                continue
        elif feature == "ming_image_01_partition":
            from core.models.ming_image_01.partition_generation import normalize_partition_config
            if normalize_partition_config(params.get(feature))["mode"] == "off":
                continue
        elif feature == "qwen_image_21_partition":
            from core.inference.qwen_image_21_partition import normalize_partition_config
            if normalize_partition_config(params.get(feature))["mode"] == "off":
                continue
        elif not any(_is_user_set(params, k, defaults) for k in trigger_keys):
            continue
        # A value this arch DOES honor (e.g. unet_quantization="int8" on Krea 2)
        # is not a reason to warn, even though other values of the same
        # parameter are ignored here.
        honored = exempt.get(feature)
        if honored and all(
            (not _is_user_set(params, k, defaults)) or params.get(k) in honored
            for k in trigger_keys
        ):
            continue
        label = FEATURE_LABELS.get(feature, feature)
        message = f"{label} is not supported on '{arch}' and was ignored: {reason}"
        warning = {"code": "unsupported_param", "message": message}
        emitted.append(warning)
        if add_warning is not None:
            add_warning(message, code="unsupported_param")
    return emitted
