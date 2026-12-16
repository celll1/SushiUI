"""Generation field ownership, shared with every request transport."""

from api.arch_capabilities import ARCH_UNSUPPORTED, ARCH_SUPPORTED_VALUES
from api.param_defaults import GENERATION_DEFAULTS

MEDIA_ARCHITECTURES = dict(video=('ltx2', 'minimax_h3'), audio=('acestep', 'minimax_music3', 'yue2', 'ace_music'))
IMAGE_ARCHITECTURES = tuple(arch for arch in ARCH_UNSUPPORTED
    if arch not in MEDIA_ARCHITECTURES['video'] + MEDIA_ARCHITECTURES['audio'])

IMAGE_PARAMETER_ARCHITECTURES = {
    **dict.fromkeys(("anima_cfg_batch", "anima_fuse_pointwise", "anima_reuse_allocator",
                    "anima_partition", "cfg_initial_update_enabled", "cfg_initial_update_max_rms",
                    "cfg_initial_update_sigma_min", "cfg_guidance_interval_enabled",
                    "cfg_guidance_interval_sigma_max"), ("anima",)),
    **dict.fromkeys(("qwen_image_21_kv_cache", "qwen_image_21_partition"), ("qwen_image_21",)),
    **dict.fromkeys(("ming_image_01_layers", "ming_image_01_partition"), ("ming_image_01",)),
    "moss_image_options": ("moss_image",),
    "timestep_shift": ("anima", "sensenova"),
    **dict.fromkeys(("original_size_w", "original_size_h", "original_size_scale"), ("sdxl",)),
    **dict.fromkeys(("cross_attention_kv_cache", "cross_attention_kv_cache_max_mb"), ("sd15", "sdxl", "anima")),
    "sd_partition": ("sd15", "sdxl"),
    "cfg_norm": ("sensenova",),
    **dict.fromkeys(("img_cfg_scale", "sensenova_mot_phase_eviction",
                    "sensenova_kv_cache_streaming"), ("sensenova",)),
    **dict.fromkeys(("pid_sr_output", "pid_use_gemma", "pid_low_vram", "pid_tile_native",
                    "pid_tile_overlap_ratio", "pid_fast_large_decode"), ("sdxl",)),
}

# Structured conditions and codec-dependent overrides retain their own admission.
_IMAGE_FEATURE_FIELDS = {
    'text_encoder_quantization': ('text_encoder_quantization',),
    'cpu_text_encoding': ('cpu_text_encoding',),
    'use_torch_compile': ('use_torch_compile',),
    'cfg_schedule': tuple(key for key in GENERATION_DEFAULTS if key.startswith('cfg_schedule_')),
    'advanced_cfg': ('cfg_rescale_snr_alpha', 'dynamic_threshold_percentile', 'dynamic_threshold_mimic_scale'),
    'negative_attention_routing': ('negative_attention_routing', 'negative_attention_scale'),
    **{feature: tuple(key for key in GENERATION_DEFAULTS if key.startswith(feature + '_'))
       for feature in ('spectrum', 'fbcache', 'nag')},
}
for _feature, _fields in _IMAGE_FEATURE_FIELDS.items():
    _owners = tuple(arch for arch in IMAGE_ARCHITECTURES if _feature not in ARCH_UNSUPPORTED.get(arch, {})
        or _feature in ARCH_SUPPORTED_VALUES.get(arch, {}))
    IMAGE_PARAMETER_ARCHITECTURES.update(dict.fromkeys(_fields, _owners))

VIDEO_PARAMETER_ARCHITECTURES = {
    **dict.fromkeys(("h3_attention_temporal_radius", "h3_attention_spatial_radius", "h3_sol_attention_tau",
                    "h3_sol_attention_threshold_type", "h3_sol_attention_dense_steps", "h3_sol_attention_dense_layers",
                    "h3_sol_attention_kv_splits", "fuse_output_proj"), ("minimax_h3",)),
}

AUDIO_PARAMETER_ARCHITECTURES = {
    **dict.fromkeys(("inference_steps", "shift", "sampler_mode", "vocal_language", "cover_strength",
                    "infer_method", "bpm", "key_scale", "time_signature"), ("acestep",)),
    **dict.fromkeys(("num_inference_steps", "flow_guidance_scale", "music3_repaint_mode"), ("minimax_music3",)),
    "guidance_scale": ("acestep", "yue2"),
    **dict.fromkeys(("yue2_nar_kv_cache", "yue2_cot", "yue2_abc", "yue2_abc_max_tokens",
                    "vae_decode_mode", "vae_tile_frames"), ("yue2",)),
    **dict.fromkeys(("temperature", "top_p", "top_k", "repetition_penalty"), ("yue2", "ace_music")),
    **dict.fromkeys(("ace_music_auto_duration", "ace_music_abc", "ace_music_score", "ace_music_bpm",
                    "ace_music_keyscale", "ace_music_timesignature", "ace_music_language", "ace_music_sampler",
                    "ace_music_steps", "ace_music_render_mode", "ace_music_redo", "ace_music_loop_depth",
                    "ace_music_decoder_half", "ace_music_listening_master", "ace_music_penalty_window",
                    "ace_music_repaint_mode", "ace_music_edit_score", "ace_music_edit_lyrics",
                    "ace_music_reference_strength", "ace_music_reference_start_sec", "ace_music_reference_seconds",
                    "ace_music_rerender_strength", "ace_music_guide_strength", "ace_music_guide_span",
                    "ace_music_guide_start_sec", "ace_music_guide_seconds", "ace_music_guide_image_id",
                    "keep_models_hot",
                    "ace_music_end_allowance_sec",
                    "ace_music_end_fade_sec", "ace_music_extend_from_sec", "ace_music_prepend_candidates",
                    "ace_music_prepend_score_sec", "ace_music_prepend_transition_sec",
                    "ace_music_prepend_intro_tag", "ace_music_head_silence_sec",
                    "ace_music_tail_silence_sec"), ("ace_music",)),
}

for _modality, _table in (('video', VIDEO_PARAMETER_ARCHITECTURES), ('audio', AUDIO_PARAMETER_ARCHITECTURES)):
    _features = {'unet_quantization': ('unet_quantization',), 'quantized_gemm': ('quantized_gemm_mode',)}
    if _modality == 'video':
        _features.update(cfg=('guidance_scale',), negative_prompt=('negative_prompt',),
                         attention_type=('attention_type',), attention_method=('attention_method',))
    for _feature, _fields in _features.items():
        _owners = tuple(arch for arch in MEDIA_ARCHITECTURES[_modality] if _feature not in ARCH_UNSUPPORTED.get(arch, {})
            or _feature in ARCH_SUPPORTED_VALUES.get(arch, {}))
        _table.update(dict.fromkeys(_fields, _owners))

GENERATION_PARAMETER_ARCHITECTURES = dict(image=IMAGE_PARAMETER_ARCHITECTURES,
    video=VIDEO_PARAMETER_ARCHITECTURES, audio=AUDIO_PARAMETER_ARCHITECTURES)


def prune_generation_parameters(params, arch, modality):
    if not arch:
        return
    for key, owners in GENERATION_PARAMETER_ARCHITECTURES[modality].items():
        if arch not in owners:
            params.pop(key, None)


def prune_image_parameters(params, arch):
    """Call after architecture validation/warnings, before execution or saving."""
    prune_generation_parameters(params, arch, 'image')
