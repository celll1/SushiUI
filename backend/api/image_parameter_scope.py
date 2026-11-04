"""Architecture ownership of image-only controls, shared with the transport."""

IMAGE_PARAMETER_ARCHITECTURES = {
    **dict.fromkeys(("anima_cfg_batch", "anima_fuse_pointwise", "anima_reuse_allocator",
                    "anima_partition", "cfg_initial_update_enabled", "cfg_initial_update_max_rms",
                    "cfg_initial_update_sigma_min"), ("anima",)),
    **dict.fromkeys(("qwen_image_21_kv_cache", "qwen_image_21_partition"), ("qwen_image_21",)),
    **dict.fromkeys(("ming_image_01_layers", "ming_image_01_partition"), ("ming_image_01",)),
    "moss_image_options": ("moss_image",),
    "sd_partition": ("sd15", "sdxl"),
    "cfg_norm": ("sensenova", "sensenova_sdxl_chimera"),
    **dict.fromkeys(("img_cfg_scale", "sensenova_mot_phase_eviction",
                    "sensenova_kv_cache_streaming"), ("sensenova",)),
    **dict.fromkeys(("pid_sr_output", "pid_use_gemma", "pid_low_vram", "pid_tile_native",
                    "pid_tile_overlap_ratio", "pid_fast_large_decode"), ("sdxl",)),
}


def prune_image_parameters(params, arch):
    """Call after architecture validation/warnings, before execution or saving."""
    if not arch:
        return
    for key, owners in IMAGE_PARAMETER_ARCHITECTURES.items():
        if arch not in owners:
            params.pop(key, None)
