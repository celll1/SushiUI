"""MiniMax-H3 components; metadata imports do not load the model loader."""

from importlib import import_module

__all__ = [
    "MINIMAX_H3_AUDIO_LATENT_CHANNELS",
    "MINIMAX_H3_AUDIO_LATENT_RATE",
    "MINIMAX_H3_AUDIO_SAMPLE_RATE",
    "MINIMAX_H3_FPS",
    "MINIMAX_H3_LATENT_CHANNELS",
    "MINIMAX_H3_PIPELINE_CLASS",
    "MINIMAX_H3_PIXEL_MEAN",
    "MINIMAX_H3_PIXEL_STD",
    "MINIMAX_H3_VAE_SPATIAL_COMPRESSION",
    "MINIMAX_H3_VAE_TEMPORAL_COMPRESSION",
    "MINIMAX_H3_VAE_TILING_POLICY",
    "MINIMAX_H3_VIDEO_VAE_DTYPE",
    "detect_minimax_h3_layout",
    "is_minimax_h3_safetensors",
    "keys_look_minimax_h3",
    "load_minimax_h3_from_path",
    "minimax_h3_latent_frames"
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".loader", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
