"""
Model-specific adapters for LoRA, Full Parameter, and ControlNet training.

This module provides a clean separation between core training logic and
model-specific implementations (SD1.5, SDXL, Z-Image, FLUX.2).
"""

from .base_adapter import BaseLoRAAdapter, BaseFullParameterAdapter
from .sd15_adapter import SD15LoRAAdapter, SD15FullParameterAdapter
from .sdxl_adapter import SDXLLoRAAdapter, SDXLFullParameterAdapter
from .zimage_adapter import ZImageLoRAAdapter, ZImageFullParameterAdapter
from .flux2_adapter import FLUX2LoRAAdapter, FLUX2FullParameterAdapter
from .anima_adapter import AnimaLoRAAdapter, AnimaFullParameterAdapter
from .lens_adapter import LensLoRAAdapter, LensFullParameterAdapter
from .ideogram4_adapter import Ideogram4LoRAAdapter, Ideogram4FullParameterAdapter
from .minit2i_adapter import MiniT2ILoRAAdapter, MiniT2IFullParameterAdapter
from .krea2_adapter import Krea2LoRAAdapter, Krea2FullParameterAdapter
from .qwen_image_21_adapter import QwenImage21LoRAAdapter, QwenImage21FullParameterAdapter
from .ming_image_01_adapter import MingImage01FullParameterAdapter
from .ltx2_adapter import Ltx2LoRAAdapter, Ltx2FullParameterAdapter
# H3's aligned Full adapter remains internal pending public training acceptance.
from .minimax_h3_adapter import MiniMaxH3LoRAAdapter, MiniMaxH3AlignedFullParameterAdapter
from .acestep_adapter import AceStepLoRAAdapter, AceStepFullParameterAdapter
from .sensenova_adapter import SenseNovaLoRAAdapter, SenseNovaFullParameterAdapter
from .yue2_adapter import YuE2FullParameterAdapter, YuE2LoRAAdapter
from .ace_music_adapter import AceMusicFullParameterAdapter, AceMusicLoRAAdapter
from .base_controlnet_adapter import BaseControlNetAdapter
from .controlnet_sd15_adapter import ControlNetSD15Adapter
from .controlnet_sdxl_adapter import ControlNetSDXLAdapter

__all__ = [
    "BaseLoRAAdapter",
    "BaseFullParameterAdapter",
    "SD15LoRAAdapter",
    "SD15FullParameterAdapter",
    "SDXLLoRAAdapter",
    "SDXLFullParameterAdapter",
    "ZImageLoRAAdapter",
    "ZImageFullParameterAdapter",
    "FLUX2LoRAAdapter",
    "FLUX2FullParameterAdapter",
    "AnimaLoRAAdapter",
    "AnimaFullParameterAdapter",
    "LensLoRAAdapter",
    "LensFullParameterAdapter",
    "Ideogram4LoRAAdapter",
    "Ideogram4FullParameterAdapter",
    "Krea2LoRAAdapter",
    "Krea2FullParameterAdapter",
    "QwenImage21LoRAAdapter",
    "QwenImage21FullParameterAdapter",
    "MingImage01FullParameterAdapter",
    "Ltx2LoRAAdapter",
    "Ltx2FullParameterAdapter",
    "MiniMaxH3LoRAAdapter",
    "MiniMaxH3AlignedFullParameterAdapter",
    "AceStepLoRAAdapter",
    "AceStepFullParameterAdapter",
    "SenseNovaLoRAAdapter",
    "SenseNovaFullParameterAdapter",
    "YuE2LoRAAdapter",
    "YuE2FullParameterAdapter",
    "AceMusicLoRAAdapter",
    "AceMusicFullParameterAdapter",
    "BaseControlNetAdapter",
    "ControlNetSD15Adapter",
    "ControlNetSDXLAdapter",
]
