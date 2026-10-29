"""Quantization capability names shared by API metadata and runtime conversion.

This catalog contains no model classes or kernel imports. Runtime converters
re-export these objects to preserve their existing import surface.
"""

from typing import Dict, Sequence

RUNTIME_INT8_ARCHS = ("anima", "krea2", "flux2", "ideogram4", "ltx2", "acestep",
                      "zimage", "ming_image_01", "iris_3b")

CONVROT_RUNTIME_INT8_ARCHS = ("moss_image",)

def runtime_int8_archs():
    return (*RUNTIME_INT8_ARCHS, *CONVROT_RUNTIME_INT8_ARCHS)

QUANTIZED_LINEAR_ARCHS = tuple(sorted({"iris_3b", "ideogram4", "minimax_h3", "sensenova", *RUNTIME_INT8_ARCHS}))

ARCH_DISPLAY_NAMES: Dict[str, str] = {
    "iris_3b": "Iris-3B",
    "anima": "Anima",
    "krea2": "Krea 2",
    "ideogram4": "Ideogram 4",
    "flux2": "FLUX.2",
    "zimage": "Z-Image",
    "lens": "Lens",
    "minit2i": "MiniT2I",
    "sd15": "SD1.5",
    "sdxl": "SDXL",
    "ltx2": "LTX-2.3",
    "acestep": "ACE-Step",
    "minimax_h3": "MiniMax H3",
    "minimax_music3": "MiniMax Music 3",
    "yue2": "YuE2",
    "sensenova": "SenseNova U1.5",
    "sensenova_sdxl_chimera": "SenseNova SDXL Chimera",
    "qwen_image_21": "Qwen-Image 2.1",
    "ming_image_01": "Ming-Image 0.1",
    "moss_image": "MOSS-Image",
}

def arch_names(archs: Sequence[str]) -> str:
    """Render an arch tuple as English prose: ``"Anima and Krea 2"``.

    Exists so a warning message cannot name a different set than the code that
    enforces it; the whole point of the tuples above is that adding an arch
    updates the message too.
    """
    names = [ARCH_DISPLAY_NAMES.get(a, a) for a in archs]
    if not names:
        return "no architecture"
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"
