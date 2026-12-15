"""LoRA targets of the ACE Music language model and the stage scope of a trained adapter.

The core layers 8-15 run once per loop visit, so an adapter on them applies on every visit.
"""
from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from core.adapters import is_adapter_covered

MIXER_PROJECTIONS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"),
}
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
STAGES = ("plan", "abc", "music")
STEM_PREFIX = "lora_lm_"


@dataclass(frozen=True)
class LoRATarget:
    parent: nn.Module
    attr: str
    path: str


def _is_target(module) -> bool:
    return isinstance(module, nn.Linear) or is_adapter_covered(module)


def iter_ace_music_lora_targets(lm, scope: dict):
    """``scope`` keys: ``attention`` (attention and GDN projections), ``mlp``."""
    for index, layer in enumerate(lm.layers):
        if scope.get("attention"):
            for mixer_name, names in MIXER_PROJECTIONS.items():
                mixer = getattr(layer, mixer_name, None)
                if mixer is None:
                    continue
                for name in names:
                    if _is_target(getattr(mixer, name)):
                        yield LoRATarget(mixer, name, f"layers.{index}.{mixer_name}.{name}")
        if scope.get("mlp"):
            for name in MLP_PROJECTIONS:
                if _is_target(getattr(layer.mlp, name)):
                    yield LoRATarget(layer.mlp, name, f"layers.{index}.mlp.{name}")


def lora_stem(path: str) -> str:
    return STEM_PREFIX + path.replace(".", "_")


def normalize_stages(value: str) -> tuple[str, ...]:
    """Comma-separated stage names; an empty value means the plan stage."""
    stages = tuple(dict.fromkeys(part.strip() for part in (value or "plan").split(",") if part.strip()))
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown or not stages:
        raise ValueError(f"ACE Music adapter stages must be among {list(STAGES)}, got {value!r}")
    return stages


def group_lora_tensors(raw):
    """Complete branch groups of an ACE Music LoRA file keyed by their ``lora_lm_`` stem."""
    from core.adapters.groups import group_adapter_tensors
    return group_adapter_tensors(raw, lambda stem: stem if stem.startswith(STEM_PREFIX) else None).groups
