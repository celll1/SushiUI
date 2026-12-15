"""ACE Music V1 Flash plan-stage language-model LoRA adapter."""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from core.adapters import is_adapter_covered
from core.models.ace_music.ace_music_lora import iter_ace_music_lora_targets, lora_stem, normalize_stages
from .base_adapter import BaseLoRAAdapter, LORA_COMPONENT_UNET, resolve_component_lr

OBJECTIVE_STAGES = {"plan": "plan"}


class AceMusicLoRAAdapter(BaseLoRAAdapter):
    def __init__(self, trainer, lora_rank: int, lora_alpha: int,
                 lora_dtype: torch.dtype = torch.float32, *,
                 objective: str = "plan", scope: Dict[str, bool] | None = None):
        super().__init__(trainer, lora_rank, lora_alpha, lora_dtype)
        if objective not in OBJECTIVE_STAGES:
            raise ValueError(f"Unsupported ACE Music training objective: {objective}")
        self.objective = objective
        self.apply_stages = normalize_stages(OBJECTIVE_STAGES[objective])
        self.scope = {"attention": True, "mlp": False, **(scope or {})}

    def apply_lora_to_unet(self, lora_layers: Dict[str, nn.Module]) -> int:
        lm = self.trainer.transformer
        if lm is None:
            return 0
        count = 0
        for target in iter_ace_music_lora_targets(lm, self.scope):
            module = getattr(target.parent, target.attr)
            if is_adapter_covered(module):
                continue
            name = lora_stem(target.path)
            branch = self.build_branch(module, name)
            setattr(target.parent, target.attr, branch)
            self.register_lora_layer(lora_layers, name, branch, LORA_COMPONENT_UNET)
            count += 1
        return count

    def apply_lora_to_text_encoders(self, lora_layers: Dict[str, nn.Module]) -> int:
        return 0

    def arch_param_groups(self, lora_layers: Dict[str, nn.Module]) -> List[Dict[str, Any]]:
        return self.component_param_groups(lora_layers, {
            LORA_COMPONENT_UNET: lambda: resolve_component_lr(self.trainer, "unet_lr", label="ACE Music LoRA"),
        })

    def resume_metadata(self) -> Dict[str, str]:
        """Fields a resumed checkpoint must carry unchanged."""
        from core.training.ops.ace_music_ops import ACE_MUSIC_TRAINING_PROTOCOL_VERSION
        identity = getattr(self.trainer, "ace_music_model_identity", {}) or {}
        return {
            "model_type": "ace_music",
            "ace_music_training_objective": self.objective,
            "ace_music_apply_stages": ",".join(self.apply_stages),
            "ace_music_training_protocol": ACE_MUSIC_TRAINING_PROTOCOL_VERSION,
            "ace_music_loop_depth": str(identity.get("loop_depth", "unknown")),
            "ace_music_base_release_digest": str(identity.get("release_digest", "unknown")),
            "lora_targets": ",".join(key for key, enabled in self.scope.items() if enabled),
            "lora_rank": str(self.lora_rank),
            "lora_alpha": str(self.lora_alpha),
        }

    def checkpoint_metadata(self, lora_layers, step: int, epoch: int) -> Dict[str, str]:
        identity = getattr(self.trainer, "ace_music_model_identity", {}) or {}
        return {
            **self.resume_metadata(),
            "modelspec.architecture": "ace_music",
            "modelspec.license": str(identity.get("license", "ACE Music v1 Flash Community License")),
            "modelspec.source": str(identity.get("source", "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash")),
            "ace_music_upstream_revision": str(identity.get("upstream_revision", "unknown")),
            "step": str(step),
            "epoch": str(epoch),
            "format": "pt",
        }
