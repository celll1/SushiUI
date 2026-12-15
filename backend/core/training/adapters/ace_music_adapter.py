"""ACE Music V1 Flash plan-stage language-model LoRA adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

from core.adapters import is_adapter_covered
from core.models.ace_music.ace_music_lora import iter_ace_music_lora_targets, lora_stem, normalize_stages
from .base_adapter import BaseFullParameterAdapter, BaseLoRAAdapter, LORA_COMPONENT_UNET, resolve_component_lr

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
            "ace_music_base_finetune": str(identity.get("finetune", "")),
            "step": str(step),
            "epoch": str(epoch),
            "format": "pt",
        }


class AceMusicFullParameterAdapter(BaseFullParameterAdapter):
    """Every language-model tensor except the tied token embedding (unless ace_music_train_embeddings), the loop
    injection included; the checkpoint is an LM overlay of the release (ACE_MUSIC_V1_FLASH_INTEGRATION.md §13)."""

    def __init__(self, trainer):
        super().__init__(trainer)
        from api.param_defaults import TRAINING_DEFAULTS
        self.train_embeddings = bool((trainer.config or {}).get(
            "ace_music_train_embeddings", TRAINING_DEFAULTS["ace_music_train_embeddings"]))
        self.apply_stages = normalize_stages(OBJECTIVE_STAGES["plan"])
        self.trained: list[str] = []

    def prepare_models_for_training(self):
        from core.models.ace_music.lm_finetune import check_trained_dtypes, prepare_full_finetune
        trainer = self.trainer
        if not getattr(trainer, "gradient_checkpointing", False):
            raise ValueError("ACE Music full_finetune requires gradient_checkpointing=true")
        if not getattr(trainer, "optimizer_stochastic_rounding", False):
            raise ValueError("ACE Music full_finetune requires optimizer_stochastic_rounding=true")
        self.trained = prepare_full_finetune(trainer.transformer, self.train_embeddings)
        check_trained_dtypes(trainer.transformer, self.written(), Path(trainer.ace_music_base_release))
        trainer.transformer.train()

    def written(self) -> list[str]:
        """The trained tensors plus those a finetune base already changed."""
        return list(dict.fromkeys([*self.trained, *getattr(self.trainer, "ace_music_overlaid", ())]))

    def arch_param_groups(self) -> List[Dict[str, Any]]:
        lm = self.trainer.transformer
        parameters = [lm.get_parameter(name) for name in self.trained]
        if not parameters:
            return []
        print(f"[AceMusicFullParameterAdapter] {sum(p.numel() for p in parameters):,} trainable language-model "
              f"parameters in {len(parameters)} tensors (tied embedding {'trained' if self.train_embeddings else 'frozen'})")
        return [{"params": parameters, "name": "unet", "component": "unet",
                 "lr": resolve_component_lr(self.trainer, "unet_lr", label="ACE Music language model")}]

    def resume_metadata(self) -> Dict[str, str]:
        from core.models.ace_music.lm_finetune import DIGEST_KEY, SCOPE, SCOPE_KEY, STAGES_KEY
        from core.training.ops.ace_music_ops import ACE_MUSIC_TRAINING_PROTOCOL_VERSION
        identity = getattr(self.trainer, "ace_music_model_identity", {}) or {}
        return {
            "model_type": "ace_music",
            SCOPE_KEY: SCOPE,
            "ace_music_training_objective": "plan",
            "ace_music_training_protocol": ACE_MUSIC_TRAINING_PROTOCOL_VERSION,
            STAGES_KEY: ",".join(self.apply_stages),
            "ace_music_loop_depth": str(identity.get("loop_depth", "unknown")),
            DIGEST_KEY: str(identity.get("release_digest", "unknown")),
            "ace_music_train_embeddings": "true" if self.train_embeddings else "false",
        }

    def write_checkpoint(self, step: int, epoch: int, output_path: Path):
        from core.models.ace_music.lm_finetune import BASE_KEY, overlay_state
        from core.models.common.single_file_format import save_single_file_state
        trainer = self.trainer
        output_path = Path(output_path)
        if output_path.is_dir():
            output_path = output_path / f"ace_music_step_{step}.safetensors"
        elif output_path.suffix.lower() != ".safetensors":
            output_path = Path(str(output_path) + ".safetensors")
        identity = getattr(trainer, "ace_music_model_identity", {}) or {}
        root = Path(trainer.ace_music_base_release)
        metadata = {
            **self.resume_metadata(),
            "modelspec.architecture": "ace_music",
            "modelspec.license": str(identity.get("license", "ACE Music v1 Flash Community License")),
            "modelspec.source": str(identity.get("source", "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash")),
            "ace_music_upstream_revision": str(identity.get("upstream_revision", "unknown")),
            BASE_KEY: str(root.resolve()),
            "step": str(step),
            "epoch": str(epoch),
            "format": "pt",
        }
        state = overlay_state(trainer.transformer, self.written(), root)
        written = save_single_file_state(state, metadata, str(output_path), stream_tensors=True)
        print(f"[AceMusicFullParameterAdapter] Saved {len(state)} language-model tensors -> {written}")
        return Path(written)
