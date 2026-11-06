"""
SD1.5 model adapter for LoRA and Full Parameter training.

Model characteristics:
- Single text encoder (CLIP ViT-L/14)
- U-Net with Transformer2DModel blocks
- Simple text embeddings (no pooled output)

Author: Claude (2026-01-04)
"""

from pathlib import Path
from typing import Dict, List, Any
import torch.nn as nn
from safetensors.torch import save_file

from core.adapters import (
    LoRALinearLayer, is_adapter_covered, named_modules_outside_adapters,
)

from .base_adapter import (
    BaseLoRAAdapter,
    BaseFullParameterAdapter,
    reject_quantized_base,
    LORA_COMPONENT_UNET,
    LORA_COMPONENT_TEXT_ENCODER_1,
)
from .state_dict_converter import (
    convert_unet_state_dict_to_original,
    convert_vae_state_dict_to_original,
    convert_openai_text_enc_to_original,
)


def sd15_modelspec_metadata(trainer) -> Dict[str, str]:
    """Unified SushiUI prediction metadata for a saved SD1.5 model.

    Mirrors sdxl_adapter.sushi_modelspec_metadata for the fields that apply to
    SD1.5: it records the resolved noise_process / prediction_target so the loader
    (ModelLoader.detect_prediction_config) can reproduce the training objective
    (epsilon / velocity / sample) on reload instead of always assuming epsilon.
    Resolved "auto" values are skipped (the loader then infers as before). SD1.5
    has no custom text-encoder swap, so that sushi.* marker is omitted; a VAE
    swap declares itself through the shared ``component.vae.*`` block instead.
    Keyspace is unchanged — only the safetensors __metadata__ block gains entries.
    """
    md: Dict[str, str] = {"modelspec.architecture": "stable-diffusion-v1"}
    np = str(getattr(trainer, "noise_process", "") or "").strip().lower()
    pt = str(getattr(trainer, "prediction_target", "") or "").strip().lower()
    if np and np != "auto":
        md["modelspec.noise_process"] = np
    if pt and pt != "auto":
        md["modelspec.prediction_type"] = pt
    return md



class SD15LoRAAdapter(BaseLoRAAdapter):
    """LoRA adapter for SD1.5 models."""

    def apply_lora_to_unet(self, lora_layers: Dict[str, nn.Module]) -> int:
        """
        Apply LoRA to all Linear layers in Transformer2DModel modules (diffusers style).

        Following sd-scripts approach: iterate ALL Linear layers within Transformer2DModel.
        This includes:
        - Attention: to_q, to_k, to_v, to_out.0
        - Projection: proj_in, proj_out (if exists)
        - FeedForward: ff.net.0.proj, ff.net.2 (if exists)

        Args:
            lora_layers: Dictionary to store LoRA layer references

        Returns:
            Number of LoRA layers injected
        """
        count = 0
        unet = self.trainer.unet

        for block_name, block_module in unet.named_modules():
            if block_module.__class__.__name__ != "Transformer2DModel":
                continue

            # Iterate ALL child Linear modules within this Transformer2DModel
            # (sd-scripts approach). NOT named_modules(): a slot an adapter
            # already covers must not be descended into, or the wrapper's own
            # lora_down/lora_up -- and the base it hides -- are offered as
            # targets. The class-name test then skips the wrapper itself.
            for child_name, child_module in named_modules_outside_adapters(block_module):
                if child_module.__class__.__name__ == "Linear":
                    lora_name = f"lora_unet_{block_name}_{child_name}".replace(".", "_")

                    lora_layer = self.build_branch(child_module, lora_name)

                    # Replace original Linear with LoRA layer
                    # Navigate to parent module and set attribute
                    if "." in child_name:
                        # Child is nested (e.g., "to_out.0", "ff.net.0.proj")
                        path_parts = child_name.split(".")
                        parent_module = block_module
                        for part in path_parts[:-1]:
                            if part.isdigit():
                                parent_module = parent_module[int(part)]
                            else:
                                parent_module = getattr(parent_module, part)

                        attr_name = path_parts[-1]
                        if attr_name.isdigit():
                            parent_module[int(attr_name)] = lora_layer
                        else:
                            setattr(parent_module, attr_name, lora_layer)
                    else:
                        # Child is direct attribute (e.g., "proj_in", "proj_out")
                        setattr(block_module, child_name, lora_layer)

                    self.register_lora_layer(lora_layers, lora_name, lora_layer, LORA_COMPONENT_UNET)
                    count += 1

        return count

    def apply_lora_to_text_encoders(self, lora_layers: Dict[str, nn.Module]) -> int:
        """
        Apply LoRA to Text Encoder 1 (CLIP ViT-L).

        Targets all MLP layers (fc1, fc2) in all encoder layers.

        Args:
            lora_layers: Dictionary to store LoRA layer references

        Returns:
            Number of LoRA layers injected
        """
        count = 0
        text_encoder = self.trainer.text_encoder

        if text_encoder is None:
            return 0

        # Text Encoder 1: All layers
        from core.transformers_clip_compat import text_layers
        for layer_idx, layer in enumerate(text_layers(text_encoder)):
            # sd-scripts compatible naming: lora_te1_text_model_encoder_layers_{N}_mlp_{fc1,fc2}
            for leaf in ("fc1", "fc2"):
                current = getattr(layer.mlp, leaf)
                if is_adapter_covered(current):
                    continue
                lora_name = f"lora_te1_text_model_encoder_layers_{layer_idx}_mlp_{leaf}"
                lora_layer = self.build_branch(current, lora_name)
                setattr(layer.mlp, leaf, lora_layer)
                self.register_lora_layer(lora_layers, lora_name, lora_layer,
                                         LORA_COMPONENT_TEXT_ENCODER_1)
                count += 1

        return count

    def arch_param_groups(self, lora_layers: Dict[str, nn.Module]) -> List[Dict[str, Any]]:
        """Collect trainable parameters with per-component learning rates."""
        return self.component_param_groups(lora_layers, {
            LORA_COMPONENT_UNET: lambda: self.trainer.unet_lr,
            LORA_COMPONENT_TEXT_ENCODER_1: lambda: self.trainer.text_encoder_1_lr,
        })

    CHECKPOINT_LOG_FORMAT = "[{adapter}] Saved LoRA checkpoint: {path}"

    def checkpoint_metadata(
        self, lora_layers: Dict[str, nn.Module], step: int, epoch: int
    ) -> Dict[str, str]:
        return {
            "lora_rank": str(self.lora_rank),
            "lora_alpha": str(self.lora_alpha),
            "step": str(step),
            "epoch": str(epoch),
        }



class SD15FullParameterAdapter(BaseFullParameterAdapter):
    """Full parameter adapter for SD1.5 models."""

    def prepare_models_for_training(self):
        """Prepare models for full parameter training."""
        trainer = self.trainer
        reject_quantized_base(trainer.unet, model_label="SD1.5")

        if trainer.train_unet and trainer.unet is not None:
            trainer.unet.requires_grad_(True)
            trainer.unet.train()

        if trainer.train_text_encoder and trainer.text_encoder is not None:
            trainer.text_encoder.requires_grad_(True)
            trainer.text_encoder.train()
        else:
            if trainer.text_encoder is not None:
                trainer.text_encoder.requires_grad_(False)
                trainer.text_encoder.eval()

        # VAE is always frozen
        if trainer.vae is not None:
            trainer.vae.requires_grad_(False)
            trainer.vae.eval()

        print(f"[SD15FullParameterAdapter] Models prepared for training")
        print(f"  U-Net trainable: {trainer.train_unet}")
        print(f"  Text Encoder trainable: {trainer.train_text_encoder}")

    def arch_param_groups(self) -> List[Dict[str, Any]]:
        """
        Collect trainable parameters with per-component learning rates.

        Returns:
            List of parameter groups for optimizer
        """
        params = []
        trainer = self.trainer
        # Second gate, not a duplicate: a caller that builds the optimizer without
        # going through prepare_models_for_training() would otherwise still get
        # the silently-truncated parameter list this guard exists to prevent.
        reject_quantized_base(trainer.unet, model_label="SD1.5")

        if trainer.train_unet and trainer.unet is not None:
            unet_params = [p for p in trainer.unet.parameters() if p.requires_grad]
            if unet_params:
                params.append({"params": unet_params, "lr": trainer.unet_lr,
                               "name": "unet", "component": "unet"})

        if trainer.train_text_encoder and trainer.text_encoder is not None:
            te1_params = [p for p in trainer.text_encoder.parameters() if p.requires_grad]
            if te1_params:
                params.append({"params": te1_params, "lr": trainer.text_encoder_1_lr,
                               "name": "text_encoder_1", "component": "text_encoder_1"})

        return params

    def write_checkpoint(self, step: int, epoch: int, output_path: Path):
        """
        Save full parameter checkpoint in single safetensors format.

        Uses ComfyUI-compatible key prefixes:
        - UNet: "model.diffusion_model.*"
        - VAE: "first_stage_model.*"
        - Text Encoder: "cond_stage_model.transformer.*"

        Args:
            step: Current training step
            epoch: Current training epoch
            output_path: Path to save checkpoint (should be .safetensors file)
        """
        trainer = self.trainer

        # Ensure output_path is a file path, not directory
        if output_path.is_dir():
            output_path = output_path / f"model_step_{step}.safetensors"
        elif not str(output_path).endswith(".safetensors"):
            output_path = Path(str(output_path) + ".safetensors")

        # Ensure parent directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        combined_state_dict = {}

        if trainer.train_unet and trainer.unet is not None:
            print(f"[SD15FullParameterAdapter] Collecting U-Net weights (diffusers -> CompVis)...")
            from core.models.components.sd_vae_alignment import split_unet_state
            unet_state,bridge_state = split_unet_state(trainer.unet)
            converted_unet = convert_unet_state_dict_to_original(unet_state)
            for key, value in converted_unet.items():
                combined_state_dict[f"model.diffusion_model.{key}"] = value.cpu()
            for key,value in bridge_state.items():
                combined_state_dict[f"model.diffusion_model.{key}"]=value.detach().cpu()

        # Save VAE weights: convert diffusers -> CompVis/LDM format (gated on
        # bundle_vae; per-arch default sd15=True for A1111/ComfyUI compatibility).
        from api.param_defaults import resolve_bundle_vae
        from core.training.vae_swap import swap_metadata
        swapped, swap_bundled, swap_md = swap_metadata(trainer)
        from core.models.components.sd_vae_alignment import checkpoint_metadata
        alignment_md=checkpoint_metadata(trainer.unet) if trainer.unet is not None else {}
        if alignment_md and (swapped is None or not trainer.train_unet):
            raise ValueError("Aligned SD export requires its trained U-Net and codec declaration")
        if alignment_md:
            from core.models.components.sd_vae_alignment import pipeline_metadata
            alignment_md.update(pipeline_metadata(trainer,arch="sd15"))
        bundle_vae = resolve_bundle_vae(getattr(trainer, "bundle_vae", None), "sd15")
        vae_embedded = bundle_vae and trainer.vae is not None and swapped is None
        if swapped is not None:
            # A swapped VAE goes under the unified `vae.` prefix in diffusers key
            # layout (design D7); the LDM converter assumes the 4ch SD VAE.
            if swap_bundled and trainer.vae is not None:
                print(f"[SD15FullParameterAdapter] Bundling swapped VAE "
                      f"({swapped.provenance}) under 'vae.' ...")
                from core.models.components.latent_adapter import NormalizedImageVAE
                codec=trainer.vae.inner if isinstance(trainer.vae,NormalizedImageVAE) else trainer.vae
                for key, value in codec.state_dict().items():
                    combined_state_dict[f"vae.{key}"] = value.detach().cpu()
            else:
                print(f"[SD15FullParameterAdapter] Swapped VAE ({swapped.provenance}) "
                      f"not bundled; resolved on load via {swapped.locator}")
        elif vae_embedded:
            print(f"[SD15FullParameterAdapter] Collecting VAE weights (diffusers -> CompVis, bundle_vae)...")
            vae_state = trainer.vae.state_dict()
            converted_vae = convert_vae_state_dict_to_original(vae_state)
            for key, value in converted_vae.items():
                combined_state_dict[f"first_stage_model.{key}"] = value.cpu()

        if (trainer.train_text_encoder or alignment_md) and trainer.text_encoder is not None:
            print(f"[SD15FullParameterAdapter] Collecting Text Encoder weights...")
            te_state = trainer.text_encoder.state_dict()
            converted_te = convert_openai_text_enc_to_original(te_state)
            for key, value in converted_te.items():
                combined_state_dict[f"cond_stage_model.transformer.{key}"] = value.cpu()

        # Save to safetensors with metadata
        metadata = {
            "step": str(step),
            "epoch": str(epoch),
            "model_type": "sd15",
            "component.vae.embedded": "1" if vae_embedded else "0",
            **sd15_modelspec_metadata(trainer),
            # Last: the swap block owns every component.vae.* key it writes.
            **swap_md,
            **alignment_md,
        }

        print(f"[SD15FullParameterAdapter] Saving to {output_path}...")
        if alignment_md:
            from core.models.common.single_file_format import save_single_file_state
            output_path=Path(save_single_file_state(combined_state_dict,metadata,str(output_path)))
        else:
            save_file(combined_state_dict,output_path,metadata=metadata)

        total_params = sum(p.numel() for p in combined_state_dict.values())
        print(f"[SD15FullParameterAdapter] Saved {len(combined_state_dict)} tensors ({total_params:,} params) to {output_path}")

        # The resolved path, not None: save_checkpoint pairs the REPA sidecar
        # with the file this actually wrote (a directory argument resolves above).
        return output_path
