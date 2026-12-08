"""Anima (Cosmos-Predict2 DiT) training adapters.

Model characteristics:
  - Cosmos-Predict2 DiT (28 blocks, AdaLN-LoRA modulation, 3D RoPE)
  - Qwen3-0.6B text encoder + 6-layer LLM Adapter
  - Qwen-Image VAE (Wan VAE 2.1 latent space, 16ch)
  - Rectified Flow / Flow Matching (predicts velocity v = noise - x_0)

LoRA targets (controlled by the `scope` dict):
  - attention:   blocks.<N>.{self_attn,cross_attn}.{q,k,v,output}_proj
  - mlp:         blocks.<N>.mlp.{layer1, layer2}
  - mod:         blocks.<N>.adaln_modulation_*.{1, 2}      (default OFF)
  - llm_adapter: llm_adapter.blocks.<N>.{self_attn,cross_attn}.{q,k,v,o}_proj
                 + llm_adapter.blocks.<N>.mlp.{0, 2}
                 + llm_adapter.{in_proj, out_proj}

The Qwen3 text encoder body (transformers Qwen3Model) and the VAE are
kept frozen — fine-tuning text-encoder weights for a small DiT model is
brittle and rarely improves quality.

Save format: sd-scripts native — `lora_unet_<flattened>.lora_down.weight` /
`lora_up.weight` / `alpha`. The Phase B.3 inference loader (anima_lora.py)
accepts this format directly and also accepts the interchange format
(diffusion_model.*.lora_A/B.weight) for files produced by other tools.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional

import torch
import torch.nn as nn
from safetensors.torch import save_file

from .base_adapter import (
    BaseLoRAAdapter, BaseFullParameterAdapter, reject_quantized_base,
    resolve_component_lr, LORA_COMPONENT_UNET, LORA_COMPONENT_ADAPTER,
)
from core.adapters import LoRALinearLayer, is_adapter_covered

# Reuse Phase B.3 iteration + flatten helpers.
from core.models.anima.anima_lora import (
    iter_anima_lora_targets, DEFAULT_TRAINING_SCOPE, _flatten_to_sdscripts,
)



class AnimaLoRAAdapter(BaseLoRAAdapter):
    """LoRA adapter for Anima DiT models."""

    def __init__(self, trainer, lora_rank: int, lora_alpha: int,
                 lora_dtype: torch.dtype = torch.float32,
                 scope: Optional[Dict[str, bool]] = None):
        super().__init__(trainer, lora_rank, lora_alpha, lora_dtype)
        self.scope = dict(DEFAULT_TRAINING_SCOPE) if scope is None else dict(scope)


    def apply_lora_to_unet(self, lora_layers: Dict[str, nn.Module]) -> int:
        """Wrap target Linear modules of the Anima DiT with LoRALinearLayer.

        The 'unet' in the interface name is historical — Anima's DiT
        (`trainer.transformer`) plays that role here. LoRA wrappers replace
        the originals in-place so the parent module's forward()
        automatically dispatches through them.
        """
        transformer = self.trainer.transformer
        if transformer is None:
            print("[AnimaLoRAAdapter] WARNING: trainer.transformer is None - skipping LoRA injection")
            return 0

        print(f"[AnimaLoRAAdapter] Injecting LoRA (scope={self.scope}, "
              f"rank={self.lora_rank}, alpha={self.lora_alpha})")

        # DiT-BlockSkip (arXiv 2603.20755): when active, LoRA must live ONLY in the
        # unskipped MIDDLE DiT blocks [front, num_blocks - back). Skipped front/back
        # blocks are frozen (no adapter, no optimizer state, no backward graph) and
        # their contribution is supplied by precomputed residual features. Only the
        # top-level DiT blocks are gated; llm_adapter.* targets are unaffected.
        import re as _re
        _bs = getattr(self.trainer, "blockskip_config", None)
        _bs_lo = _bs_hi = None
        if _bs is not None:
            _num_blocks = len(transformer.blocks)
            _bs_lo = int(_bs["front"])
            _bs_hi = _num_blocks - int(_bs["back"])
            if _bs_hi - _bs_lo < 1:
                raise ValueError(
                    f"[AnimaLoRAAdapter] BlockSkip leaves no middle blocks: "
                    f"num_blocks={_num_blocks}, front={_bs['front']}, back={_bs['back']} "
                    f"=> middle range [{_bs_lo}, {_bs_hi}). Reduce blockskip_front/back."
                )
            print(f"[AnimaLoRAAdapter] BlockSkip active: injecting LoRA only into "
                  f"middle DiT blocks [{_bs_lo}, {_bs_hi}) of {_num_blocks}.")

        count = 0
        skipped_blockskip = 0
        for module_path, parent, attr, current in iter_anima_lora_targets(transformer, self.scope):
            if not getattr(self.trainer, "train_unet", True) and not module_path.startswith("llm_adapter."):
                continue
            # Skip if an adapter already covers this slot (idempotent /
            # stacking-safe). The enumerator yields a CompositeAdapterLayer too,
            # and that one exposes in_features/out_features, so wrapping it would
            # NEST rather than fail.
            if is_adapter_covered(current):
                continue

            # BlockSkip: gate top-level DiT block targets to the middle range.
            if _bs_lo is not None:
                _m = _re.match(r"^blocks\.(\d+)\.", module_path)
                if _m is not None:
                    _bidx = int(_m.group(1))
                    if _bidx < _bs_lo or _bidx >= _bs_hi:
                        skipped_blockskip += 1
                        continue

            lora_name = f"lora_unet_{_flatten_to_sdscripts(module_path)}"
            lora_layer = self.build_branch(current, lora_name)

            # parent.attr might be a normal attribute (str) or a Sequential /
            # ModuleList index (int) — handle both.
            if isinstance(attr, int):
                parent[attr] = lora_layer
            else:
                setattr(parent, attr, lora_layer)

            component = (LORA_COMPONENT_ADAPTER
                         if module_path.startswith("llm_adapter.")
                         and self.trainer.config.get("adapter_lr") is not None
                         else LORA_COMPONENT_UNET)
            self.register_lora_layer(lora_layers, lora_name, lora_layer, component)
            count += 1

        if _bs_lo is not None:
            print(f"[AnimaLoRAAdapter] BlockSkip: excluded {skipped_blockskip} "
                  f"LoRA target(s) in skipped front/back blocks.")
        print(f"[AnimaLoRAAdapter] Injected {count} LoRA layer(s) into Anima DiT")
        return count

    def apply_lora_to_text_encoders(self, lora_layers: Dict[str, nn.Module]) -> int:
        """Anima keeps the Qwen3 text encoder frozen.

        The LLM Adapter (the 6-layer transformer that re-projects Qwen3
        hidden states into the DiT cross-attention input space) lives inside
        the DiT module, so LoRA on it is applied via apply_lora_to_unet()
        when scope["llm_adapter"] is enabled.
        """
        print("[AnimaLoRAAdapter] Qwen3 text encoder is frozen - no LoRA applied to TE")
        return 0


    def arch_param_groups(self, lora_layers: Dict[str, nn.Module]
                                    ) -> List[Dict[str, Any]]:
        """Single optimizer parameter group for the LoRA weights.

        Per-component LR groups (self_attn / cross_attn / mlp / mod /
        llm_adapter) can be added in a follow-up; for the initial release
        we expose a single `unet_lr` knob.
        """
        return self.component_param_groups(lora_layers, {
            LORA_COMPONENT_UNET: lambda: resolve_component_lr(
                self.trainer, "unet_lr", label="Anima LoRA"),
            LORA_COMPONENT_ADAPTER: lambda: (
                float(self.trainer.config["adapter_lr"])
                if self.trainer.config.get("adapter_lr") is not None
                else resolve_component_lr(self.trainer, "unet_lr", label="Anima LLM Adapter LoRA")
            ),
        })


    def checkpoint_metadata(self, lora_layers: Dict[str, nn.Module],
                            step: int, epoch: int) -> Dict[str, str]:
        """sd-scripts native format."""
        metadata = {
            "model_type": "anima",
            "modelspec.architecture": "anima",
            "lora_rank": str(self.lora_rank),
            "lora_alpha": str(self.lora_alpha),
            "lora_targets": ",".join(k for k, v in self.scope.items() if v),
            "step": str(step),
            "epoch": str(epoch),
            "format": "pt",
        }
        from core.models.anima.residual_unet import model_topology_metadata
        metadata.update(model_topology_metadata(self.trainer.transformer))
        from core.models.anima.te_source import export_metadata
        metadata.update(export_metadata(self.trainer))
        return metadata



class AnimaFullParameterAdapter(BaseFullParameterAdapter):
    """Full-parameter training adapter for Anima DiT models.

    Trainable surface:
      - DiT blocks (`blocks.<N>.*`) when train_unet=True
      - LLM Adapter (`llm_adapter.*`) when train_llm_adapter=True
      - Everything else (Qwen3 text encoder, Qwen-Image VAE) is frozen

    Optimizer parameter groups (per sd-scripts convention, simplified):
      1. base       — all DiT params that aren't in groups 2/3
      2. attn_mlp   — self_attn / cross_attn / mlp Linears
                      (LR = unet_lr * anima_attn_mlp_lr_factor)
      3. modulation — adaln_modulation_* Linears
                      (LR = unet_lr * anima_mod_lr_factor)
      4. llm_adapter — full LLM Adapter when train_llm_adapter=True
                       (LR = unet_lr * anima_llm_adapter_lr_factor)

    Save format:
      Single safetensors file with the DiT state dict prefixed with
      `net.` — matches the sd-scripts native layout that our Phase A
      inference loader (load_anima_dit) auto-strips. metadata carries
      model_type / modelspec.architecture so the file is self-describing.
    """

    def prepare_models_for_training(self):
        trainer = self.trainer
        reject_quantized_base(trainer.transformer, model_label="Anima")
        train_dit = bool(getattr(trainer, "train_unet", True))
        adapter_override = trainer.config.get("train_adapter")
        train_adapter_only = (bool(adapter_override) if adapter_override is not None
                              else bool(getattr(trainer, "train_llm_adapter",
                                                trainer.config.get("train_llm_adapter", True))))

        # DiT
        if train_dit and trainer.transformer is not None:
            trainer.transformer.requires_grad_(True)
            trainer.transformer.train()
            # If the user opted out of LLM Adapter training, freeze just that
            # submodule even though the rest of the DiT is trainable.
            if not train_adapter_only and hasattr(trainer.transformer, "llm_adapter"):
                trainer.transformer.llm_adapter.requires_grad_(False)
                trainer.transformer.llm_adapter.eval()
                print("[AnimaFullParameterAdapter] LLM Adapter frozen (train_llm_adapter=False)")

            # DiT-BlockSkip (arXiv 2603.20755), partial-FT variant: freeze the
            # skipped front [0, front) and back [num_blocks - back, num_blocks)
            # transformer blocks so ONLY the middle blocks train with full
            # parameters. Frozen block params get requires_grad_(False) here and
            # are consequently excluded from the optimizer (setup_trainable_parameters
            # filters on p.requires_grad). The BlockSkip forward supplies the frozen
            # spans' contribution as detached residual features, so the reconstruction
            # stays exact (identical reasoning to the LoRA variant). All non-block
            # components (embedders, final layer, adaLN/t-embedding, llm_adapter when
            # trained) remain trainable — grads reach the embedders through the
            # identity+delta path and the final layer after the back reconstruction.
            _bs = getattr(trainer, "blockskip_config", None)
            if _bs is not None and hasattr(trainer.transformer, "blocks"):
                _num_blocks = len(trainer.transformer.blocks)
                _bs_lo = int(_bs["front"])
                _bs_hi = _num_blocks - int(_bs["back"])
                if _bs_hi - _bs_lo < 1:
                    raise ValueError(
                        f"[AnimaFullParameterAdapter] BlockSkip leaves no middle "
                        f"blocks: num_blocks={_num_blocks}, front={_bs['front']}, "
                        f"back={_bs['back']} => middle range [{_bs_lo}, {_bs_hi}). "
                        f"Reduce blockskip_front/back."
                    )
                _frozen = 0
                for _i, _blk in enumerate(trainer.transformer.blocks):
                    if _i < _bs_lo or _i >= _bs_hi:
                        _blk.requires_grad_(False)
                        _frozen += 1
                print(f"[AnimaFullParameterAdapter] BlockSkip (full-FT): froze "
                      f"{_frozen} skipped block(s); full-parameter training limited "
                      f"to middle DiT blocks [{_bs_lo}, {_bs_hi}) of {_num_blocks} "
                      f"+ shared non-block components.")
            print("[AnimaFullParameterAdapter] Anima DiT set to train mode")
        elif trainer.transformer is not None:
            trainer.transformer.requires_grad_(False).eval()
            if train_adapter_only and hasattr(trainer.transformer, "llm_adapter"):
                trainer.transformer.llm_adapter.requires_grad_(True).train()

        from core.models.anima.local_refiner import prepare_training
        prepare_training(trainer.transformer)

        # Text encoder (Qwen3): always frozen.
        if trainer.text_encoder is not None:
            trainer.text_encoder.requires_grad_(False)
            trainer.text_encoder.eval()
            print("[AnimaFullParameterAdapter] Qwen3 text encoder is frozen")

        # VAE: always frozen.
        if trainer.vae is not None:
            trainer.vae.requires_grad_(False)
            trainer.vae.eval()

        print(f"[AnimaFullParameterAdapter] Models prepared for training "
              f"(DiT trainable={train_dit}, LLM Adapter trainable={train_adapter_only})")

    def arch_param_groups(self) -> List[Dict[str, Any]]:
        trainer = self.trainer
        if trainer.transformer is None:
            return []
        # Second gate, not a duplicate: a caller that builds the optimizer without
        # going through prepare_models_for_training() would otherwise get the
        # silently-partial parameter list this guard exists to prevent.
        reject_quantized_base(trainer.transformer, model_label="Anima")

        base_lr = resolve_component_lr(trainer, "unet_lr", label="Anima transformer")
        attn_mlp_factor = float(trainer.config.get("anima_attn_mlp_lr_factor", 1.0))
        mod_factor = float(trainer.config.get("anima_mod_lr_factor", 1.0))
        adapter_factor = float(trainer.config.get("anima_llm_adapter_lr_factor", 1.0))
        from api.param_defaults import TRAINING_DEFAULTS
        from core.models.anima.vae_alignment import split_passthrough_io
        passthrough = split_passthrough_io(trainer.transformer)
        direct = getattr(getattr(trainer.transformer, 'vae_latent_bridge', None), 'declaration', {}).get('channel_io') == 'target_channels_v1'
        native_direct = getattr(trainer.transformer, '_native_codec_io', None) is not None
        io_factor = float(trainer.config.get("vae_swap_io_lr_factor", TRAINING_DEFAULTS["vae_swap_io_lr_factor"]))
        bridge_factor = float(trainer.config.get("vae_swap_bridge_lr_factor",
                                                 TRAINING_DEFAULTS["vae_swap_bridge_lr_factor"]))

        # Bucket parameters by named-path prefix.
        base_params: List[nn.Parameter] = []
        attn_mlp_params: List[nn.Parameter] = []
        mod_params: List[nn.Parameter] = []
        adapter_params: List[nn.Parameter] = []
        io_params: List[nn.Parameter] = []
        bridge_params: List[nn.Parameter] = []
        refiner_params: List[nn.Parameter] = []
        global_kv_params: List[nn.Parameter] = []
        for name, p in trainer.transformer.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("anima_global_kv."):
                global_kv_params.append(p)
            elif name.startswith("latent_detail_refiner."):
                refiner_params.append(p)
            elif (direct or native_direct) and (name in ('x_embedder.proj.1.weight', 'final_layer.linear.weight',
                    'vae_latent_bridge.input_halo', 'vae_latent_bridge.output_halo', 'vae_latent_bridge.output_time')):
                io_params.append(p)
            elif passthrough and name.endswith(".weight_fresh"):
                io_params.append(p)
            elif (passthrough or direct) and name.startswith("vae_latent_bridge."):
                bridge_params.append(p)
            elif name.startswith("llm_adapter"):
                adapter_params.append(p)
            elif ".adaln_modulation_" in name or name.startswith("adaln_modulation_"):
                mod_params.append(p)
            elif (".self_attn." in name or ".cross_attn." in name
                  or ".mlp." in name):
                attn_mlp_params.append(p)
            else:
                base_params.append(p)

        groups: List[Dict[str, Any]] = []
        if base_params:
            groups.append({"params": base_params, "lr": base_lr,
                           "name": "base", "component": "unet"})
        if attn_mlp_params:
            groups.append({"params": attn_mlp_params, "lr": base_lr * attn_mlp_factor,
                           "name": "attn_mlp", "component": "unet"})
        if mod_params:
            groups.append({"params": mod_params, "lr": base_lr * mod_factor,
                           "name": "mod", "component": "unet"})
        if adapter_params:
            adapter_lr = trainer.config.get("adapter_lr")
            groups.append({"params": adapter_params,
                           "lr": float(adapter_lr) if adapter_lr is not None else base_lr * adapter_factor,
                           "name": "llm_adapter",
                           "component": "adapter" if adapter_lr is not None else "unet"})
        if io_params:
            groups.append({"params": io_params, "lr": base_lr * io_factor,
                           "name": "vae_swap_io", "component": "unet"})
        if bridge_params:
            groups.append({"params": bridge_params, "lr": base_lr * bridge_factor,
                           "name": "vae_swap_bridge", "component": "unet"})

        if refiner_params:
            groups.append({"params": refiner_params, "lr": base_lr * float(trainer.config.get(
                "latent_refiner_lr_factor", TRAINING_DEFAULTS["latent_refiner_lr_factor"])),
                "name": "latent_detail_refiner", "component": "unet"})
        if global_kv_params:
            gkv_factor = float(trainer.config.get(
                "anima_global_kv_lr_factor", TRAINING_DEFAULTS["anima_global_kv_lr_factor"]))
            gkv_decay_steps = int(trainer.config.get(
                "anima_global_kv_lr_decay_steps", TRAINING_DEFAULTS["anima_global_kv_lr_decay_steps"]) or 0)
            gkv_group: Dict[str, Any] = {
                "params": global_kv_params,
                "lr": base_lr * gkv_factor,
                "name": "anima_global_kv",
                "component": "unet",
            }
            # Converge coupling LR smoothly toward its nearest main block component (attn_mlp).
            if gkv_decay_steps > 0 and gkv_factor > attn_mlp_factor > 0.0:
                gkv_group["lr_converge_steps"] = gkv_decay_steps
                gkv_group["lr_converge_target_ratio"] = attn_mlp_factor / gkv_factor
            groups.append(gkv_group)
        total = sum(sum(p.numel() for p in g["params"]) for g in groups)
        print(f"[AnimaFullParameterAdapter] {len(groups)} param group(s), "
              f"{total:,} trainable params total "
              f"(base={len(base_params)} | attn_mlp={len(attn_mlp_params)} | "
              f"mod={len(mod_params)} | adapter={len(adapter_params)} | "
              f"vae_swap_io={len(io_params)} | vae_swap_bridge={len(bridge_params)} | "
              f"global_kv={len(global_kv_params)})")
        return groups

    def write_checkpoint(self, step: int, epoch: int, output_path: Path):
        trainer = self.trainer
        if trainer.transformer is None:
            print("[AnimaFullParameterAdapter] WARNING: no transformer to save")
            return

        # Normalise output path to a .safetensors file.
        if output_path.is_dir():
            output_path = output_path / f"anima_step_{step}.safetensors"
        elif not str(output_path).endswith(".safetensors"):
            output_path = Path(str(output_path) + ".safetensors")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        dit_state = trainer.transformer.state_dict()
        combined: Dict[str, torch.Tensor] = {}
        for k, v in dit_state.items():
            combined[f"net.{k}"] = v.detach()

        # Optional VAE bundling (default off). Anima uses the comfy-heritage
        # ``first_stage_model.*`` prefix; the loader splits + reattaches it into the
        # AutoencoderKLQwenImage. Absent -> loader resolves the companion/store VAE.
        from api.param_defaults import resolve_bundle_vae
        from core.training.vae_swap import swap_metadata
        swapped, swap_bundled, swap_md = swap_metadata(trainer)
        codec_bound = (getattr(trainer.transformer, 'vae_latent_bridge', None) is not None
                       or getattr(trainer.transformer, '_native_codec_io', None) is not None)
        if codec_bound and swapped is None:
            raise ValueError("Aligned Anima export requires its codec declaration")
        bundle_vae = resolve_bundle_vae(getattr(trainer, "bundle_vae", None), "anima")
        vae_embedded = (bundle_vae and getattr(trainer, "vae", None) is not None
                        and swapped is None)
        if swapped is not None:
            # A swapped VAE goes under the unified `vae.` prefix (design §8.7):
            # first_stage_model. is where a reader looks for Anima's OWN VAE.
            if swap_bundled and getattr(trainer, "vae", None) is not None:
                print(f"[AnimaFullParameterAdapter] Bundling swapped VAE "
                      f"({swapped.provenance}) under 'vae.' ...")
                from core.models.components.latent_adapter import NormalizedImageVAE
                codec=trainer.vae.inner if isinstance(trainer.vae,NormalizedImageVAE) else trainer.vae
                for k, v in codec.state_dict().items():
                    combined[f"vae.{k}"] = v.detach()
            else:
                print(f"[AnimaFullParameterAdapter] Swapped VAE ({swapped.provenance}) "
                      f"not bundled; resolved on load via {swapped.locator}")
        elif vae_embedded:
            print(f"[AnimaFullParameterAdapter] Collecting VAE weights (bundle_vae)...")
            for k, v in trainer.vae.state_dict().items():
                combined[f"first_stage_model.{k}"] = v.detach()

        metadata = {
            "step": str(step),
            "epoch": str(epoch),
            "model_type": "anima",
            "modelspec.architecture": "anima",
            "format": "pt",
        }
        from core.models.components.spatial_swap import artifact_metadata
        metadata.update(artifact_metadata(trainer.transformer))
        from core.models.components.local_refiner import metadata_for
        metadata.update(metadata_for(trainer.transformer))

        # Transformer config JSON (declarative) + component hints. The TE is never
        # embedded (resolved out-of-band by anima_loader); the VAE is embedded only
        # when bundle_vae is set (else the loader resolves companion/store VAE).
        import json as _json
        from core.models.anima.residual_unet import native_config, model_topology_metadata
        metadata["transformer_config"] = _json.dumps(native_config(trainer.transformer))
        metadata.update(model_topology_metadata(trainer.transformer))
        from core.models.anima.partition_global import metadata as global_metadata
        metadata.update(global_metadata(trainer.transformer))
        try:
            from core.models.common.single_file_format import build_component_metadata
            metadata.update(build_component_metadata(
                te_type="qwen3", te_embedded=False,
                vae_type="qwen_image", vae_channels=16, vae_embedded=vae_embedded,
            ))
            # The swap's own block replaces every component.vae.* key above.
            metadata.update(swap_md)
        except Exception as _e:
            if codec_bound:
                raise
            print(f"[AnimaFullParameterAdapter] component metadata skipped: {_e}")

        from core.models.anima.te_source import export_metadata
        metadata.update(export_metadata(trainer))
        print(f"[AnimaFullParameterAdapter] Saving to {output_path}...")
        from core.models.common.single_file_format import save_single_file_state
        output_path=Path(save_single_file_state(combined,metadata,str(output_path),stream_tensors=True))
        total_params = sum(t.numel() for t in combined.values())
        print(f"[AnimaFullParameterAdapter] Saved {len(combined)} tensors "
              f"({total_params:,} params) -> {output_path}")
        # The resolved path, not the argument: BaseFullParameterAdapter pairs the
        # REPA projector sidecar with the file actually written.
        return output_path
