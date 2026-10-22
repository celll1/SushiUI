"""
ReLoRA (Reinitialized Low-Rank Adaptation) Trainer.

Extends LoRATrainer with periodic merge-reinit-reset-restart cycles,
enabling effective high-rank updates through cumulative low-rank training.

Algorithm:
    1. Train LoRA for N steps/epochs
    2. MERGE: W_base += (lora_up @ lora_down) * scale
    3. REINIT: lora_down = kaiming_uniform, lora_up = zeros
    4. RESET: optimizer state reset (configurable strategy)
    5. RESTART: LR warmup restart
    6. Repeat from 1
    -> After K merges, effective rank = K * r

Reference:
    "Stack More Layers Differently: High-Rank Training Through Low-Rank Updates"
    (arXiv:2307.05695) by Guitaricet et al.
    https://github.com/Guitaricet/relora

Author: Claude (2026-01-29)
"""

import json
from pathlib import Path
from typing import Dict, Optional, Set

from api.param_defaults import TRAINING_DEFAULTS

import torch
import torch.nn as nn

from .base_trainer import (
    live_scheduler_step,
    lr_scheduler_advance_interval,
    reapply_lr_schedule_position,
)
from .lora_trainer import LoRATrainer
from .lr_schedules import to_scheduler_axis
from .relora_utils import merge_lora_into_base, reinitialize_lora, reset_optimizer_state


class ReLoRATrainer(LoRATrainer):
    """
    ReLoRA Trainer: LoRA with periodic merge-reinit cycles.

    Inherits all LoRA functionality (adapter system, checkpoint, parameter groups)
    and adds the periodic merge-reinit-reset-restart cycle.

    Class hierarchy: BaseTrainer -> LoRATrainer -> ReLoRATrainer
    Supports SD1.5 / SDXL / Z-Image / FLUX.2 via adapter system.
    """

    def _load_resume_adapter(self, requested: Optional[str]) -> None:
        super()._load_resume_adapter(requested)
        if not self._loaded_checkpoint_path:
            return
        checkpoint = Path(self._loaded_checkpoint_path)
        state_path = checkpoint.with_name(checkpoint.stem + "_state.json")
        if not state_path.is_file():
            raise RuntimeError("ReLoRA resume requires training state to verify merged base history")
        with state_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        restored=getattr(self,'_moss_relora_restored_merges',None)
        if getattr(self,'is_moss_image',False) and restored is not None:
            if restored!=int(state.get('merge_count',0)):
                raise ValueError('MOSS ReLoRA training state and merged-base companion disagree')
            return
        if int(state.get("merge_count", 0)) > 0 and not getattr(self,"_iris_relora_resume_base",None):
            raise RuntimeError(
                "ReLoRA cannot resume after a merge: the checkpoint contains adapter weights "
                "but not the merged base weights. Start from an unmerged checkpoint."
            )

    def _load_optimizer_state_by_parameter_name(self,optimizer,optimizer_state,saved_names,current_names,label):
        expected=getattr(self,"_iris_relora_empty_reset_step",None)
        groups=optimizer_state.get("param_groups",[])
        names=[name for group in saved_names for name in group]
        if (expected is not None and f"_step_{expected:06d}_optimizer.pt" in label
                and not optimizer_state.get("state") and saved_names==current_names
                and len(groups)==len(saved_names)==len(optimizer.param_groups)
                and all(len(names_)==len(group.get("params",[])) for names_,group in zip(saved_names,groups))
                and None not in names and len(names)==len(set(names))
                and optimizer_state.get("_sushi_opt_class")==type(optimizer).__name__):
            optimizer.load_state_dict({key:value for key,value in optimizer_state.items()
                                       if key!="_sushi_param_names"})
            print(f"{self.log_prefix} Restored recorded empty ReLoRA reset from {label}")
            return True
        return super()._load_optimizer_state_by_parameter_name(optimizer,optimizer_state,saved_names,current_names,label)

    def __init__(
        self,
        relora_merge_every: int = TRAINING_DEFAULTS["relora_merge_every"],
        relora_merge_unit: str = TRAINING_DEFAULTS["relora_merge_unit"],
        restart_warmup_steps: int = TRAINING_DEFAULTS["restart_warmup_steps"],
        optimizer_reset_strategy: str = TRAINING_DEFAULTS["optimizer_reset_strategy"],
        optimizer_pruning_ratio: float = TRAINING_DEFAULTS["optimizer_pruning_ratio"],
        **kwargs,
    ):
        """
        Initialize ReLoRA Trainer.

        Args:
            relora_merge_every: Interval between merge-reinit cycles
            relora_merge_unit: Unit for merge interval ("steps" or "epochs")
            restart_warmup_steps: Number of warmup steps after each merge
            optimizer_reset_strategy: Strategy for optimizer state reset
                ("full_reset", "magnitude_pruning", "random_pruning")
            optimizer_pruning_ratio: Fraction to prune (for pruning strategies)
            **kwargs: Arguments forwarded to LoRATrainer
        """
        # Refused, not folded to 1 or to "never": the merge-reinit cycle IS
        # ReLoRA, so neither reading of 0 is what the caller asked for, and the
        # modulo in should_merge() would divide by zero.
        if int(relora_merge_every or 0) <= 0:
            raise ValueError(
                f"relora_merge_every must be >= 1, got {relora_merge_every}. It is the "
                f"interval between merge-reinit cycles; without them ReLoRA is plain "
                f"LoRA, so use training_method='lora' if that is what you want."
            )

        # ReLoRA-specific settings (set before super().__init__)
        self.relora_merge_every = relora_merge_every
        self.relora_merge_unit = relora_merge_unit
        self.restart_warmup_steps = restart_warmup_steps
        self.optimizer_reset_strategy = optimizer_reset_strategy
        from .relora_utils import validate_pruning_ratio
        self.optimizer_pruning_ratio = validate_pruning_ratio(optimizer_pruning_ratio)

        # Merge tracking
        self.merge_count = 0
        self._last_merge_epoch = -1  # For epoch-based merge tracking

        from .adapters.base_adapter import TrainingAdapterSpec
        spec=TrainingAdapterSpec(algorithm=kwargs.get("adapter_algorithm") or TRAINING_DEFAULTS["adapter_algorithm"],
            weight_decompose=bool(kwargs.get("weight_decompose",TRAINING_DEFAULTS["weight_decompose"])),
            options=kwargs.get("adapter_config") or {})
        if not spec.is_ordinary_lora:
            raise ValueError("ReLoRA requires ordinary LoRA without weight decomposition; use training_method='lora' for other adapter algebras")

        self._refuse_unsupported_relora(kwargs.get("model_path"))

        super().__init__(**kwargs)

        from core.adapters import count_quantized_linears

        if getattr(self,"is_iris_3b",False):
            from core.models.iris_3b.training_quantization import packed_contract
            if packed_contract(self.transformer) is not None:
                self.cleanup()
                raise ValueError("Iris ReLoRA requires a floating transformer companion, including decoder-only training; use LoRA or a floating base")

        quantized_targets = sum(
            count_quantized_linears(getattr(layer, "original_module", None))
            for layer in self.lora_layers.values()
            if not (getattr(self,'is_moss_image',False) and getattr(layer,'_moss_frozen_qwen',False))
        )
        if quantized_targets:
            raise ValueError(
                "ReLoRA cannot merge dense LoRA deltas into a weight-only quantized base "
                f"({quantized_targets} target layer(s)); use training_method='lora'.")

        # Override log prefix
        self.log_prefix = "[ReLoRA Trainer]"

        print(f"{self.log_prefix} ReLoRA settings:")
        print(f"{self.log_prefix}   merge_every={self.relora_merge_every} {self.relora_merge_unit}")
        print(f"{self.log_prefix}   restart_warmup_steps={self.restart_warmup_steps}")
        print(f"{self.log_prefix}   optimizer_reset_strategy={self.optimizer_reset_strategy}")
        if self.optimizer_reset_strategy != "full_reset":
            print(f"{self.log_prefix}   optimizer_pruning_ratio={self.optimizer_pruning_ratio}")

    @staticmethod
    def _refuse_unsupported_relora(model_path):
        if not model_path:
            return
        try:
            from core.model_loader import ModelLoader

            arch = ModelLoader.detect_model_type(model_path)
        except Exception:
            return
        from api.arch_capabilities import TRAINING_UNSUPPORTED

        reason = (TRAINING_UNSUPPORTED.get(arch) or {}).get("relora")
        if reason:
            raise ValueError(
                f"ReLoRA is not supported for architecture '{arch}': {reason}")


    def setup_optimizer(
        self,
        optimizer_type: str = "adamw",
        lr_scheduler_type: str = "constant",
        total_steps: int = 1000,
    ):
        """
        Setup optimizer and LR scheduler.

        ReLoRA's schedule is the registry's ``relora`` curve
        (``lr_schedules.py``, §4.2): the merge restarts shape it, so no other
        name can express it and the run's ``lr_scheduler`` setting is ignored --
        as it always was, when this method discarded the scheduler the parent
        had just built. What it builds now is a ``LambdaLR`` like every other
        schedule, which is what makes the resume fast-forward, the post-reset
        re-warmup and the config-LR re-assertion work for ReLoRA too.

        Args:
            optimizer_type: Optimizer type
            lr_scheduler_type: LR scheduler type (ignored; see above)
            total_steps: Total training steps
        """
        if str(lr_scheduler_type or "").strip().lower() != "relora":
            print(f"{self.log_prefix} lr_scheduler '{lr_scheduler_type}' is ignored: "
                  f"ReLoRA's own restart schedule is used "
                  f"(initial warmup {self.optimizer_warmup_steps}, "
                  f"restart warmup {self.restart_warmup_steps} steps)")
        super().setup_optimizer(optimizer_type, "relora", total_steps)


    def should_merge(self, global_step: int, epoch: int, is_first_batch_in_epoch: bool = False) -> bool:
        """
        Check whether a merge-reinit cycle should occur at the current point.

        For step-based merging: fires at every multiple of merge_every
        (after the initial period).
        For epoch-based merging: fires at the first batch of every
        merge_every-th epoch (after gradient accumulation).

        Args:
            global_step: Current global training step
            epoch: Current epoch (0-indexed)
            is_first_batch_in_epoch: Whether this is the first batch in epoch

        Returns:
            True if merge should occur
        """
        if getattr(self,'is_moss_image',False):
            from core.models.moss_image.relora_accumulation import recipe,should_merge
            if recipe(self) is not None:return should_merge(self,global_step,epoch)
        if self.relora_merge_unit == "steps":
            # Step-based: merge at multiples of merge_every
            # Guard: don't merge at step 0 or before first full cycle
            if global_step < self.relora_merge_every:
                return False
            return global_step % self.relora_merge_every == 0
        else:
            # Epoch-based: merge at multiples of merge_every epochs
            # Trigger on the epoch's first optimizer update.
            if epoch == 0 or not is_first_batch_in_epoch:
                return False
            # Prevent double-triggering in same epoch
            if epoch == self._last_merge_epoch:
                return False
            return epoch % self.relora_merge_every == 0

    def perform_merge_reinit_cycle(self, global_step: int, epoch: int):
        """
        Execute a full merge-reinit-reset-restart cycle.

        Steps:
            1. Save pre-merge LoRA checkpoint (for debugging/recovery)
            2. Merge LoRA weights into base model
            3. Reinitialize LoRA layers (A=kaiming, B=zeros)
            4. Reset optimizer state
            5. Register LR warmup restart

        Args:
            global_step: Current global training step
            epoch: Current epoch
        """
        self.merge_count += 1
        print(f"{self.log_prefix} ========================================")
        print(f"{self.log_prefix} Merge-Reinit Cycle #{self.merge_count} at step {global_step} (epoch {epoch})")
        print(f"{self.log_prefix} ========================================")

        self._save_pre_merge_checkpoint(global_step, epoch)

        self._flush_layer_offload_conductors()
        merge_layers=self.lora_layers
        if getattr(self,'is_moss_image',False):
            from core.models.moss_image.relora import collect_merge,commit_merge
            from core.models.moss_image.relora_structural import split_layers
            merge_layers,_=split_layers(self.lora_layers)
            moss_merge=collect_merge(self)
        merged_count = merge_lora_into_base(merge_layers)
        if getattr(self,'is_moss_image',False):commit_merge(self,moss_merge,merged_count)
        print(f"{self.log_prefix} Merged {merged_count}/{len(merge_layers)} LoRA layers into base model")

        reinitialize_lora(merge_layers)
        if getattr(self,"is_iris_3b",False):
            for conductor in self._layer_offload_conductors(): conductor.invalidate_cached_weights()
        print(f"{self.log_prefix} Reinitialized LoRA layers (A=kaiming, B=zeros)")

        trainable_param_ids = ({id(p) for layer in merge_layers.values() for p in layer.parameters() if p.requires_grad}
            if getattr(self,'is_moss_image',False) else self._get_trainable_param_ids())
        optimizers=[self.optimizer]
        if self.fused_optimizer_groups is not None:
            optimizers.extend(optimizer for optimizer in self.fused_optimizer_groups.optimizers
                              if optimizer is not self.optimizer)
        if getattr(self,"is_iris_3b",False):
            from .relora_utils import reset_optimizer_collection
            parameters=[];seen=set()
            for layer in self.lora_layers.values():
                for parameter in layer.parameters():
                    if parameter.requires_grad and id(parameter) not in seen:
                        parameters.append(parameter);seen.add(id(parameter))
            reset_optimizer_collection(optimizers,self.optimizer_reset_strategy,self.optimizer_pruning_ratio,
                                       trainable_param_ids,parameters)
        else:
            reset_optimizer_state(
                self.optimizer,
                strategy=self.optimizer_reset_strategy,
                pruning_ratio=self.optimizer_pruning_ratio,
                trainable_param_ids=trainable_param_ids,
            )
        print(f"{self.log_prefix} Reset optimizer state (strategy={self.optimizer_reset_strategy})")

        # The fused clip's running scales describe the gradients of the adapters
        # that were just merged away and re-initialised, so every one of them is
        # about to change scale legitimately. Kept, they would clip the new
        # adapters against the old ones' history.
        clipper = getattr(self, "_fused_grad_clipper", None)
        if clipper is not None:
            clipper.reset_scales()
            print(f"{self.log_prefix} Reset fused gradient-clip scales "
                  f"(warmup restarts for every parameter)")

        # If fused optimizer groups, reset all optimizers
        if self.fused_optimizer_groups is not None and not getattr(self,"is_iris_3b",False):
            for i, optimizer in enumerate(self.fused_optimizer_groups.optimizers):
                if optimizer is not self.optimizer:  # Already reset above
                    reset_optimizer_state(
                        optimizer,
                        strategy=self.optimizer_reset_strategy,
                        pruning_ratio=self.optimizer_pruning_ratio,
                        trainable_param_ids=trainable_param_ids,
                    )

        self._relora_optimizer_reset={"step":int(global_step),"strategy":self.optimizer_reset_strategy}
        self._add_lr_restart(global_step)

        if self.relora_merge_unit == "epochs":
            self._last_merge_epoch = epoch

        if getattr(self,'is_moss_image',False):self._moss_relora_last_merge_step=global_step

        # Free CUDA cache after merge cycle
        torch.cuda.empty_cache()

        print(f"{self.log_prefix} Merge-Reinit Cycle #{self.merge_count} complete")
        print(f"{self.log_prefix} ========================================")

    def _save_pre_merge_checkpoint(self, global_step: int, epoch: int):
        """
        Save a pre-merge LoRA checkpoint for debugging and recovery.

        The checkpoint is saved with a '_premerge_N' suffix to distinguish
        it from regular checkpoints.

        Args:
            global_step: Current global step
            epoch: Current epoch
        """
        directory = self.output_dir
        if getattr(self, "is_iris_3b", False):
            directory = directory / "relora_premerge"
            directory.mkdir(parents=True, exist_ok=True)
        checkpoint_path = directory / f"{self.run_name}_step_{global_step:06d}_premerge_{self.merge_count}.safetensors"
        try:
            self.adapter.save_checkpoint(
                self.lora_layers, global_step, epoch, checkpoint_path
            )
            print(f"{self.log_prefix} Saved pre-merge checkpoint: {checkpoint_path.name}")
        except Exception as e:
            print(f"{self.log_prefix} WARNING: Failed to save pre-merge checkpoint: {e}")

    def _record_completed_training_batch(self, step, epoch, batch_idx):
        if getattr(self, "is_iris_3b", False):
            self._iris_relora_completed_batch = (step, epoch, batch_idx)

    @property
    def _interrupted_checkpoint_bundle_writer(self):
        if not getattr(self, "is_iris_3b", False):
            return None
        def save(step, epoch, batch_idx, multi_noise_timesteps, save_kind):
            boundary = getattr(self, "_iris_relora_completed_batch", (0, 0, 0))
            if boundary[0] != step:
                raise ValueError("Iris ReLoRA interrupt has no completed batch boundary")
            return self._save_checkpoint_bundle(step, boundary[1], boundary[2], multi_noise_timesteps, save_kind)
        return save

    def _existing_checkpoint_set_parts(self):
        if not getattr(self, "is_iris_3b", False):
            return super()._existing_checkpoint_set_parts()
        from .base_trainer import (_list_checkpoint_entries, _checkpoint_step_from_name,
                                   _checkpoint_set_byte_parts, _file_bytes,
                                   EMA_ENTRY_MARKER, QUARANTINE_ENTRY_MARKER)
        from core.models.iris_3b.relora_bundle import bundle_path, read_manifest
        entries = _list_checkpoint_entries(self.output_dir,
            exclude_substr=("vision_encoder", EMA_ENTRY_MARKER, QUARANTINE_ENTRY_MARKER))
        entries.sort(key=lambda path: _checkpoint_step_from_name(path.name) or 0, reverse=True)
        parts = []
        for entry in entries:
            manifest = bundle_path(entry)
            if not manifest.is_file():
                parts.append(_checkpoint_set_byte_parts(entry))
                continue
            record = read_manifest(entry)
            weights = sidecars = 0
            for name in record["files"]:
                size = _file_bytes(entry.parent / name)
                if name.endswith(".safetensors"):
                    weights += size
                else:
                    sidecars += size
            parts.append((weights, sidecars + _file_bytes(manifest)))
        return parts

    def _estimate_checkpoint_set_bytes(self, parts):
        estimate = super()._estimate_checkpoint_set_bytes(parts)
        if not getattr(self, "is_iris_3b", False) or parts:
            return estimate
        from core.models.iris_3b.relora_artifacts import native_base,bundled_decoder
        with native_base(self.transformer) as model:
            base_bytes = sum(value.numel() * value.element_size() for value in model.state_dict().values())
        decoder=bundled_decoder(self)
        if decoder is not None:
            with native_base(decoder) as model:
                base_bytes+=sum(value.numel()*value.element_size() for value in model.state_dict().values())
        from core.models.iris_3b.training_references import reference_capable
        encoder = getattr(self, "iris_3b_encoder", None)
        if reference_capable(encoder):
            base_bytes += sum(value.numel() * value.element_size() for value in encoder.vision.state_dict().values())
        copies = 2 if getattr(self, "use_ema", False) else 1
        extra = 0
        if copies == 2:
            extra = sum(value.numel() * value.element_size() for value in self.adapter.export_state_dict(self.lora_layers).values())
            extra += sum(value.numel() * value.element_size() for value in self.ema_shadow.values())
        return estimate + copies * base_bytes + extra + 1024 * 1024

    def _save_checkpoint_bundle(self, step, epoch, batch_idx, multi_noise_timesteps, save_kind="periodic"):
        if not getattr(self, "is_iris_3b", False):
            return super()._save_checkpoint_bundle(step, epoch, batch_idx, multi_noise_timesteps, save_kind)
        from core.models.iris_3b.relora_bundle import save_bundle
        return save_bundle(self, step, epoch, batch_idx, multi_noise_timesteps, save_kind)

    def _delete_partial_step_artifacts(self, step):
        if getattr(self, "is_iris_3b", False) and getattr(self, "_iris_relora_rollback_step", None) == step:
            return
        return super()._delete_partial_step_artifacts(step)

    def _cleanup_old_checkpoints(self, max_step_saves_to_keep: int):
        super()._cleanup_old_checkpoints(max_step_saves_to_keep)
        if not getattr(self, "is_iris_3b", False) or max_step_saves_to_keep <= 0:
            return
        from .base_trainer import (CHECKPOINT_BUNDLE_STAGES, _checkpoint_member_files,
                                   _checkpoint_step_from_name)
        directory = self.output_dir / "relora_premerge"
        entries = [path for path in directory.glob("*_premerge_*.safetensors")
                   if (not path.name.endswith("_relora_base.safetensors")
                       and path.stem.rsplit("_premerge_", 1)[1].isdigit())]
        entries.sort(key=lambda path: (_checkpoint_step_from_name(path.name) or 0,
                     int(path.stem.rsplit("_premerge_", 1)[1])), reverse=True)
        progress = getattr(self, "_checkpoint_bundle_progress", None)
        latest_recovery = max((_checkpoint_step_from_name(path.name) or 0 for path in entries), default=0)
        if (not isinstance(progress, tuple) or progress[0] < latest_recovery
                or not set(progress[1]).issuperset(CHECKPOINT_BUNDLE_STAGES)):
            return
        for entry in entries[max_step_saves_to_keep:]:
            for member in _checkpoint_member_files(entry):
                self._safe_unlink(member)
        for companion in directory.glob("*_relora_base.safetensors"):
            adapter = companion.with_name(companion.name.removesuffix("_relora_base.safetensors") + ".safetensors")
            if not adapter.is_file():
                self._safe_unlink(companion)

    def _get_trainable_param_ids(self) -> Set[int]:
        """
        Collect Python IDs of all trainable LoRA parameters.

        Used to target optimizer state reset only for LoRA parameters
        (preserving any base model state if it exists).

        Returns:
            Set of parameter IDs (from id())
        """
        param_ids = set()
        for lora_layer in self.lora_layers.values():
            for param in lora_layer.parameters():
                if param.requires_grad:
                    param_ids.add(id(param))
        return param_ids

    def _add_lr_restart(self, global_step: int):
        """
        Record the merge's warmup restart on the schedule timeline.

        Seam (d) of the design's §5.2. One event, not one per scheduler: under
        fused optimizer groups the N schedulers share a single timeline, so they
        cannot disagree about where a restart is.

        Args:
            global_step: Step at which the restart occurs (logged; the event's
                position is on the scheduler axis)
        """
        timeline = getattr(self, "lr_timeline", None)
        if timeline is None:
            print(f"{self.log_prefix} WARNING: no LR schedule timeline; the merge at "
                  f"step {global_step} will not restart the warmup")
            return

        at = live_scheduler_step(self)
        result = timeline.add("restart", at=at)
        if result == "applied":
            # This hook runs AFTER scheduler.step(), so the param groups still
            # hold the pre-restart LR; without rewriting them the reinitialized
            # adapter would take one more step at it.
            reapply_lr_schedule_position(self)
        print(f"{self.log_prefix} Added LR warmup restart at scheduler step {at} "
              f"(global step {global_step}): {result}")


    def _setup_ema(self):
        super()._setup_ema()
        if getattr(self,"is_iris_3b",False) and self.use_ema:
            from core.models.iris_3b.relora_ema import setup
            setup(self)

    def _supports_fused_ema(self):
        return bool(getattr(self,"is_iris_3b",False))

    def _update_ema(self):
        if getattr(self,"is_iris_3b",False) and getattr(self,"use_ema",False):
            from core.models.iris_3b.relora_ema import update
            self._flush_layer_offload_conductors()
            return update(self)
        return super()._update_ema()

    def _save_ema_checkpoint(self, step: int, epoch: int):
        if getattr(self,"is_iris_3b",False) and getattr(self,"use_ema",False):
            from core.models.iris_3b.relora_ema import zero_adapter_ups
            with zero_adapter_ups(self):
                return super()._save_ema_checkpoint(step,epoch)
        return super()._save_ema_checkpoint(step,epoch)

    def load_training_state(self, step: int) -> Optional[dict]:
        from core.models.iris_3b.relora_artifacts import resume_identity
        with resume_identity(self, step):
            return super().load_training_state(step)

    def load_optimizer_state(self, step: int) -> bool:
        from core.models.iris_3b.relora_artifacts import resume_identity
        with resume_identity(self, step):
            return super().load_optimizer_state(step)

    def load_ema_state(self, step: int) -> bool:
        from core.models.iris_3b.relora_artifacts import resume_identity
        with resume_identity(self, step):
            if getattr(self,"is_iris_3b",False) and getattr(self,"use_ema",False):
                from core.models.iris_3b.relora_ema import restore
                path=self.output_dir/f"{self.run_name}_step_{step:06d}_ema_state.pt"
                return restore(self,path,step)
            return super().load_ema_state(step)

    def save_training_state(self, step: int, epoch: int, batch_idx: int, multi_noise_timesteps: int = 1):
        """
        Save training state with ReLoRA-specific fields.

        Adds merge_count and last_merge_epoch to the standard training state.

        Args:
            step: Current global step
            epoch: Current epoch
            batch_idx: Current batch index
            multi_noise_timesteps: MNT value
        """
        super().save_training_state(step, epoch, batch_idx, multi_noise_timesteps)

        # Append ReLoRA state to the saved JSON
        import json
        state_file = self.output_dir / f"{self.run_name}_step_{step:06d}_state.json"
        if state_file.exists():
            with open(state_file, 'r') as f:
                state = json.load(f)

            state["merge_count"] = self.merge_count
            state["last_merge_epoch"] = self._last_merge_epoch
            state["relora_optimizer_reset"] = getattr(self,"_relora_optimizer_reset",None)
            if getattr(self,"is_iris_3b",False):
                device=torch.device(self.device)
                state["relora_rng_state"]={"cpu":torch.random.get_rng_state().tolist(),
                    "cuda":torch.cuda.get_rng_state(device).tolist() if device.type=="cuda" else None}
            if getattr(self,'is_moss_image',False):
                from core.models.moss_image.relora_accumulation import capture
                value=capture(self)
                if value is not None:state['moss_relora_accumulation']=value

            with open(state_file, 'w') as f:
                json.dump(state, f, indent=2)

    def _restore_step_random_state(self,state):
        if not getattr(self,"is_iris_3b",False) or getattr(self,"_relora_rng_restored",False):return
        from core.models.iris_3b.relora_artifacts import decode_rng_state
        cpu, cuda = decode_rng_state(state, self.device)
        device = torch.device(self.device)
        torch.random.set_rng_state(cpu)
        if device.type=="cuda":torch.cuda.set_rng_state(cuda,device)
        self._relora_rng_restored=True

    def _restore_relora_state(self, state: dict):
        """
        Restore ReLoRA-specific state from training state dict.

        Called during resume to restore merge_count and epoch tracking.

        Args:
            state: Training state dict loaded from JSON
        """
        self.merge_count = state.get('merge_count', 0)
        self._last_merge_epoch = state.get('last_merge_epoch', -1)
        self._relora_optimizer_reset = state.get('relora_optimizer_reset')
        if getattr(self, "is_iris_3b", False):
            self._iris_relora_completed_batch = (state['global_step'], state['epoch'], state['batch_idx'])
        if getattr(self,'is_moss_image',False):
            from core.models.moss_image.relora_accumulation import restore
            restore(self,state)

        if self.merge_count > 0:
            print(f"{self.log_prefix} Restored ReLoRA state: merge_count={self.merge_count}")
            if self.relora_merge_unit == "epochs":
                print(f"{self.log_prefix}   last_merge_epoch={self._last_merge_epoch}")
        # The restarts themselves come back with the schedule timeline in
        # state.json. Checkpoints that predate that are handled by
        # _restore_legacy_lr_restarts, which install_lr_schedule_events calls
        # after the load -- not from here, which runs before it.

    def _restore_legacy_lr_restarts(self, position: int) -> None:
        """
        Rebuild `restart` events for a checkpoint that carries none.

        Since P4 a merge IS a timeline event and is restored with the rest of
        state.json; this is the back-compat path for checkpoints written before
        that, which record only ``merge_count``. Only step-unit merges can be
        placed from it -- an epoch-unit run's merge steps were never recorded
        anywhere, which is why the old re-registration dropped them outright.

        Args:
            position: the resumed scheduler-axis position; restarts after it
                belong to a future this resume has rewound past.
        """
        timeline = getattr(self, "lr_timeline", None)
        if timeline is None or self.merge_count <= 0:
            return
        if timeline.restarts():
            return

        if self.relora_merge_unit != "steps":
            print(f"{self.log_prefix} WARNING: this checkpoint predates LR restart events "
                  f"and merges by epoch, so the steps of its {self.merge_count} past "
                  f"merge(s) are not recorded anywhere. The schedule resumes as if none "
                  f"had happened; merges from here on are recorded.")
            return

        interval = lr_scheduler_advance_interval(self)
        restored = 0
        for i in range(1, self.merge_count + 1):
            at = to_scheduler_axis(i * self.relora_merge_every, interval)
            if at > position:
                break
            if timeline.add("restart", at=at) == "applied":
                restored += 1
        print(f"{self.log_prefix} Restored {restored} LR restart point(s) from merge_count "
              f"(estimated positions: this checkpoint predates restart events)")
