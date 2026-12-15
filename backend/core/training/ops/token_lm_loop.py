"""Token-native causal-LM training loop shared by the YuE2 and ACE Music planners.

It never enters the image/latent cache code of ``BaseTrainer.train``; each architecture builds its
examples, collation and loss, and chooses how resume weights are restored.
"""
from __future__ import annotations

import contextlib
import math
import random
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch


def reload_datasets(trainer, datasets, epoch: int) -> bool:
    """Reprocess captions for ``epoch`` through each dataset's ``reload_for_epoch``; whether any reloaded."""
    reloaded = False
    for dataset in datasets:
        if not hasattr(dataset, "reload_for_epoch"):
            continue
        items = dataset.reload_for_epoch(epoch_num=epoch, run_id=trainer.run_id)
        if items is not None:
            dataset.items = items
            reloaded = True
    return reloaded


def resume_adapter_weights(trainer, resume_from_checkpoint, *, label: str) -> Optional[int]:
    """Load a LoRA checkpoint named by ``resume_from_checkpoint``; ``None`` when ``latest`` finds none."""
    if str(resume_from_checkpoint).lower() == "latest":
        found = trainer.find_latest_checkpoint()
        if found is None:
            return None
        checkpoint = Path(found[0])
    else:
        candidate = trainer.output_dir / str(resume_from_checkpoint)
        checkpoint = candidate if candidate.is_file() else Path(str(resume_from_checkpoint))
        if not checkpoint.is_file():
            raise ValueError(f"{label} resume checkpoint does not exist: {resume_from_checkpoint}")
    return int(trainer.load_checkpoint(str(checkpoint)))


def _save_recovery_bundle(trainer, *, label: str, step: int, epoch: int, batch_idx: int,
                          max_step_saves_to_keep: int, max_optimizer_saves_to_keep: int) -> None:
    """Best-effort paired recovery save."""
    if step < 1:
        print(f"{trainer.log_prefix} No completed {label} update to recover")
        return
    try:
        trainer.save_checkpoint(step, epoch)
    except Exception as exc:
        print(f"{trainer.log_prefix} {label} recovery checkpoint failed: {exc}")
        return
    try:
        trainer.save_optimizer_state(step)
    except Exception as exc:
        print(f"{trainer.log_prefix} {label} recovery optimizer state failed: {exc}")
    try:
        trainer.save_training_state(step, epoch, batch_idx)
    except Exception as exc:
        print(f"{trainer.log_prefix} {label} recovery training state failed: {exc}")
    _cleanup(trainer, label, step, max_step_saves_to_keep, max_optimizer_saves_to_keep)


def _cleanup(trainer, label, step, max_step_saves_to_keep, max_optimizer_saves_to_keep) -> None:
    if hasattr(trainer, "_cleanup_old_checkpoints"):
        try:
            trainer._cleanup_old_checkpoints(int(max_step_saves_to_keep or 0))
        except Exception as exc:
            print(f"{trainer.log_prefix} {label} checkpoint cleanup failed: {exc}")
    if hasattr(trainer, "_cleanup_old_optimizer_states"):
        try:
            trainer._cleanup_old_optimizer_states(int(max_optimizer_saves_to_keep or 0), current_step=step)
        except Exception as exc:
            print(f"{trainer.log_prefix} {label} optimizer cleanup failed: {exc}")


def _save(trainer, step, epoch, batch_index, max_step_saves_to_keep, max_optimizer_saves_to_keep):
    trainer.save_checkpoint(step, epoch)
    trainer.save_optimizer_state(step)
    trainer.save_training_state(step, epoch, batch_index)
    from core.training.checkpoint_upload import notify_checkpoint
    notify_checkpoint(trainer, step)
    if hasattr(trainer, "_cleanup_old_checkpoints"):
        trainer._cleanup_old_checkpoints(int(max_step_saves_to_keep or 0))
    if hasattr(trainer, "_cleanup_old_optimizer_states"):
        trainer._cleanup_old_optimizer_states(int(max_optimizer_saves_to_keep or 0), current_step=step)


def run_token_lm_loop(trainer, *, label: str, examples: Sequence, collate: Callable[[list], dict],
                      compute_loss: Callable[[torch.nn.Module, dict], torch.Tensor], datasets,
                      dataset_fingerprint: dict, resume_weights: Callable[[object], Optional[int]],
                      num_epochs=1, total_steps=None, batch_size=1, save_every_n_steps=500,
                      gradient_accumulation_steps=1, max_grad_norm=1.0, optimizer_type="adamw",
                      lr_scheduler_type="constant", progress_callback=None, update_total_steps_callback=None,
                      resume_from_checkpoint=None, max_step_saves_to_keep=10,
                      max_optimizer_saves_to_keep=1,
                      refresh_examples: Optional[Callable[[int], Optional[Sequence]]] = None) -> bool:
    """Train ``trainer.transformer`` on ``examples``; ``resume_weights(request)`` returns the restored step.

    ``refresh_examples(epoch)`` runs at the start of every epoch and returns that epoch's examples, or
    ``None`` to keep the current ones; the count must not change.
    """
    batches_per_epoch = math.ceil(len(examples) / batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch / gradient_accumulation_steps)
    planned_steps = int(total_steps) if total_steps else int(num_epochs) * updates_per_epoch
    if planned_steps < 1:
        raise ValueError(f"{label} training requires at least one step")
    trainer._training_datasets = datasets
    trainer._dataset_fingerprint = dataset_fingerprint
    trainer._batches_per_epoch = batches_per_epoch
    trainer._grad_accum_steps = gradient_accumulation_steps
    trainer.setup_optimizer(optimizer_type, lr_scheduler_type, planned_steps)

    global_step = 0
    start_epoch = 0
    resume_batch = 0
    if resume_from_checkpoint:
        restored = resume_weights(resume_from_checkpoint)
        if restored is not None:
            global_step = int(restored)
            state = trainer.load_training_state(global_step)
            trainer._fast_forward_lr_schedulers(global_step)
            if not trainer.load_optimizer_state(global_step):
                trainer._rearm_warmup_after_optimizer_reset(global_step)
            trainer._reassert_config_lr_on_resume()
            if state:
                start_epoch = int(state.get("epoch", 0))
                if state.get("dataset_fingerprint") == trainer._dataset_fingerprint:
                    resume_batch = int(state.get("batch_idx", 0))
                    random.setstate(state["random_state"])
                else:
                    print(f"{trainer.log_prefix} {label} dataset changed; restarting "
                          f"epoch {start_epoch + 1} at batch 0 with checkpoint weights")
    if update_total_steps_callback:
        update_total_steps_callback(planned_steps)
    model = trainer.transformer
    model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    save_interval = max(0, int(save_every_n_steps or 0))
    last_saved = global_step
    accumulated = 0
    epoch = start_epoch
    completed_batch = resume_batch
    try:
        while global_step < planned_steps:
            trainer._current_epoch = epoch
            if refresh_examples is not None:
                refreshed = refresh_examples(epoch)
                if refreshed is not None:
                    if len(refreshed) != len(examples):
                        raise ValueError(f"{label} epoch {epoch + 1} built {len(refreshed)} examples; "
                                         f"the run planned {len(examples)}")
                    examples = refreshed
            order = list(range(len(examples)))
            trainer._epoch_batch_rng_state = random.getstate()
            random.shuffle(order)
            first_item = min(len(order), resume_batch * batch_size)
            for batch_index in range(first_item, len(order), batch_size):
                if global_step >= planned_steps:
                    break
                trainer._check_stop_requested()
                rows = [examples[index] for index in order[batch_index:batch_index + batch_size]]
                batch = {key: value.to(trainer.device, non_blocking=True) for key, value in collate(rows).items()}
                autocast_supported = (trainer.device.type == "cuda"
                                      or (trainer.device.type == "cpu" and trainer.training_dtype == torch.bfloat16))
                autocast = (torch.autocast(device_type=trainer.device.type, dtype=trainer.training_dtype)
                            if trainer.mixed_precision and autocast_supported else contextlib.nullcontext())
                with autocast:
                    loss = compute_loss(model, batch)
                    scaled_loss = loss / gradient_accumulation_steps
                scaler = getattr(trainer, "scaler", None)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accumulated += 1
                last_batch = batch_index + batch_size >= len(order)
                if accumulated < gradient_accumulation_steps and not last_batch:
                    continue
                parameters = [parameter for group in trainer.optimizer.param_groups
                              for parameter in group["params"] if parameter.grad is not None]
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(trainer.optimizer)
                if accumulated < gradient_accumulation_steps:
                    correction = gradient_accumulation_steps / accumulated
                    for parameter in parameters:
                        parameter.grad.mul_(correction)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
                if scaler is not None and scaler.is_enabled():
                    scaler.step(trainer.optimizer)
                    scaler.update()
                else:
                    trainer.optimizer.step()
                trainer.optimizer.zero_grad(set_to_none=True)
                trainer.lr_scheduler.step()
                accumulated = 0
                global_step += 1
                completed_batch = batch_index // batch_size + 1
                loss_value = float(loss.detach())
                learning_rate = float(trainer.optimizer.param_groups[0]["lr"])
                if trainer.run_id is not None:
                    trainer._log_metrics_to_db(global_step, loss=loss_value, learning_rate=learning_rate,
                                               grad_norm=float(grad_norm))
                if progress_callback:
                    progress_callback(phase="training", step=global_step, total=planned_steps, epoch=epoch,
                                      loss=loss_value, lr=learning_rate)
                if save_interval and global_step % save_interval == 0:
                    _save(trainer, global_step, epoch, completed_batch,
                          max_step_saves_to_keep, max_optimizer_saves_to_keep)
                    last_saved = global_step
            resume_batch = 0
            epoch += 1
            completed_batch = 0
        if global_step and last_saved != global_step:
            _save(trainer, global_step, max(0, epoch - 1), batches_per_epoch,
                  max_step_saves_to_keep, max_optimizer_saves_to_keep)
        return False
    except (KeyboardInterrupt, Exception):
        _save_recovery_bundle(trainer, label=label, step=global_step, epoch=epoch, batch_idx=completed_batch,
                              max_step_saves_to_keep=max_step_saves_to_keep,
                              max_optimizer_saves_to_keep=max_optimizer_saves_to_keep)
        raise
    finally:
        model.eval()
        if trainer.run_id is not None and trainer._metrics_buffer:
            trainer._log_metrics_to_db(global_step, force_flush=True)
