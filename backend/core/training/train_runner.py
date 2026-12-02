"""
Training Runner for SushiUI

Entry point for training processes. Reads YAML config and executes training.
Can be run as: python -m core.train_runner config.yaml run_id
"""

import sys
import os

_stopped_worker_ready_to_exit = False


def _exit_stopped_windows_worker():
    if _stopped_worker_ready_to_exit:
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                stream.flush()
        os._exit(2)


if __name__ == "__main__" and sys.platform == "win32":
    import atexit

    # Run after library atexit hooks and before CPython frees the training heap.
    atexit.register(_exit_stopped_windows_worker)

import yaml
import signal
import time
_worker_entry_clock = (time.perf_counter(), time.process_time(), time.time())
import re
import json
import threading

# Reduce CUDA caching-allocator fragmentation across the many aspect-ratio bucket
# shapes (the allocator otherwise reserves a non-reusable block per distinct shape,
# so `reserved` grows far beyond `allocated` and the real "available VRAM" becomes
# history-dependent). MUST be set before torch initialises the CUDA allocator.
# Respect an existing user setting (escape hatch: set PYTORCH_CUDA_ALLOC_CONF).
#   - expandable_segments: best fix, but LINUX-ONLY (PyTorch logs "not supported on
#     this platform" on Windows), so only enable it off-Windows.
#   - garbage_collection_threshold: cross-platform; releases cached blocks once
#     reserved exceeds the fraction, so reserved tracks the live shape instead of
#     the union of every shape seen.
import platform as _platform
_alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
_opts = []
if "expandable_segments" not in _alloc_conf and _platform.system() != "Windows":
    _opts.append("expandable_segments:True")
if "garbage_collection_threshold" not in _alloc_conf:
    _opts.append("garbage_collection_threshold:0.8")
if _opts:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        (_alloc_conf + "," if _alloc_conf else "") + ",".join(_opts))
    print(f"[TrainRunner] PYTORCH_CUDA_ALLOC_CONF={os.environ['PYTORCH_CUDA_ALLOC_CONF']}")

# Belt-and-braces on top of the per-module disable_scaled_mm() calls every
# trainer-side loader already makes (see krea2_ops.py / ideogram4_ops.py): force
# the whole training process onto the dequant-only FP8 path regardless of which
# loader ran, so a future training entry point that obtains an Fp8Linear module
# without going through those loaders cannot silently regress into W8A8.
#
# UNCONDITIONAL, not setdefault(): training_process.py hands this subprocess an
# os.environ.copy() of the backend's environment, so an operator who launched the
# backend with SUSHI_FP8_SCALED_MM=1 (for inference) had that "1" INHERITED here
# and setdefault() left it in place -- exactly the case this line exists to
# prevent. Training has no legitimate use for W8A8: a LoRA fitted against W8A8
# conditioning (~2.7e-02 rel RMS noisier) is fitted against a base function
# nobody runs at inference.
#
# MUST be set before `core.models.ideogram4.vendor.fp8_linear` is first
# imported: `_SCALED_MM_ENABLED` is initialized from this variable at that
# module's import time, and nothing above this point (stdlib only, plus the
# PYTORCH_CUDA_ALLOC_CONF logic) imports it or anything that transitively
# imports it. The runtime toggle (set_scaled_mm_enabled / the
# /system/fp8-scaled-mm endpoint) lives in the API process and cannot reach this
# one, so the import-time value is the whole story here.
os.environ["SUSHI_FP8_SCALED_MM"] = "0"
# Identical treatment for the INT8 W8A8 path (torch._int_mm). Same inheritance
# problem, same reasoning, same ordering requirement: `int8_linear`'s
# `_INT8_MM_ENABLED` is initialized from this variable at ITS import time, and
# nothing above this line imports it.
os.environ["SUSHI_INT8_MM"] = "0"

import torch
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

backend_dir = Path(__file__).parent.parent.parent  # backend/
sys.path.insert(0, str(backend_dir))

from core.training.startup_timing import begin_startup, startup_stage, timed_startup

from database import (
    TrainingSessionLocal,
    ensure_training_schema,
    get_datasets_db,
    get_training_db,
)
from database.models import TrainingRun, Dataset, DatasetItem, DatasetCaption
from sqlalchemy.orm import Session
from core.training.caption_processor import (
    apply_caption_dropout,
    get_default_caption_processing_config,
    process_caption,
)
from core.training.base_trainer import DEFAULT_MAX_OPTIMIZER_SAVES_TO_KEEP
from api.param_defaults import TRAINING_DEFAULTS, TRAINING_SAMPLE_DEFAULTS_BY_ARCH

# Second half of the FP8 hard-off above. The env write only works while nothing
# has imported fp8_linear yet, which holds for the shipped launch path
# (training_process.py runs this file as a SCRIPT, so `core.training/__init__` --
# which pulls base_trainer and, transitively, fp8_linear -- is not executed
# before line 57). It does NOT hold for `import core.training.train_runner`,
# where the package __init__ runs first and `_SCALED_MM_ENABLED` is already
# initialized from the inherited environment by then. This call is order-
# independent: it flips the module global whenever fp8_linear is reachable, and
# it also clears any probe cache that a "1" had populated.
try:
    from core.models.ideogram4.vendor.fp8_linear import set_scaled_mm_enabled as _fp8_hard_off
    _fp8_hard_off(False, origin="default")
except Exception as _e:  # pragma: no cover - fp8 support is optional at import time
    print(f"[TrainRunner] Could not force the FP8 dequant path: {_e}")

# Same second half for INT8. Separate try block on purpose: if the fp8 import
# fails for any reason, the int8 hard-off must still run.
try:
    from core.models.ideogram4.vendor.int8_linear import set_int8_mm_enabled as _int8_hard_off
    _int8_hard_off(False, origin="default")
except Exception as _e:  # pragma: no cover - int8 support is optional at import time
    print(f"[TrainRunner] Could not force the INT8 dequant path: {_e}")


def _is_krea2_base_model(base_model_path: str) -> bool:
    """Krea 2 base-model check for the bf16 force.

    Path-name match first (cheap, also covers not-yet-downloaded/scratch specs),
    then key/config-based detection so renamed sushiUI checkpoints are caught.
    """
    lowered = base_model_path.lower()
    if 'krea2' in lowered or 'krea-2' in lowered:
        return True
    try:
        from core.model_loader import ModelLoader
        return ModelLoader.detect_model_type(base_model_path) == "krea2"
    except Exception:
        return False


def _is_bf16_native_base_model(base_model_path: str) -> bool:
    """Large bf16-native DiT / audio architectures not handled by name guards.
    caught by the per-name checks above. bf16 is their correct training dtype and
    is REQUIRED for Full fine-tune (fp16 Full-FT is rejected by the trainer --
    GradScaler.unscale_ needs fp32 master params; bf16 needs no scaler). Path-name
    match first, then key/config detection for renamed checkpoints.

    MiniMax-H3 is here for a sharper reason than "native precision": its released
    DiT is weight-only FP8 and `weight_dtype` is the dtype those codes DEQUANTIZE
    INTO inside every forward. Left at the non-bf16-native default (fp32), the
    50-block stack runs fp32 and the per-block dequantized-weight transient
    roughly doubles -- no error, just a run that is a different function from the
    measured one. `minimax_h3_ops.load_components` normalizes it as a second line
    of defence; this keeps the config that reaches the trainer honest in the first
    place."""
    lowered = (base_model_path or "").lower()
    if any(s in lowered for s in ("lens", "ltx", "ace-step", "acestep", "yue2",
                                  "minimax", "minimax_h3", "minimax-h3",
                                  "sensenova", "sense-nova", "qwen21", "qwen_image_21", "ming-image", "ming_image")):
        return True
    try:
        from core.model_loader import ModelLoader
        return ModelLoader.detect_model_type(base_model_path) in (
            "lens", "ltx2", "acestep", "minimax_h3", "sensenova", "yue2", "qwen_image_21", "ming_image_01")
    except Exception:
        return False


def _apply_sensenova_training_contract(
    base_model_path: str,
    network_type: str,
    train_config: Dict[str, Any],
    process_config: Dict[str, Any],
) -> bool:
    """Validate the SenseNova B1 training envelope, per training method.

    ``lora`` and ``full_finetune`` are the two accepted methods. Everything else
    is refused BY NAME rather than by falling through: this check is the only
    thing that ever refused a SenseNova ControlNet run (that method has a
    ``TRAINING_UNSUPPORTED`` entry but no trainer-side guard reading it, unlike
    ReLoRA's ``_refuse_unsupported_relora``), so accepting whatever is not LoRA
    would open it.

    Full fine-tuning adds the clauses of its memory budget that are knowable
    from the config alone (SENSENOVA_TRAINING_DESIGN.md 6.2/6.4); the rest are
    checked by ``ops.sensenova_ops.assert_full_finetune_contract``, still before
    the 17.6 GiB load.
    """
    if network_type == "vae_decoder":
        return False
    try:
        from core.model_loader import ModelLoader
        is_sensenova = ModelLoader.detect_model_type(base_model_path) == "sensenova"
    except Exception:
        lowered = (base_model_path or "").lower()
        is_sensenova = "sensenova" in lowered or "sense-nova" in lowered
    if not is_sensenova:
        return False
    if network_type not in ("lora", "full_finetune"):
        raise ValueError(
            f"SenseNova training supports network.type='lora' and "
            f"network.type='full_finetune', not '{network_type}'"
        )
    is_full_finetune = network_type == "full_finetune"
    from api.param_defaults import TRAINING_DEFAULTS

    refiner_request = str(train_config.get(
        "sensenova_latent_refiner",
        TRAINING_DEFAULTS["sensenova_latent_refiner"],
    )).strip().lower()
    if refiner_request not in {"inherit", "attach", "detach"}:
        raise ValueError(f"Unknown sensenova_latent_refiner {refiner_request!r}")
    refiner_mode = str(train_config.get(
        "sensenova_refiner_training_mode",
        TRAINING_DEFAULTS["sensenova_refiner_training_mode"],
    )).strip().lower()
    if refiner_mode not in {"joint", "refiner_only", "base_only"}:
        raise ValueError(f"Unknown sensenova_refiner_training_mode {refiner_mode!r}")
    refiner_width = _normalize_sensenova_integer(
        train_config, "sensenova_refiner_width", 0
    )
    if refiner_width and (not 16 <= refiner_width <= 1024 or refiner_width % 16):
        raise ValueError("sensenova_refiner_width must be 0 or a multiple of 16 in [16, 1024]")
    refiner_depth = _normalize_sensenova_integer(
        train_config, "sensenova_refiner_depth", 0
    )
    if refiner_depth and not 1 <= refiner_depth <= 8:
        raise ValueError("sensenova_refiner_depth must be 0 or in [1, 8]")
    refiner_lr = _normalize_sensenova_float(
        train_config, "sensenova_refiner_lr_factor", 1.0
    )
    if refiner_lr <= 0:
        raise ValueError("sensenova_refiner_lr_factor must be > 0")
    detach_mode = str(train_config.get(
        "sensenova_refiner_detach_mode", "anneal"
    )).strip().lower()
    if detach_mode not in {"anneal", "hard"}:
        raise ValueError(f"Unknown sensenova_refiner_detach_mode {detach_mode!r}")
    detach_steps = _normalize_sensenova_integer(
        train_config, "sensenova_refiner_detach_steps", 1000
    )
    if detach_steps < 1:
        raise ValueError("sensenova_refiner_detach_steps must be >= 1")
    train_config.update({
        "sensenova_latent_refiner": refiner_request,
        "sensenova_refiner_training_mode": refiner_mode,
        "sensenova_refiner_width": refiner_width,
        "sensenova_refiner_depth": refiner_depth,
        "sensenova_refiner_lr_factor": refiner_lr,
        "sensenova_refiner_detach_mode": detach_mode,
        "sensenova_refiner_detach_steps": detach_steps,
    })
    if not is_full_finetune and refiner_request != "inherit":
        raise ValueError("SenseNova refiner attach/detach requires full_finetune")
    if is_full_finetune and refiner_request in {"attach", "detach"} and not _normalize_sensenova_bool(
        train_config, "train_unet", True
    ):
        raise ValueError("SenseNova refiner attach/detach requires train_unet=true")
    if is_full_finetune and refiner_mode == "refiner_only":
        if _normalize_sensenova_bool(train_config, "train_text_encoder", False):
            raise ValueError("SenseNova refiner_only requires train_text_encoder=false")
        if bool(train_config.get("repa_enable", False)):
            raise ValueError("SenseNova refiner_only does not train a REPA projector")
        if train_config.get("sensenova_train_scopes"):
            raise ValueError("SenseNova refiner_only does not accept explicit trainable task scopes")
        if str(train_config.get(
            "sensenova_full_finetune_save_format", "mixed"
        )).strip().lower() != "mixed":
            raise ValueError("SenseNova refiner_only requires sensenova_full_finetune_save_format='mixed'")
        if train_config.get("vae_swap_source") or int(
            train_config.get("sensenova_gen_patch", 0) or 0
        ):
            raise ValueError("SenseNova refiner_only cannot rebuild the frozen base geometry")
    if is_full_finetune and refiner_mode != "refiner_only":
        try:
            from core.models.sensenova.loader import sensenova_checkpoint_metadata

            source_metadata = sensenova_checkpoint_metadata(base_model_path)
        except (OSError, ValueError, KeyError):
            source_metadata = {}
        portable_refiner_base = bool(
            source_metadata.get("sensenova_refiner_training_mode") == "refiner_only"
            and source_metadata.get("sensenova_save_layout_branch") == "both"
            and source_metadata.get("sensenova_save_format") == "bf16"
        )
        requested_format = str(train_config.get(
            "sensenova_full_finetune_save_format", "mixed"
        )).strip().lower()
        if portable_refiner_base and requested_format != "bf16":
            raise ValueError(
                "SenseNova base_only/joint training from a self-contained "
                "refiner distribution requires "
                "sensenova_full_finetune_save_format='bf16' because its frozen "
                "MoT half remains floating point"
            )
    if is_full_finetune and refiner_request == "attach":
        if int(train_config.get("lr_warmup_steps", 0) or 0) <= 0:
            raise ValueError("Attaching a SenseNova refiner requires lr_warmup_steps > 0")
        if not _normalize_sensenova_bool(train_config, "rewarmup_on_optimizer_reset", True):
            raise ValueError("Attaching a SenseNova refiner requires rewarmup_on_optimizer_reset=true")
    batch_size = _normalize_sensenova_integer(train_config, "batch_size", 1)
    if batch_size > 1 and not _normalize_sensenova_bool(train_config, "enable_bucketing", False):
        # A physical batch is one pixel tensor at one resolution (packed
        # prompts, SENSENOVA_TRAINING_DESIGN.md "Packed batches"); only the
        # bucket manager guarantees that.
        raise ValueError(
            f"SenseNova training with batch_size={batch_size} requires "
            "enable_bucketing so every item in a batch has the same resolution; "
            "batch_size=1 works without bucketing"
        )
    # Both methods: a LoRA on an already-latent base reaches apply_vae_swap
    # through the base's own component.vae declaration, with no
    # vae_swap_source for the full-fine-tune gate to key on.
    _check_sensenova_noise_scale(train_config, base_model_path,
                                 is_full_finetune=is_full_finetune)
    if is_full_finetune:
        _apply_sensenova_full_finetune_contract(
            train_config, base_model_path=base_model_path)
    elif (not _normalize_sensenova_bool(train_config, "train_unet", True)
          and not train_config.get("sensenova_train_scopes")):
        # LoRA only. Under full fine-tuning the understanding half alone is a
        # branch resolve_full_finetune_branch names ("und"); under LoRA it is
        # not an artefact -- SenseNovaLoRAAdapter.save_checkpoint refuses a
        # generation-free file, so the run would train to its first save (100
        # steps by default) and die there.
        raise ValueError(
            "Legacy SenseNova LoRA requires train_unet=True. To train an "
            "understanding-only LoRA for img2txt, configure explicit i2t task_views "
            "and sensenova_train_scopes=['understanding_decoder']."
        )
    _assert_sensenova_block_swap_contract(train_config)
    # Normalized, not gated: reference conditioning is armed run-globally here and
    # applied per item (Phase 3), and composes with a trainable understanding
    # branch (Phase U-3) rather than being refused against it. Strict typing
    # still applies.
    _normalize_sensenova_bool(train_config, "use_reference_images", False)
    phase_eviction = _normalize_sensenova_bool(
        train_config,
        "sensenova_mot_phase_eviction",
        TRAINING_DEFAULTS["sensenova_mot_phase_eviction"],
    )
    # Reused, never duplicated: SenseNova's prompt encoder IS the understanding
    # branch of the same LLM that denoises, so `train_text_encoder` arms
    # understanding-branch LoRA.
    train_understanding = _normalize_sensenova_bool(
        train_config, "train_text_encoder", False
    )
    four_phase = _normalize_sensenova_bool(
        train_config,
        "sensenova_four_phase_eviction",
        TRAINING_DEFAULTS["sensenova_four_phase_eviction"],
    )
    shared_prefix = _normalize_sensenova_bool(
        train_config,
        "sensenova_four_phase_shared_prefix",
        TRAINING_DEFAULTS["sensenova_four_phase_shared_prefix"],
    )
    reduction = str(
        train_config.get(
            "sensenova_four_phase_grad_reduction",
            TRAINING_DEFAULTS["sensenova_four_phase_grad_reduction"],
        )
        or TRAINING_DEFAULTS["sensenova_four_phase_grad_reduction"]
    ).strip().lower()
    if reduction not in ("sum", "mean"):
        raise ValueError(
            f"SenseNova sensenova_four_phase_grad_reduction must be 'sum' or "
            f"'mean', got {reduction!r}."
        )
    train_config["sensenova_four_phase_grad_reduction"] = reduction
    if shared_prefix and not four_phase:
        raise ValueError(
            "SenseNova sensenova_four_phase_shared_prefix requires "
            "sensenova_four_phase_eviction: it shares ONE boundary cut across an "
            "MNT window, and without the split there is no boundary cut to share."
        )
    if four_phase:
        # The lift of the refusal below, and its preconditions. Every clause is
        # restated by ops.sensenova_ops.assert_four_phase_contract inside the
        # trainer; what this adds is that the message arrives before the load.
        if not is_full_finetune:
            raise ValueError(
                "SenseNova sensenova_four_phase_eviction requires "
                "network.type='full_finetune': the split leaves the generation "
                "half on CPU at the step boundary, which is only safe on the "
                "fused backward route where each half is updated by its own "
                "per-parameter hooks while it is resident."
            )
        if not train_understanding:
            raise ValueError(
                "SenseNova sensenova_four_phase_eviction requires "
                "train_text_encoder: it exists so a TRAINED understanding half "
                "can still be evicted. With that half frozen, "
                "sensenova_mot_phase_eviction alone already does this."
            )
        if not phase_eviction:
            raise ValueError(
                "SenseNova sensenova_four_phase_eviction requires "
                "sensenova_mot_phase_eviction: on its own the split only adds a "
                "second backward and a recomputed understanding forward, with "
                "both halves resident exactly as they are without it."
            )
    elif train_understanding and phase_eviction:
        # An explicit error, not a silent auto-disable: both flags are opt-in,
        # and quietly dropping either one breaks a contract the user set (a VRAM
        # budget, or which weights get trained).
        raise ValueError(
            "SenseNova train_text_encoder cannot be combined with "
            "sensenova_mot_phase_eviction: the understanding half must stay "
            "GPU-resident until backward, while the evictor moves it to CPU for "
            "the denoise phase. Set sensenova_four_phase_eviction to split the "
            "backward at the prefix KV cache instead, which keeps the "
            "understanding half through its own backward; that route is "
            "full-finetune only. Otherwise disable one of the two."
        )
    if phase_eviction and is_full_finetune:
        # The evictor requires the two MoT halves to be per-layer symmetric
        # (`select_mot_weight_modules(require_exact_symmetry=True)`), and full
        # fine-tuning materializes only the branch it trains: `gen` or `und`
        # leaves one half bf16 and the other int8, so the halves differ in dtype
        # at every layer. Refused here rather than by the selector, which raises
        # AFTER the 17.6 GiB load and the materialize, in a message about
        # layer-0 mlp tensor shapes.
        train_gen = _normalize_sensenova_bool(train_config, "train_unet", True)
        if not (train_gen and train_understanding):
            raise ValueError(
                "SenseNova MoT phase eviction under full fine-tuning requires "
                "both train_unet and train_text_encoder (the 'both' branch): the "
                "evictor moves whole halves and requires them to hold the same "
                "kind of weight, but a single-branch full fine-tune materializes "
                "only the half it trains and leaves the other quantized. Train "
                "both halves, or disable sensenova_mot_phase_eviction."
            )
    if phase_eviction:
        groups = _normalize_sensenova_integer(
            train_config, "num_optimizer_groups", 0
        )
        if groups != 0:
            raise ValueError(
                "SenseNova MoT phase eviction requires num_optimizer_groups=0"
            )
        if _normalize_sensenova_bool(
            train_config, "block_swap_h2d_only", False
        ):
            raise ValueError(
                "SenseNova chooses block-swap writeback from the training method; "
                "set block_swap_h2d_only=false"
            )
    pageable_staging = _normalize_sensenova_bool(
        train_config,
        "sensenova_mot_pageable_staging",
        TRAINING_DEFAULTS["sensenova_mot_pageable_staging"],
    )
    if pageable_staging and not phase_eviction:
        raise ValueError(
            "SenseNova sensenova_mot_pageable_staging requires "
            "sensenova_mot_phase_eviction: it selects how the evictor stages "
            "a half to CPU, and with the evictor off nothing is ever staged."
        )
    overlap_transfer = _normalize_sensenova_bool(
        train_config,
        "sensenova_mot_overlap_transfer",
        TRAINING_DEFAULTS["sensenova_mot_overlap_transfer"],
    )
    if overlap_transfer and not phase_eviction:
        raise ValueError(
            "SenseNova sensenova_mot_overlap_transfer requires "
            "sensenova_mot_phase_eviction: it selects how the evictor moves a "
            "half, and with the evictor off nothing is ever moved."
        )
    if overlap_transfer and pageable_staging:
        # Refused rather than silently degraded: see sensenova_phase_eviction's
        # OVERLAPPED TRANSFER note.
        raise ValueError(
            "SenseNova sensenova_mot_overlap_transfer cannot be combined with "
            "sensenova_mot_pageable_staging: an async copy against pageable "
            "host memory is staged through a driver bounce buffer and is "
            "effectively host-synchronous, so the overlap would pay its "
            "correctness cost for no concurrency. Enable one of the two."
        )
    _warn_on_sensenova_timestep_sampling(base_model_path, train_config)
    train_config["text_encoding_mode"] = "onthefly_gpu"
    train_config["latent_encoding_mode"] = "onthefly_gpu"
    return True


def _assert_sensenova_block_swap_contract(train_config: Dict[str, Any]) -> None:
    from api.param_defaults import TRAINING_DEFAULTS

    blocks_to_swap = _normalize_sensenova_integer(train_config, "blocks_to_swap", 0)
    if not 0 <= blocks_to_swap < 42:
        raise ValueError(
            f"SenseNova blocks_to_swap must be between 0 and 41, got {blocks_to_swap}"
        )
    if blocks_to_swap == 0:
        return
    if not _normalize_sensenova_bool(
        train_config,
        "gradient_checkpointing",
        TRAINING_DEFAULTS["gradient_checkpointing"],
    ):
        raise ValueError("SenseNova block swap requires gradient_checkpointing=true")
    ring_size = _normalize_sensenova_integer(
        train_config,
        "block_swap_ring_size",
        TRAINING_DEFAULTS["block_swap_ring_size"],
    )
    if ring_size < 2:
        raise ValueError(
            f"SenseNova block_swap_ring_size must be at least 2, got {ring_size}; "
            "mixed understanding/generation calls need two simultaneous slots"
        )
    if _normalize_sensenova_bool(train_config, "block_swap_h2d_only", False):
        raise ValueError(
            "SenseNova selects block-swap writeback from the training method; "
            "set block_swap_h2d_only=false"
        )


def _preflight_sensenova_before_dataset_config(
    base_model_path: str, network_type: str, train_config: Dict[str, Any]
) -> None:
    """Reject model/config-only failures before task views are inspected."""
    if network_type == "vae_decoder":
        return
    from core.model_loader import ModelLoader

    try:
        is_sensenova = ModelLoader.detect_model_type(base_model_path) == "sensenova"
    except Exception:
        lowered = (base_model_path or "").lower()
        is_sensenova = "sensenova" in lowered or "sense-nova" in lowered
    if is_sensenova:
        _assert_sensenova_block_swap_contract(train_config)


def _apply_sensenova_task_contract(
    base_model_path: str,
    network_type: str,
    train_config: Dict[str, Any],
    process_config: Dict[str, Any],
) -> bool:
    """Validate and normalize explicit task views before checkpoint loading."""
    datasets = process_config.get("datasets") or []
    configured = [list(dataset.get("task_views") or []) for dataset in datasets]
    if not any(configured):
        return False
    try:
        from core.model_loader import ModelLoader
        is_sensenova = ModelLoader.detect_model_type(base_model_path) == "sensenova"
    except Exception:
        lowered = (base_model_path or "").lower()
        is_sensenova = "sensenova" in lowered or "sense-nova" in lowered
    if not is_sensenova:
        raise ValueError("dataset task_views are supported only for SenseNova training")
    if any(not views for views in configured):
        raise ValueError(
            "Every selected dataset must define task_views in an explicit SenseNova task run"
        )

    from core.training.sensenova_tasks import (
        IMAGE_TASKS, TASKS, TEXT_TASKS, task_views_signature,
    )

    tasks = set()
    versions = set()
    for views in configured:
        for view in views:
            task = str(view.get("task", ""))
            if task not in TASKS:
                raise ValueError(f"Unknown SenseNova task view: {task!r}")
            targets = [str(value).strip() for value in view.get("target_caption_types", ()) if str(value).strip()]
            hints = [str(value).strip() for value in view.get("hint_caption_types", ()) if str(value).strip()]
            if not targets:
                raise ValueError(f"SenseNova task {task} requires target_caption_types")
            if set(targets) & set(hints):
                raise ValueError(
                    f"SenseNova task {task} uses the same caption source as target and hint"
                )
            weight = float(view.get("weight", 1.0))
            loss_weight = float(view.get("loss_weight", 1.0))
            dropout = float(view.get("hint_dropout", 0.25))
            if weight <= 0 or loss_weight <= 0 or not 0 <= dropout <= 1:
                raise ValueError(f"SenseNova task {task} has invalid weight/dropout values")
            tasks.add(task)
            versions.add(int(view.get("prompt_template_version", 1)))
    if versions != {1}:
        raise ValueError(f"Unsupported SenseNova prompt template version(s): {sorted(versions)}")

    allowed_scopes = {
        "understanding_vision", "understanding_decoder", "understanding_norms", "shared",
        "generation_decoder", "generation_norms", "generation_flow",
    }
    scopes = list(train_config.get("sensenova_train_scopes") or [])
    if not scopes:
        raise ValueError("Explicit SenseNova task views require sensenova_train_scopes")
    if len(scopes) != len(set(scopes)) or set(scopes) - allowed_scopes:
        raise ValueError(f"Invalid or duplicate SenseNova training scopes: {scopes}")
    if tasks & TEXT_TASKS and not set(scopes) & {
        "understanding_vision", "understanding_decoder", "understanding_norms", "shared",
    }:
        raise ValueError("Text-output tasks freeze every parameter on their path")
    if tasks & IMAGE_TASKS and not set(scopes) & {
        "understanding_decoder", "understanding_norms", "shared", "generation_decoder",
        "generation_norms", "generation_flow",
    }:
        raise ValueError("Image-output tasks freeze every parameter on their path")
    if network_type == "lora" and set(scopes) - {
        "understanding_decoder", "generation_decoder",
    }:
        raise ValueError(
            "SenseNova LoRA scopes are understanding_decoder and generation_decoder; "
            "decoder norms, vision/projector, shared embeddings, LM head, and "
            "flow modules require full_finetune"
        )
    if network_type == "full_finetune" and not set(scopes) & {
        "understanding_decoder", "generation_decoder",
    }:
        from api.param_defaults import TRAINING_DEFAULTS

        save_format = str(train_config.get(
            "sensenova_full_finetune_save_format",
            TRAINING_DEFAULTS["sensenova_full_finetune_save_format"],
        )).strip().lower()
        if save_format != "mixed":
            raise ValueError(
                "SenseNova full fine-tuning without a decoder scope requires "
                "sensenova_full_finetune_save_format='mixed' so both untouched "
                "int8 decoder halves remain resumable"
            )
    if tasks & TEXT_TASKS and int(train_config.get("multi_noise_timesteps", 1) or 1) != 1:
        raise ValueError("SenseNova text-output tasks require multi_noise_timesteps=1")

    # Bridge the explicit scopes into the legacy branch selectors used by the
    # existing loader and adapters. Extra full-FT scopes are collected separately.
    train_config["train_unet"] = "generation_decoder" in scopes
    train_config["train_text_encoder"] = bool(
        {"understanding_decoder", "understanding_norms"} & set(scopes)
    )
    train_config["sensenova_train_fm_modules"] = "generation_flow" in scopes
    train_config["_sensenova_explicit_tasks"] = sorted(tasks)
    train_config["_sensenova_prompt_template_versions"] = sorted(versions)
    train_config["_sensenova_task_views_signature"] = task_views_signature(datasets)
    return True


def _apply_sensenova_full_finetune_contract(
    train_config: Dict[str, Any], *, base_model_path: str = "",
) -> None:
    """The full-fine-tune clauses that are decidable from the config alone.

    Duplicating nothing: each clause below is checked again inside the trainer
    (``assert_full_finetune_contract`` before the load,
    ``BaseTrainer.train`` from its own arguments). What this adds is the point
    at which it is checked -- before the checkpoint load, not minutes in.

    ``base_model_path`` is read for its METADATA only, by the one clause
    (``sensenova_gen_patch``) whose answer depends on whether the base is
    already in a latent space.

    ``weight_dtype``/``training_dtype`` are NOT checked here: the full-finetune
    dispatch below forces both to bf16 for this architecture via
    ``_is_bf16_native_base_model``, so a config value is not what the trainer
    will see.
    """
    accumulation = _normalize_sensenova_integer(
        train_config, "gradient_accumulation_steps", 1
    )
    if accumulation != 1:
        raise ValueError(
            f"SenseNova full fine-tuning requires gradient_accumulation_steps=1, "
            f"got {accumulation}. Its updates are applied per parameter during "
            f"backward and each gradient is freed as it is applied, so no "
            f"gradient survives to be summed across backward passes. A larger "
            f"effective batch comes from batch_size with enable_bucketing, not "
            f"from accumulation; LoRA training on this architecture does "
            f"support accumulation."
        )
    groups = _normalize_sensenova_integer(train_config, "num_optimizer_groups", 0)
    if groups != 0:
        raise ValueError(
            f"SenseNova full fine-tuning requires num_optimizer_groups=0, got "
            f"{groups}. Fused optimizer groups replace the per-parameter hooks "
            f"this route's memory budget depends on with a batched "
            f"optimizer.step(). SenseNova block swap uses those same "
            f"per-parameter updates before mutable weights return to CPU."
        )
    if _normalize_sensenova_bool(train_config, "use_ema", False):
        raise ValueError(
            "SenseNova full fine-tuning does not support use_ema: the EMA update "
            "is attached to the single optimizer.step() call site, which this "
            "route never reaches, so the shadow would silently never update."
        )
    from api.param_defaults import TRAINING_DEFAULTS
    from core.models.sensenova.latent_space import (
        INHERIT_GEN_PATCH, validate_gen_patch,
    )
    from core.training.vae_swap import resolve_vae_swap_source

    gen_patch = _normalize_sensenova_integer(
        train_config, "sensenova_gen_patch",
        int(TRAINING_DEFAULTS["sensenova_gen_patch"]))
    if gen_patch != INHERIT_GEN_PATCH:
        # 0 inherits the base's own grid and asks for nothing; only a positive
        # multiple of 4 requests a rebuild, and nothing but a swap rebuilds --
        # except on a base that already carries its own VAE, whose declaration
        # takes the run through apply_vae_swap with no source of its own.
        validate_gen_patch(gen_patch, label="sensenova_gen_patch")
        if not (resolve_vae_swap_source(train_config)
                or _base_declares_own_vae(base_model_path)):
            raise ValueError(
                f"SenseNova sensenova_gen_patch={gen_patch} requires a "
                f"vae_swap_source: the generation grid is only rebuilt by a "
                f"swap, so without one the run would train at the base "
                f"checkpoint's own patch and the setting would be silently "
                f"ignored. Leave it at {INHERIT_GEN_PATCH} to inherit that "
                f"patch deliberately.")
    if resolve_vae_swap_source(train_config) and not _normalize_sensenova_bool(
            train_config, "sensenova_train_fm_modules",
            TRAINING_DEFAULTS["sensenova_train_fm_modules"]):
        # The served requirement (arch_capabilities: required value, lifted when
        # vae_swap_source is empty), enforced before the load rather than only
        # when the resize runs.
        raise ValueError(
            "SenseNova vae_swap_source requires sensenova_train_fm_modules: the "
            "swap rebuilds the generation ViT's patch embed and the fm_head's "
            "output convolution, both of which live in transformer.fm_modules "
            "and are part of the default gen-all full fine-tune scope, so "
            "without it they would stay at their initialisation for the whole run."
        )
    if train_config.get("optimizer_stochastic_rounding") is False:
        # Only reachable for an explicit False; a None (unset) is forced on
        # silently by enforce_full_finetune_stochastic_rounding instead.
        raise ValueError(
            "SenseNova full fine-tuning requires optimizer_stochastic_rounding "
            "and cannot run with it explicitly set to False: the trainable "
            "half is bf16 with no fp32 master, and under round-to-nearest "
            "84.5% of its elements never move at any step count while the "
            "loss falls normally (measured, SENSENOVA_TRAINING_DESIGN.md 6.3). "
            "Leave it unset to let this route enable it, or set it to True."
        )
    from api.param_defaults import (
        SENSENOVA_FULL_FINETUNE_SAVE_FORMATS, TRAINING_DEFAULTS,
    )
    from core.training.ops.sensenova_ops import (
        SENSENOVA_FULL_FINETUNE_OPTIMIZERS, assert_ringbuffer_host_state,
    )

    optimizer = train_config.get("optimizer")
    if optimizer is not None:
        name = str(optimizer).strip().lower()
        if name not in SENSENOVA_FULL_FINETUNE_OPTIMIZERS:
            raise ValueError(
                f"SenseNova full fine-tuning does not support optimizer='{name}'. "
                f"Supported: {', '.join(SENSENOVA_FULL_FINETUNE_OPTIMIZERS)}. Each "
                f"update is applied from that parameter's own "
                f"post-accumulate-grad hook, so the optimizer needs a "
                f"per-parameter seam and state small enough to sit beside the "
                f"dequantized bf16 half."
            )
        # The optimizer name and the residency flag arrive on different channels
        # and can disagree; checked on both, like every other clause here.
        if str(train_config.get(
            "sensenova_refiner_training_mode", "joint"
        )).strip().lower() != "refiner_only":
            assert_ringbuffer_host_state(name, _normalize_sensenova_bool(
                train_config, "optimizer_state_host_resident",
                TRAINING_DEFAULTS["optimizer_state_host_resident"],
            ))
    # Refused here rather than at the first save: the adapter resolves this
    # value only when it writes, and save_every defaults to 100 steps, so an
    # unknown format authored in a hand-written YAML would take the run down
    # after it had already trained (SENSENOVA_TRAINING_DESIGN.md 6.4). The API
    # constrains the field to a Literal, so only that path can reach it.
    save_format = str(train_config.get(
        "sensenova_full_finetune_save_format",
        TRAINING_DEFAULTS["sensenova_full_finetune_save_format"],
    )).strip().lower()
    if save_format not in SENSENOVA_FULL_FINETUNE_SAVE_FORMATS:
        raise ValueError(
            f"Unknown sensenova_full_finetune_save_format {save_format!r}. "
            f"Supported: {', '.join(SENSENOVA_FULL_FINETUNE_SAVE_FORMATS)}."
        )
    train_config["sensenova_full_finetune_save_format"] = save_format
    _warn_on_unresumable_sensenova_save_format(train_config, save_format)


def _warn_on_unresumable_sensenova_save_format(
    train_config: Dict[str, Any], save_format: str
) -> None:
    """Say at run creation which resume path a full fine-tune's save format leaves it.

    Which format resumes without any extra requirement depends on the branch
    (``ops.sensenova_ops`` ``_SENSENOVA_RESUME_FORMAT_FOR_BRANCH``), and the
    answer used to only be discovered when a run was restarted -- possibly
    hours in, and the file already written by then. Every format still
    produces a checkpoint this repo can load for INFERENCE; not every format
    resumes THIS run the same way:

    * the branch's own lossless format (``mixed`` for a single half, ``bf16``
      for ``both``) resumes with nothing else required;
    * ``bf16`` on a single-half branch ALSO resumes, but only via
      ``accept_resume_shaped_base``'s base-model fallback: it restores the
      frozen half's int8 weights from this run's configured base model,
      verified tensor-for-tensor before use, so it fails if that base is
      later moved, deleted, or replaced with a different file;
    * ``int8`` resumes but is lossy (requantizes the trained half on every
      save);
    * any other case is refused at resume rather than silently reshaped.
    """
    from types import SimpleNamespace

    from core.training.ops.sensenova_ops import (
        _SENSENOVA_RESUME_FORMAT_FOR_BRANCH, resolve_full_finetune_branch,
    )
    from core.training.training_events import emit_training_warning

    train_gen = _normalize_sensenova_bool(train_config, "train_unet", True)
    train_und = _normalize_sensenova_bool(train_config, "train_text_encoder", False)
    try:
        # The one resolver, so a run with nothing to train cannot be warned about
        # a branch it does not have; that configuration is refused in the trainer
        # and this advisory has no business naming "und" for it.
        branch = resolve_full_finetune_branch(
            SimpleNamespace(train_unet=train_gen, train_text_encoder=train_und)
        )
    except ValueError:
        return
    lossless = _SENSENOVA_RESUME_FORMAT_FOR_BRANCH[branch]
    # What the writer will actually emit: 'mixed' has no int8 half to keep when
    # both halves are trained, so it degenerates to 'bf16' -- which IS resumable.
    effective = "bf16" if (save_format == "mixed" and branch == "both") else save_format
    if effective == lossless:
        return
    if effective == "bf16" and branch != "both":
        # Resumable via accept_resume_shaped_base's base-model fallback, not
        # refused -- but conditionally, unlike 'lossless' above.
        emit_training_warning(
            f"SenseNova full fine-tuning on the {branch!r} branch is set to "
            f"sensenova_full_finetune_save_format='bf16'; a restart resumes by "
            f"restoring the frozen half from this run's configured base model "
            f"(verified tensor-for-tensor against the saved checkpoint) rather "
            f"than from '{lossless}', which keeps both halves inside the "
            f"checkpoint file itself. This fails if that base model is later "
            f"moved, deleted, or replaced with a different file.",
            code="sensenova_save_format_resume_needs_base",
        )
        return
    if effective == "int8":
        detail = (
            "'int8' resumes, but it requantizes the trained half on every save, "
            "so each restart re-rounds the weights onto the int8 grid"
        )
    else:
        detail = (
            f"'{save_format}' leaves the decoder in a layout a {branch!r}-branch "
            f"resume does not accept, so a restart of this run would be refused"
        )
    emit_training_warning(
        f"SenseNova full fine-tuning on the {branch!r} branch resumes losslessly "
        f"only from sensenova_full_finetune_save_format='{lossless}'; this run is "
        f"set to '{save_format}'. {detail}. The format cannot be changed after the "
        f"fact -- the weights are already written in the shape it chose.",
        code="sensenova_save_format_not_resumable",
    )


def _check_sensenova_noise_scale(train_config: dict, base_model_path: str, *,
                                 is_full_finetune: bool) -> None:
    """The noise-scale recalibration's refusals, before the 17.6 GiB load.

    Reached for BOTH methods: a LoRA on a base that declares its own VAE enters
    ``apply_vae_swap`` from that declaration, so the ``vae_swap`` capability's
    method gate -- which keys on ``vae_swap_source`` -- never sees it. Same hole
    ``sensenova_gen_patch`` closes with its own trainer-side refusal.
    """
    from core.training.vae_swap import resolve_vae_swap_source

    gain, auto = _resolve_noise_scale_request(train_config)
    if not (gain or auto):
        return
    setting = ("sensenova_noise_scale_auto" if auto
               else f"sensenova_noise_scale_gain={gain:g}")
    if not is_full_finetune:
        raise ValueError(
            f"SenseNova {setting} requires training_method='full_finetune': the "
            f"recalibrated scale lives in the checkpoint's own config block, "
            f"and a LoRA save writes no config block, so the run would train on "
            f"one noise schedule and every inference of the result would use "
            f"the base's.")
    if not (resolve_vae_swap_source(train_config)
            or _base_declares_own_vae(base_model_path)):
        raise ValueError(
            f"SenseNova {setting} requires a latent space to calibrate against: "
            f"this run has no vae_swap_source and its base declares no VAE, so "
            f"the sample IS the [-1,1] image the checkpoint's noise schedule was "
            f"calibrated on and there is nothing to correct.")


def _resolve_noise_scale_request(train_config: dict) -> tuple:
    """``(gain, auto)`` read through the strict normalisers, so a hand-written
    ``"false"`` cannot enable auto by Python truthiness."""
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.arch.sensenova import SenseNovaArchHandler

    gain = _normalize_sensenova_float(
        train_config, "sensenova_noise_scale_gain",
        float(TRAINING_DEFAULTS["sensenova_noise_scale_gain"]))
    auto = _normalize_sensenova_bool(
        train_config, "sensenova_noise_scale_auto",
        bool(TRAINING_DEFAULTS["sensenova_noise_scale_auto"]))
    return SenseNovaArchHandler.resolve_noise_scale_config(
        {"sensenova_noise_scale_gain": gain, "sensenova_noise_scale_auto": auto})


def _base_declares_own_vae(base_model_path: str) -> bool:
    """Does this checkpoint carry a ``component.vae.*`` block of its own?

    Such a base is ALREADY in a latent space, so ``load_components`` reaches
    ``apply_vae_swap`` from the declaration alone and an explicit
    ``sensenova_gen_patch`` is honoured without a ``vae_swap_source``. Metadata
    only (``load_weights=False``); an unreadable header answers "yes" so a probe
    failure cannot refuse a run the loader would accept.
    """
    from core.models.common.vae_source import load_declared_latent_io

    try:
        return load_declared_latent_io(base_model_path, arch="sensenova",
                                       load_weights=False,
                                       download=False) is not None
    except Exception:
        return True


def _normalize_sensenova_integer(
    train_config: Dict[str, Any], key: str, default: int
) -> int:
    """Normalize one SenseNova integer field without accepting bools or floats."""
    value = train_config.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"SenseNova {key} must be an integer, got boolean {value!r}")
    if isinstance(value, int):
        normalized = value
    elif isinstance(value, str):
        text = value.strip()
        if not re.fullmatch(r"[+-]?[0-9]+", text):
            raise ValueError(f"SenseNova {key} must be an integer, got {value!r}")
        normalized = int(text, 10)
    else:
        raise ValueError(
            f"SenseNova {key} must be an integer, got {value!r} "
            f"({type(value).__name__})"
        )
    train_config[key] = normalized
    return normalized


def _normalize_sensenova_float(
    train_config: Dict[str, Any], key: str, default: float
) -> float:
    """Normalize one SenseNova float field without accepting bools."""
    value = train_config.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"SenseNova {key} must be a number, got boolean {value!r}")
    if isinstance(value, (int, float)):
        normalized = float(value)
    elif isinstance(value, str):
        try:
            normalized = float(value.strip())
        except ValueError:
            raise ValueError(f"SenseNova {key} must be a number, got {value!r}")
    else:
        raise ValueError(
            f"SenseNova {key} must be a number, got {value!r} "
            f"({type(value).__name__})"
        )
    train_config[key] = normalized
    return normalized


def _normalize_sensenova_bool(
    train_config: Dict[str, Any], key: str, default: bool
) -> bool:
    """Normalize one SenseNova boolean field without Python truthiness."""
    value = train_config.get(key, default)
    if isinstance(value, bool):
        normalized = value
    elif isinstance(value, int) and not isinstance(value, bool) and value in (0, 1):
        normalized = bool(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1"):
            normalized = True
        elif text in ("false", "0"):
            normalized = False
        else:
            raise ValueError(f"SenseNova {key} must be a boolean, got {value!r}")
    else:
        raise ValueError(
            f"SenseNova {key} must be a boolean, got {value!r} "
            f"({type(value).__name__})"
        )
    train_config[key] = normalized
    return normalized


_SENSENOVA_TAIL_T = 0.9
_SENSENOVA_TAIL_MASS_LIMIT = 0.01
_SENSENOVA_WEIGHT_RATIO_LIMIT = 2.0
_SENSENOVA_PROBE_SAMPLES = 200000
_SENSENOVA_PROBE_SEED = 0


def _sensenova_config_t_eps(base_model_path: str):
    """Read t_eps from the checkpoint's config.json (no model weights loaded)."""
    try:
        path = Path(base_model_path or "")
        candidates = [path / "config.json", path.parent / "config.json"]
    except (TypeError, ValueError, OSError):
        return None
    for candidate in candidates:
        try:
            with open(candidate, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        value = data.get("t_eps")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        value = float(value)
        if 0.0 < value < 1.0:
            return value
    return None


def _sensenova_timestep_probe(sampling_config: Dict[str, Any], t_eps):
    """Estimate P(t > 0.9) and, when t_eps is known, E[1/(1-t)^2] for one config."""
    from core.training.timestep_sampler import TimestepSampler

    sampler = TimestepSampler.from_config(dict(sampling_config))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_SENSENOVA_PROBE_SEED)
        samples = sampler.sample(_SENSENOVA_PROBE_SAMPLES, torch.device("cpu"))
    samples = samples.detach().double().clamp(0.0, 1.0)
    tail = float((samples > _SENSENOVA_TAIL_T).double().mean())
    if t_eps is None:
        return tail, None
    weights = 1.0 / (1.0 - samples).clamp_min(t_eps) ** 2
    return tail, float(weights.mean())


def _warn_on_sensenova_timestep_sampling(
    base_model_path: str, train_config: Dict[str, Any]
) -> bool:
    """Warn once when timestep_sampling puts weight on SenseNova's t->1 side.

    Advisory only: nothing is clamped and no value is rewritten.
    """
    configured = train_config.get("timestep_sampling")
    if configured is None or not isinstance(configured, dict):
        return False
    from api.param_defaults import TIMESTEP_SAMPLING_DEFAULTS_BY_ARCH

    default = TIMESTEP_SAMPLING_DEFAULTS_BY_ARCH["sensenova"]
    if configured == default:
        return False
    t_eps = _sensenova_config_t_eps(base_model_path)
    try:
        tail, weight = _sensenova_timestep_probe(configured, t_eps)
        default_tail, default_weight = _sensenova_timestep_probe(default, t_eps)
    except Exception as exc:
        print(
            "[TrainRunner] SenseNova timestep_sampling check skipped "
            f"({type(exc).__name__}: {exc})"
        )
        return False
    triggered = tail >= _SENSENOVA_TAIL_MASS_LIMIT
    if weight is not None and default_weight is not None and default_weight > 0:
        if weight >= _SENSENOVA_WEIGHT_RATIO_LIMIT * default_weight:
            triggered = True
    if not triggered:
        return False

    if t_eps is None:
        clamp_text = "clamped only by the model's t_eps at 1/t_eps^2"
    else:
        clamp_text = (
            f"clamped only by the model's t_eps at 1/t_eps^2 = {1.0 / (t_eps ** 2):.1f} "
            f"(t_eps={t_eps:g})"
        )
    print("[TrainRunner] WARNING: SenseNova timestep_sampling departs from the "
          "architecture default toward t=1 (the clean side).")
    print(f"[TrainRunner]   configured:   {configured}")
    print(f"[TrainRunner]   arch default: {default}")
    print("[TrainRunner]   SenseNova's velocity-space MSE reduces to "
          "mse(x0_pred, x0) / (1-t)^2 (the noised sample z cancels on both sides), "
          "and SenseNova uses t=0 = noise / t=1 = clean, so the effective per-sample "
          f"loss weight grows without bound as t -> 1 and is {clamp_text}.")
    print(f"[TrainRunner]   P(t > {_SENSENOVA_TAIL_T:g}): configured {tail * 100:.2f}% vs "
          f"arch default {default_tail * 100:.4f}% "
          f"({_SENSENOVA_PROBE_SAMPLES}-sample estimate, seed {_SENSENOVA_PROBE_SEED})")
    if weight is not None and default_weight is not None:
        print(f"[TrainRunner]   E[1/(1-t)^2] (t_eps-clamped): configured {weight:.1f} vs "
              f"arch default {default_weight:.1f}")
    print("[TrainRunner]   SenseNova's train_step returns this loss unchanged; the shared "
          "min-SNR weighting applies only to epsilon-prediction losses and does not "
          "offset it.")
    print("[TrainRunner]   Recommended: the architecture default "
          f"{default['distribution']}(mean={default['mean']}, std={default['std']}). "
          "The configured setting is kept as-is.")
    return True


# train_config keys that each turn ON one trainable component. `train_unet`
# defaults True; the rest default False.
_TRAINING_SCOPE_FLAGS = (
    "train_unet", "train_text_encoder", "train_image_encoder",
)


def _normalize_scope_flag(
    train_config: Dict[str, Any], key: str, default: bool
) -> bool:
    """Read one scope flag without Python truthiness, and write the bool back.

    A hand-written YAML ``train_unet: "false"`` is a non-empty string: it would
    pass this guard AND read as trainable in the trainer. The API types these as
    booleans, so only that path can produce one. Normalizing in place means the
    trainer receives what the config meant, not what it happened to be truthy as.
    """
    value = train_config.get(key, default)
    if value is None:
        normalized = default          # an explicit YAML `null` means "unset"
    elif isinstance(value, bool):
        normalized = value
    elif isinstance(value, int) and value in (0, 1):
        normalized = bool(value)
    elif isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        normalized = value.strip().lower() in ("true", "1")
    else:
        raise ValueError(
            f"Training config {key} must be a boolean, got {value!r} "
            f"({type(value).__name__})"
        )
    train_config[key] = normalized
    return normalized


def _assert_training_scope_is_nonempty(
    network_type: str, train_config: Dict[str, Any], *, architecture: str | None = None
) -> None:
    """Refuse a run that would train nothing, from the config and before the load.

    Ming and MOSS caption-only training have explicit adapter scopes. SenseNova names this case itself
    (``resolve_full_finetune_branch``), but sd15/sdxl/krea2 collect no parameters
    and hand the optimizer an empty list minutes later, with the checkpoint
    already resident.

    Only the three methods that read the flags are checked: ControlNet trains its
    own module with ``train_unet=False`` by construction, and ``vae_decoder`` has
    no such flags at all.
    """
    if network_type not in ("lora", "relora", "full_finetune"):
        return
    if architecture == "iris_3b":
        from core.models.iris_3b.training_contract import validate_training_components
        validate_training_components(dict(train_config, training_method=network_type))
        if network_type == "full_finetune" and train_config.get("train_vision_encoder") is True:
            return
    if train_config.get("sensenova_train_scopes"):
        return
    if architecture in {"ming_image_01", "iris_3b"} and network_type in {"lora", "full_finetune"} and train_config.get("train_adapter") is True:
        return
    on = [name for name in _TRAINING_SCOPE_FLAGS
          if _normalize_scope_flag(train_config, name, name == "train_unet")]
    if architecture == "moss_image" and train_config.get("train_adapter") is True:
        on.append("train_adapter")
    # MOSS can restore VE weights from its primary artifact without a raw path.
    if _normalize_scope_flag(train_config, "train_vision_encoder", False) \
            and (train_config.get("vision_encoder_path") or architecture == "moss_image"):
        on.append("train_vision_encoder")
    if on:
        return
    raise ValueError(
        f"This {network_type} run has nothing to train: "
        + ", ".join(f"{name}=false" for name in _TRAINING_SCOPE_FLAGS)
        + ". Set at least one of them (or train_vision_encoder together with "
        "vision_encoder_path)."
    )


def _control_conditioning_config(network_config,train_config,base_model_path):
    from core.model_loader import ModelLoader
    from core.models.moss_image.control_conditioning import selected_config
    if ModelLoader.detect_model_type(base_model_path)=='moss_image' and (
            train_config.get('train_text_encoder',TRAINING_DEFAULTS['train_text_encoder']) or selected_config(train_config)):
        from core.models.moss_image.control_text import from_network
        return from_network(network_config,train_config)
    return train_config


def _assert_adapter_algebra_contract(
    network_type: str, network_config: Dict[str, Any], base_model_path: str,
    train_config: Dict[str, Any]
) -> None:
    """Refuse an adapter algebra this run cannot train, before the model loads.

    A missing field normalizes to ordinary LoRA without weight decomposition,
    which is what every YAML written before this existed means. ``train_config``
    is here for ``blocks_to_swap`` and ``fp8_base_dtype``, which live in that
    section: without it those refusals would land after the checkpoint is
    resident.
    """
    from core.adapters.spec import ALGORITHMS
    from core.training.adapters.base_adapter import (
        TrainingAdapterSpec, refuse_untrainable_algebra)
    from core.training.arch import ARCH_REGISTRY

    algorithm = str(network_config.get('adapter_algorithm') or 'lora').strip().lower()
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"network.adapter_algorithm={algorithm!r} is not one of "
            f"{list(ALGORITHMS)}")
    weight_decompose = bool(network_config.get('weight_decompose', False))
    # Built before the arch lookup so a stale adapter_config is refused by name
    # on an ORDINARY LoRA run too, where nothing else would ever read it.
    spec = TrainingAdapterSpec(algorithm=algorithm,
                               weight_decompose=weight_decompose,
                               options=network_config.get('adapter_config') or {})
    if spec.is_ordinary_lora:
        return
    from core.model_loader import ModelLoader
    from core.models.moss_image.control_conditioning import selected_config
    text_control=(network_type=='controlnet' and ModelLoader.detect_model_type(base_model_path)=='moss_image'
        and selected_config(train_config))
    if network_type != 'lora' and not text_control:
        # ReLoRA merges and reinitializes the branch and resets optimizer state;
        # neither is defined for a Hadamard or Kronecker factorization, nor for a
        # magnitude vector whose meaning depends on the base it was merged into.
        raise ValueError(
            f"network.adapter_algorithm={algorithm!r} "
            f"(weight_decompose={weight_decompose}) is supported for "
            f"network.type='lora' only, not '{network_type}'. ReLoRA's merge / "
            f"reinitialize and optimizer reset are defined for the ordinary "
            f"low-rank branch alone.")
    architecture = ModelLoader.detect_model_type(base_model_path)
    handler = ARCH_REGISTRY.get(architecture)
    if handler is None:
        return  # the trainer's own backstop answers for an unknown name
    refuse_untrainable_algebra(spec, handler.adapter_capability,
                               int(train_config.get('blocks_to_swap', 0) or 0),
                               None if text_control else train_config.get('fp8_base_dtype') or None,
                               architecture=handler.name)


def _apply_reference_training_contract(
    base_model_path: str, train_config: Dict[str, Any], *, method: str | None = None
) -> None:
    """Normalize and reject reference settings before model loading."""
    from core.model_loader import ModelLoader

    model_type = ModelLoader.detect_model_type(base_model_path)
    if model_type == "iris_3b":
        from core.models.iris_3b.training_contract import validate_training_components
        validate_training_components(dict(train_config, training_method=method or train_config.get("training_method") or TRAINING_DEFAULTS["training_method"]))
        return
    use_references = _normalize_scope_flag(
        train_config, "use_reference_images", False
    )
    train_ve = _normalize_scope_flag(train_config, "train_vision_encoder", False)
    ve_path = train_config.get("vision_encoder_path")
    is_sd_ve = model_type in ("sd15", "sdxl")

    if ve_path and not (is_sd_ve or model_type=="moss_image"):
        raise ValueError(
            "vision_encoder_path is supported only for SD1.5/SDXL training; "
            f"selected architecture is {model_type}"
        )
    if train_ve and not ve_path and model_type!="moss_image":
        raise ValueError("train_vision_encoder=true requires vision_encoder_path")
    if (is_sd_ve or model_type=="moss_image") and ve_path:
        train_config["use_reference_images"] = True
    elif is_sd_ve and use_references:
        raise ValueError(
            "SD1.5/SDXL use_reference_images=true requires vision_encoder_path"
        )
    elif use_references and model_type not in ("flux2", "sensenova", "ming_image_01", "moss_image"):
        raise ValueError(
            "use_reference_images is supported only for FLUX.2, SenseNova, Ming, MOSS, "
            "and SD1.5/SDXL with a SigLIP2 vision encoder"
        )


def _apply_yue2_training_contract(
    base_model_path: str, network_type: str, train_config: Dict[str, Any]
) -> bool:
    """Refuse settings the token-native ABC planner loop cannot honor."""
    if network_type == "vae_decoder":
        return False
    from core.model_loader import ModelLoader

    try:
        is_yue2 = ModelLoader.detect_model_type(base_model_path) == "yue2"
    except Exception:
        is_yue2 = "yue2" in (base_model_path or "").lower()
    if not is_yue2:
        return False
    if network_type not in {"lora", "full_finetune"}:
        raise ValueError("YuE2 supports network.type='lora' or 'full_finetune'")
    objective = str(train_config.get("yue2_training_objective", "abc_ar")).strip().lower()
    if objective != "abc_ar":
        raise ValueError("YuE2 Phase A supports yue2_training_objective='abc_ar' only")
    scope = str(train_config.get("yue2_lora_scope", "attention")).strip().lower()
    if network_type == "lora" and scope not in {"attention", "attention,mlp"}:
        raise ValueError("YuE2 yue2_lora_scope must be 'attention' or 'attention,mlp'")
    abc_mode = str(train_config.get("yue2_abc_mode", "full")).strip().lower()
    if abc_mode not in {"full", "melody"}:
        raise ValueError("YuE2 yue2_abc_mode must be 'full' or 'melody'")
    train_config["yue2_training_objective"] = objective
    train_config["yue2_lora_scope"] = scope
    train_config["yue2_abc_mode"] = abc_mode
    if not _normalize_scope_flag(train_config, "train_unet", True):
        raise ValueError("YuE2 abc_ar training requires train_unet=true")
    if _normalize_scope_flag(train_config, "train_text_encoder", False):
        raise ValueError("YuE2 has no separate trainable text encoder; set train_text_encoder=false")
    if _normalize_scope_flag(train_config, "train_image_encoder", False):
        raise ValueError("YuE2 has no trainable image encoder")
    if int(train_config.get("blocks_to_swap", 0) or 0):
        raise ValueError("YuE2 does not implement training block swap")
    if int(train_config.get("num_optimizer_groups", 0) or 0):
        raise ValueError("YuE2 does not implement fused optimizer groups")
    if bool(train_config.get("use_ema", False)):
        raise ValueError("YuE2 does not implement EMA checkpoints")
    if bool(train_config.get("repa_enable", False)):
        raise ValueError("YuE2 abc_ar has no image-token grid for REPA")
    if str(train_config.get("regularization_type") or "none").lower() != "none":
        raise ValueError("YuE2 does not implement diffusion regularization losses")
    if int(train_config.get("multi_noise_timesteps", 1) or 1) != 1:
        raise ValueError("YuE2 abc_ar is a causal-LM objective; multi_noise_timesteps must be 1")
    if str(train_config.get("torch_compile") or "off").lower() != "off":
        raise ValueError("YuE2 has not validated torch_compile; set torch_compile='off'")
    if train_config.get("fp8_base_dtype"):
        raise ValueError("YuE2 checkpoint storage determines its precision; fp8_base_dtype is inapplicable")
    if network_type == "full_finetune":
        from core.models.yue2.loader import preflight_yue2

        checkpoint = preflight_yue2(base_model_path)
        if checkpoint["quantized"]:
            raise ValueError(
                "YuE2 full_finetune requires the complete dense-BF16 single file; "
                "the selected checkpoint is ConvRot INT8 and supports LoRA only"
            )
        if not _normalize_scope_flag(train_config, "gradient_checkpointing", True):
            raise ValueError("YuE2 full_finetune requires gradient_checkpointing=true")
        if int(train_config.get("batch_size", 1) or 1) != 1:
            raise ValueError("YuE2 full_finetune requires physical batch_size=1")
        optimizer = str(train_config.get("optimizer") or "adamw8bit").lower()
        allowed = {"adamw8bit", "adamw8bit_ringbuffer", "lion8bit_ringbuffer", "adafactor"}
        if optimizer not in allowed:
            raise ValueError(
                f"YuE2 full_finetune requires a memory-bounded optimizer; got {optimizer!r}"
            )
        rounding = train_config.get("optimizer_stochastic_rounding")
        if rounding is False:
            raise ValueError(
                "YuE2 full_finetune requires optimizer_stochastic_rounding=true for BF16 updates"
            )
        train_config["optimizer_stochastic_rounding"] = True
    return True


def _apply_chimera_training_contract(
    base_model_path: str, network_type: str, train_config: Dict[str, Any]
) -> bool:
    """Normalize the stage-exact Chimera graph before loading either source."""
    if network_type == "vae_decoder":
        return False
    from core.model_loader import ModelLoader

    try:
        is_chimera = ModelLoader.detect_model_type(base_model_path) == "sensenova_sdxl_chimera"
    except Exception:
        is_chimera = False
    if not is_chimera:
        return False
    if network_type != "full_finetune":
        raise ValueError(
            "SenseNova SDXL Chimera supports training_method='full_finetune' only"
        )
    from core.models.sensenova_sdxl_chimera.artifact import (
        migrate_manifest_prediction,
        prediction_contract,
        read_artifact_documents,
        validated_prediction_contract,
    )
    from core.models.sensenova_sdxl_chimera.flow import (
        FLOW_V2_PREDICTION,
        FLOW_V2_VELOCITY_PREDICTION,
        FLOW_V3_PREDICTION,
        FLOW_V4_PREDICTION,
    )

    manifest, _runtime = read_artifact_documents(base_model_path)
    artifact_prediction = validated_prediction_contract(manifest)
    requested_flow = str(train_config.get("chimera_flow_version", "auto")).strip().lower()
    if requested_flow not in {"auto", "v1", "v2", "v3", "v4"}:
        raise ValueError(
            "chimera_flow_version must be 'auto', 'v1', 'v2', 'v3', or 'v4'"
        )
    v2_types = {FLOW_V2_PREDICTION, FLOW_V2_VELOCITY_PREDICTION}
    artifact_is_v2 = artifact_prediction["type"] in v2_types
    artifact_is_v3 = artifact_prediction["type"] == FLOW_V3_PREDICTION
    artifact_is_v4 = artifact_prediction["type"] == FLOW_V4_PREDICTION
    artifact_flow = (
        "v4" if artifact_is_v4 else "v3" if artifact_is_v3 else "v2" if artifact_is_v2 else "v1"
    )
    resolved_flow = artifact_flow if requested_flow == "auto" else requested_flow
    aligned_vae = manifest.get("vae_alignment") is not None
    if aligned_vae and resolved_flow != artifact_flow:
        raise ValueError("A Chimera VAE-aligned checkpoint requires its saved prediction contract")
    if artifact_is_v2 and resolved_flow == "v1":
        raise ValueError("A Chimera v2 artifact cannot be trained with v1 velocity targets")
    if artifact_is_v3 and resolved_flow != "v3":
        raise ValueError("A Chimera v3 artifact requires v3 polar targets")
    if artifact_is_v4 and resolved_flow != "v4":
        raise ValueError("A Chimera v4 artifact requires v4 destruction-coordinate targets")
    if resolved_flow == "v3" and not artifact_is_v3:
        raise ValueError(
            "Chimera v3 training requires a format-4 polar artifact; v1/v2 "
            "optimizer and output heads are not resume-compatible"
        )
    if resolved_flow == "v4" and not artifact_is_v4:
        raise ValueError(
            "Chimera v4 training requires a format-5 destruction-coordinate "
            "artifact; v3 tangent-head and optimizer state are not resume-compatible"
        )
    if resolved_flow == "v2" and aligned_vae:
        expected = "direct_velocity" if artifact_prediction["type"] == FLOW_V2_VELOCITY_PREDICTION else "analytic_residual"
        requested = str(train_config.get("chimera_v2_parameterization", "auto")).strip().lower()
        if requested not in ("auto", expected):
            raise ValueError("A Chimera VAE-aligned checkpoint requires its saved prediction contract")
        train_config["chimera_v2_parameterization"] = expected
        # Calibration fields describe a native base; aligned statistics belong to the artifact.
        train_config["chimera_v2_latent_mean"] = None
        train_config["chimera_v2_latent_centered_second_moment"] = None
        train_config["chimera_v2_calibration"] = None
    elif resolved_flow == "v2":
        requested_parameterization = str(
            train_config.get("chimera_v2_parameterization", "auto")
        ).strip().lower()
        if requested_parameterization not in {
            "auto",
            "analytic_residual",
            "direct_velocity",
        }:
            raise ValueError(
                "chimera_v2_parameterization must be 'auto', "
                "'analytic_residual', or 'direct_velocity'"
            )
        if requested_parameterization == "auto":
            if artifact_prediction["type"] == FLOW_V2_VELOCITY_PREDICTION:
                resolved_parameterization = "direct_velocity"
            else:
                resolved_parameterization = "analytic_residual"
        else:
            resolved_parameterization = requested_parameterization
        selected_prediction = (
            FLOW_V2_VELOCITY_PREDICTION
            if resolved_parameterization == "direct_velocity"
            else FLOW_V2_PREDICTION
        )
        mean = train_config.get("chimera_v2_latent_mean")
        moment = train_config.get("chimera_v2_latent_centered_second_moment")
        if mean is None and artifact_is_v2:
            mean = artifact_prediction["latent_mean"]
        if moment is None and artifact_is_v2:
            moment = artifact_prediction["latent_centered_second_moment"]
        contract = prediction_contract(
            selected_prediction,
            latent_mean=mean,
            latent_centered_second_moment=moment,
        )
        train_config["chimera_v2_latent_mean"] = list(contract["latent_mean"])
        train_config["chimera_v2_latent_centered_second_moment"] = float(
            contract["latent_centered_second_moment"]
        )
        # Exercise the same migration validation here, before dataset/model load.
        migrate_manifest_prediction(
            manifest,
            latent_mean=contract["latent_mean"],
            latent_centered_second_moment=contract["latent_centered_second_moment"],
            prediction_type=selected_prediction,
            calibration=train_config.get("chimera_v2_calibration"),
        )
        train_config["chimera_v2_parameterization"] = resolved_parameterization
    elif resolved_flow in {"v3", "v4"}:
        train_config["chimera_v2_parameterization"] = "auto"
        train_config["chimera_v2_latent_mean"] = None
        train_config["chimera_v2_latent_centered_second_moment"] = None
        train_config["chimera_v2_calibration"] = None
        train_config["chimera_v3_latent_centered_second_moment"] = float(
            artifact_prediction["latent_centered_second_moment"]
        )
        if resolved_flow == "v3":
            train_config["chimera_v3_angular_endpoint_slope"] = float(
                artifact_prediction["angular_endpoint_slope"]
            )
            train_config["chimera_v3_angular_schedule"] = str(
                artifact_prediction["angular_schedule"]
            )
        else:
            train_config["chimera_v3_angular_endpoint_slope"] = None
            train_config["chimera_v3_angular_schedule"] = None
    else:
        train_config["chimera_v2_parameterization"] = "auto"
        train_config["chimera_v2_latent_mean"] = None
        train_config["chimera_v2_latent_centered_second_moment"] = None
        train_config["chimera_v2_calibration"] = None
        train_config["chimera_v3_latent_centered_second_moment"] = None
        train_config["chimera_v3_angular_endpoint_slope"] = None
        train_config["chimera_v3_angular_schedule"] = None
    train_config["chimera_flow_version"] = resolved_flow
    stage = str(train_config.get("chimera_training_stage", "unet")).strip().lower()
    if stage not in {"bridge_align", "unet", "joint"}:
        raise ValueError(
            "chimera_training_stage must be 'bridge_align', 'unet', or 'joint'"
        )
    train_config["chimera_training_stage"] = stage
    align_steps = int(train_config.get("chimera_bridge_align_steps", 0) or 0)
    if align_steps < 0:
        raise ValueError("chimera_bridge_align_steps must be >= 0")
    if align_steps and stage == "bridge_align":
        raise ValueError(
            "chimera_bridge_align_steps requires chimera_training_stage='unet' "
            "or 'joint'; bridge_align already remains in that stage for the full run"
        )
    accumulation = int(train_config.get("gradient_accumulation_steps", 1) or 1)
    if align_steps and align_steps % accumulation:
        raise ValueError(
            "chimera_bridge_align_steps must be divisible by "
            "gradient_accumulation_steps so no bridge gradient crosses the stage boundary"
        )
    total_steps = train_config.get("total_steps")
    if align_steps and total_steps is not None and align_steps >= int(total_steps):
        raise ValueError(
            "chimera_bridge_align_steps must be smaller than total_steps so the "
            f"run reaches its {stage} stage"
        )
    train_config["chimera_bridge_align_steps"] = align_steps
    train_config["train_unet"] = stage in {"unet", "joint"}
    if _normalize_scope_flag(train_config, "train_text_encoder", False):
        raise ValueError(
            "Chimera keeps the SenseNova understanding tower frozen; use "
            "chimera_training_stage='bridge_align' or 'joint' to train its bridge"
        )
    if _normalize_scope_flag(train_config, "train_image_encoder", False):
        raise ValueError("Chimera has no separately trainable image encoder")
    for key, label in (
        ("blocks_to_swap", "block swap"),
        ("num_optimizer_groups", "fused optimizer groups"),
    ):
        if int(train_config.get(key, 0) or 0):
            raise ValueError(f"Chimera does not support {label}; set {key}=0")
    for key, label in (
        ("use_ema", "EMA"),
        ("use_reference_images", "reference-image training"),
    ):
        if _normalize_scope_flag(train_config, key, False):
            raise ValueError(f"Chimera does not support {label} in this release")
    repa_enable = _normalize_scope_flag(train_config, "repa_enable", False)
    if repa_enable and stage == "bridge_align":
        raise ValueError(
            "Chimera REPA requires chimera_training_stage='unet' or 'joint'; "
            "bridge_align freezes the U-Net"
        )
    repa_target_source = str(
        train_config.get("repa_target_source", "pixel")
    ).strip().lower()
    train_config["repa_target_source"] = repa_target_source
    if repa_enable and repa_target_source != "pixel":
        raise ValueError(
            "Chimera REPA currently requires repa_target_source='pixel'; its "
            "bundled donor VAE has not been validated against latent-stem teachers"
        )
    if train_config.get("vae_swap_source") and stage == "bridge_align":
        raise ValueError("Chimera VAE swaps require the unet or joint training stage")
    if stage == "bridge_align" or align_steps:
        for key in ("chimera_clip_hidden_weight", "chimera_clip_pooled_weight"):
            value = train_config.get(key)
            if value is None:
                raise ValueError(f"bridge_align requires an explicit measured {key}")
            train_config[key] = float(value)
    dropout = float(train_config.get("chimera_context_dropout", 0.1))
    if not 0.0 <= dropout <= 1.0:
        raise ValueError("chimera_context_dropout must be between 0 and 1")
    train_config["chimera_context_dropout"] = dropout
    if train_config.get("cfg_uncond_drop_rate") is None:
        train_config["cfg_uncond_drop_rate"] = dropout
    cache = _normalize_scope_flag(train_config, "chimera_conditioning_cache", True)
    prefetch = _normalize_scope_flag(train_config, "chimera_prefix_prefetch", True)
    prefetch_device = str(
        train_config.get("chimera_prefix_prefetch_device", "auto")
    ).strip().lower()
    if prefetch_device not in {"auto", "cpu", "cuda"}:
        raise ValueError(
            "chimera_prefix_prefetch_device must be 'auto', 'cpu', or 'cuda'"
        )
    prefetch_depth = int(train_config.get("chimera_prefix_prefetch_depth", 1) or 1)
    if not 1 <= prefetch_depth <= 4:
        raise ValueError("chimera_prefix_prefetch_depth must be between 1 and 4")
    train_config["chimera_prefix_prefetch"] = prefetch
    train_config["chimera_prefix_prefetch_device"] = prefetch_device
    train_config["chimera_prefix_prefetch_depth"] = prefetch_depth
    train_config["text_encoding_mode"] = (
        "pre_encoded_cache"
        if stage == "unet" and cache and align_steps == 0
        else "onthefly_gpu"
    )
    return True


def _apply_dit_checkpoint_contract(
    base_model_path: str, train_config: Dict[str, Any]
) -> None:
    """Normalize generic DiT checkpoint controls before loading the model."""
    from core.model_loader import ModelLoader
    from core.training.arch import ARCH_REGISTRY

    canonical_partition = train_config.get(
        "dit_partition_gradient_checkpointing_blocks")
    legacy_partition = train_config.get(
        "qwen_partition_gradient_checkpointing_blocks")
    if (canonical_partition is not None and legacy_partition is not None
            and int(canonical_partition) != int(legacy_partition)):
        raise ValueError(
            "dit_partition_gradient_checkpointing_blocks conflicts with "
            "qwen_partition_gradient_checkpointing_blocks"
        )
    if canonical_partition is None:
        canonical_partition = legacy_partition
    train_config["dit_partition_gradient_checkpointing_blocks"] = canonical_partition

    canonical_base = train_config.get("dit_gradient_checkpointing_blocks")
    legacy_base = train_config.get("qwen_gradient_checkpointing_blocks")
    if (canonical_base is not None and legacy_base is not None
            and int(canonical_base) != int(legacy_base)):
        raise ValueError(
            "dit_gradient_checkpointing_blocks conflicts with "
            "qwen_gradient_checkpointing_blocks"
        )
    if canonical_base is None:
        canonical_base = legacy_base
    train_config["dit_gradient_checkpointing_blocks"] = canonical_base

    partition_enabled = bool(train_config.get(
        "dit_partition_training_enabled",
        train_config.get("qwen_partition_training_enabled", False),
    ))
    from core.rewiring.checkpoint_policy import policy_value
    checkpoint_policy = policy_value(train_config)
    if canonical_base is None and canonical_partition is None and not partition_enabled and checkpoint_policy == 'prefix':
        return
    architecture = ModelLoader.detect_model_type(base_model_path)
    handler = ARCH_REGISTRY.get(architecture)
    if checkpoint_policy != 'prefix' and not getattr(handler, 'supports_grid_checkpointing', False):
        raise ValueError(f'Token-grid checkpoint selection is unsupported for {architecture}')
    depth = getattr(handler, "dit_checkpoint_block_count", None) if handler else None
    if architecture == "ming_image_01":
        from core.models.ming_image_01.artifact import inspect_artifact
        from core.models.ming_image_01.checkpointing import block_limit
        depth = inspect_artifact(base_model_path, require_weights=False).configs["transformer"]["n_layers"]
        block_limit(train_config, depth)
        block_limit(train_config, depth, partition=True)
    if architecture == "iris_3b":
        from core.models.iris_3b.loader import inspect_package
        from core.models.iris_3b.checkpointing import block_limit
        depth = inspect_package(base_model_path)[0].model.depth
        block_limit(train_config, depth)
        from core.models.iris_3b.partition_training import validate_options,config_value
        validate_options(train_config)
        limit=config_value(train_config,"gradient_checkpointing_blocks")
        if limit is not None and limit>depth:raise ValueError("Iris partition checkpoint depth exceeds trunk depth")
    if architecture == "anima":
        from core.models.anima.residual_unet import preflight_artifact
        from core.models.anima.checkpointing import block_limit
        from core.models.anima.partition_training import validate_training_options
        _, native = preflight_artifact(base_model_path)
        depth = native["num_blocks"]
        block_limit(train_config, depth)
        block_limit(train_config, depth, partition=True)
        validate_training_options(train_config)
    if architecture == "moss_image":
        from pathlib import Path
        from core.models.moss_image.model import _package_files
        from core.models.moss_image.training_options import checkpoint_block_count
        depth = _package_files(Path(base_model_path))[1]["num_layers"]
        checkpoint_block_count(train_config, depth)
        from core.models.moss_image.partition import block_limit
        block_limit(train_config,depth,partition=True)
    supports_partition = bool(
        getattr(handler, "supports_dit_partition_training", False)) if handler else False
    if canonical_base is not None and depth is None:
        raise ValueError(
            f"dit_gradient_checkpointing_blocks is unsupported for {architecture}"
        )
    if canonical_partition is not None and not supports_partition:
        raise ValueError(
            "dit_partition_gradient_checkpointing_blocks is unsupported for "
            f"{architecture}"
        )
    if partition_enabled and not supports_partition:
        raise ValueError(
            f"complete-coverage DiT partition training is unsupported for {architecture}"
        )
    for key, value in (
        ("dit_gradient_checkpointing_blocks", canonical_base),
        ("dit_partition_gradient_checkpointing_blocks", canonical_partition),
    ):
        if value is not None and not 0 <= int(value) <= int(depth):
            raise ValueError(f"{key} must be between 0 and {depth}, got {value}")


def _prepare_training_process_config(
    config: Dict[str, Any], base_model_path: str
):
    """Extract and preflight the process block before dataset work begins."""
    process_config = config['config']['process'][0]
    from core.training.training_sample_rpc import sample_filename
    sample_filename(0,0,image_format=process_config.get('sample',{}).get('image_format',TRAINING_DEFAULTS['sample_image_format']))
    train_config = process_config['train']
    from core.training.activation_dispatch_config import validate_options
    validate_options(train_config)
    network_config = process_config.get('network', {})
    network_type = network_config.get('type', 'lora')
    from core.models.moss_image.initialization_scope import validate
    validate(train_config,model_path=base_model_path)
    train_config['_rewiring_training_method'] = network_type
    from core.training.concept_batch_order import ConceptOrderConfig
    concept_order = ConceptOrderConfig.parse(train_config.get("concept_batch_order"))
    if concept_order is not None and concept_order.multiplied and train_config.get(
        "text_encoding_mode", TRAINING_DEFAULTS["text_encoding_mode"]
    ) == "pre_encoded_cache":
        raise ValueError("Concept sample multiplier requires per-exposure text encoding; use swap_onthefly, cpu_prefetch, or onthefly_gpu")
    from core.rewiring.training import validate_training_rewiring
    from core.model_loader import ModelLoader
    from core.training.concept_support import validate_concept_order
    from core.training.local_refiner import preflight_config as preflight_local_refiner
    preflight_local_refiner(train_config, base_model_path, method=network_type)
    if concept_order is not None:
        validate_concept_order(ModelLoader.detect_model_type(base_model_path), concept_order,
            text_encoding_mode=train_config.get("text_encoding_mode", TRAINING_DEFAULTS["text_encoding_mode"]),
            dataset_configs=process_config.get("datasets") or (), training_method=network_type,
            resume_dataset_change_policy=train_config.get("resume_dataset_change_policy"))
    if ModelLoader.detect_model_type(base_model_path) == "ming_image_01":
        from core.models.ming_image_01.training_options import preflight_training
        for key in _TRAINING_SCOPE_FLAGS:
            _normalize_scope_flag(train_config, key, key == "train_unet")
        preflight_training(train_config, method=network_type)
    if ModelLoader.detect_model_type(base_model_path)=='moss_image':
        from core.models.moss_image.training_options import preflight_training
        dtype=process_config.get('dtype',{})
        control=network_config.get('controlnet',{}) if network_type=='controlnet' else {}
        from core.models.moss_image.guidance import KEYS as guidance_keys
        from core.models.moss_image.nag import KEYS as nag_keys
        sample=process_config.get('sample',{})
        sample_options={'sample_'+key:value for key,value in sample.items() if key in (*guidance_keys,*nag_keys,'sampler','schedule_type')}
        from core.models.moss_image.external_training import request_source
        external_source=request_source(model_path=base_model_path,method=network_type,
            requested=train_config.get('resume_from_checkpoint'),output_dir=process_config.get('training_folder'),
            run_name=config['config'].get('name'),controlnet_type=control.get('type',TRAINING_DEFAULTS['controlnet_type'])) if any(train_config.get(key) for key in ('use_reference_images','vision_encoder_path','train_vision_encoder','gradient_routing_ve')) else None
        preflight_training(dict(train_config,**sample_options,base_model_path=base_model_path,
            _moss_external_reference_source=external_source,_moss_reference_resume_pending=False,
            sample_every=sample.get('sample_every',TRAINING_DEFAULTS['sample_every']),
            **{('controlnet_type' if key=='type' else key):value for key,value in control.items()},
            weight_dtype=dtype.get('weight',TRAINING_DEFAULTS['weight_dtype']),
            training_dtype=dtype.get('training',TRAINING_DEFAULTS['training_dtype']),
            lora_dtype=network_config.get('lora_dtype',TRAINING_DEFAULTS['lora_dtype']),
            lora_rank=network_config.get('linear',TRAINING_DEFAULTS['lora_rank']),
            lora_alpha=network_config.get('linear_alpha',TRAINING_DEFAULTS['lora_alpha']),
            adapter_algorithm=network_config.get('adapter_algorithm',TRAINING_DEFAULTS['adapter_algorithm']),
            adapter_config=network_config.get('adapter_config',TRAINING_DEFAULTS['adapter_config']),
            weight_decompose=network_config.get('weight_decompose',TRAINING_DEFAULTS['weight_decompose'])),method=network_type)
    if (train_config.get("anima_partition_position_enabled", TRAINING_DEFAULTS["anima_partition_position_enabled"])
            and ModelLoader.detect_model_type(base_model_path) != "anima"):
        raise ValueError("Anima partition position conditioning requires the Anima architecture")
    if ModelLoader.detect_model_type(base_model_path) == "anima":
        from core.models.anima.partition_training import validate_training_options
        validate_training_options(train_config, method=network_type)
    elif train_config.get("dit_partition_mode") == "tile_budget" or train_config.get("anima_partition_full_frame_mix_probability"):
        raise ValueError("Tile budgets and mixed full-frame partition training require stagewise Anima")
    if ModelLoader.detect_model_type(base_model_path) == "iris_3b":
        from core.models.iris_3b.training_contract import validate_training_options
        train_config["training_method"] = network_type
        for key in _TRAINING_SCOPE_FLAGS:
            _normalize_scope_flag(train_config, key, key == "train_unet")
        validate_training_options(train_config)
        if network_type == "controlnet":
            from core.training.iris_3b_control_trainer import validate_control_configuration
            control = network_config.get("controlnet") or {}
            base_topology=None
            if train_config.get('blocks_to_swap',TRAINING_DEFAULTS['blocks_to_swap']):
                from core.models.iris_3b.loader import inspect_package
                from core.rewiring.artifacts import read_artifact_topology
                _,weights,prefixed=inspect_package(base_model_path)
                base_topology=read_artifact_topology(weights) if prefixed else None
            validate_control_configuration(train_config, control,topology=base_topology)
    mode, topology = validate_training_rewiring(
        train_config, ModelLoader.detect_model_type(base_model_path))
    train_config["dit_rewiring_mode"] = mode
    train_config["dit_rewiring_spec"] = topology
    from core.rewiring.training import supports_configured_training
    inherited_control=(ModelLoader.detect_model_type(base_model_path)in {"moss_image", "iris_3b"} and network_type=="controlnet" and mode=="inherit")
    if (mode == "configure" or topology is not None) and not inherited_control and not supports_configured_training(ModelLoader.detect_model_type(base_model_path),network_type):
        raise ValueError("Residual rewiring supports LoRA/Full and MOSS ReLoRA training")
    _apply_dit_checkpoint_contract(base_model_path, train_config)
    _apply_yue2_training_contract(base_model_path, network_type, train_config)
    is_chimera = _apply_chimera_training_contract(
        base_model_path, network_type, train_config
    )
    _preflight_sensenova_before_dataset_config(
        base_model_path, network_type, train_config
    )
    _apply_sensenova_task_contract(
        base_model_path, network_type, train_config, process_config
    )
    if not (is_chimera and train_config["chimera_training_stage"] == "bridge_align"):
        _assert_training_scope_is_nonempty(network_type, train_config,
            architecture=ModelLoader.detect_model_type(base_model_path))
    _assert_adapter_algebra_contract(network_type, network_config,
                                     base_model_path, train_config)
    _apply_reference_training_contract(base_model_path, train_config, method=network_type)
    _preflight_vae_swap(train_config, base_model_path, network_type)
    _apply_sensenova_training_contract(
        base_model_path, network_type, train_config, process_config
    )
    return process_config, train_config, network_config, network_type


def _preflight_cfg_null_caption_conflict(
    train_config: Dict[str, Any], base_model_path: str,
    dataset_configs: List[Dict[str, Any]], datasets_db,
) -> None:
    """Refuse an unusable aligned-CFG-null combination, here.

    The route runs the same check on POST/PUT /training/runs, which a
    hand-authored YAML never touches. A run that pairs an explicit
    ``cfg_uncond_drop_rate`` with a dataset ``caption_dropout_rate`` (or an
    enabled Danbooru caption dropout) trains two different empty-condition
    representations at an uncontrolled combined rate -- the outcome the feature
    exists to prevent -- so it has to be refused where training actually starts.
    ``resolve_and_check`` also refuses a nonzero rate on a reference-conditioned
    run, whose inference CFG baseline is a different branch; that half reads
    ``use_reference_images``, already normalised by
    ``_apply_reference_training_contract`` when this runs.

    Run before dataset scanning and model loading. The dataset half of the
    check comes from the datasets DB, which is why it lives here and not in the
    trainer: caption processing is never written to the YAML. The resolved
    pairs are parked on ``train_config`` under the resolver's own key, so
    ``BaseTrainer.cfg_null_drop_rate()`` re-checks against the same inputs.

    Warnings are left to the trainer, which emits them on the training-events
    channel from this same data.
    """
    from api.cfg_null_resolver import DATASET_CAPTION_CONFIGS_KEY, resolve_and_check
    from api.error_handlers import ValidationError
    from core.training.training_config import _detect_arch

    caption_configs = []
    for ds_config in dataset_configs:
        dataset = datasets_db.query(Dataset).filter(
            Dataset.id == ds_config.get("dataset_id")).first()
        if dataset is None:
            continue
        caption_configs.append(
            (dataset.name or dataset.path, dataset.caption_processing))
    train_config[DATASET_CAPTION_CONFIGS_KEY] = caption_configs
    if train_config.get('anima_cfg_penalty_enabled', TRAINING_DEFAULTS['anima_cfg_penalty_enabled']):
        from core.training.anima_experiment_config import validate as validate_anima_experiments
        validate_anima_experiments(train_config, arch=_detect_arch(base_model_path))
    try:
        resolve_and_check(train_config, arch=_detect_arch(base_model_path),
                          dataset_caption_configs=caption_configs)
    except ValidationError as exc:
        raise ValueError(f"{exc.message}: {exc.detail}" if exc.detail
                         else exc.message)


def _preflight_minimax_h3_caption_contract(
    base_model_path: str, dataset_configs: List[Dict[str, Any]], datasets_db,
) -> None:
    """Reject whole-caption dropout for MiniMax-H3 before dataset/model work."""
    from core.training.training_config import _detect_arch

    if _detect_arch(base_model_path) != "minimax_h3":
        return

    offenders = []
    for ds_config in dataset_configs:
        dataset = datasets_db.query(Dataset).filter(
            Dataset.id == ds_config.get("dataset_id")
        ).first()
        if dataset is None:
            continue
        processing = dataset.caption_processing or {}
        try:
            rate = float(processing.get("caption_dropout_rate", 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"MiniMax-H3 dataset {dataset.name or dataset.path!r} has an invalid "
                "caption_dropout_rate; expected a number in [0, 1]."
            ) from exc
        if not 0.0 <= rate <= 1.0:
            raise ValueError(
                f"MiniMax-H3 dataset {dataset.name or dataset.path!r} has an invalid "
                f"caption_dropout_rate={rate:g}; expected a number in [0, 1]."
            )
        if rate > 0.0:
            offenders.append((dataset.name or dataset.path, rate))

    if offenders:
        detail = ", ".join(f"{name!r}={rate:g}" for name, rate in offenders)
        raise ValueError(
            "MiniMax-H3 requires a non-empty caption for every item and cannot use "
            "whole-caption dropout because its text encoder rejects an empty "
            f"presentation. Set caption_dropout_rate=0 for: {detail}."
        )


def _validate_minimax_h3_captions(
    base_model_path: str, items: List[Dict[str, Any]], *, dataset_label: str,
) -> None:
    """Validate the captions produced by the per-epoch processing pipeline."""
    from core.training.training_config import _detect_arch

    if _detect_arch(base_model_path) != "minimax_h3":
        return
    empty = [str(item.get("image_path", "<unknown>")) for item in items
             if not str(item.get("caption", "")).strip()]
    if empty:
        examples = ", ".join(empty[:3])
        suffix = "" if len(empty) <= 3 else f" (+{len(empty) - 3} more)"
        raise ValueError(
            f"MiniMax-H3 dataset {dataset_label!r} produced {len(empty)} item(s) "
            "with an empty caption after caption processing. Every H3 item needs "
            f"a non-empty presentation. Examples: {examples}{suffix}"
        )


def _preflight_minimax_h3_reference_dataset_contract(
    base_model_path: str, dataset_configs: List[Dict[str, Any]], datasets_db,
) -> None:
    """Reject paired reference datasets that H3 cannot condition on yet."""
    from core.training.training_config import _detect_arch

    if _detect_arch(base_model_path) != "minimax_h3":
        return

    offenders = []
    for ds_config in dataset_configs:
        dataset = datasets_db.query(Dataset).filter(
            Dataset.id == ds_config.get("dataset_id")
        ).first()
        if dataset is not None and (dataset.reference_suffixes or []):
            offenders.append(dataset.name or dataset.path)

    if offenders:
        detail = ", ".join(repr(name) for name in offenders)
        raise ValueError(
            "MiniMax-H3 cannot train paired source/target/instruction datasets yet "
            "because its training path does not consume reference-image conditioning. "
            f"Remove these datasets from the run or use ordinary target-only datasets: {detail}."
        )


def _validate_minimax_h3_reference_items(
    base_model_path: str, items: List[Dict[str, Any]], *, dataset_label: str,
) -> None:
    """Catch paired items from stale caches or non-standard dataset producers."""
    from core.training.training_config import _detect_arch

    if _detect_arch(base_model_path) != "minimax_h3":
        return
    paired = [str(item.get("image_path", "<unknown>")) for item in items
              if item.get("reference_images")]
    if paired:
        examples = ", ".join(paired[:3])
        suffix = "" if len(paired) <= 3 else f" (+{len(paired) - 3} more)"
        raise ValueError(
            f"MiniMax-H3 dataset {dataset_label!r} produced {len(paired)} paired "
            "item(s), but H3 training does not consume reference-image conditioning. "
            f"Examples: {examples}{suffix}"
        )


def _validate_latent_io(trainer, train_config: Dict[str, Any]) -> None:
    """Check the loaded backbone and VAE agree on the latent space (§8.6).

    A mismatch here means the run would train the wrong shape or encode into a
    latent space the backbone does not read. ``strict_validation`` (forced True
    for a full fine-tune) makes it fatal; otherwise it is a warning, like the
    prediction-config check above.
    """
    from core.training.vae_swap import validate_latent_io

    try:
        problems = validate_latent_io(trainer)
    except Exception as e:
        problems = [f"latent I/O validation itself failed: {type(e).__name__}: {e}"]
    if not problems:
        return
    strict = bool(train_config.get('strict_validation', False))
    print(f"\n{'='*60}")
    print("[TrainRunner] LATENT I/O MISMATCH DETECTED")
    print(f"{'='*60}")
    for problem in problems:
        print(f"  - {problem}")
    if strict:
        print("\nERROR: strict_validation=True: Aborting training.")
        print(f"{'='*60}\n")
        sys.exit(1)
    print("\nWARNING: strict_validation=False: Continuing with warning.")
    print(f"{'='*60}\n")


def _preflight_vae_swap(train_config: Dict[str, Any], base_model_path: str,
                        network_type: str) -> None:
    """Refuse an impossible VAE swap where training actually starts.

    The route runs the same check on POST/PUT /training/runs, which a
    hand-authored or hand-edited YAML never touches.
    """
    from core.training.training_config import _detect_arch
    from core.training.vae_swap import preflight_vae_swap, resolve_vae_swap_source

    if (not resolve_vae_swap_source(train_config)
            and train_config.get("bundle_vae") is not False
            and str(network_type).lower() not in ("full", "full_finetune")):
        return  # nothing to check, and arch detection reads the checkpoint
    preflight_vae_swap(
        train_config,
        arch=_detect_arch(base_model_path),
        method=str(network_type or "lora"),
        bundle_vae_explicit_false=train_config.get("bundle_vae") is False,
        base_model_path=base_model_path,
    )


def _update_phase_progress(run_id: int, phase: str, progress: float, detail: str = None):
    """
    Update training run phase progress in database.

    Args:
        run_id: Training run ID
        phase: Current phase name
        progress: Progress percentage (0-100)
        detail: Optional detail string
    """
    if run_id is None:
        return
    try:
        training_db = next(get_training_db())
        try:
            run = training_db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if run:
                run.phase = phase
                run.phase_progress = progress
                if detail:
                    run.phase_detail = detail
                training_db.commit()
        finally:
            training_db.close()
    except Exception as e:
        print(f"[TrainRunner] Warning: Failed to update phase progress: {e}")


def _check_init_stop(output_dir):
    """Abort a long-running INIT phase (dataset scan / caption processing /
    bucketing) promptly on a user stop request.

    Mirrors ``BaseTrainer._check_stop_requested()`` (used for the pre-encode
    phases once training has started), but runs during train_runner.py's
    dataset-loading stage, which happens BEFORE BaseTrainer.train() is ever
    called and can take many minutes on multi-million-item datasets. Without
    this check, ``TrainingProcess.stop()``'s ``.stop_training`` flag file is
    written but never observed until the scan finishes, so the API's /stop
    call hangs.

    Uses KeyboardInterrupt deliberately: it is the same stop token
    BaseTrainer and the SIGINT handler above use, and — being a
    BaseException, not an Exception — it bypasses main()'s
    ``except Exception`` handler so an intentional stop is never misreported
    as a training failure.

    A cheap ``Path.is_file()`` stat; safe to call frequently.
    """
    if output_dir is None:
        return
    flag = Path(output_dir) / ".stop_training"
    if flag.is_file():
        print(f"[TrainRunner] Stop flag detected during initialization, aborting...")
        try:
            flag.unlink()
        except OSError:
            pass
        raise KeyboardInterrupt("Training stopped by user during initialization")


class TeeOutput:
    """
    Redirects output to both console and file (like Unix tee command).
    """
    def __init__(self, console, file):
        self.console = console
        self.file = file

    def write(self, message):
        # Console first (primary output to the parent process). Guard it too so a
        # broken pipe can't crash training.
        try:
            self.console.write(message)
            self.console.flush()
        except Exception:
            pass
        # The log file is secondary: a transient lock (antivirus/indexer, or the
        # file being opened elsewhere on Windows) must NEVER kill a multi-hour run.
        # On failure, drop the file handle so we don't keep raising every print().
        if self.file:
            try:
                self.file.write(message)
                self.file.flush()
            except Exception:
                self.file = None

    def flush(self):
        try:
            self.console.flush()
        except Exception:
            pass
        if self.file:
            try:
                self.file.flush()
            except Exception:
                self.file = None

    def isatty(self):
        # Teed output is captured/logged, never an interactive terminal — return
        # False so libraries (e.g. transformers' loading report) don't emit ANSI
        # colour codes into the log file.
        return False

    def __getattr__(self, name):
        # Delegate any other stdout attribute probes (fileno, encoding, buffer,
        # ...) to the underlying console so TeeOutput is a drop-in stdout.
        # __getattr__ only fires for attributes not set on the instance, so
        # write/flush/isatty are unaffected. Guard the own attrs to avoid
        # infinite recursion before __init__ sets them.
        if name in ("console", "file"):
            raise AttributeError(name)
        return getattr(self.console, name)


class TrainingLogger:
    """
    Logger for training that supports both console+file and file-only output.

    Usage:
        logger.info("This goes to both console and file")
        logger.log_only("This goes only to file (verbose logs)")
    """
    def __init__(self, log_file=None):
        self.log_file = log_file
        self.original_stdout = sys.stdout

    def info(self, message):
        """Print to both console and log file."""
        print(message)

    def log_only(self, message):
        """Print only to log file, not to console (for verbose logs)."""
        if self.log_file:
            self.log_file.write(message + "\n")
            self.log_file.flush()
        # If no log file, silently ignore (don't spam console)


# Global logger instance (initialized in main)
logger: TrainingLogger = None


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def detect_start_epoch_from_checkpoint(output_dir: str, resume_from_checkpoint: str) -> int:
    """
    Detect the start epoch from checkpoint state file.

    This is used to load dataset items with the correct epoch_num at initialization,
    avoiding redundant dataset scanning when resuming training.

    Args:
        output_dir: Training output directory containing checkpoints
        resume_from_checkpoint: Checkpoint setting ("latest", specific path, or None)

    Returns:
        Start epoch (0 for new training, actual epoch for resume)
    """
    import json
    import re

    if not resume_from_checkpoint:
        return 0

    output_path = Path(output_dir)
    if not output_path.exists():
        return 0

    if resume_from_checkpoint == "latest":
        state_files = list(output_path.glob("*_step_*_state.json"))
        if not state_files:
            return 0

        def get_step(path):
            try:
                step_str = path.stem.split("_step_")[-1].replace("_state", "")
                return int(step_str)
            except:
                return 0

        state_files_with_steps = [(f, get_step(f)) for f in state_files]
        state_files_with_steps.sort(key=lambda x: x[1], reverse=True)

        if not state_files_with_steps:
            return 0

        latest_state_file = state_files_with_steps[0][0]
    else:
        # Specific checkpoint path - find corresponding state file
        checkpoint_path = Path(resume_from_checkpoint)
        if not checkpoint_path.exists():
            # Try relative to output_dir
            checkpoint_path = output_path / resume_from_checkpoint

        if not checkpoint_path.exists():
            return 0

        try:
            step_str = checkpoint_path.stem.split("_step_")[-1]
            step = int(step_str)
        except:
            return 0

        state_file_pattern = f"*_step_{step:06d}_state.json"
        state_files = list(output_path.glob(state_file_pattern))

        # Try without leading zeros for legacy format
        if not state_files:
            state_file_pattern = f"*_step_{step}_state.json"
            state_files = list(output_path.glob(state_file_pattern))

        if not state_files:
            return 0

        latest_state_file = state_files[0]

    try:
        with open(latest_state_file, 'r') as f:
            state = json.load(f)
        epoch = state.get('epoch', 0)
        print(f"[TrainRunner] Detected start_epoch={epoch} from checkpoint: {latest_state_file.name}")
        return epoch
    except Exception as e:
        print(f"[TrainRunner] Warning: Failed to read state file {latest_state_file}: {e}")
        return 0


# =============================================================================
# Dataset Cache System
# =============================================================================
# Caches dataset items to avoid repeated DB queries on resume.
# Cache is invalidated when dataset is modified (item count or updated_at changes).

import hashlib
import json
import pickle

def _compute_dataset_cache_key(db: Session, dataset_ids: list, caption_types: list = None) -> str:
    """Compute a revision-keyed identity for the raw training snapshot."""
    from core.datasets.revisions import DATASET_SNAPSHOT_SCHEMA_VERSION

    key_parts = [f"schema:{DATASET_SNAPSHOT_SCHEMA_VERSION}"]

    for dataset_id in sorted(dataset_ids):
        dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        if not dataset:
            continue

        key_parts.append(f"{dataset_id}:{dataset.revision or 0}")

    # Include caption types in key
    if caption_types:
        key_parts.append(f"caption_types:{','.join(caption_types)}")

    key_string = "|".join(key_parts)
    return hashlib.sha256(key_string.encode()).hexdigest()[:16]


def _get_dataset_cache_path(output_dir: Path, cache_key: str) -> Path:
    """Get path to dataset cache file."""
    cache_dir = output_dir / ".dataset_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"dataset_{cache_key}.pkl"


def _prune_captioned_dataset_caches(output_dir: Path) -> None:
    """Delete caption-bearing dataset pickles from a PIXELS-ONLY run's cache dir.

    A ``vae_decoder`` run reads only ``dataset_<key>_nocap.pkl``. Any other
    ``dataset_*.pkl`` in its own ``.dataset_cache/`` was written by an earlier
    load of the SAME run that still built captions (e.g. the same config run
    before pixels-only loading existed) — it can never be read again, and it is
    not small: run 113's 22 datasets left 8.4 GB behind. The cache dir belongs
    to exactly one training run (``output_dir/.dataset_cache``), so nothing else
    can be relying on these files.

    Best-effort: any failure is logged and ignored, since this is disk hygiene,
    not correctness.
    """
    cache_dir = Path(output_dir) / ".dataset_cache"
    if not cache_dir.is_dir():
        return
    freed, removed = 0, 0
    try:
        entries = list(cache_dir.glob("dataset_*.pkl"))
    except OSError:
        return
    for entry in entries:
        if entry.name.endswith("_nocap.pkl"):
            continue
        try:
            size = entry.stat().st_size
            entry.unlink()
            freed += size
            removed += 1
        except OSError as e:
            print(f"[TrainRunner] Could not remove stale dataset cache {entry.name}: {e}")
    if removed:
        # ASCII only: train_runner runs as a subprocess whose stdout is a PIPE,
        # so on Windows it encodes with the locale codepage (cp932 here) and a
        # non-ASCII character in a print raises UnicodeEncodeError mid-run.
        print(f"[TrainRunner] Removed {removed} stale caption-bearing dataset cache "
              f"file(s) ({freed / (1024 ** 3):.2f} GB); this run loads image paths only")


def _load_dataset_cache(cache_path: Path) -> dict:
    """Load dataset cache from disk."""
    if not cache_path.exists():
        return None

    try:
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        return cache
    except Exception as e:
        print(f"[TrainRunner] Warning: Failed to load dataset cache: {e}")
        return None


def _save_dataset_cache(cache_path: Path, cache_data: dict):
    """Save dataset cache to disk.

    Writes to a ``.tmp`` sibling then ``os.replace``s it into place, so a
    process killed mid-write (e.g. a stop request arriving during the pickle
    dump) can never leave a truncated/corrupt cache file at ``cache_path`` --
    ``os.replace`` is atomic on both POSIX and Windows.
    """
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    try:
        with open(tmp_path, 'wb') as f:
            pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
        print(f"[TrainRunner] Dataset cache saved: {cache_path}")
    except Exception as e:
        print(f"[TrainRunner] Warning: Failed to save dataset cache: {e}")
        try:
            tmp_path.unlink()
        except OSError:
            pass


def _apply_video_metadata(item_dict: dict, item_type, exif_data, image_path: str) -> None:
    """Propagate LTX-2.3 video / ACE-Step audio metadata onto an item dict (in place).

    For item_type=="video" (LTX-2.3 VIDEO datasets), spreads the probed metadata
    stored in DatasetItem.exif_data ({video_path, fps, num_frames, duration,
    width, height, codec} per P4a) so the trainer's video-clip encode guards
    (item_type=="video") and VideoBucketManager see it.

    For item_type=="audio" (ACE-Step datasets, Phase 8a), spreads the probed
    metadata stored in DatasetItem.exif_data ({audio_path, sample_rate,
    duration, channels} per ``dataset_scanner.probe_audio_metadata``) so the
    trainer's audio-clip encode guard (item_type=="audio") and the
    acestep_audio_batches grouping (keyed by duration) see it.

    Image items get item_type="single" and are otherwise untouched.
    """
    if item_type == "video":
        item_dict["item_type"] = "video"
        meta = exif_data if isinstance(exif_data, dict) else {}
        item_dict["video_path"] = meta.get("video_path") or image_path
        if meta.get("fps") is not None:
            item_dict["fps"] = meta.get("fps")
        if meta.get("num_frames") is not None:
            item_dict["num_frames"] = meta.get("num_frames")
        if meta.get("duration") is not None:
            item_dict["duration"] = meta.get("duration")
        # Prefer probed spatial dims when the DB row lacks them.
        if not item_dict.get("width") and meta.get("width"):
            item_dict["width"] = meta.get("width")
        if not item_dict.get("height") and meta.get("height"):
            item_dict["height"] = meta.get("height")
    elif item_type == "audio":
        item_dict["item_type"] = "audio"
        meta = exif_data if isinstance(exif_data, dict) else {}
        item_dict["audio_path"] = meta.get("audio_path") or image_path
        if meta.get("sample_rate") is not None:
            item_dict["sample_rate"] = meta.get("sample_rate")
        if meta.get("duration") is not None:
            item_dict["duration"] = meta.get("duration")
        if meta.get("channels") is not None:
            item_dict["channels"] = meta.get("channels")
    else:
        item_dict["item_type"] = item_type or "single"


@timed_startup("dataset_query")
def get_dataset_items_fast(db: Session, dataset_id: int, caption_types: list = None,
                           auxiliary_caption_types: list = None,
                           run_id: int = None, output_dir=None,
                           skip_captions: bool = False) -> list:
    """Build the raw training snapshot from projected, streamed database rows."""
    from core.datasets.caption_selection import select_training_caption

    # Surface the streaming phase so large first-epoch reads do not look stalled.
    _update_phase_progress(run_id, "initializing", 0.0,
                           f"Reading dataset {dataset_id} from DB...")

    _check_init_stop(output_dir)

    item_columns = (
        DatasetItem.id.label("item_id"),
        DatasetItem.image_path,
        DatasetItem.width,
        DatasetItem.height,
        DatasetItem.related_images,
        DatasetItem.item_type,
        DatasetItem.exif_data,
    )
    query = db.query(*item_columns).filter(DatasetItem.dataset_id == dataset_id)
    if skip_captions:
        query = query.order_by(DatasetItem.id)
    else:
        query = query.add_columns(
            DatasetCaption.id.label("caption_id"),
            DatasetCaption.caption_type,
            DatasetCaption.content,
            DatasetCaption.tag_data,
            DatasetCaption.is_tags_format,
            DatasetCaption.field_category,
            DatasetCaption.source_field,
        ).outerjoin(DatasetCaption, DatasetCaption.item_id == DatasetItem.id).order_by(
            DatasetItem.id, DatasetCaption.id
        )

    # yield_per prevents SQLAlchemy from retaining both every ORM entity and
    # the equivalent snapshot dictionaries while the cache is constructed.
    rows = query.yield_per(512)
    item_count = db.query(DatasetItem.id).filter(
        DatasetItem.dataset_id == dataset_id
    ).count()
    dataset_items: list[dict] = []
    skipped_missing = 0
    _last_emit = 0.0

    def emit_progress(processed: int) -> None:
        nonlocal _last_emit
        if run_id is not None:
            _now = time.time()
            if _now - _last_emit >= 0.5:
                _last_emit = _now
                _pct = (processed / item_count * 100.0) if item_count else 0.0
                _update_phase_progress(
                    run_id, "initializing", _pct,
                    f"Reading dataset {dataset_id}: {processed:,}/{item_count:,} items",
                )
                _check_init_stop(output_dir)

    def append_item(item_row, captions: list) -> None:
        nonlocal skipped_missing
        if not os.path.exists(item_row.image_path):
            skipped_missing += 1
            return

        primary_caption = None
        if not skip_captions:
            primary_caption = select_training_caption(captions, caption_types)

        item_dict = {
            "image_path": item_row.image_path,
            "raw_caption": primary_caption.content if primary_caption else "",
            "tag_data": primary_caption.tag_data if primary_caption else None,
            "is_tags_format": primary_caption.is_tags_format if primary_caption else True,
            "width": item_row.width,
            "height": item_row.height,
            "related_images": item_row.related_images,
        }
        if auxiliary_caption_types:
            wanted = set(auxiliary_caption_types)
            item_dict["_captions_by_type"] = {
                caption.caption_type: {
                    "content": caption.content,
                    "tag_data": caption.tag_data,
                    "is_tags_format": caption.is_tags_format,
                }
                for caption in captions
                if caption.caption_type in wanted
            }
        if item_row.item_type == "audio" and not skip_captions:
            lyrics_caption = next((caption for caption in captions if caption.caption_type == "lyrics"), None)
            item_dict["lyrics"] = lyrics_caption.content if lyrics_caption else ""
        _apply_video_metadata(
            item_dict, item_row.item_type, item_row.exif_data, item_row.image_path
        )
        dataset_items.append(item_dict)

    current_row = None
    current_captions: list = []
    processed = 0
    for row in rows:
        if current_row is not None and row.item_id != current_row.item_id:
            append_item(current_row, current_captions)
            processed += 1
            emit_progress(processed)
            current_captions = []
        current_row = row
        if not skip_captions and row.caption_id is not None:
            current_captions.append(row)
    if current_row is not None:
        append_item(current_row, current_captions)
        processed += 1
        emit_progress(processed)

    if skipped_missing > 0:
        print(f"[get_dataset_items_fast] WARNING: Skipped {skipped_missing} items whose image files no longer exist on disk. "
              f"Re-scan the dataset to clean up stale records.")

    return dataset_items


@timed_startup("dataset_metadata")
def get_dataset_items_cached(
    db: Session,
    dataset_id: int,
    output_dir: Path,
    epoch_num: int = 0,
    run_id: int = None,
    caption_types: list = None,
    auxiliary_caption_types: list = None,
    use_cache: bool = True,
    force_reload: bool = False,
    skip_captions: bool = False,
) -> list:
    """
    Get dataset items with caching support.

    On first load (or cache miss), fetches from DB with optimized JOIN query
    and saves raw data to cache. On subsequent loads (resume), loads from cache
    and applies caption processing.

    Args:
        db: Database session
        dataset_id: Dataset ID
        output_dir: Training output directory (for cache storage)
        epoch_num: Current epoch number (for per-epoch shuffle/dropout)
        run_id: Training run ID (for phase progress updates)
        caption_types: List of caption types to use
        use_cache: Whether to use caching (default: True)
        force_reload: Force reload from DB even if cache exists
        skip_captions: Pixels-only mode for the VAE fine-tune path — forwarded
            to ``get_dataset_items_fast`` and, additionally, skips the
            per-epoch caption-processing pass (``_process_cached_items``)
            entirely, since there is no caption to shuffle/drop out. The
            on-disk cache key is suffixed so a caption-free cache can never be
            mistaken for a full one (or vice versa) if the same output_dir is
            ever reused.

    Returns:
        List of dataset items with processed captions
    """
    import time
    start_time = time.time()

    # Entry check: abort immediately if a stop was requested before this
    # dataset's load even began (e.g. between datasets in a multi-dataset run).
    _check_init_stop(output_dir)

    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise ValueError(f"Dataset {dataset_id} not found")

    caption_config = dataset.caption_processing or get_default_caption_processing_config()

    # Honor the dataset's configured caption_types (from Dataset Management ->
    # caption_processing) when the caller passes none. The YAML datasets section does not
    # carry caption_types, so ds_config["caption_types"] arrives empty; without this fallback
    # get_dataset_items_fast() would hit its hardcoded ["tags", "natural_language"] default
    # and silently train on tags even when the dataset is set to captions.
    if not caption_types:
        _cfg_types = caption_config.get("caption_types")
        if _cfg_types:
            caption_types = list(_cfg_types)
            print(f"[TrainRunner] caption_types not supplied; using dataset.caption_processing: {caption_types}")

    # Compute cache key (includes caption_types, so a corrected type invalidates stale cache)
    cache_caption_types = list(caption_types or [])
    cache_caption_types.extend(
        f"task:{caption_type}" for caption_type in (auxiliary_caption_types or [])
    )
    cache_key = _compute_dataset_cache_key(db, [dataset_id], cache_caption_types)
    if skip_captions:
        # A pixels-only cache holds no captions; keep it in a separate slot so it
        # can never be picked up by (or overwrite) a text-conditioned run's cache.
        cache_key = f"{cache_key}_nocap"
    cache_path = _get_dataset_cache_path(output_dir, cache_key)

    raw_items = None

    # Try to load from cache
    if use_cache and not force_reload:
        cache_data = _load_dataset_cache(cache_path)
        if cache_data and cache_data.get("dataset_id") == dataset_id:
            raw_items = cache_data.get("items", [])
            print(f"[TrainRunner] Loaded {len(raw_items)} items from cache ({cache_path.name})")

    # After the (potentially slow, pickle-deserializing) cache load / cache-miss
    # decision above, and before we either fetch from DB or process captions.
    _check_init_stop(output_dir)

    # If no cache, fetch from DB with optimized query
    if raw_items is None:
        print(f"[TrainRunner] Fetching dataset {dataset_id} from DB (optimized JOIN query)...")
        raw_items = get_dataset_items_fast(
            db, dataset_id, caption_types,
            auxiliary_caption_types=auxiliary_caption_types, run_id=run_id,
            output_dir=output_dir, skip_captions=skip_captions)
        print(f"[TrainRunner] Fetched {len(raw_items)} items in {time.time() - start_time:.2f}s")

        # Save to cache. Checked immediately before, so a stop request doesn't
        # kick off a multi-minute pickle dump of a multi-million-item dataset.
        if use_cache:
            _check_init_stop(output_dir)
            cache_data = {
                "dataset_id": dataset_id,
                "cache_key": cache_key,
                "items": raw_items,
                "created_at": datetime.now().isoformat(),
            }
            _save_dataset_cache(cache_path, cache_data)

    if skip_captions:
        # VAE fine-tune: the raw items ALREADY carry everything the consumer
        # reads (image_path, plus width/height/item_type/related_images for the
        # shared wrappers). Running the caption pass here would process millions
        # of empty captions to produce a field nothing reads.
        print(f"[TrainRunner] Caption processing skipped (pixels-only training)")
        _update_phase_progress(run_id, "initializing", 100.0,
                               f"Loaded {len(raw_items)} items (captions not used)")
        processed_items = raw_items
    else:
        # Apply caption processing (must be done every time for shuffle/dropout)
        print(f"[TrainRunner] Processing captions for epoch {epoch_num}...")
        processed_items = _process_cached_items(
            raw_items=raw_items,
            epoch_num=epoch_num,
            caption_config=caption_config,
            run_id=run_id,
            output_dir=output_dir,
        )

    elapsed = time.time() - start_time
    print(f"[TrainRunner] Dataset loading complete: {len(processed_items)} items in {elapsed:.2f}s")

    return processed_items


@timed_startup("caption_processing")
def _process_cached_items(
    raw_items: list,
    epoch_num: int,
    caption_config: dict,
    run_id: int = None,
    output_dir=None,
) -> list:
    """
    Apply caption processing to cached raw items.

    Args:
        raw_items: List of raw item dicts from cache
        epoch_num: Current epoch number
        caption_config: Caption processing configuration
        run_id: Training run ID (for progress updates)
        output_dir: Optional training output dir — when given, checked for a
            ``.stop_training`` flag so a user stop during caption processing
            aborts promptly instead of blocking until it finishes.

    Returns:
        List of processed items
    """
    from core.training.implied_tag_dropout import attach
    caption_config = attach(caption_config)
    total_items = len(raw_items)
    processed_items = []

    # Initial progress update
    _update_phase_progress(run_id, "initializing", 0.0, f"Processing captions: 0/{total_items}")

    for idx, item in enumerate(raw_items):
        raw_caption = item.get("raw_caption", "")
        tag_data_str = item.get("tag_data")
        is_tags_format = item.get("is_tags_format", True)

        if is_tags_format:
            # Tags format: Apply tag processing
            if tag_data_str:
                # Fast path: Use pre-categorized tag_data
                try:
                    tag_data = json.loads(tag_data_str)
                except:
                    tag_data = None

                if tag_data:
                    from core.training.caption_processor import process_caption_with_tag_data
                    processed_caption = process_caption_with_tag_data(
                        tag_data=tag_data,
                        epoch_num=epoch_num,
                        item_path=item["image_path"],
                        caption_config=caption_config,
                    )
                else:
                    # Fallback to legacy path
                    processed_caption = process_caption(
                        caption=raw_caption,
                        epoch_num=epoch_num,
                        item_path=item["image_path"],
                        normalize_tags=caption_config.get("normalize_tags", True),
                        category_order=caption_config.get("category_order", None),
                        caption_dropout_rate=caption_config.get("caption_dropout_rate", 0.0),
                        token_dropout_rate=caption_config.get("token_dropout_rate", 0.0),
                        keep_tokens=caption_config.get("keep_tokens", 0),
                        shuffle_tokens=caption_config.get("shuffle_tokens", False),
                        shuffle_per_epoch=caption_config.get("shuffle_per_epoch", False),
                        shuffle_keep_first_n=caption_config.get("shuffle_keep_first_n", 0),
                        shuffle_tag_groups=caption_config.get("shuffle_tag_groups", None),
                        shuffle_groups_together=caption_config.get("shuffle_groups_together", False),
                        tag_group_dir=caption_config.get("tag_group_dir", "taglist"),
                        exclude_person_count_from_shuffle=caption_config.get("exclude_person_count_from_shuffle", False),
                        tag_dropout_rate=caption_config.get("tag_dropout_rate", 0.0),
                        tag_dropout_per_epoch=caption_config.get("tag_dropout_per_epoch", False),
                        tag_dropout_keep_first_n=caption_config.get("tag_dropout_keep_first_n", 0),
                        tag_dropout_category_rates=caption_config.get("tag_dropout_category_rates", {}),
                        tag_dropout_exclude_person_count=caption_config.get("tag_dropout_exclude_person_count", False),
                        implied_tag_dropout=caption_config.get("implied_tag_dropout"),
                    )
            else:
                # No tag_data, use legacy path
                processed_caption = process_caption(
                    caption=raw_caption,
                    epoch_num=epoch_num,
                    item_path=item["image_path"],
                    normalize_tags=caption_config.get("normalize_tags", True),
                    category_order=caption_config.get("category_order", None),
                    caption_dropout_rate=caption_config.get("caption_dropout_rate", 0.0),
                    token_dropout_rate=caption_config.get("token_dropout_rate", 0.0),
                    keep_tokens=caption_config.get("keep_tokens", 0),
                    shuffle_tokens=caption_config.get("shuffle_tokens", False),
                    shuffle_per_epoch=caption_config.get("shuffle_per_epoch", False),
                    shuffle_keep_first_n=caption_config.get("shuffle_keep_first_n", 0),
                    shuffle_tag_groups=caption_config.get("shuffle_tag_groups", None),
                    shuffle_groups_together=caption_config.get("shuffle_groups_together", False),
                    tag_group_dir=caption_config.get("tag_group_dir", "taglist"),
                    exclude_person_count_from_shuffle=caption_config.get("exclude_person_count_from_shuffle", False),
                    tag_dropout_rate=caption_config.get("tag_dropout_rate", 0.0),
                    tag_dropout_per_epoch=caption_config.get("tag_dropout_per_epoch", False),
                    tag_dropout_keep_first_n=caption_config.get("tag_dropout_keep_first_n", 0),
                    tag_dropout_category_rates=caption_config.get("tag_dropout_category_rates", {}),
                    tag_dropout_exclude_person_count=caption_config.get("tag_dropout_exclude_person_count", False),
                    implied_tag_dropout=caption_config.get("implied_tag_dropout"),
                )
        else:
            # Whole-caption dropout is format-agnostic; token operations stay tag-only.
            processed_caption = apply_caption_dropout(
                raw_caption, caption_config.get("caption_dropout_rate", 0.0)
            )

        processed_item = {
            "image_path": item["image_path"],
            "caption": processed_caption,
            "raw_caption": raw_caption,
            "tag_data": tag_data_str,
            "is_tags_format": is_tags_format,
            "width": item.get("width"),
            "height": item.get("height"),
        }
        if "_captions_by_type" in item:
            processed_item["_captions_by_type"] = item["_captions_by_type"]

        # Carry LTX-2.3 video / ACE-Step audio fields through this re-copy (item
        # is a dict from the fast/DB load above, so item_type + media metadata
        # already live on it).
        if item.get("item_type") == "video":
            processed_item["item_type"] = "video"
            for _vk in ("video_path", "fps", "num_frames", "duration"):
                if _vk in item:
                    processed_item[_vk] = item[_vk]
        elif item.get("item_type") == "audio":
            processed_item["item_type"] = "audio"
            for _ak in ("audio_path", "sample_rate", "duration", "channels", "lyrics"):
                if _ak in item:
                    processed_item[_ak] = item[_ak]
        else:
            processed_item["item_type"] = item.get("item_type", "single")

        if item.get("related_images") and "reference" in item.get("related_images", {}):
            processed_item["reference_images"] = item["related_images"]["reference"]

        processed_items.append(processed_item)
        processed_item["_caption_processing_config"] = caption_config

        # Progress update every 1000 items (for UI responsiveness)
        if (idx + 1) % 1000 == 0:
            progress_pct = ((idx + 1) / total_items) * 100.0
            _update_phase_progress(run_id, "initializing", progress_pct, f"Processing captions: {idx + 1}/{total_items}")
            _check_init_stop(output_dir)

        # Console logging every 10000 items (to reduce log spam)
        if (idx + 1) % 10000 == 0:
            print(f"[TrainRunner] Processed {idx + 1}/{total_items} captions ({(idx + 1) / total_items * 100:.1f}%)")

    # Final progress update
    _update_phase_progress(run_id, "initializing", 100.0, f"Processing captions: {total_items}/{total_items}")

    return processed_items


def _prepare_implied_tag_dropout(training_datasets, train_config: dict, output_dir, epoch_num: int) -> None:
    """Build (or reuse) the run-wide implied-tag dropout table, activate it and redo the loaded captions."""
    from core.training import implied_tag_dropout
    from core.training.concept_batch_order import ConceptOrderConfig, expected_multiplicities
    from core.training.concept_supplement import DATASET_ID as SUPPLEMENT_ID

    settings = implied_tag_dropout.run_settings(train_config)
    if settings is None:
        return
    params, protection = settings
    if train_config.get("text_encoding_mode") == "pre_encoded_cache":
        print("[ImpliedTagDropout] WARNING: text_encoding_mode=pre_encoded_cache encodes each caption once; "
              "tag dropout does not vary between epochs")

    pairs = [(item, ds) for ds in training_datasets for item in ds.items
             if not item.get("_concept_refresh_only")]
    concept = ConceptOrderConfig.parse(train_config.get("concept_batch_order"))
    weights = expected_multiplicities(pairs, concept) if concept else {}
    tagged = [(item, ds) for item, ds in pairs if item.get("is_tags_format", True) and item.get("tag_data")]

    # Supplement entries stream in during training; leaving them out keeps the table stable across restarts.
    fingerprint = hashlib.sha256(json.dumps(concept.fingerprint() if concept else None).encode())
    for row in sorted((str(ds.unique_id), str(item["image_path"]), str(item["tag_data"]))
                      for item, ds in tagged if str(ds.unique_id) != SUPPLEMENT_ID):
        fingerprint.update(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        fingerprint.update(b"\n")

    class _Samples:
        def __iter__(self):
            for item, _ in tagged:
                tag_data = item["tag_data"]
                yield (json.loads(tag_data) if isinstance(tag_data, str) else tag_data,
                       weights.get(id(item), 1.0))

    table, summary, cached = implied_tag_dropout.load_or_build(
        output_dir, params, fingerprint.hexdigest(), _Samples())
    entry = implied_tag_dropout.activate(table, protection)
    print(f"[ImpliedTagDropout] {'Reused' if cached else 'Built'} table {entry['digest']}: "
          f"{summary['anchors']} anchors, {summary['pairs']} pairs over {summary['samples']:.0f} weighted samples "
          f"(anchor_protection={protection})")

    for ds in training_datasets:
        if not ds.items or "_caption_processing_config" not in ds.items[0]:
            continue
        reprocessed = _process_cached_items(ds.items, epoch_num, ds.items[0]["_caption_processing_config"])
        for item, new in zip(ds.items, reprocessed):
            item["caption"] = new["caption"]
            item["_caption_processing_config"] = new["_caption_processing_config"]


def update_training_progress(
    db: Session,
    run_id: int,
    phase: str,
    step: int,
    total: int,
    epoch: int = 0,
    loss: float = None,
    lr: float = None,
    detail: str = None,
):
    """
    Update training run progress in database with phase-based progress.

    Args:
        db: Database session
        run_id: Training run ID
        phase: Current phase (e.g. "initializing", "concept_plan", "training")
        step: Current step within phase
        total: Total steps in phase
        epoch: Current epoch (training phase only)
        loss: Current loss (training phase only)
        lr: Learning rate (training phase only)
        detail: Optional initialization or sampling phase description.
    """
    run = db.get(TrainingRun, run_id)
    if run:
        _apply_training_progress(run, phase, step, total, epoch, loss, lr, detail)
        db.commit()


def _apply_training_progress(run, phase, step, total, epoch=0, loss=None,
                             lr=None, detail=None):
    """Apply one progress snapshot to an already-loaded TrainingRun row."""
    run.phase = phase
    phase_progress = min((step / total * 100.0) if total > 0 else 0.0, 100.0)
    run.phase_progress = None if phase == "concept_plan" and total <= 0 else phase_progress
    if phase == "initializing":
        run.phase_detail = detail or f"Loading dataset: {step}/{total} items"
    elif phase == "concept_plan":
        run.phase_detail = detail
    elif phase == "bucketing":
        run.phase_detail = f"Assigning buckets: {step}/{total} images"
    elif phase == "crop_precompute":
        run.phase_detail = f"Planning crop schedule: {step}/{total} images"
    elif phase == "resolution_precompute":
        run.phase_detail = f"Planning resolution curriculum: {step}/{total}"
    elif phase == "condition_cache":
        run.phase_detail = f"Generating condition images: {step}/{total} items"
    elif phase == "latent_cache":
        run.phase_detail = f"Encoding latents: {step}/{total} items"
    elif phase == "condition_cache":
        run.phase_detail = detail or f"Preparing control conditions: {step}/{total} images"
    elif phase == "text_encoder_cache":
        run.phase_detail = f"Encoding captions: {step}/{total} captions"
    elif phase == "sampling":
        run.phase_detail = detail or f"Generating sample: {step}/{total}"
    elif phase == "training":
        run.phase_detail = f"Epoch {epoch}, Step {step}/{total}"
        run.current_step = step
        if loss is not None:
            run.loss = loss
        if lr is not None:
            run.learning_rate = lr
        run.progress = phase_progress


class TrainingProgressReporter:
    """Persist only the latest progress snapshot off the training thread."""

    def __init__(self, run_id, session_factory=TrainingSessionLocal):
        self.run_id = run_id
        self._session_factory = session_factory
        self._condition = threading.Condition()
        self._pending = None
        self._writing = False
        self._closing = False
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run, name="training_progress", daemon=True)
        self._thread.start()

    def publish(self, phase, step, total, epoch=0, loss=None, lr=None,
                detail=None):
        snapshot = (phase, step, total, epoch, loss, lr, detail)
        with self._condition:
            if self._closing or self._stopped:
                return
            self._pending = snapshot
            self._condition.notify()

    def flush(self):
        with self._condition:
            self._condition.wait_for(
                lambda: (self._pending is None and not self._writing)
                or self._stopped)

    def close(self):
        self.flush()
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._thread.join()

    def _run(self):
        db = None
        try:
            db = self._session_factory()
            run = db.get(TrainingRun, self.run_id)
            if run is None:
                return
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._pending is not None or self._closing)
                    if self._pending is None and self._closing:
                        return
                    snapshot, self._pending = self._pending, None
                    self._writing = True
                try:
                    _apply_training_progress(run, *snapshot)
                    db.commit()
                except Exception as error:  # noqa: BLE001
                    db.rollback()
                    print(f"[TrainRunner] WARNING: progress update failed: {error}")
                finally:
                    with self._condition:
                        self._writing = False
                        self._condition.notify_all()
        finally:
            if db is not None:
                db.close()
            with self._condition:
                self._pending = None
                self._writing = False
                self._stopped = True
                self._condition.notify_all()


def make_training_progress_callback(reporter, trainer):
    def progress_callback(phase, step, total, epoch=0, loss=None, detail=None):
        lr = None
        if getattr(trainer, "optimizer", None) is not None:
            lr = trainer.optimizer.param_groups[0]["lr"]
            if phase == "training" and step % 100 == 0:
                loss_str = f"{loss:.4f}" if loss is not None else "N/A"
                print(f"[ProgressCallback] Step {step}: LR={lr:.2e}, Loss={loss_str}")
        reporter.publish(phase, step, total, epoch, loss, lr, detail)
    return progress_callback


def _warn_removed_cache_keys(process_config: Dict[str, Any]) -> None:
    """Latent-cache lifecycle left the run surface: `latent_encoding_mode` is
    all a run declares, and rebuilding/deleting a cache is a dataset operation
    (`/datasets/{id}/latent-cache`). Old configs still carrying the removed keys
    are read, not rejected.
    """
    stale = sorted({
        key
        for ds in (process_config.get('datasets') or [])
        if isinstance(ds, dict)
        for key in ('force_recache', 'cache_latents_to_disk')
        if ds.get(key)
    })
    if stale:
        print(f"[TrainRunner] Ignoring removed dataset key(s) {', '.join(stale)}: "
              f"latent_encoding_mode decides latent caching, and a cache is rebuilt or "
              f"deleted from the dataset screen")


def _resolve_save_every_n_steps(save_every_unit: str, save_every: int,
                                 dataset_item_count: int, batch_size: int) -> int:
    """Legacy step estimate; epoch mode uses the trainer's actual batch boundary."""
    if save_every_unit == 'epochs':
        steps_per_epoch = (dataset_item_count + batch_size - 1) // batch_size
        return save_every * steps_per_epoch
    return save_every


def _resolve_training_sample_config(
    process_config: Dict[str, Any], arch: str = "_default"
) -> Dict[str, Any]:
    """Resolve the generated YAML sample section against the API defaults."""
    section = process_config.get("sample", {})
    from core.training.training_config import _sample_defaults_arch
    default_arch = _sample_defaults_arch(process_config.get("model", {}).get("name_or_path", ""), arch)
    arch_defaults = TRAINING_SAMPLE_DEFAULTS_BY_ARCH.get(
        default_arch, TRAINING_SAMPLE_DEFAULTS_BY_ARCH["_default"]
    )
    prompts = section.get("prompts", section.get("sample_prompts"))
    if not prompts:
        prompts = [dict(prompt) for prompt in TRAINING_DEFAULTS["sample_prompts"]]
    return {
        "sample_every": section.get("sample_every", TRAINING_DEFAULTS["sample_every"]),
        "prompts": prompts,
        "width": section.get("width", TRAINING_DEFAULTS["sample_width"]),
        "height": section.get("height", TRAINING_DEFAULTS["sample_height"]),
        "sample_steps": section.get("sample_steps", arch_defaults["sample_steps"]),
        "image_format": section.get("image_format", TRAINING_DEFAULTS["sample_image_format"]),
        "guidance_scale": section.get("guidance_scale", arch_defaults["sample_cfg_scale"]),
        "sampler": section.get("sampler", arch_defaults.get("sample_sampler", TRAINING_DEFAULTS["sample_sampler"])),
        "schedule_type": section.get("schedule_type", TRAINING_DEFAULTS["sample_schedule_type"]),
        "cfg_schedule_type": section.get("cfg_schedule_type", TRAINING_DEFAULTS["sample_cfg_schedule_type"]),
        "cfg_schedule_min": section.get("cfg_schedule_min", TRAINING_DEFAULTS["sample_cfg_schedule_min"]),
        "cfg_schedule_max": section.get("cfg_schedule_max", TRAINING_DEFAULTS["sample_cfg_schedule_max"]),
        "cfg_schedule_power": section.get("cfg_schedule_power", TRAINING_DEFAULTS["sample_cfg_schedule_power"]),
        "cfg_initial_update_enabled": section.get("cfg_initial_update_enabled", TRAINING_DEFAULTS["sample_cfg_initial_update_enabled"]),
        "cfg_initial_update_max_rms": section.get("cfg_initial_update_max_rms", TRAINING_DEFAULTS["sample_cfg_initial_update_max_rms"]),
        "cfg_initial_update_sigma_min": section.get("cfg_initial_update_sigma_min", TRAINING_DEFAULTS["sample_cfg_initial_update_sigma_min"]),
        "cfg_guidance_interval_enabled": section.get("cfg_guidance_interval_enabled", TRAINING_DEFAULTS["sample_cfg_guidance_interval_enabled"]),
        "cfg_guidance_interval_sigma_max": section.get("cfg_guidance_interval_sigma_max", TRAINING_DEFAULTS["sample_cfg_guidance_interval_sigma_max"]),
        "cfg_rescale_snr_alpha": section.get("cfg_rescale_snr_alpha", TRAINING_DEFAULTS["sample_cfg_rescale_snr_alpha"]),
        "dynamic_threshold_percentile": section.get("dynamic_threshold_percentile", TRAINING_DEFAULTS["sample_dynamic_threshold_percentile"]),
        "dynamic_threshold_mimic_scale": section.get("dynamic_threshold_mimic_scale", TRAINING_DEFAULTS["sample_dynamic_threshold_mimic_scale"]),
        "nag_enable": section.get("nag_enable", TRAINING_DEFAULTS["sample_nag_enable"]),
        "nag_scale": section.get("nag_scale", TRAINING_DEFAULTS["sample_nag_scale"]),
        "nag_tau": section.get("nag_tau", TRAINING_DEFAULTS["sample_nag_tau"]),
        "nag_alpha": section.get("nag_alpha", TRAINING_DEFAULTS["sample_nag_alpha"]),
        "nag_sigma_end": section.get("nag_sigma_end", TRAINING_DEFAULTS["sample_nag_sigma_end"]),
        "nag_negative_prompt": section.get("nag_negative_prompt", TRAINING_DEFAULTS["sample_nag_negative_prompt"]),
        "seed": section.get("seed", TRAINING_DEFAULTS["sample_seed"]),
        "anima_timestep_shift": section.get("anima_timestep_shift", TRAINING_DEFAULTS["anima_sample_timestep_shift"]),
        "sensenova_timestep_shift": section.get("sensenova_timestep_shift", TRAINING_DEFAULTS["sensenova_sample_timestep_shift"]),
        "sensenova_img_cfg_scale": section.get("sensenova_img_cfg_scale", TRAINING_DEFAULTS["sensenova_sample_img_cfg_scale"]),
        "sensenova_cfg_norm": section.get("sensenova_cfg_norm", TRAINING_DEFAULTS["sensenova_sample_cfg_norm"]),
    }


def create_controlnet_trainer(**kwargs):
    """Select the trainer from the base package, never the checkpoint filename."""
    from core.model_loader import ModelLoader
    if ModelLoader.detect_model_type(kwargs.get("model_path")) == "iris_3b":
        kwargs = dict(kwargs)
        config = kwargs.get("train_config") or {}
        for key in ("blocks_to_swap", "num_optimizer_groups", "use_pinned_memory"):
            kwargs.setdefault(key, config.get(key, TRAINING_DEFAULTS[key]))
        from core.training.iris_3b_control_trainer import Iris3BControlTrainer
        pretrained = kwargs.get("controlnet_pretrained_path")
        if pretrained:
            from core.extensions.controlnet_manager import controlnet_manager
            resolved = controlnet_manager._resolve_controlnet_path(pretrained)
            if resolved is None or not resolved.is_file():
                raise ValueError("Iris pretrained control artifact was not found")
            kwargs = dict(kwargs, controlnet_pretrained_path=str(resolved.resolve()))
        return Iris3BControlTrainer(**kwargs)
    from core.training.controlnet_trainer import ControlNetTrainer
    return ControlNetTrainer(**kwargs)
def _training_geometry_kwargs(trainer,train_config):
    """Forward configured geometry for MOSS workers."""
    names=("bucket_strategy","multi_resolution_mode")
    if getattr(trainer,"is_moss_image",False) or getattr(trainer,"is_iris_3b",False):
        return {key:train_config.get(key,TRAINING_DEFAULTS[key]) for key in names}
    return {key:TRAINING_DEFAULTS[key] for key in names}


def _training_order_kwargs(trainer,train_config,*,control=False):
    priority=train_config.get('priority_training')
    if control and not (getattr(trainer,'is_moss_image',False) or getattr(trainer,'is_iris_3b',False)):
        return dict(concept_batch_order=train_config.get('concept_batch_order',TRAINING_DEFAULTS['concept_batch_order']))
    if isinstance(priority,str):priority={'_legacy_path':priority}
    return dict(priority_training=priority,
        concept_batch_order=train_config.get('concept_batch_order',TRAINING_DEFAULTS['concept_batch_order']))


def main():
    """Main training entry point."""
    # Fix Windows cp932 encoding issue: force UTF-8 for stdout/stderr
    if sys.platform == 'win32':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

    if len(sys.argv) < 3:
        print("Usage: python -m core.train_runner <config_path> <run_id>")
        sys.exit(1)

    config_path = sys.argv[1]
    run_id = int(sys.argv[2])

    print(f"[TrainRunner] Starting training")
    print(f"[TrainRunner] Config: {config_path}")
    print(f"[TrainRunner] Run ID: {run_id}")

    # Set up training log file (will be created after we load config and get output_dir)
    log_file = None
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    # Declare global logger
    global logger, _stopped_worker_ready_to_exit

    def signal_handler(signum, frame):
        print(f"\n[TrainRunner] Received signal {signum}, converting to KeyboardInterrupt for graceful shutdown...")
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)  # Also handle Ctrl+C explicitly
    print(f"[TrainRunner] Signal handlers registered (SIGTERM, SIGINT)")

    config = load_config(config_path)
    print(f"[TrainRunner] Loaded config: {config['job']}")

    try:
        training_folder = config['config']['process'][0].get('training_folder')
        if training_folder:
            training_folder_path = Path(training_folder)

            logs_dir = training_folder_path / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_filename = f"training_{timestamp}.log"
            log_file_path = logs_dir / log_filename

            log_file = open(log_file_path, 'w', encoding='utf-8')

            # Redirect stdout and stderr to both console and file
            sys.stdout = TeeOutput(original_stdout, log_file)
            sys.stderr = TeeOutput(original_stderr, log_file)

            logger = TrainingLogger(log_file=log_file)

            print(f"[TrainRunner] Training log will be saved to: {log_file_path}")
        else:
            print(f"[TrainRunner] Warning: training_folder not found in config, log file not created")
            # Initialize logger without file
            logger = TrainingLogger(log_file=None)
    except Exception as e:
        print(f"[TrainRunner] Warning: Failed to set up log file: {e}")
        # Initialize logger without file
        logger = TrainingLogger(log_file=None)

    begin_startup(_worker_entry_clock)

    # The generation model's VRAM belongs to the BACKEND process. Releasing it
    # from here is impossible: importing core.pipeline in this child builds a
    # fresh, empty DiffusionPipelineManager, so the unload block that used to sit
    # here freed nothing and printed success while doing it. The real release now
    # runs in the backend, in start_training_run, before this process is spawned.

    # This worker may be newer than a deliberately non-restarted backend.
    # Reconcile before the ORM builds a SELECT containing newly added columns.
    ensure_training_schema()

    training_db_gen = get_training_db()
    training_db = next(training_db_gen)

    datasets_db_gen = get_datasets_db()
    datasets_db = next(datasets_db_gen)
    progress_reporter = None
    stopped_status_saved = False

    try:
        run = training_db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        if not run:
            print(f"[TrainRunner] ERROR: Training run {run_id} not found")
            sys.exit(1)
        progress_reporter = TrainingProgressReporter(run_id)

        # Extract the process/train block before dataset discovery, scanning,
        # cache access, wrapper construction, or model loading. SenseNova's
        # contract must fail before those side effects, and the network type
        # must come from this same process block used by dispatch below.
        process_config, train_config, network_config, network_type = (
            _prepare_training_process_config(config, run.base_model_path)
        )

        # Get dataset configs from YAML (priority) or database (fallback)
        # This ensures YAML edits are reflected in training
        process_config_for_datasets = process_config
        yaml_datasets = process_config_for_datasets.get('datasets', [])

        dataset_configs = []
        if yaml_datasets:
            for yaml_ds in yaml_datasets:
                from core.training.dataset_params import read_dataset_params
                ds_config = {
                    "dataset_id": yaml_ds.get("dataset_id"),
                    "filters": {},
                    **read_dataset_params(yaml_ds),
                }
                # If dataset_id is missing in YAML, try to resolve from folder_path
                if not ds_config["dataset_id"] and yaml_ds.get("folder_path"):
                    folder_path = yaml_ds.get("folder_path")
                    dataset_by_path = datasets_db.query(Dataset).filter(Dataset.path == folder_path).first()
                    if dataset_by_path:
                        ds_config["dataset_id"] = dataset_by_path.id
                        print(f"[TrainRunner] Resolved dataset_id={dataset_by_path.id} from folder_path={folder_path}")
                    else:
                        print(f"[TrainRunner] WARNING: Could not resolve dataset from folder_path={folder_path}")
                        continue
                if ds_config["dataset_id"]:
                    dataset_configs.append(ds_config)
            print(f"[TrainRunner] Loaded {len(dataset_configs)} dataset(s) from YAML")

        # Fallback to database if YAML has no datasets
        if not dataset_configs:
            dataset_configs = run.dataset_configs or []
            if dataset_configs:
                print(f"[TrainRunner] Loaded {len(dataset_configs)} dataset(s) from database (fallback)")

        # Fallback to legacy single dataset
        if not dataset_configs and run.dataset_id:
            dataset_configs = [{"dataset_id": run.dataset_id, "caption_types": [], "filters": {}}]
            print(f"[TrainRunner] Using legacy single dataset_id={run.dataset_id}")

        if not dataset_configs:
            print("[TrainRunner] ERROR: No datasets configured")
            sys.exit(1)

        # Before the scan and before any model load: the aligned CFG null
        # cannot share a run with whole-caption dropout.
        _preflight_cfg_null_caption_conflict(
            train_config, run.base_model_path, dataset_configs, datasets_db)
        _preflight_minimax_h3_caption_contract(
            run.base_model_path, dataset_configs, datasets_db)
        _preflight_minimax_h3_reference_dataset_contract(
            run.base_model_path, dataset_configs, datasets_db)

        resume_from_checkpoint = train_config.get('resume_from_checkpoint')

        # Resolve first so a resumed epoch is not scanned twice during startup.
        start_epoch = detect_start_epoch_from_checkpoint(run.output_dir, resume_from_checkpoint)
        if start_epoch > 0:
            print(f"[TrainRunner] Resume training detected: loading dataset for epoch {start_epoch}")
        else:
            print(f"[TrainRunner] New training: loading dataset for epoch 0")

        # Pixels-only training methods: no caption is ever read, so the caption
        # join + per-item caption processing (minutes on multi-million-item
        # datasets) is pure waste. Resolved from the SAME process config block
        # the network_type dispatch below uses, so the two can't disagree.
        # `vae_decoder` is the only such method: the four diffusion methods
        # (lora / relora / full_finetune / controlnet) and the tagger are all
        # text-conditioned and keep the full caption pipeline.
        skip_captions = str(
            (process_config_for_datasets.get('network') or {}).get('type', 'lora')
        ).lower() == 'vae_decoder'
        if skip_captions:
            print("[TrainRunner] VAE fine-tune: loading image paths only "
                  "(captions are not read by this training method)")
            # Reclaim any caption-bearing pickles this run wrote before it
            # switched to the pixels-only cache slot; they are unreadable from
            # here on and can be tens of GB.
            _prune_captioned_dataset_caches(Path(run.output_dir))

        print(f"[TrainRunner] Loading {len(dataset_configs)} dataset(s)...")

        all_dataset_items = []
        dataset_unique_ids = []  # Collect unique IDs for cache management
        for i, ds_config in enumerate(dataset_configs):
            # Check for a user stop request before starting each dataset's
            # (potentially many-minutes-long) scan/load, so a stop between
            # datasets in a multi-dataset run doesn't wait for the next one.
            _check_init_stop(run.output_dir)

            dataset_id = ds_config["dataset_id"]
            dataset = datasets_db.query(Dataset).filter(Dataset.id == dataset_id).first()
            if not dataset:
                print(f"[TrainRunner] ERROR: Dataset {dataset_id} not found")
                sys.exit(1)

            print(f"[TrainRunner] Dataset {i+1}: {dataset.name} ({dataset.path})")
            dataset_unique_ids.append(dataset.unique_id)

            # Get dataset items with caching support
            # On resume: loads from cache (fast), on first run: fetches from DB and caches
            from core.training.dataset_params import read_dataset_params
            ds_params = read_dataset_params(ds_config)
            caption_types = ds_params["caption_types"]
            ve_reconstruction_mode = ds_params["ve_reconstruction_mode"]
            task_views = ds_params["task_views"]
            from core.training.sensenova_tasks import required_caption_types
            task_caption_types = required_caption_types(task_views)
            from core.training.concept_matching import auxiliary_caption_types
            task_caption_types = list(dict.fromkeys([*task_caption_types, *auxiliary_caption_types(train_config.get("concept_batch_order"))]))
            output_dir = Path(run.output_dir)
            is_resume = start_epoch > 0
            dataset_items = get_dataset_items_cached(
                db=datasets_db,
                dataset_id=dataset_id,
                output_dir=output_dir,
                epoch_num=start_epoch,
                run_id=run_id,
                caption_types=caption_types,
                auxiliary_caption_types=task_caption_types,
                use_cache=True,
                force_reload=not is_resume,  # Force reload on new training to ensure fresh data
                skip_captions=skip_captions,
            )
            print(f"[TrainRunner]   Items: {len(dataset_items)}")
            _validate_minimax_h3_captions(
                run.base_model_path, dataset_items, dataset_label=dataset.name or dataset.path)
            _validate_minimax_h3_reference_items(
                run.base_model_path, dataset_items, dataset_label=dataset.name or dataset.path)

            # Add dataset_unique_id to each item for cache management
            for item in dataset_items:
                item["dataset_unique_id"] = dataset.unique_id
                if ve_reconstruction_mode:
                    item["_ve_reconstruction_mode"] = True
                if task_views:
                    item["_sensenova_task_views"] = task_views

            all_dataset_items.extend(dataset_items)

        print(f"[TrainRunner] Total dataset items: {len(all_dataset_items)}")

        if len(all_dataset_items) == 0:
            print("[TrainRunner] ERROR: All datasets are empty")
            sys.exit(1)

        dataset_items = all_dataset_items

        # Extract remaining config sections (process_config and train_config already extracted above)
        network_config = process_config.get('network', {})
        model_config = process_config.get('model', {})

        class TrainRunnerDataset:
            """
            Dataset wrapper for train_runner.py to use new BaseTrainer.train() interface.

            This wrapper converts the old dataset_items format (list of dicts) to
            the new Dataset object format expected by BaseTrainer.train().
            """
            def __init__(self, unique_id: str, items: List[Dict], dataset_config: Dict, output_dir: Path, initial_epoch: int = 0, dataset_root: Path = None, dataset_name: str = None):
                self.unique_id = unique_id
                self.dataset_name = dataset_name
                self.items = items
                self.dataset_config = dataset_config
                self.dataset_root = dataset_root
                self.output_dir = output_dir  # For dataset cache storage
                self.cache_dir = Path(f"./latent_cache/{unique_id}")
                # Track which epoch the initial items were loaded for (to avoid redundant reload)
                self._initial_load_epoch = initial_epoch
                self._has_been_reloaded = False

                # Extract caption configuration from first item (all items share same config)
                if items:
                    self.caption_config = {
                        "normalize_tags": items[0].get("normalize_tags", True),
                        "shuffle_tokens": items[0].get("shuffle_tokens", True),
                        "category_order": items[0].get("category_order", []),
                    }
                else:
                    self.caption_config = {
                        "normalize_tags": True,
                        "shuffle_tokens": True,
                        "category_order": [],
                    }

            def reload_for_epoch(self, epoch_num: int, run_id: int) -> List[Dict] | None:
                """
                Reload dataset items with caption processing for the current epoch.

                This method is called by the trainer at the start of each epoch to
                get freshly processed captions (with shuffling, etc.).

                Returns:
                    List of items if reload was performed, None if skipped (same epoch as initial load)
                """
                # Skip reload if this is the same epoch as initial load and hasn't been reloaded yet
                # This avoids redundant dataset scanning at training start
                if not self._has_been_reloaded and epoch_num == self._initial_load_epoch:
                    self._has_been_reloaded = True  # Mark as "processed" so next epoch will reload
                    return None  # Signal to caller that reload was skipped (use existing items)

                self._has_been_reloaded = True
                from core.training.dataset_params import read_dataset_params
                dataset_id = self.dataset_config["dataset_id"]
                ds_params = read_dataset_params(self.dataset_config)
                caption_types = ds_params["caption_types"]
                task_views = ds_params["task_views"]
                from core.training.sensenova_tasks import required_caption_types

                auxiliary_types = required_caption_types(task_views)
                from core.training.concept_matching import auxiliary_caption_types
                auxiliary_types = list(dict.fromkeys([*auxiliary_types, *auxiliary_caption_types(train_config.get("concept_batch_order"))]))

                items = get_dataset_items_cached(
                    db=datasets_db,
                    dataset_id=dataset_id,
                    output_dir=self.output_dir,
                    epoch_num=epoch_num,
                    run_id=run_id,
                    caption_types=caption_types,
                    auxiliary_caption_types=auxiliary_types,
                    use_cache=True,
                    force_reload=False,  # Use cache for epoch reloads
                    skip_captions=skip_captions,
                )
                _validate_minimax_h3_captions(
                    run.base_model_path, items, dataset_label=self.unique_id)
                _validate_minimax_h3_reference_items(
                    run.base_model_path, items, dataset_label=self.unique_id)

                # Add dataset_unique_id for cache management
                for item in items:
                    item["dataset_unique_id"] = self.unique_id
                    if task_views:
                        item["_sensenova_task_views"] = task_views

                return items

        print(f"[TrainRunner] Preparing {len(dataset_configs)} dataset(s) for training...")

        from collections import defaultdict
        items_by_dataset = defaultdict(lambda: {"items": [], "config": None})

        for item in dataset_items:
            unique_id = item.get("dataset_unique_id", "default")
            items_by_dataset[unique_id]["items"].append(item)

        # Match dataset configs to items
        for ds_config in dataset_configs:
            dataset_id = ds_config["dataset_id"]
            dataset = datasets_db.query(Dataset).filter(Dataset.id == dataset_id).first()
            if dataset and dataset.unique_id in items_by_dataset:
                items_by_dataset[dataset.unique_id]["config"] = ds_config
                items_by_dataset[dataset.unique_id]["root"] = Path(dataset.path)
                items_by_dataset[dataset.unique_id]["name"] = dataset.name

        # Create Dataset wrapper objects with initial_epoch for skip-reload optimization
        training_output_dir = Path(run.output_dir)
        training_datasets = [
            TrainRunnerDataset(unique_id, data["items"], data["config"], output_dir=training_output_dir,
                               initial_epoch=start_epoch, dataset_root=data["root"], dataset_name=data["name"])
            for unique_id, data in items_by_dataset.items()
            if data["config"] is not None
        ]

        from core.training import concept_supplement
        _supplement_cfg = None if skip_captions else concept_supplement.settings(train_config)
        if _supplement_cfg is not None:
            # Entries consumed before the saved epoch began are trained; only the refresh pool and later ones load.
            _supplement_raw = concept_supplement.training_raw_items(
                training_output_dir, _supplement_cfg, train_config, check_stop=lambda: _check_init_stop(run.output_dir),
                start=int(concept_supplement.read_stream(training_output_dir).get("epoch_start", 0)),
                retired=set(concept_supplement.load_retired(training_output_dir)))

            class SupplementDataset(TrainRunnerDataset):
                """Journal entries as one dataset; captions reprocessed per epoch like a cached dataset."""

                def __init__(self, raw_items, caption_config):
                    self._raw_items = raw_items
                    self._caption_config = caption_config
                    super().__init__(concept_supplement.DATASET_ID, self._process(start_epoch),
                                     {"dataset_id": None}, output_dir=training_output_dir,
                                     initial_epoch=start_epoch, dataset_name="Concept supplement")

                def _process(self, epoch_num):
                    items = _process_cached_items(self._raw_items, epoch_num, self._caption_config)
                    if len(items) != len(self._raw_items):
                        raise ValueError("Concept supplement caption processing changed the item count")
                    for raw, item in zip(self._raw_items, items):
                        item["dataset_unique_id"] = concept_supplement.DATASET_ID
                        # Refresh-pool marks and the journal position survive the caption pass, which rebuilds each item.
                        item.update({key: value for key, value in raw.items()
                                     if key.startswith("_concept_refresh") or key == "_concept_supplement_seq"})
                    return items

                def reload_for_epoch(self, epoch_num, run_id):
                    if not self._has_been_reloaded and epoch_num == self._initial_load_epoch:
                        self._has_been_reloaded = True
                        return None
                    self._has_been_reloaded = True
                    return self._process(epoch_num)

                def load_new_entries(self, epoch_num):
                    """Items of journal entries added since this dataset was built, processed for ``epoch_num``."""
                    start = max((raw["_concept_supplement_seq"] for raw in self._raw_items), default=-1) + 1
                    new_raw = concept_supplement.training_raw_items(
                        training_output_dir, _supplement_cfg, train_config, start=start)
                    if not new_raw:
                        return []
                    previous = self._raw_items
                    self._raw_items = new_raw
                    try:
                        items = self._process(epoch_num)
                    finally:
                        self._raw_items = previous + new_raw
                    self.items.extend(items)
                    return items

            if _supplement_raw:
                training_datasets.append(SupplementDataset(_supplement_raw, concept_supplement.caption_config(_supplement_cfg)))
            print(f"[TrainRunner] Concept supplement: {len(_supplement_raw)} journal item(s) registered")
            if _supplement_cfg["build_during_training"]:
                import threading

                def _build_supplement():
                    session_gen = get_datasets_db()
                    session = next(session_gen)
                    try:
                        counts, keys = concept_supplement.dataset_concept_counts(
                            session, [c["dataset_id"] for c in dataset_configs], _supplement_cfg["category"])
                        session.close()
                        concept_supplement.build(training_output_dir, _supplement_cfg, counts, keys,
                                                 owner=f"training:{os.getpid()}")
                    except Exception as exc:  # noqa: BLE001 - the build must never stop training
                        print(f"[ConceptSupplement] Builder stopped: {exc}")
                    finally:
                        session.close()

                threading.Thread(target=_build_supplement, name="concept-supplement", daemon=True).start()

        print(f"[TrainRunner] Created {len(training_datasets)} dataset wrapper(s) (initial_epoch={start_epoch})")
        for ds in training_datasets:
            print(f"  Dataset {ds.unique_id}: {len(ds.items)} items")
        if not skip_captions:
            _prepare_implied_tag_dropout(training_datasets, train_config, training_output_dir, start_epoch)


        if network_type == 'lora':
            print("[TrainRunner] Training method: LoRA")
            from core.training.lora_trainer import LoRATrainer

            # Get dtype settings from unified dtype section
            dtype_config = process_config.get('dtype', {})
            weight_dtype = dtype_config.get('weight', 'fp16')
            training_dtype = dtype_config.get('training', 'fp16')
            output_dtype = dtype_config.get('save', 'fp32')
            vae_dtype = dtype_config.get('vae', 'fp16')

            # Z-Image requires BFloat16 for numerical stability (trained with bf16)
            if 'z-image' in run.base_model_path.lower() or 'zimage' in run.base_model_path.lower():
                print("[TrainRunner] Z-Image model detected: forcing training_dtype=bf16 for numerical stability")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Anima (Cosmos-Predict2 DiT) is also trained in bf16 — force it
            # whenever the model path or arch metadata says so.
            if 'anima' in run.base_model_path.lower():
                print("[TrainRunner] Anima model detected: forcing training_dtype=bf16 for numerical stability")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Ideogram 4 (flow-matching DiT, fp8 base) is trained in bf16.
            if 'ideogram4' in run.base_model_path.lower() or 'ideogram-4' in run.base_model_path.lower():
                print("[TrainRunner] Ideogram 4 model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # MiniT2I (pixel-space MM-JiT, flow matching, x0 prediction) is trained in bf16.
            if 'minit2i' in run.base_model_path.lower():
                print("[TrainRunner] MiniT2I model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Krea 2 (single-stream flow-matching MMDiT) is trained in bf16.
            if _is_krea2_base_model(run.base_model_path):
                print("[TrainRunner] Krea 2 model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Lens / LTX-2.3 / ACE-Step (bf16-native DiT / audio) are trained in bf16 too
            # -- backend enforcement so API-created runs (not just the frontend preset)
            # get bf16, avoiding the fp16 Full-FT rejection.
            if _is_bf16_native_base_model(run.base_model_path):
                print("[TrainRunner] bf16-native model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'

            mixed_precision = train_config.get('mixed_precision', True)
            debug_vram = train_config.get('debug_vram', False)  # Debug VRAM profiling (default: False)
            use_flash_attention = train_config.get('use_flash_attention', False)  # Flash Attention (default: False)
            # Attention backend string selector (native|flash); back-compat maps the
            # legacy boolean to flash when the string key is absent.
            attention_backend = train_config.get('attention_backend') or ('flash' if use_flash_attention else 'native')
            # Attention implementation registry (conduit|diffusers). None when the
            # saved config lacks the key -> base_trainer applies resume backward-compat
            # (fresh -> conduit, resume w/o key -> diffusers) and persists the choice.
            attention_impl = train_config.get('attention_impl')
            min_snr_gamma = train_config.get('min_snr_gamma', 5.0)  # Min-SNR gamma weighting (default: 5.0)
            reconstruction_loss_weight = train_config.get('reconstruction_loss_weight', 0.0)  # Dual loss weight (default: 0.0, pred loss only)

            unet_lr = train_config.get('unet_lr')
            text_encoder_lr = train_config.get('text_encoder_lr')
            text_encoder_1_lr = train_config.get('text_encoder_1_lr')
            text_encoder_2_lr = train_config.get('text_encoder_2_lr')

            optimizer_cautious = train_config.get('optimizer_cautious', False)
            optimizer_beta1 = train_config.get('optimizer_beta1')
            optimizer_beta2 = train_config.get('optimizer_beta2')
            optimizer_epsilon = train_config.get('optimizer_epsilon')
            optimizer_weight_decay = train_config.get('optimizer_weight_decay')

            # Schedule-Free optimizer options (RingBuffer optimizers only)
            optimizer_schedule_free = train_config.get('optimizer_schedule_free', False)
            optimizer_warmup_steps = train_config.get('optimizer_warmup_steps', 0)
            optimizer_schedule_free_r = train_config.get('optimizer_schedule_free_r', 0.0)
            optimizer_schedule_free_weight_lr_power = train_config.get('optimizer_schedule_free_weight_lr_power', 2.0)
            optimizer_use_radam = train_config.get('optimizer_use_radam', False)
            # Stochastic rounding for BF16 parameter updates; on unless explicitly off.
            optimizer_stochastic_rounding = train_config.get('optimizer_stochastic_rounding')

            # Prompt chunking settings (SD/SDXL only, for long prompts >75 tokens)
            prompt_chunking_mode = train_config.get('prompt_chunking_mode', 'a1111')
            max_prompt_chunks = train_config.get('max_prompt_chunks', 0)

            # Training scope control. `train_unet` reaches the trainer here for
            # the same reason it does on the full-FT path: without it the
            # constructor default (True) always won and the UI checkbox was
            # inert. LoRATrainer._apply_lora gates injection on it for every
            # architecture, so a text-encoder-only LoRA is what False means.
            train_unet = train_config.get('train_unet', True)
            train_text_encoder = train_config.get('train_text_encoder', False)

            trainer = LoRATrainer(
                model_path=run.base_model_path,
                output_dir=run.output_dir,
                run_name=run.run_name,  # Pass run_name for checkpoint filename generation
                run_id=run_id,  # Pass run_id for DB metrics logging
                lora_rank=network_config.get('linear', 16),
                lora_alpha=network_config.get('linear_alpha', 16),
                lora_dtype=network_config.get('lora_dtype', 'fp32'),
                adapter_algorithm=network_config.get('adapter_algorithm') or 'lora',
                weight_decompose=bool(network_config.get('weight_decompose', False)),
                adapter_config=network_config.get('adapter_config') or {},
                learning_rate=train_config.get('lr', 1e-4),
                weight_dtype=weight_dtype,
                training_dtype=training_dtype,
                output_dtype=output_dtype,
                vae_dtype=vae_dtype,
                mixed_precision=mixed_precision,
                debug_vram=debug_vram,
                use_flash_attention=use_flash_attention,
                attention_backend=attention_backend,
                attention_impl=attention_impl,
                min_snr_gamma=min_snr_gamma,
                reconstruction_loss_weight=reconstruction_loss_weight,
                blocks_to_swap=train_config.get('blocks_to_swap', TRAINING_DEFAULTS['blocks_to_swap']),
                use_pinned_memory=train_config.get('use_pinned_memory', TRAINING_DEFAULTS['use_pinned_memory']),
                num_optimizer_groups=train_config.get('num_optimizer_groups', TRAINING_DEFAULTS['num_optimizer_groups']),
                # Component-specific learning rates
                unet_lr=unet_lr,
                text_encoder_lr=text_encoder_lr,
                text_encoder_1_lr=text_encoder_1_lr,
                text_encoder_2_lr=text_encoder_2_lr,
                # Optimizer options and hyperparameters
                optimizer_cautious=optimizer_cautious,
                optimizer_beta1=optimizer_beta1,
                optimizer_beta2=optimizer_beta2,
                optimizer_epsilon=optimizer_epsilon,
                optimizer_weight_decay=optimizer_weight_decay,
                # Schedule-Free optimizer options
                optimizer_schedule_free=optimizer_schedule_free,
                optimizer_warmup_steps=optimizer_warmup_steps,
                optimizer_schedule_free_r=optimizer_schedule_free_r,
                optimizer_schedule_free_weight_lr_power=optimizer_schedule_free_weight_lr_power,
                optimizer_use_radam=optimizer_use_radam,
                optimizer_stochastic_rounding=optimizer_stochastic_rounding,
                # Prompt chunking settings (SD/SDXL only, for long prompts >75 tokens)
                prompt_chunking_mode=prompt_chunking_mode,
                max_prompt_chunks=max_prompt_chunks,
                # Training scope control
                train_unet=train_unet,
                train_text_encoder=train_text_encoder,
                train_image_encoder=train_config.get('train_image_encoder',TRAINING_DEFAULTS['train_image_encoder']),
                image_encoder_lr=train_config.get('image_encoder_lr',TRAINING_DEFAULTS['image_encoder_lr']),
                # Full YAML train_config — must reach BaseTrainer.__init__
                # BEFORE _load_*_components runs, so arch-specific setup
                # (Anima FP8 base / checkpointing / LoRA scope / LR factors)
                # can read its own keys via self.config.get(...).
                train_config=train_config,
            )

            # Note: setup_optimizer() is now called inside train() method
            # This avoids double initialization and provides clearer separation of concerns

            optimizer_type = train_config.get('optimizer', 'adamw8bit')
            lr_scheduler_type = train_config.get('lr_scheduler', 'constant')

            from core.model_loader import ModelLoader

            model_type = ModelLoader.detect_model_type(run.base_model_path)
            if model_type == "yue2":
                trainer.noise_process = "token_causal"
                trainer.prediction_target = "cross_entropy"
                print("[TrainRunner] YuE2 objective: token_causal + cross_entropy")
            else:
                model_pred_config = ModelLoader.detect_prediction_config(
                    run.base_model_path, model_type
                )

                print(f"[TrainRunner] Model prediction configuration detected:")
                print(f"  Noise Process: {model_pred_config['noise_process']}")
                print(f"  Prediction Target: {model_pred_config['prediction_target']}")
                print(f"  Detection Source: {model_pred_config['source']}")

                training_noise_process = train_config.get('noise_process', 'auto')
                training_prediction_target = train_config.get('prediction_target', 'auto')
                strict_validation = train_config.get('strict_validation', False)

                # Auto-detect: use model's configuration
                if training_noise_process == 'auto':
                    training_noise_process = model_pred_config['noise_process']
                    print(f"[TrainRunner] noise_process='auto' → using model's config: {training_noise_process}")

                if training_prediction_target == 'auto':
                    training_prediction_target = model_pred_config['prediction_target']
                    print(f"[TrainRunner] prediction_target='auto' → using model's config: {training_prediction_target}")

                # Validate compatibility
                mismatch_warnings = []
                if training_noise_process != model_pred_config['noise_process']:
                    mismatch_warnings.append(
                        f"noise_process mismatch: model={model_pred_config['noise_process']}, training={training_noise_process}"
                    )
                if training_prediction_target != model_pred_config['prediction_target']:
                    mismatch_warnings.append(
                        f"prediction_target mismatch: model={model_pred_config['prediction_target']}, training={training_prediction_target}"
                    )

                if mismatch_warnings:
                    print(f"\n{'='*60}")
                    print(f"[TrainRunner] WARNING: PREDICTION CONFIG MISMATCH DETECTED")
                    print(f"{'='*60}")
                    for warning in mismatch_warnings:
                        print(f"  - {warning}")
                    print(f"\nThis may cause training instability or poor convergence.")
                    print(f"Model was trained with: {model_pred_config['noise_process']} + {model_pred_config['prediction_target']}")
                    print(f"You are training with: {training_noise_process} + {training_prediction_target}")

                    if strict_validation:
                        print(f"\nERROR: strict_validation=True: Aborting training due to mismatch.")
                        print(f"{'='*60}\n")
                        sys.exit(1)
                    else:
                        print(f"\nWARNING: strict_validation=False: Continuing with warning.")
                        print(f"Set strict_validation=true in training config to abort on mismatch.")
                        print(f"{'='*60}\n")
                else:
                    print(f"[TrainRunner] OK Prediction configuration validated successfully")

                trainer.noise_process = training_noise_process
                trainer.prediction_target = training_prediction_target
                _validate_latent_io(trainer, train_config)

            if getattr(trainer,"is_moss_image",False):
                from core.models.moss_image.regularization import configure as configure_regularization
                configure_regularization(trainer,train_config)
            else:
                from core.training.losses.regularization import setup_regularization_losses
                setup_regularization_losses(trainer, train_config)

            # Determine epochs or steps
            num_epochs = train_config.get('epochs', None)
            total_steps_config = train_config.get('steps', None)

            if num_epochs:
                print(f"[TrainRunner] Training for {num_epochs} epochs")
            elif total_steps_config:
                # Pass total_steps_config to trainer; it will calculate epochs based on actual batch count
                # (batch count depends on bucketing, which is only known after dataset processing)
                num_epochs = None  # Will be calculated by trainer
                print(f"[TrainRunner] Training for {total_steps_config} steps (epochs will be calculated by trainer)")
            else:
                num_epochs = 1

            progress_callback = make_training_progress_callback(
                progress_reporter, trainer)

            # Total steps callback (called once when actual total_steps is determined)
            def update_total_steps_callback(total_steps: int):
                print(f"[TrainRunner] Updating total_steps in DB: {total_steps}")
                run.total_steps = total_steps
                training_db.commit()

            run.status = "running"
            training_db.commit()
            print("[TrainRunner] Status updated to 'running'")

            sample_config = _resolve_training_sample_config(process_config, model_type)
            sample_prompts = sample_config["prompts"]

            # Debug: Log sample generation settings
            print(f"[TrainRunner] Sample generation settings:")
            print(f"  sample_every: {sample_config['sample_every']}")
            print(f"  sample_prompts: {len(sample_prompts) if sample_prompts else 0} prompts")
            if sample_prompts:
                for i, prompt in enumerate(sample_prompts):
                    print(f"    Prompt {i}: positive={prompt.get('positive', '')[:50]}..., negative={prompt.get('negative', '')[:50]}...")
            print(f"  sample_config: {sample_config}")

            debug_latents = train_config.get('debug_latents', TRAINING_DEFAULTS['debug_latents'])
            debug_latents_every = train_config.get('debug_latents_every', TRAINING_DEFAULTS['debug_latents_every'])
            convergence_diagnostics_enable = train_config.get('convergence_diagnostics_enable', TRAINING_DEFAULTS['convergence_diagnostics_enable'])
            convergence_diagnostics_interval = train_config.get('convergence_diagnostics_interval', TRAINING_DEFAULTS['convergence_diagnostics_interval'])
            crop_decode_loss_enable = train_config.get('crop_decode_loss_enable', False)
            crop_decode_loss_weight = train_config.get('crop_decode_loss_weight', 0.0)
            crop_decode_loss_margin_cells = train_config.get('crop_decode_loss_margin_cells', 16)
            crop_decode_loss_out_cells = train_config.get('crop_decode_loss_out_cells', 32)
            crop_decode_loss_metric = train_config.get('crop_decode_loss_metric', 'lpips')
            crop_decode_loss_snr_range = train_config.get('crop_decode_loss_snr_range', '')


            enable_bucketing = train_config.get('enable_bucketing', False)
            base_resolutions = train_config.get('base_resolutions', [1024])
            bucket_strategy = train_config.get('bucket_strategy', 'resize')
            multi_resolution_mode = train_config.get('multi_resolution_mode', 'max')

            _warn_removed_cache_keys(process_config)

            save_every_unit = process_config['save'].get('save_every_unit', 'steps')
            save_every = process_config['save'].get('save_every', 100)
            max_step_saves_to_keep = process_config['save'].get('max_step_saves_to_keep', 3)
            max_optimizer_saves_to_keep = process_config['save'].get(
                'max_optimizer_saves_to_keep', DEFAULT_MAX_OPTIMIZER_SAVES_TO_KEEP)

            save_every_n_steps = _resolve_save_every_n_steps(
                save_every_unit, save_every, len(dataset_items), train_config.get('batch_size', 1))
            if save_every_unit == 'epochs':
                print(f"[TrainRunner] Checkpoint cadence: every {save_every} completed epochs (initial estimate: {save_every_n_steps} steps)")

            print(f"[TrainRunner] Max step saves to keep: {max_step_saves_to_keep} "
                  f"(optimizer states: {max_optimizer_saves_to_keep})")

            sample_guidance_scale = sample_config["guidance_scale"]
            sample_steps = sample_config["sample_steps"]
            sample_width = sample_config["width"]
            sample_height = sample_config["height"]
            sample_seed = sample_config["seed"]
            sample_sampler = sample_config["sampler"]
            sample_schedule_type = sample_config["schedule_type"]
            anima_sample_timestep_shift = sample_config["anima_timestep_shift"]
            sensenova_sample_timestep_shift = sample_config["sensenova_timestep_shift"]
            sensenova_sample_img_cfg_scale = sample_config["sensenova_img_cfg_scale"]
            sensenova_sample_cfg_norm = sample_config["sensenova_cfg_norm"]
            print(f"[TrainRunner] Sample generation config: width={sample_width}, height={sample_height}, guidance_scale={sample_guidance_scale}, sample_steps={sample_steps}, sampler={sample_sampler}, schedule_type={sample_schedule_type}, seed={sample_seed}")

            # Get resume from checkpoint setting
            resume_from_checkpoint = train_config.get('resume_from_checkpoint')
            if resume_from_checkpoint:
                print(f"[TrainRunner] Resume from checkpoint: {resume_from_checkpoint}")

            text_encoding_mode = train_config.get('text_encoding_mode', 'swap_onthefly')
            text_encoding_swap_interval = train_config.get('text_encoding_swap_interval', 256)
            text_encoding_prefetch_depth = train_config.get('text_encoding_prefetch_depth', 4)

            latent_encoding_mode = train_config.get('latent_encoding_mode', 'swap_onthefly')
            latent_encoding_swap_interval = train_config.get('latent_encoding_swap_interval', TRAINING_DEFAULTS['latent_encoding_swap_interval'])

            # Get Multi Noise-Timestep (MNT) settings
            multi_noise_timesteps = train_config.get('multi_noise_timesteps', 1)
            multi_noise_mode = train_config.get('multi_noise_mode', 'independent')
            trajectory_blend_alpha = train_config.get('trajectory_blend_alpha', 0.7)
            timestep_sampling_config = train_config.get('timestep_sampling', None)

            use_reference_images = train_config.get('use_reference_images', False)
            vision_encoder_path = train_config.get('vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path'])
            train_vision_encoder = train_config.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder'])
            vision_encoder_lr = train_config.get('vision_encoder_lr', TRAINING_DEFAULTS['vision_encoder_lr'])
            gradient_routing_ve = train_config.get('gradient_routing_ve', TRAINING_DEFAULTS['gradient_routing_ve'])
            param_tracking = train_config.get('param_tracking', TRAINING_DEFAULTS['param_tracking'])
            param_tracking_interval = train_config.get('param_tracking_interval', TRAINING_DEFAULTS['param_tracking_interval'])
            # Get priority training settings (inline dict or legacy file path)
            priority_training = train_config.get('priority_training', None)
            concept_batch_order = train_config.get('concept_batch_order', None)
            # Legacy support: if it's a string path, load from file
            if isinstance(priority_training, str):
                from core.training.priority_training import PriorityTrainingConfig
                priority_training = {"_legacy_path": priority_training}

            from core.training.checkpoint_upload import configure as configure_upload
            configure_upload(trainer, process_config.get("save", {}))
            trainer.train(
                datasets=training_datasets,
                num_epochs=num_epochs if num_epochs else 1,
                total_steps=total_steps_config,  # Pass total_steps from YAML
                batch_size=train_config.get('batch_size', 1),
                save_every_n_steps=save_every_n_steps,
                save_every_n_epochs=save_every if save_every_unit == "epochs" else 0,
                sample_every_n_steps=sample_config["sample_every"],
                sample_image_format=sample_config["image_format"],
                sample_prompts=sample_prompts,
                sample_guidance_scale=sample_guidance_scale,
                sample_steps=sample_steps,
                sample_width=sample_width,
                sample_height=sample_height,
                sample_seed=sample_seed,
                sample_sampler=sample_sampler,
                sample_schedule_type=sample_schedule_type,
                sample_cfg_schedule_type=sample_config["cfg_schedule_type"],
                sample_cfg_schedule_min=sample_config["cfg_schedule_min"],
                sample_cfg_schedule_max=sample_config["cfg_schedule_max"],
                sample_cfg_schedule_power=sample_config["cfg_schedule_power"],
                sample_cfg_rescale_snr_alpha=sample_config["cfg_rescale_snr_alpha"],
                sample_cfg_initial_update_enabled=sample_config["cfg_initial_update_enabled"],
                sample_cfg_initial_update_max_rms=sample_config["cfg_initial_update_max_rms"],
                sample_cfg_initial_update_sigma_min=sample_config["cfg_initial_update_sigma_min"],
                sample_cfg_guidance_interval_enabled=sample_config["cfg_guidance_interval_enabled"],
                sample_cfg_guidance_interval_sigma_max=sample_config["cfg_guidance_interval_sigma_max"],
                sample_dynamic_threshold_percentile=sample_config["dynamic_threshold_percentile"],
                sample_dynamic_threshold_mimic_scale=sample_config["dynamic_threshold_mimic_scale"],
                sample_nag_enable=sample_config["nag_enable"],
                sample_nag_scale=sample_config["nag_scale"],
                sample_nag_tau=sample_config["nag_tau"],
                sample_nag_alpha=sample_config["nag_alpha"],
                sample_nag_sigma_end=sample_config["nag_sigma_end"],
                sample_nag_negative_prompt=sample_config["nag_negative_prompt"],
                anima_sample_timestep_shift=anima_sample_timestep_shift,
                sensenova_sample_timestep_shift=sensenova_sample_timestep_shift,
                sensenova_sample_img_cfg_scale=sensenova_sample_img_cfg_scale,
                sensenova_sample_cfg_norm=sensenova_sample_cfg_norm,
                optimizer_type=optimizer_type,
                lr_scheduler_type=lr_scheduler_type,
                enable_bucketing=enable_bucketing,
                base_resolutions=base_resolutions,
                **_training_geometry_kwargs(trainer,train_config),
                gradient_accumulation_steps=train_config.get('gradient_accumulation_steps', 1),
                max_grad_norm=train_config.get('max_grad_norm', 1.0),
                debug_latents=debug_latents,
                debug_latents_every=debug_latents_every,
                convergence_diagnostics_enable=convergence_diagnostics_enable,
                convergence_diagnostics_interval=convergence_diagnostics_interval,
                crop_decode_loss_enable=crop_decode_loss_enable,
                crop_decode_loss_weight=crop_decode_loss_weight,
                crop_decode_loss_margin_cells=crop_decode_loss_margin_cells,
                crop_decode_loss_out_cells=crop_decode_loss_out_cells,
                crop_decode_loss_metric=crop_decode_loss_metric,
                crop_decode_loss_snr_range=crop_decode_loss_snr_range,
                progress_callback=progress_callback,
                update_total_steps_callback=update_total_steps_callback,
                run_id=run_id,
                resume_from_checkpoint=resume_from_checkpoint,
                max_step_saves_to_keep=max_step_saves_to_keep,
                max_optimizer_saves_to_keep=max_optimizer_saves_to_keep,
                text_encoding_mode=text_encoding_mode,
                text_encoding_swap_interval=text_encoding_swap_interval,
                text_encoding_prefetch_depth=text_encoding_prefetch_depth,
                latent_encoding_mode=latent_encoding_mode,
                latent_encoding_swap_interval=latent_encoding_swap_interval,
                multi_noise_timesteps=multi_noise_timesteps,
                multi_noise_mode=multi_noise_mode,
                trajectory_blend_alpha=trajectory_blend_alpha,
                timestep_sampling_config=timestep_sampling_config,
                use_reference_images=use_reference_images,
                vision_encoder_path=vision_encoder_path,
                train_vision_encoder=train_vision_encoder,
                vision_encoder_lr=vision_encoder_lr,
                gradient_routing_ve=gradient_routing_ve,
                param_tracking=param_tracking,
                param_tracking_interval=param_tracking_interval,
                **_training_order_kwargs(trainer,train_config),
                resume_dataset_change_policy=train_config.get("resume_dataset_change_policy", TRAINING_DEFAULTS["resume_dataset_change_policy"]),
            )

            print("[TrainRunner] Training completed successfully!")

            run.status = "completed"
            run.completed_at = datetime.utcnow()
            training_db.commit()

        elif network_type == 'relora':
            print("[TrainRunner] Training method: ReLoRA (Reinitialized Low-Rank Adaptation)")
            from core.training.relora_trainer import ReLoRATrainer

            # Get dtype settings from unified dtype section
            dtype_config = process_config.get('dtype', {})
            weight_dtype = dtype_config.get('weight', 'fp16')
            training_dtype = dtype_config.get('training', 'fp16')
            output_dtype = dtype_config.get('save', 'fp32')
            vae_dtype = dtype_config.get('vae', 'fp16')

            # Z-Image requires BFloat16 for numerical stability (trained with bf16)
            if 'z-image' in run.base_model_path.lower() or 'zimage' in run.base_model_path.lower():
                print("[TrainRunner] Z-Image model detected: forcing training_dtype=bf16 for numerical stability")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Anima (Cosmos-Predict2 DiT) is also trained in bf16 — force it
            # whenever the model path or arch metadata says so.
            if 'anima' in run.base_model_path.lower():
                print("[TrainRunner] Anima model detected: forcing training_dtype=bf16 for numerical stability")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Ideogram 4 (flow-matching DiT, fp8 base) is trained in bf16.
            if 'ideogram4' in run.base_model_path.lower() or 'ideogram-4' in run.base_model_path.lower():
                print("[TrainRunner] Ideogram 4 model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # MiniT2I (pixel-space MM-JiT, flow matching, x0 prediction) is trained in bf16.
            if 'minit2i' in run.base_model_path.lower():
                print("[TrainRunner] MiniT2I model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Krea 2 (single-stream flow-matching MMDiT) is trained in bf16.
            if _is_krea2_base_model(run.base_model_path):
                print("[TrainRunner] Krea 2 model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # Lens / LTX-2.3 / ACE-Step (bf16-native DiT / audio) are trained in bf16 too
            # -- backend enforcement so API-created runs (not just the frontend preset)
            # get bf16, avoiding the fp16 Full-FT rejection.
            if _is_bf16_native_base_model(run.base_model_path):
                print("[TrainRunner] bf16-native model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'

            mixed_precision = train_config.get('mixed_precision', True)
            debug_vram = train_config.get('debug_vram', False)
            use_flash_attention = train_config.get('use_flash_attention', False)
            # Attention backend string selector (native|flash); back-compat maps the
            # legacy boolean to flash when the string key is absent.
            attention_backend = train_config.get('attention_backend') or ('flash' if use_flash_attention else 'native')
            # Attention implementation registry (conduit|diffusers). None when the
            # saved config lacks the key -> base_trainer applies resume backward-compat
            # (fresh -> conduit, resume w/o key -> diffusers) and persists the choice.
            attention_impl = train_config.get('attention_impl')
            min_snr_gamma = train_config.get('min_snr_gamma', 5.0)
            reconstruction_loss_weight = train_config.get('reconstruction_loss_weight', 0.0)

            # Component-specific learning rates
            unet_lr = train_config.get('unet_lr')
            text_encoder_lr = train_config.get('text_encoder_lr')
            text_encoder_1_lr = train_config.get('text_encoder_1_lr')
            text_encoder_2_lr = train_config.get('text_encoder_2_lr')

            # Optimizer options and hyperparameters
            optimizer_cautious = train_config.get('optimizer_cautious', False)
            optimizer_beta1 = train_config.get('optimizer_beta1')
            optimizer_beta2 = train_config.get('optimizer_beta2')
            optimizer_epsilon = train_config.get('optimizer_epsilon')
            optimizer_weight_decay = train_config.get('optimizer_weight_decay')

            # Schedule-Free optimizer options (RingBuffer optimizers only)
            optimizer_schedule_free = train_config.get('optimizer_schedule_free', False)
            optimizer_warmup_steps = train_config.get('optimizer_warmup_steps', 0)
            optimizer_schedule_free_r = train_config.get('optimizer_schedule_free_r', 0.0)
            optimizer_schedule_free_weight_lr_power = train_config.get('optimizer_schedule_free_weight_lr_power', 2.0)
            optimizer_use_radam = train_config.get('optimizer_use_radam', False)
            # Stochastic rounding for BF16 parameter updates; on unless explicitly off.
            optimizer_stochastic_rounding = train_config.get('optimizer_stochastic_rounding')

            # Prompt chunking settings (SD/SDXL only, for long prompts >75 tokens)
            prompt_chunking_mode = train_config.get('prompt_chunking_mode', 'a1111')
            max_prompt_chunks = train_config.get('max_prompt_chunks', 0)

            # Training scope control (ReLoRATrainer subclasses LoRATrainer, so
            # the same flag governs the same injection).
            train_unet = train_config.get('train_unet', True)
            train_text_encoder = train_config.get('train_text_encoder', False)

            # ReLoRA-specific settings
            relora_config = network_config.get('relora', {})
            relora_merge_every = relora_config.get('merge_every', 500)
            relora_merge_unit = relora_config.get('merge_unit', 'steps')
            restart_warmup_steps = relora_config.get('restart_warmup_steps', 100)
            optimizer_reset_strategy = relora_config.get('optimizer_reset_strategy', 'full_reset')
            optimizer_pruning_ratio = relora_config.get('optimizer_pruning_ratio', TRAINING_DEFAULTS['optimizer_pruning_ratio'])

            print(f"[TrainRunner] ReLoRA config: merge_every={relora_merge_every} {relora_merge_unit}, "
                  f"restart_warmup={restart_warmup_steps}, reset_strategy={optimizer_reset_strategy}")

            trainer = ReLoRATrainer(
                # Base model settings
                model_path=run.base_model_path,
                output_dir=run.output_dir,
                run_name=run.run_name,
                run_id=run_id,
                # LoRA settings (inherited)
                lora_rank=network_config.get('linear', 16),
                lora_alpha=network_config.get('linear_alpha', 16),
                lora_dtype=network_config.get('lora_dtype', 'fp32'),
                learning_rate=train_config.get('lr', 1e-4),
                # Dtype settings
                weight_dtype=weight_dtype,
                training_dtype=training_dtype,
                output_dtype=output_dtype,
                vae_dtype=vae_dtype,
                mixed_precision=mixed_precision,
                debug_vram=debug_vram,
                use_flash_attention=use_flash_attention,
                attention_backend=attention_backend,
                attention_impl=attention_impl,
                min_snr_gamma=min_snr_gamma,
                reconstruction_loss_weight=reconstruction_loss_weight,
                # Component-specific learning rates
                unet_lr=unet_lr,
                text_encoder_lr=text_encoder_lr,
                text_encoder_1_lr=text_encoder_1_lr,
                text_encoder_2_lr=text_encoder_2_lr,
                # Optimizer options and hyperparameters
                optimizer_cautious=optimizer_cautious,
                optimizer_beta1=optimizer_beta1,
                optimizer_beta2=optimizer_beta2,
                optimizer_epsilon=optimizer_epsilon,
                optimizer_weight_decay=optimizer_weight_decay,
                # Schedule-Free optimizer options
                optimizer_schedule_free=optimizer_schedule_free,
                optimizer_warmup_steps=optimizer_warmup_steps,
                optimizer_schedule_free_r=optimizer_schedule_free_r,
                optimizer_schedule_free_weight_lr_power=optimizer_schedule_free_weight_lr_power,
                optimizer_use_radam=optimizer_use_radam,
                optimizer_stochastic_rounding=optimizer_stochastic_rounding,
                # Prompt chunking settings
                prompt_chunking_mode=prompt_chunking_mode,
                max_prompt_chunks=max_prompt_chunks,
                # Training scope control
                train_unet=train_unet,
                train_text_encoder=train_text_encoder,
                train_image_encoder=train_config.get('train_image_encoder',TRAINING_DEFAULTS['train_image_encoder']),
                image_encoder_lr=train_config.get('image_encoder_lr',TRAINING_DEFAULTS['image_encoder_lr']),
                # ReLoRA-specific settings
                relora_merge_every=relora_merge_every,
                relora_merge_unit=relora_merge_unit,
                restart_warmup_steps=restart_warmup_steps,
                optimizer_reset_strategy=optimizer_reset_strategy,
                optimizer_pruning_ratio=optimizer_pruning_ratio,
                # See LoRATrainer construction above for why this is needed.
                train_config=train_config,
            )

            optimizer_type = train_config.get('optimizer', 'adamw8bit')
            lr_scheduler_type = train_config.get('lr_scheduler', 'constant')

            # ============================================================
            # Validate Prediction Configuration (same as LoRA)
            # ============================================================
            from core.model_loader import ModelLoader

            model_type = ModelLoader.detect_model_type(run.base_model_path)
            model_pred_config = ModelLoader.detect_prediction_config(run.base_model_path, model_type)

            print(f"[TrainRunner] Model prediction configuration detected:")
            print(f"  Noise Process: {model_pred_config['noise_process']}")
            print(f"  Prediction Target: {model_pred_config['prediction_target']}")
            print(f"  Detection Source: {model_pred_config['source']}")

            training_noise_process = train_config.get('noise_process', 'auto')
            training_prediction_target = train_config.get('prediction_target', 'auto')
            strict_validation = train_config.get('strict_validation', False)

            if training_noise_process == 'auto':
                training_noise_process = model_pred_config['noise_process']
                print(f"[TrainRunner] noise_process='auto' -> using model's config: {training_noise_process}")

            if training_prediction_target == 'auto':
                training_prediction_target = model_pred_config['prediction_target']
                print(f"[TrainRunner] prediction_target='auto' -> using model's config: {training_prediction_target}")

            mismatch_warnings = []
            if training_noise_process != model_pred_config['noise_process']:
                mismatch_warnings.append(
                    f"noise_process mismatch: model={model_pred_config['noise_process']}, training={training_noise_process}"
                )
            if training_prediction_target != model_pred_config['prediction_target']:
                mismatch_warnings.append(
                    f"prediction_target mismatch: model={model_pred_config['prediction_target']}, training={training_prediction_target}"
                )

            if mismatch_warnings:
                print(f"\n{'='*60}")
                print(f"[TrainRunner] PREDICTION CONFIG MISMATCH DETECTED")
                print(f"{'='*60}")
                for warning in mismatch_warnings:
                    print(f"  - {warning}")
                print(f"\nThis may cause training instability or poor convergence.")
                if strict_validation:
                    print(f"\nstrict_validation=True: Aborting training due to mismatch.")
                    print(f"{'='*60}\n")
                    sys.exit(1)
                else:
                    print(f"\nstrict_validation=False: Continuing with warning.")
                    print(f"{'='*60}\n")
            else:
                print(f"[TrainRunner] Prediction configuration validated successfully")

            trainer.noise_process = training_noise_process
            trainer.prediction_target = training_prediction_target

            _validate_latent_io(trainer, train_config)

            # ============================================================
            # Setup Regularization Loss (same as LoRA)
            # ============================================================
            if getattr(trainer,"is_moss_image",False):
                from core.models.moss_image.regularization import configure as configure_regularization
                configure_regularization(trainer,train_config)
            else:
                from core.training.losses.regularization import setup_regularization_losses
                setup_regularization_losses(trainer, train_config)

            # Determine epochs or steps
            num_epochs = train_config.get('epochs', None)
            total_steps_config = train_config.get('steps', None)

            if num_epochs:
                print(f"[TrainRunner] Training for {num_epochs} epochs")
            elif total_steps_config:
                num_epochs = None
                print(f"[TrainRunner] Training for {total_steps_config} steps (epochs will be calculated by trainer)")
            else:
                num_epochs = 1

            progress_callback = make_training_progress_callback(
                progress_reporter, trainer)

            def update_total_steps_callback(total_steps: int):
                print(f"[TrainRunner] Updating total_steps in DB: {total_steps}")
                run.total_steps = total_steps
                training_db.commit()

            run.status = "running"
            training_db.commit()
            print("[TrainRunner] Status updated to 'running'")

            sample_config = _resolve_training_sample_config(process_config, model_type)
            sample_prompts = sample_config["prompts"]

            debug_latents = train_config.get('debug_latents', TRAINING_DEFAULTS['debug_latents'])
            debug_latents_every = train_config.get('debug_latents_every', TRAINING_DEFAULTS['debug_latents_every'])
            convergence_diagnostics_enable = train_config.get('convergence_diagnostics_enable', TRAINING_DEFAULTS['convergence_diagnostics_enable'])
            convergence_diagnostics_interval = train_config.get('convergence_diagnostics_interval', TRAINING_DEFAULTS['convergence_diagnostics_interval'])
            crop_decode_loss_enable = train_config.get('crop_decode_loss_enable', False)
            crop_decode_loss_weight = train_config.get('crop_decode_loss_weight', 0.0)
            crop_decode_loss_margin_cells = train_config.get('crop_decode_loss_margin_cells', 16)
            crop_decode_loss_out_cells = train_config.get('crop_decode_loss_out_cells', 32)
            crop_decode_loss_metric = train_config.get('crop_decode_loss_metric', 'lpips')
            crop_decode_loss_snr_range = train_config.get('crop_decode_loss_snr_range', '')


            enable_bucketing = train_config.get('enable_bucketing', False)
            base_resolutions = train_config.get('base_resolutions', [1024])

            _warn_removed_cache_keys(process_config)

            save_every_unit = process_config['save'].get('save_every_unit', 'steps')
            save_every = process_config['save'].get('save_every', 100)
            max_step_saves_to_keep = process_config['save'].get('max_step_saves_to_keep', 3)
            max_optimizer_saves_to_keep = process_config['save'].get(
                'max_optimizer_saves_to_keep', DEFAULT_MAX_OPTIMIZER_SAVES_TO_KEEP)

            save_every_n_steps = _resolve_save_every_n_steps(
                save_every_unit, save_every, len(dataset_items), train_config.get('batch_size', 1))
            if save_every_unit == 'epochs':
                print(f"[TrainRunner] Checkpoint cadence: every {save_every} completed epochs (initial estimate: {save_every_n_steps} steps)")

            print(f"[TrainRunner] Max step saves to keep: {max_step_saves_to_keep} "
                  f"(optimizer states: {max_optimizer_saves_to_keep})")

            sample_guidance_scale = sample_config["guidance_scale"]
            sample_steps = sample_config["sample_steps"]
            sample_width = sample_config["width"]
            sample_height = sample_config["height"]
            sample_seed = sample_config["seed"]
            sample_sampler = sample_config["sampler"]
            sample_schedule_type = sample_config["schedule_type"]
            anima_sample_timestep_shift = sample_config["anima_timestep_shift"]
            sensenova_sample_timestep_shift = sample_config["sensenova_timestep_shift"]
            sensenova_sample_img_cfg_scale = sample_config["sensenova_img_cfg_scale"]
            sensenova_sample_cfg_norm = sample_config["sensenova_cfg_norm"]

            resume_from_checkpoint = train_config.get('resume_from_checkpoint')
            if resume_from_checkpoint:
                print(f"[TrainRunner] Resume from checkpoint: {resume_from_checkpoint}")

            # Text/Latent encoding modes
            text_encoding_mode = train_config.get('text_encoding_mode', 'swap_onthefly')
            text_encoding_swap_interval = train_config.get('text_encoding_swap_interval', 256)
            text_encoding_prefetch_depth = train_config.get('text_encoding_prefetch_depth', 4)
            latent_encoding_mode = train_config.get('latent_encoding_mode', 'swap_onthefly')
            latent_encoding_swap_interval = train_config.get('latent_encoding_swap_interval', TRAINING_DEFAULTS['latent_encoding_swap_interval'])

            # Multi Noise Timestep (MNT) settings
            multi_noise_timesteps = train_config.get('multi_noise_timesteps', 1)
            multi_noise_mode = train_config.get('multi_noise_mode', 'independent')
            trajectory_blend_alpha = train_config.get('trajectory_blend_alpha', 0.7)
            timestep_sampling_config = train_config.get('timestep_sampling', None)

            # Reference image settings
            use_reference_images = train_config.get('use_reference_images', False)
            vision_encoder_path = train_config.get('vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path'])
            train_vision_encoder = train_config.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder'])
            vision_encoder_lr = train_config.get('vision_encoder_lr', TRAINING_DEFAULTS['vision_encoder_lr'])
            gradient_routing_ve = train_config.get('gradient_routing_ve', TRAINING_DEFAULTS['gradient_routing_ve'])
            param_tracking = train_config.get('param_tracking', TRAINING_DEFAULTS['param_tracking'])
            param_tracking_interval = train_config.get('param_tracking_interval', TRAINING_DEFAULTS['param_tracking_interval'])

            priority_training = train_config.get('priority_training', TRAINING_DEFAULTS['priority_training'])
            concept_batch_order = train_config.get('concept_batch_order', TRAINING_DEFAULTS['concept_batch_order'])
            if isinstance(priority_training, str):
                priority_training = {"_legacy_path": priority_training}

            from core.training.checkpoint_upload import configure as configure_upload
            configure_upload(trainer, process_config.get("save", {}))
            trainer.train(
                datasets=training_datasets,
                num_epochs=num_epochs if num_epochs else 1,
                total_steps=total_steps_config,
                batch_size=train_config.get('batch_size', 1),
                save_every_n_steps=save_every_n_steps,
                save_every_n_epochs=save_every if save_every_unit == "epochs" else 0,
                sample_every_n_steps=sample_config["sample_every"],
                sample_image_format=sample_config["image_format"],
                sample_prompts=sample_prompts,
                sample_guidance_scale=sample_guidance_scale,
                sample_steps=sample_steps,
                sample_width=sample_width,
                sample_height=sample_height,
                sample_seed=sample_seed,
                sample_sampler=sample_sampler,
                sample_schedule_type=sample_schedule_type,
                sample_cfg_schedule_type=sample_config["cfg_schedule_type"],
                sample_cfg_schedule_min=sample_config["cfg_schedule_min"],
                sample_cfg_schedule_max=sample_config["cfg_schedule_max"],
                sample_cfg_schedule_power=sample_config["cfg_schedule_power"],
                sample_cfg_rescale_snr_alpha=sample_config["cfg_rescale_snr_alpha"],
                sample_cfg_initial_update_enabled=sample_config["cfg_initial_update_enabled"],
                sample_cfg_initial_update_max_rms=sample_config["cfg_initial_update_max_rms"],
                sample_cfg_initial_update_sigma_min=sample_config["cfg_initial_update_sigma_min"],
                sample_cfg_guidance_interval_enabled=sample_config["cfg_guidance_interval_enabled"],
                sample_cfg_guidance_interval_sigma_max=sample_config["cfg_guidance_interval_sigma_max"],
                sample_dynamic_threshold_percentile=sample_config["dynamic_threshold_percentile"],
                sample_dynamic_threshold_mimic_scale=sample_config["dynamic_threshold_mimic_scale"],
                sample_nag_enable=sample_config["nag_enable"],
                sample_nag_scale=sample_config["nag_scale"],
                sample_nag_tau=sample_config["nag_tau"],
                sample_nag_alpha=sample_config["nag_alpha"],
                sample_nag_sigma_end=sample_config["nag_sigma_end"],
                sample_nag_negative_prompt=sample_config["nag_negative_prompt"],
                anima_sample_timestep_shift=anima_sample_timestep_shift,
                sensenova_sample_timestep_shift=sensenova_sample_timestep_shift,
                sensenova_sample_img_cfg_scale=sensenova_sample_img_cfg_scale,
                sensenova_sample_cfg_norm=sensenova_sample_cfg_norm,
                optimizer_type=optimizer_type,
                lr_scheduler_type=lr_scheduler_type,
                enable_bucketing=enable_bucketing,
                base_resolutions=base_resolutions,
                **_training_geometry_kwargs(trainer,train_config),
                gradient_accumulation_steps=train_config.get('gradient_accumulation_steps', 1),
                max_grad_norm=train_config.get('max_grad_norm', 1.0),
                debug_latents=debug_latents,
                debug_latents_every=debug_latents_every,
                convergence_diagnostics_enable=convergence_diagnostics_enable,
                convergence_diagnostics_interval=convergence_diagnostics_interval,
                crop_decode_loss_enable=crop_decode_loss_enable,
                crop_decode_loss_weight=crop_decode_loss_weight,
                crop_decode_loss_margin_cells=crop_decode_loss_margin_cells,
                crop_decode_loss_out_cells=crop_decode_loss_out_cells,
                crop_decode_loss_metric=crop_decode_loss_metric,
                crop_decode_loss_snr_range=crop_decode_loss_snr_range,
                progress_callback=progress_callback,
                update_total_steps_callback=update_total_steps_callback,
                run_id=run_id,
                resume_from_checkpoint=resume_from_checkpoint,
                max_step_saves_to_keep=max_step_saves_to_keep,
                max_optimizer_saves_to_keep=max_optimizer_saves_to_keep,
                text_encoding_mode=text_encoding_mode,
                text_encoding_swap_interval=text_encoding_swap_interval,
                text_encoding_prefetch_depth=text_encoding_prefetch_depth,
                latent_encoding_mode=latent_encoding_mode,
                latent_encoding_swap_interval=latent_encoding_swap_interval,
                multi_noise_timesteps=multi_noise_timesteps,
                multi_noise_mode=multi_noise_mode,
                trajectory_blend_alpha=trajectory_blend_alpha,
                timestep_sampling_config=timestep_sampling_config,
                use_reference_images=use_reference_images,
                vision_encoder_path=vision_encoder_path,
                train_vision_encoder=train_vision_encoder,
                vision_encoder_lr=vision_encoder_lr,
                gradient_routing_ve=gradient_routing_ve,
                param_tracking=param_tracking,
                param_tracking_interval=param_tracking_interval,
                **_training_order_kwargs(trainer,train_config),
                resume_dataset_change_policy=train_config.get("resume_dataset_change_policy", TRAINING_DEFAULTS["resume_dataset_change_policy"]),
            )

            print("[TrainRunner] ReLoRA training completed successfully!")

            run.status = "completed"
            run.completed_at = datetime.utcnow()
            training_db.commit()

        elif network_type == 'full_finetune':
            print("[TrainRunner] Training method: Full Parameter Fine-Tuning")
            from core.training.full_parameter_trainer import FullParameterTrainer

            # Get resume from checkpoint setting
            resume_from_checkpoint = train_config.get('resume_from_checkpoint')
            if resume_from_checkpoint:
                print(f"[TrainRunner] Resume from checkpoint: {resume_from_checkpoint}")

            # Get dtype settings from unified dtype section
            dtype_config = process_config.get('dtype', {})
            weight_dtype = dtype_config.get('weight', 'fp16')
            training_dtype = dtype_config.get('training', 'fp16')
            output_dtype = dtype_config.get('save', 'fp32')
            vae_dtype = dtype_config.get('vae', 'fp16')
            # These architectures need BF16 compute; their trainable weights are plain
            # Parameters, so an explicit FP32 weight request is kept as FP32 storage
            # (an FP32 master copy updated exactly) while compute stays BF16.
            fp32_weights_requested = dtype_config.get('weight') == 'fp32'
            fp32_weights_supported = False

            # Z-Image requires BFloat16 for numerical stability (trained with bf16)
            if 'z-image' in run.base_model_path.lower() or 'zimage' in run.base_model_path.lower():
                print("[TrainRunner] Z-Image model detected: forcing training_dtype=bf16 for numerical stability")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
                fp32_weights_supported = True
            # Anima (Cosmos-Predict2 DiT) is also trained in bf16 — force it
            # whenever the model path or arch metadata says so.
            if 'anima' in run.base_model_path.lower():
                print("[TrainRunner] Anima model detected: forcing training_dtype=bf16 for numerical stability")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
                fp32_weights_supported = True
            # Ideogram 4 (flow-matching DiT, fp8 base) is trained in bf16.
            if 'ideogram4' in run.base_model_path.lower() or 'ideogram-4' in run.base_model_path.lower():
                print("[TrainRunner] Ideogram 4 model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
            # MiniT2I (pixel-space MM-JiT, flow matching, x0 prediction) is trained in bf16.
            if 'minit2i' in run.base_model_path.lower():
                print("[TrainRunner] MiniT2I model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
                fp32_weights_supported = True
            # Krea 2 (single-stream flow-matching MMDiT) is trained in bf16.
            if _is_krea2_base_model(run.base_model_path):
                print("[TrainRunner] Krea 2 model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
                fp32_weights_supported = True
            # Lens / LTX-2.3 / ACE-Step (bf16-native DiT / audio) are trained in bf16 too
            # -- backend enforcement so API-created runs (not just the frontend preset)
            # get bf16, avoiding the fp16 Full-FT rejection.
            if _is_bf16_native_base_model(run.base_model_path):
                print("[TrainRunner] bf16-native model detected: forcing training_dtype=bf16")
                training_dtype = 'bf16'
                weight_dtype = 'bf16'
                fp32_weights_supported = False
            if fp32_weights_requested and fp32_weights_supported:
                print("[TrainRunner] Keeping requested weight_dtype=fp32 (FP32 weights, BF16 compute)")
                weight_dtype = 'fp32'

            mixed_precision = train_config.get('mixed_precision', True)
            debug_vram = train_config.get('debug_vram', False)  # Debug VRAM profiling (default: False)
            use_flash_attention = train_config.get('use_flash_attention', False)  # Flash Attention (default: False)
            # Attention backend string selector (native|flash); back-compat maps the
            # legacy boolean to flash when the string key is absent.
            attention_backend = train_config.get('attention_backend') or ('flash' if use_flash_attention else 'native')
            # Attention implementation registry (conduit|diffusers). None when the
            # saved config lacks the key -> base_trainer applies resume backward-compat
            # (fresh -> conduit, resume w/o key -> diffusers) and persists the choice.
            attention_impl = train_config.get('attention_impl')
            min_snr_gamma = train_config.get('min_snr_gamma', 5.0)  # Min-SNR gamma weighting (default: 5.0)
            reconstruction_loss_weight = train_config.get('reconstruction_loss_weight', 0.0)  # Dual loss weight (default: 0.0, pred loss only)

            # Prompt chunking settings (SD/SDXL only, for long prompts >75 tokens)
            prompt_chunking_mode = train_config.get('prompt_chunking_mode', 'a1111')
            max_prompt_chunks = train_config.get('max_prompt_chunks', 0)

            unet_lr = train_config.get('unet_lr')
            text_encoder_lr = train_config.get('text_encoder_lr')
            text_encoder_1_lr = train_config.get('text_encoder_1_lr')
            text_encoder_2_lr = train_config.get('text_encoder_2_lr')
            image_encoder_lr = train_config.get('image_encoder_lr')

            # train_unet was NOT read here, so the constructor default (True)
            # won every run even though `_build_train_section` always emits the
            # key. On SenseNova the two flags ARE the two MoT halves, so
            # train_unet=False + train_text_encoder=True asked for one half and
            # dequantized both.
            train_unet = train_config.get('train_unet', True)
            train_text_encoder = train_config.get('train_text_encoder', False)
            train_image_encoder = train_config.get('train_image_encoder', False)

            # Get optimizer options and hyperparameters from train_config.
            # Same keys, same defaults and the same read sites as the LoRA /
            # ReLoRA / ControlNet branches. They were absent here, so a full
            # fine-tune silently ran with the BaseTrainer fallbacks no matter
            # what the user set: betas (0.9, 0.999), eps 1e-8, weight_decay 0.01,
            # no cautious masking, no Schedule-Free -- and, because
            # optimizer_warmup_steps also feeds the LR scheduler's
            # num_warmup_steps, no LR warmup at all.
            optimizer_cautious = train_config.get('optimizer_cautious', False)
            optimizer_beta1 = train_config.get('optimizer_beta1')
            optimizer_beta2 = train_config.get('optimizer_beta2')
            optimizer_epsilon = train_config.get('optimizer_epsilon')
            optimizer_weight_decay = train_config.get('optimizer_weight_decay')

            # Schedule-Free optimizer options (RingBuffer optimizers only)
            optimizer_schedule_free = train_config.get('optimizer_schedule_free', False)
            optimizer_warmup_steps = train_config.get('optimizer_warmup_steps', 0)
            optimizer_schedule_free_r = train_config.get('optimizer_schedule_free_r', 0.0)
            optimizer_schedule_free_weight_lr_power = train_config.get('optimizer_schedule_free_weight_lr_power', 2.0)
            optimizer_use_radam = train_config.get('optimizer_use_radam', False)

            # Stochastic rounding for BF16 parameter updates; on unless explicitly off.
            # Full fine-tuning is where this matters: the block above forces
            # weight_dtype=bf16 for Z-Image, Anima, Ideogram 4, MiniT2I, Krea 2
            # and the bf16-native models (Lens / LTX-2.3 / ACE-Step), and BF16
            # round-to-nearest silently drops every optimizer update below half
            # a ULP (an element only moves when |w| <= 512*lr).
            # NOT covered: Flux2, SD1.5 and SDXL are absent from that block and
            # keep the configured weight dtype (fp16 by default). fp16 has the
            # same failure with a threshold of |w| <= 2048*lr, but stochastic
            # rounding as implemented applies to bf16 parameters only.
            optimizer_stochastic_rounding = train_config.get('optimizer_stochastic_rounding')

            trainer = FullParameterTrainer(
                model_path=run.base_model_path,
                output_dir=run.output_dir,
                run_name=run.run_name,  # Pass run_name for checkpoint filename generation
                run_id=run_id,  # Pass run_id for DB metrics logging
                learning_rate=train_config.get('lr', 1e-4),
                weight_dtype=weight_dtype,
                training_dtype=training_dtype,
                output_dtype=output_dtype,
                vae_dtype=vae_dtype,
                mixed_precision=mixed_precision,
                debug_vram=debug_vram,
                use_flash_attention=use_flash_attention,
                attention_backend=attention_backend,
                attention_impl=attention_impl,
                min_snr_gamma=min_snr_gamma,
                reconstruction_loss_weight=reconstruction_loss_weight,
                blocks_to_swap=train_config.get('blocks_to_swap', 0),
                use_pinned_memory=train_config.get('use_pinned_memory', TRAINING_DEFAULTS['use_pinned_memory']),
                activation_dispatch_enable=train_config.get('activation_dispatch_enable', False),
                activation_dispatch_margin_gb=train_config.get('activation_dispatch_margin_gb', 1.0),
                activation_dispatch_seed_coef=train_config.get('activation_dispatch_seed_coef', 24.0e-6),
                activation_dispatch_residual_frac=train_config.get('activation_dispatch_residual_frac', 0.85),
                activation_dispatch_threshold_mb=train_config.get('activation_dispatch_threshold_mb', 4),
                activation_offload_transfer_mode=train_config.get('activation_offload_transfer_mode', 'sync'),
                activation_offload_pinned_budget_mb=train_config.get('activation_offload_pinned_budget_mb', 2048),
                num_optimizer_groups=train_config.get('num_optimizer_groups', 0),
                # Optimizer options and hyperparameters
                optimizer_cautious=optimizer_cautious,
                optimizer_beta1=optimizer_beta1,
                optimizer_beta2=optimizer_beta2,
                optimizer_epsilon=optimizer_epsilon,
                optimizer_weight_decay=optimizer_weight_decay,
                # Schedule-Free optimizer options
                optimizer_schedule_free=optimizer_schedule_free,
                optimizer_warmup_steps=optimizer_warmup_steps,
                optimizer_schedule_free_r=optimizer_schedule_free_r,
                optimizer_schedule_free_weight_lr_power=optimizer_schedule_free_weight_lr_power,
                optimizer_use_radam=optimizer_use_radam,
                # Stochastic rounding for BF16 parameter updates
                optimizer_stochastic_rounding=optimizer_stochastic_rounding,
                # Component-specific learning rates
                unet_lr=unet_lr,
                text_encoder_lr=text_encoder_lr,
                text_encoder_1_lr=text_encoder_1_lr,
                text_encoder_2_lr=text_encoder_2_lr,
                image_encoder_lr=image_encoder_lr,
                # Training scope control
                train_unet=train_unet,
                train_text_encoder=train_text_encoder,
                train_image_encoder=train_image_encoder,
                # Prompt chunking settings (SD/SDXL only, for long prompts >75 tokens)
                prompt_chunking_mode=prompt_chunking_mode,
                max_prompt_chunks=max_prompt_chunks,
                # Resume training
                resume_from_checkpoint=resume_from_checkpoint,
                # See LoRATrainer construction above for why this is needed.
                train_config=train_config,
            )

            # Note: setup_optimizer() is now called inside train() method
            # This avoids double initialization and provides clearer separation of concerns

            optimizer_type = train_config.get('optimizer', 'adamw8bit')
            lr_scheduler_type = train_config.get('lr_scheduler', 'constant')

            from core.model_loader import ModelLoader

            model_type = ModelLoader.detect_model_type(run.base_model_path)
            if model_type == "yue2":
                model_pred_config = {
                    "noise_process": "token_causal",
                    "prediction_target": "cross_entropy",
                    "source": "YuE2 ABC planner contract",
                }
            else:
                model_pred_config = ModelLoader.detect_prediction_config(run.base_model_path, model_type)

            print(f"[TrainRunner] Model prediction configuration detected:")
            print(f"  Noise Process: {model_pred_config['noise_process']}")
            print(f"  Prediction Target: {model_pred_config['prediction_target']}")
            print(f"  Detection Source: {model_pred_config['source']}")

            training_noise_process = train_config.get('noise_process', 'auto')
            training_prediction_target = train_config.get('prediction_target', 'auto')
            strict_validation = train_config.get('strict_validation', False)

            # Auto-detect: use model's configuration
            if training_noise_process == 'auto':
                training_noise_process = model_pred_config['noise_process']
                print(f"[TrainRunner] noise_process='auto' → using model's config: {training_noise_process}")

            if training_prediction_target == 'auto':
                training_prediction_target = model_pred_config['prediction_target']
                print(f"[TrainRunner] prediction_target='auto' → using model's config: {training_prediction_target}")

            # Validate compatibility
            mismatch_warnings = []
            if training_noise_process != model_pred_config['noise_process']:
                mismatch_warnings.append(
                    f"noise_process mismatch: model={model_pred_config['noise_process']}, training={training_noise_process}"
                )
            if training_prediction_target != model_pred_config['prediction_target']:
                mismatch_warnings.append(
                    f"prediction_target mismatch: model={model_pred_config['prediction_target']}, training={training_prediction_target}"
                )

            if mismatch_warnings:
                print(f"\n{'='*60}")
                print(f"[TrainRunner] WARNING: PREDICTION CONFIG MISMATCH DETECTED")
                print(f"{'='*60}")
                for warning in mismatch_warnings:
                    print(f"  - {warning}")
                print(f"\nThis may cause training instability or poor convergence.")
                print(f"Model was trained with: {model_pred_config['noise_process']} + {model_pred_config['prediction_target']}")
                print(f"You are training with: {training_noise_process} + {training_prediction_target}")

                if strict_validation:
                    print(f"\nERROR: strict_validation=True: Aborting training due to mismatch.")
                    print(f"{'='*60}\n")
                    sys.exit(1)
                else:
                    print(f"\nWARNING: strict_validation=False: Continuing with warning.")
                    print(f"Set strict_validation=true in training config to abort on mismatch.")
                    print(f"{'='*60}\n")
            else:
                print(f"[TrainRunner] OK Prediction configuration validated successfully")

            trainer.noise_process = training_noise_process
            trainer.prediction_target = training_prediction_target

            if model_type != "yue2":
                _validate_latent_io(trainer, train_config)

            if getattr(trainer,"is_moss_image",False):
                from core.models.moss_image.regularization import configure as configure_regularization
                configure_regularization(trainer,train_config)
            else:
                from core.training.losses.regularization import setup_regularization_losses
                setup_regularization_losses(trainer, train_config)

            # Determine epochs or steps
            num_epochs = train_config.get('epochs', None)
            total_steps_config = train_config.get('steps', None)

            if num_epochs:
                print(f"[TrainRunner] Training for {num_epochs} epochs")
            elif total_steps_config:
                num_epochs = None  # Will be calculated by trainer
                print(f"[TrainRunner] Training for {total_steps_config} steps (epochs will be calculated by trainer)")
            else:
                num_epochs = 1

            progress_callback = make_training_progress_callback(
                progress_reporter, trainer)

            # Total steps callback
            def update_total_steps_callback(total_steps: int):
                print(f"[TrainRunner] Updating total_steps in DB: {total_steps}")
                run.total_steps = total_steps
                training_db.commit()

            run.status = "running"
            training_db.commit()
            print("[TrainRunner] Status updated to 'running'")

            sample_config = _resolve_training_sample_config(process_config, model_type)
            sample_prompts = sample_config["prompts"]

            # Debug: Log sample generation settings
            print(f"[TrainRunner] Sample generation settings:")
            print(f"  sample_every: {sample_config['sample_every']}")
            print(f"  sample_prompts: {len(sample_prompts) if sample_prompts else 0} prompts")
            if sample_prompts:
                for i, prompt in enumerate(sample_prompts):
                    print(f"    Prompt {i}: positive={prompt.get('positive', '')[:50]}..., negative={prompt.get('negative', '')[:50]}...")
            print(f"  sample_config: {sample_config}")

            debug_latents = train_config.get('debug_latents', TRAINING_DEFAULTS['debug_latents'])
            debug_latents_every = train_config.get('debug_latents_every', TRAINING_DEFAULTS['debug_latents_every'])
            convergence_diagnostics_enable = train_config.get('convergence_diagnostics_enable', TRAINING_DEFAULTS['convergence_diagnostics_enable'])
            convergence_diagnostics_interval = train_config.get('convergence_diagnostics_interval', TRAINING_DEFAULTS['convergence_diagnostics_interval'])
            crop_decode_loss_enable = train_config.get('crop_decode_loss_enable', False)
            crop_decode_loss_weight = train_config.get('crop_decode_loss_weight', 0.0)
            crop_decode_loss_margin_cells = train_config.get('crop_decode_loss_margin_cells', 16)
            crop_decode_loss_out_cells = train_config.get('crop_decode_loss_out_cells', 32)
            crop_decode_loss_metric = train_config.get('crop_decode_loss_metric', 'lpips')
            crop_decode_loss_snr_range = train_config.get('crop_decode_loss_snr_range', '')


            enable_bucketing = train_config.get('enable_bucketing', False)
            base_resolutions = train_config.get('base_resolutions', [1024])
            bucket_strategy = train_config.get('bucket_strategy', 'resize')
            multi_resolution_mode = train_config.get('multi_resolution_mode', 'max')

            _warn_removed_cache_keys(process_config)

            save_every_unit = process_config['save'].get('save_every_unit', 'steps')
            save_every = process_config['save'].get('save_every', 100)
            max_step_saves_to_keep = process_config['save'].get('max_step_saves_to_keep', 3)
            max_optimizer_saves_to_keep = process_config['save'].get(
                'max_optimizer_saves_to_keep', DEFAULT_MAX_OPTIMIZER_SAVES_TO_KEEP)

            save_every_n_steps = _resolve_save_every_n_steps(
                save_every_unit, save_every, len(dataset_items), train_config.get('batch_size', 1))
            if save_every_unit == 'epochs':
                print(f"[TrainRunner] Checkpoint cadence: every {save_every} completed epochs (initial estimate: {save_every_n_steps} steps)")

            print(f"[TrainRunner] Max step saves to keep: {max_step_saves_to_keep} "
                  f"(optimizer states: {max_optimizer_saves_to_keep})")

            sample_guidance_scale = sample_config["guidance_scale"]
            sample_steps = sample_config["sample_steps"]
            sample_width = sample_config["width"]
            sample_height = sample_config["height"]
            sample_seed = sample_config["seed"]
            sample_sampler = sample_config["sampler"]
            sample_schedule_type = sample_config["schedule_type"]
            anima_sample_timestep_shift = sample_config["anima_timestep_shift"]
            sensenova_sample_timestep_shift = sample_config["sensenova_timestep_shift"]
            sensenova_sample_img_cfg_scale = sample_config["sensenova_img_cfg_scale"]
            sensenova_sample_cfg_norm = sample_config["sensenova_cfg_norm"]
            print(f"[TrainRunner] Sample generation config: width={sample_width}, height={sample_height}, guidance_scale={sample_guidance_scale}, sample_steps={sample_steps}, sampler={sample_sampler}, schedule_type={sample_schedule_type}, seed={sample_seed}")

            # Get resume from checkpoint setting
            resume_from_checkpoint = train_config.get('resume_from_checkpoint')
            if resume_from_checkpoint:
                print(f"[TrainRunner] Resume from checkpoint: {resume_from_checkpoint}")

            text_encoding_mode = train_config.get('text_encoding_mode', 'swap_onthefly')
            text_encoding_swap_interval = train_config.get('text_encoding_swap_interval', 256)
            text_encoding_prefetch_depth = train_config.get('text_encoding_prefetch_depth', 4)

            latent_encoding_mode = train_config.get('latent_encoding_mode', 'swap_onthefly')
            latent_encoding_swap_interval = train_config.get('latent_encoding_swap_interval', TRAINING_DEFAULTS['latent_encoding_swap_interval'])

            # Get Multi Noise-Timestep (MNT) settings
            multi_noise_timesteps = train_config.get('multi_noise_timesteps', 1)
            multi_noise_mode = train_config.get('multi_noise_mode', 'independent')
            trajectory_blend_alpha = train_config.get('trajectory_blend_alpha', 0.7)
            timestep_sampling_config = train_config.get('timestep_sampling', None)

            use_reference_images = train_config.get('use_reference_images', False)
            vision_encoder_path = train_config.get('vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path'])
            train_vision_encoder = train_config.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder'])
            vision_encoder_lr = train_config.get('vision_encoder_lr', TRAINING_DEFAULTS['vision_encoder_lr'])
            gradient_routing_ve = train_config.get('gradient_routing_ve', TRAINING_DEFAULTS['gradient_routing_ve'])
            param_tracking = train_config.get('param_tracking', TRAINING_DEFAULTS['param_tracking'])
            param_tracking_interval = train_config.get('param_tracking_interval', TRAINING_DEFAULTS['param_tracking_interval'])

            from core.training.checkpoint_upload import configure as configure_upload
            configure_upload(trainer, process_config.get("save", {}))
            trainer.train(
                datasets=training_datasets,
                num_epochs=num_epochs if num_epochs else 1,
                total_steps=total_steps_config,  # Pass total_steps from YAML
                batch_size=train_config.get('batch_size', 1),
                save_every_n_steps=save_every_n_steps,
                save_every_n_epochs=save_every if save_every_unit == "epochs" else 0,
                sample_every_n_steps=sample_config["sample_every"],
                sample_image_format=sample_config["image_format"],
                sample_prompts=sample_prompts,
                sample_guidance_scale=sample_guidance_scale,
                sample_steps=sample_steps,
                sample_width=sample_width,
                sample_height=sample_height,
                sample_seed=sample_seed,
                sample_sampler=sample_sampler,
                sample_schedule_type=sample_schedule_type,
                sample_cfg_schedule_type=sample_config["cfg_schedule_type"],
                sample_cfg_schedule_min=sample_config["cfg_schedule_min"],
                sample_cfg_schedule_max=sample_config["cfg_schedule_max"],
                sample_cfg_schedule_power=sample_config["cfg_schedule_power"],
                sample_cfg_rescale_snr_alpha=sample_config["cfg_rescale_snr_alpha"],
                sample_cfg_initial_update_enabled=sample_config["cfg_initial_update_enabled"],
                sample_cfg_initial_update_max_rms=sample_config["cfg_initial_update_max_rms"],
                sample_cfg_initial_update_sigma_min=sample_config["cfg_initial_update_sigma_min"],
                sample_cfg_guidance_interval_enabled=sample_config["cfg_guidance_interval_enabled"],
                sample_cfg_guidance_interval_sigma_max=sample_config["cfg_guidance_interval_sigma_max"],
                sample_dynamic_threshold_percentile=sample_config["dynamic_threshold_percentile"],
                sample_dynamic_threshold_mimic_scale=sample_config["dynamic_threshold_mimic_scale"],
                sample_nag_enable=sample_config["nag_enable"],
                sample_nag_scale=sample_config["nag_scale"],
                sample_nag_tau=sample_config["nag_tau"],
                sample_nag_alpha=sample_config["nag_alpha"],
                sample_nag_sigma_end=sample_config["nag_sigma_end"],
                sample_nag_negative_prompt=sample_config["nag_negative_prompt"],
                anima_sample_timestep_shift=anima_sample_timestep_shift,
                sensenova_sample_timestep_shift=sensenova_sample_timestep_shift,
                sensenova_sample_img_cfg_scale=sensenova_sample_img_cfg_scale,
                sensenova_sample_cfg_norm=sensenova_sample_cfg_norm,
                optimizer_type=optimizer_type,
                lr_scheduler_type=lr_scheduler_type,
                enable_bucketing=enable_bucketing,
                base_resolutions=base_resolutions,
                **_training_geometry_kwargs(trainer,train_config),
                gradient_accumulation_steps=train_config.get('gradient_accumulation_steps', 1),
                max_grad_norm=train_config.get('max_grad_norm', 1.0),
                debug_latents=debug_latents,
                debug_latents_every=debug_latents_every,
                convergence_diagnostics_enable=convergence_diagnostics_enable,
                convergence_diagnostics_interval=convergence_diagnostics_interval,
                crop_decode_loss_enable=crop_decode_loss_enable,
                crop_decode_loss_weight=crop_decode_loss_weight,
                crop_decode_loss_margin_cells=crop_decode_loss_margin_cells,
                crop_decode_loss_out_cells=crop_decode_loss_out_cells,
                crop_decode_loss_metric=crop_decode_loss_metric,
                crop_decode_loss_snr_range=crop_decode_loss_snr_range,
                progress_callback=progress_callback,
                update_total_steps_callback=update_total_steps_callback,
                run_id=run_id,
                resume_from_checkpoint=resume_from_checkpoint,
                max_step_saves_to_keep=max_step_saves_to_keep,
                max_optimizer_saves_to_keep=max_optimizer_saves_to_keep,
                text_encoding_mode=text_encoding_mode,
                text_encoding_swap_interval=text_encoding_swap_interval,
                text_encoding_prefetch_depth=text_encoding_prefetch_depth,
                latent_encoding_mode=latent_encoding_mode,
                latent_encoding_swap_interval=latent_encoding_swap_interval,
                multi_noise_timesteps=multi_noise_timesteps,
                multi_noise_mode=multi_noise_mode,
                trajectory_blend_alpha=trajectory_blend_alpha,
                timestep_sampling_config=timestep_sampling_config,
                use_reference_images=use_reference_images,
                vision_encoder_path=vision_encoder_path,
                train_vision_encoder=train_vision_encoder,
                vision_encoder_lr=vision_encoder_lr,
                gradient_routing_ve=gradient_routing_ve,
                param_tracking=param_tracking,
                param_tracking_interval=param_tracking_interval,
                **_training_order_kwargs(trainer,train_config),
                resume_dataset_change_policy=train_config.get("resume_dataset_change_policy", TRAINING_DEFAULTS["resume_dataset_change_policy"]),
            )

            print("[TrainRunner] Training completed successfully!")

            training_db.refresh(run)
            if run.status not in {"stopped", "failed"}:
                run.status = "completed"
                run.completed_at = datetime.utcnow()
                training_db.commit()
                if train_config.get("training_export_format") == "int8_convrot":
                    try:
                        from api.training_export_job import export_run

                        export_run(run.id, run.run_name, run.output_dir)
                    except Exception as exc:
                        print(f"[TrainRunner] INT8 ConvRot export failed; floating checkpoint retained: {exc}")

        elif network_type == 'controlnet':
            print("[TrainRunner] Training method: ControlNet")

            # Get dtype settings from unified dtype section
            dtype_config = process_config.get('dtype', {})
            weight_dtype = dtype_config.get('weight', 'fp16')
            training_dtype = dtype_config.get('training', 'fp16')
            output_dtype = dtype_config.get('save', 'fp32')
            vae_dtype = dtype_config.get('vae', 'fp16')

            mixed_precision = train_config.get('mixed_precision', True)
            debug_vram = train_config.get('debug_vram', False)
            use_flash_attention = train_config.get('use_flash_attention', False)
            # Attention backend string selector (native|flash); back-compat maps the
            # legacy boolean to flash when the string key is absent.
            attention_backend = train_config.get('attention_backend') or ('flash' if use_flash_attention else 'native')
            # Attention implementation registry (conduit|diffusers). None when the
            # saved config lacks the key -> base_trainer applies resume backward-compat
            # (fresh -> conduit, resume w/o key -> diffusers) and persists the choice.
            attention_impl = train_config.get('attention_impl')
            min_snr_gamma = train_config.get('min_snr_gamma', 5.0)

            # ControlNet-specific parameters
            controlnet_config = network_config.get('controlnet', {})
            controlnet_type = controlnet_config.get('type', 'standard')
            controlnet_pretrained_path = controlnet_config.get('pretrained_path')
            init_from_unet = controlnet_config.get('init_from_unet', True)
            lllite_conditioning_channels = controlnet_config.get('lllite_conditioning_channels', 32)
            lllite_rank = controlnet_config.get('lllite_rank', 64)

            # Condition generation parameters
            condition_preprocessors = controlnet_config.get('condition_preprocessors')
            condition_cache_mode = controlnet_config.get('condition_cache_mode', 'on_the_fly')

            # Outpaint-native conditioning (PART B)
            conditioning_mode = controlnet_config.get('conditioning_mode', TRAINING_DEFAULTS['conditioning_mode'])
            outpaint_crop_min_area = controlnet_config.get('outpaint_crop_min_area', TRAINING_DEFAULTS['outpaint_crop_min_area'])
            outpaint_crop_max_area = controlnet_config.get('outpaint_crop_max_area', TRAINING_DEFAULTS['outpaint_crop_max_area'])
            outpaint_edge_anchor_prob = controlnet_config.get('outpaint_edge_anchor_prob', TRAINING_DEFAULTS['outpaint_edge_anchor_prob'])
            outpaint_corner_anchor_prob = controlnet_config.get('outpaint_corner_anchor_prob', TRAINING_DEFAULTS['outpaint_corner_anchor_prob'])
            outpaint_mask_channel = controlnet_config.get('outpaint_mask_channel', TRAINING_DEFAULTS['outpaint_mask_channel'])
            outpaint_known_loss_weight = controlnet_config.get('outpaint_known_loss_weight', TRAINING_DEFAULTS['outpaint_known_loss_weight'])
            outpaint_seam_loss_boost = controlnet_config.get('outpaint_seam_loss_boost', TRAINING_DEFAULTS['outpaint_seam_loss_boost'])
            outpaint_seam_ring_width = controlnet_config.get('outpaint_seam_ring_width', TRAINING_DEFAULTS['outpaint_seam_ring_width'])
            outpaint_seam_grad_lambda = controlnet_config.get('outpaint_seam_grad_lambda', TRAINING_DEFAULTS['outpaint_seam_grad_lambda'])
            outpaint_loss_normalize = controlnet_config.get('outpaint_loss_normalize', TRAINING_DEFAULTS['outpaint_loss_normalize'])
            # R1 (scratchpad/outpaint_boundary_structure_fix.md D3-R1)
            outpaint_edge_feather_min_px = controlnet_config.get('outpaint_edge_feather_min_px', TRAINING_DEFAULTS['outpaint_edge_feather_min_px'])
            outpaint_edge_feather_max_px = controlnet_config.get('outpaint_edge_feather_max_px', TRAINING_DEFAULTS['outpaint_edge_feather_max_px'])

            # Prompt chunking settings
            prompt_chunking_mode = train_config.get('prompt_chunking_mode', 'a1111')
            max_prompt_chunks = train_config.get('max_prompt_chunks', 0)

            unet_lr = train_config.get('unet_lr')

            optimizer_cautious = train_config.get('optimizer_cautious', False)
            optimizer_beta1 = train_config.get('optimizer_beta1')
            optimizer_beta2 = train_config.get('optimizer_beta2')
            optimizer_epsilon = train_config.get('optimizer_epsilon')
            optimizer_weight_decay = train_config.get('optimizer_weight_decay')

            # Schedule-Free optimizer options
            optimizer_schedule_free = train_config.get('optimizer_schedule_free', False)
            optimizer_warmup_steps = train_config.get('optimizer_warmup_steps', 0)
            optimizer_schedule_free_r = train_config.get('optimizer_schedule_free_r', 0.0)
            optimizer_schedule_free_weight_lr_power = train_config.get('optimizer_schedule_free_weight_lr_power', 2.0)
            optimizer_use_radam = train_config.get('optimizer_use_radam', False)
            # Stochastic rounding for BF16 parameter updates; on unless explicitly off.
            optimizer_stochastic_rounding = train_config.get('optimizer_stochastic_rounding')

            train_config=_control_conditioning_config(network_config,train_config,run.base_model_path)
            trainer = create_controlnet_trainer(
                model_path=run.base_model_path,
                output_dir=run.output_dir,
                run_name=run.run_name,
                run_id=run_id,
                controlnet_type=controlnet_type,
                controlnet_pretrained_path=controlnet_pretrained_path,
                init_from_unet=init_from_unet,
                # ControlNet loads its own (directory/lllite) checkpoint in __init__
                # on resume, so the constructor needs this (base_trainer only used it
                # via .train() before, which is why CN resume silently restarted).
                resume_from_checkpoint=train_config.get('resume_from_checkpoint'),
                lllite_conditioning_channels=lllite_conditioning_channels,
                lllite_rank=lllite_rank,
                condition_preprocessors=condition_preprocessors,
                condition_cache_mode=condition_cache_mode,
                conditioning_mode=conditioning_mode,
                outpaint_crop_min_area=outpaint_crop_min_area,
                outpaint_crop_max_area=outpaint_crop_max_area,
                outpaint_edge_anchor_prob=outpaint_edge_anchor_prob,
                outpaint_corner_anchor_prob=outpaint_corner_anchor_prob,
                outpaint_mask_channel=outpaint_mask_channel,
                outpaint_known_loss_weight=outpaint_known_loss_weight,
                outpaint_seam_loss_boost=outpaint_seam_loss_boost,
                outpaint_seam_ring_width=outpaint_seam_ring_width,
                outpaint_seam_grad_lambda=outpaint_seam_grad_lambda,
                outpaint_loss_normalize=outpaint_loss_normalize,
                outpaint_edge_feather_min_px=outpaint_edge_feather_min_px,
                outpaint_edge_feather_max_px=outpaint_edge_feather_max_px,
                learning_rate=train_config.get('lr', 1e-4),
                weight_dtype=weight_dtype,
                training_dtype=training_dtype,
                output_dtype=output_dtype,
                vae_dtype=vae_dtype,
                mixed_precision=mixed_precision,
                debug_vram=debug_vram,
                use_flash_attention=use_flash_attention,
                attention_backend=attention_backend,
                attention_impl=attention_impl,
                min_snr_gamma=min_snr_gamma,
                reconstruction_loss_weight=train_config.get('reconstruction_loss_weight',TRAINING_DEFAULTS['reconstruction_loss_weight']),
                blocks_to_swap=train_config.get('blocks_to_swap',TRAINING_DEFAULTS['blocks_to_swap']),
                use_pinned_memory=train_config.get('use_pinned_memory',TRAINING_DEFAULTS['use_pinned_memory']),
                num_optimizer_groups=train_config.get('num_optimizer_groups',TRAINING_DEFAULTS['num_optimizer_groups']),
                # Component-specific learning rates
                unet_lr=unet_lr,
                text_encoder_lr=train_config.get('text_encoder_lr',TRAINING_DEFAULTS['text_encoder_lr']),
                # Optimizer options and hyperparameters
                optimizer_cautious=optimizer_cautious,
                optimizer_beta1=optimizer_beta1,
                optimizer_beta2=optimizer_beta2,
                optimizer_epsilon=optimizer_epsilon,
                optimizer_weight_decay=optimizer_weight_decay,
                # Schedule-Free optimizer options
                optimizer_schedule_free=optimizer_schedule_free,
                optimizer_warmup_steps=optimizer_warmup_steps,
                optimizer_schedule_free_r=optimizer_schedule_free_r,
                optimizer_schedule_free_weight_lr_power=optimizer_schedule_free_weight_lr_power,
                optimizer_use_radam=optimizer_use_radam,
                optimizer_stochastic_rounding=optimizer_stochastic_rounding,
                # Prompt chunking settings
                prompt_chunking_mode=prompt_chunking_mode,
                max_prompt_chunks=max_prompt_chunks,
                # See LoRATrainer construction above for why this is needed.
                train_config=train_config,
            )

            optimizer_type = train_config.get('optimizer', 'adamw8bit')
            lr_scheduler_type = train_config.get('lr_scheduler', 'constant')

            # Validate Prediction Configuration
            from core.model_loader import ModelLoader
            model_type = ModelLoader.detect_model_type(run.base_model_path)
            model_pred_config = ModelLoader.detect_prediction_config(run.base_model_path, model_type)

            print(f"[TrainRunner] Model prediction configuration:")
            print(f"  Noise Process: {model_pred_config['noise_process']}")
            print(f"  Prediction Target: {model_pred_config['prediction_target']}")

            training_noise_process = train_config.get('noise_process', 'auto')
            training_prediction_target = train_config.get('prediction_target', 'auto')

            if training_noise_process == 'auto':
                training_noise_process = model_pred_config['noise_process']
            if training_prediction_target == 'auto':
                training_prediction_target = model_pred_config['prediction_target']

            trainer.noise_process = training_noise_process
            trainer.prediction_target = training_prediction_target

            _validate_latent_io(trainer, train_config)

            # Determine epochs or steps
            num_epochs = train_config.get('epochs', None)
            total_steps_config = train_config.get('steps', None)

            if num_epochs:
                print(f"[TrainRunner] Training for {num_epochs} epochs")
            elif total_steps_config:
                num_epochs = None  # Will be calculated by trainer
                print(f"[TrainRunner] Training for {total_steps_config} steps (epochs will be calculated by trainer)")
            else:
                num_epochs = 1

            progress_callback = make_training_progress_callback(
                progress_reporter, trainer)

            # Total steps callback
            def update_total_steps_callback(total_steps: int):
                print(f"[TrainRunner] Updating total_steps in DB: {total_steps}")
                run.total_steps = total_steps
                training_db.commit()

            run.status = "running"
            training_db.commit()
            print("[TrainRunner] Status updated to 'running'")

            sample_config = _resolve_training_sample_config(process_config, model_type)
            sample_prompts = sample_config["prompts"]

            # Legacy migration: if old-style sample_condition_image_path exists at sample level,
            # apply it to all prompts that don't have their own condition_image_path
            legacy_condition_path = process_config['sample'].get('sample_condition_image_path')
            if legacy_condition_path:
                print(f"[TrainRunner] Migrating legacy sample_condition_image_path to per-prompt format: {legacy_condition_path}")
                for prompt in sample_prompts:
                    if isinstance(prompt, dict) and not prompt.get('condition_image_path'):
                        prompt['condition_image_path'] = legacy_condition_path

            sample_guidance_scale = sample_config["guidance_scale"]
            sample_steps = sample_config["sample_steps"]
            sample_width = sample_config["width"]
            sample_height = sample_config["height"]
            sample_seed = sample_config["seed"]
            sample_sampler = sample_config["sampler"]
            sample_schedule_type = sample_config["schedule_type"]
            anima_sample_timestep_shift = sample_config["anima_timestep_shift"]
            sensenova_sample_timestep_shift = sample_config["sensenova_timestep_shift"]
            sensenova_sample_img_cfg_scale = sample_config["sensenova_img_cfg_scale"]
            sensenova_sample_cfg_norm = sample_config["sensenova_cfg_norm"]
            print(f"[TrainRunner] Sample generation config: width={sample_width}, height={sample_height}, guidance_scale={sample_guidance_scale}, sample_steps={sample_steps}, sampler={sample_sampler}, schedule_type={sample_schedule_type}, seed={sample_seed}")

            debug_latents = train_config.get('debug_latents', TRAINING_DEFAULTS['debug_latents'])
            debug_latents_every = train_config.get('debug_latents_every', TRAINING_DEFAULTS['debug_latents_every'])
            convergence_diagnostics_enable = train_config.get('convergence_diagnostics_enable', TRAINING_DEFAULTS['convergence_diagnostics_enable'])
            convergence_diagnostics_interval = train_config.get('convergence_diagnostics_interval', TRAINING_DEFAULTS['convergence_diagnostics_interval'])
            crop_decode_loss_enable = train_config.get('crop_decode_loss_enable', False)
            crop_decode_loss_weight = train_config.get('crop_decode_loss_weight', 0.0)
            crop_decode_loss_margin_cells = train_config.get('crop_decode_loss_margin_cells', 16)
            crop_decode_loss_out_cells = train_config.get('crop_decode_loss_out_cells', 32)
            crop_decode_loss_metric = train_config.get('crop_decode_loss_metric', 'lpips')
            crop_decode_loss_snr_range = train_config.get('crop_decode_loss_snr_range', '')


            enable_bucketing = train_config.get('enable_bucketing', False)
            base_resolutions = train_config.get('base_resolutions', [1024])

            _warn_removed_cache_keys(process_config)

            save_every_unit = process_config['save'].get('save_every_unit', 'steps')
            save_every = process_config['save'].get('save_every', 100)
            max_step_saves_to_keep = process_config['save'].get('max_step_saves_to_keep', 3)
            max_optimizer_saves_to_keep = process_config['save'].get(
                'max_optimizer_saves_to_keep', DEFAULT_MAX_OPTIMIZER_SAVES_TO_KEEP)

            save_every_n_steps = _resolve_save_every_n_steps(
                save_every_unit, save_every, len(dataset_items), train_config.get('batch_size', 1))
            if save_every_unit == 'epochs':
                print(f"[TrainRunner] Checkpoint cadence: every {save_every} completed epochs (initial estimate: {save_every_n_steps} steps)")

            print(f"[TrainRunner] Max step saves to keep: {max_step_saves_to_keep} "
                  f"(optimizer states: {max_optimizer_saves_to_keep})")

            # Get resume from checkpoint setting
            resume_from_checkpoint = train_config.get('resume_from_checkpoint')
            if resume_from_checkpoint:
                print(f"[TrainRunner] Resume from checkpoint: {resume_from_checkpoint}")

            text_encoding_mode = train_config.get('text_encoding_mode', 'swap_onthefly')
            text_encoding_swap_interval = train_config.get('text_encoding_swap_interval', 256)
            text_encoding_prefetch_depth = train_config.get('text_encoding_prefetch_depth', 4)

            latent_encoding_mode = train_config.get('latent_encoding_mode', 'swap_onthefly')
            latent_encoding_swap_interval = train_config.get('latent_encoding_swap_interval', TRAINING_DEFAULTS['latent_encoding_swap_interval'])

            # Get Multi Noise-Timestep (MNT) settings
            multi_noise_timesteps = train_config.get('multi_noise_timesteps', 1)
            multi_noise_mode = train_config.get('multi_noise_mode', 'independent')
            trajectory_blend_alpha = train_config.get('trajectory_blend_alpha', 0.7)
            timestep_sampling_config = train_config.get('timestep_sampling', None)

            from core.training.checkpoint_upload import configure as configure_upload
            configure_upload(trainer, process_config.get("save", {}))
            trainer.train(
                datasets=training_datasets,
                num_epochs=num_epochs if num_epochs else 1,
                total_steps=total_steps_config,
                batch_size=train_config.get('batch_size', 1),
                save_every_n_steps=save_every_n_steps,
                save_every_n_epochs=save_every if save_every_unit == "epochs" else 0,
                sample_every_n_steps=sample_config["sample_every"],
                sample_image_format=sample_config["image_format"],
                sample_prompts=sample_prompts,
                sample_guidance_scale=sample_guidance_scale,
                sample_steps=sample_steps,
                sample_width=sample_width,
                sample_height=sample_height,
                sample_seed=sample_seed,
                sample_sampler=sample_sampler,
                sample_schedule_type=sample_schedule_type,
                sample_cfg_schedule_type=sample_config["cfg_schedule_type"],
                sample_cfg_schedule_min=sample_config["cfg_schedule_min"],
                sample_cfg_schedule_max=sample_config["cfg_schedule_max"],
                sample_cfg_schedule_power=sample_config["cfg_schedule_power"],
                sample_cfg_rescale_snr_alpha=sample_config["cfg_rescale_snr_alpha"],
                sample_cfg_initial_update_enabled=sample_config["cfg_initial_update_enabled"],
                sample_cfg_initial_update_max_rms=sample_config["cfg_initial_update_max_rms"],
                sample_cfg_initial_update_sigma_min=sample_config["cfg_initial_update_sigma_min"],
                sample_cfg_guidance_interval_enabled=sample_config["cfg_guidance_interval_enabled"],
                sample_cfg_guidance_interval_sigma_max=sample_config["cfg_guidance_interval_sigma_max"],
                sample_dynamic_threshold_percentile=sample_config["dynamic_threshold_percentile"],
                sample_dynamic_threshold_mimic_scale=sample_config["dynamic_threshold_mimic_scale"],
                sample_nag_enable=sample_config["nag_enable"],
                sample_nag_scale=sample_config["nag_scale"],
                sample_nag_tau=sample_config["nag_tau"],
                sample_nag_alpha=sample_config["nag_alpha"],
                sample_nag_sigma_end=sample_config["nag_sigma_end"],
                sample_nag_negative_prompt=sample_config["nag_negative_prompt"],
                anima_sample_timestep_shift=anima_sample_timestep_shift,
                sensenova_sample_timestep_shift=sensenova_sample_timestep_shift,
                sensenova_sample_img_cfg_scale=sensenova_sample_img_cfg_scale,
                sensenova_sample_cfg_norm=sensenova_sample_cfg_norm,
                optimizer_type=optimizer_type,
                lr_scheduler_type=lr_scheduler_type,
                enable_bucketing=enable_bucketing,
                base_resolutions=base_resolutions,
                **_training_geometry_kwargs(trainer,train_config),
                gradient_accumulation_steps=train_config.get('gradient_accumulation_steps', 1),
                max_grad_norm=train_config.get('max_grad_norm', 1.0),
                debug_latents=debug_latents,
                debug_latents_every=debug_latents_every,
                convergence_diagnostics_enable=convergence_diagnostics_enable,
                convergence_diagnostics_interval=convergence_diagnostics_interval,
                crop_decode_loss_enable=crop_decode_loss_enable,
                crop_decode_loss_weight=crop_decode_loss_weight,
                crop_decode_loss_margin_cells=crop_decode_loss_margin_cells,
                crop_decode_loss_out_cells=crop_decode_loss_out_cells,
                crop_decode_loss_metric=crop_decode_loss_metric,
                crop_decode_loss_snr_range=crop_decode_loss_snr_range,
                progress_callback=progress_callback,
                update_total_steps_callback=update_total_steps_callback,
                run_id=run_id,
                resume_from_checkpoint=resume_from_checkpoint,
                max_step_saves_to_keep=max_step_saves_to_keep,
                max_optimizer_saves_to_keep=max_optimizer_saves_to_keep,
                text_encoding_mode=text_encoding_mode,
                text_encoding_swap_interval=text_encoding_swap_interval,
                text_encoding_prefetch_depth=text_encoding_prefetch_depth,
                latent_encoding_mode=latent_encoding_mode,
                latent_encoding_swap_interval=latent_encoding_swap_interval,
                use_reference_images=train_config.get('use_reference_images', TRAINING_DEFAULTS['use_reference_images']),
                train_vision_encoder=train_config.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder']),
                vision_encoder_path=train_config.get('vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path']),
                vision_encoder_lr=train_config.get('vision_encoder_lr', TRAINING_DEFAULTS['vision_encoder_lr']),
                gradient_routing_ve=train_config.get('gradient_routing_ve', TRAINING_DEFAULTS['gradient_routing_ve']),
                param_tracking=train_config.get('param_tracking', TRAINING_DEFAULTS['param_tracking']),
                param_tracking_interval=train_config.get('param_tracking_interval', TRAINING_DEFAULTS['param_tracking_interval']),
                priority_training=train_config.get('priority_training', TRAINING_DEFAULTS['priority_training']),
                multi_noise_timesteps=multi_noise_timesteps,
                multi_noise_mode=multi_noise_mode,
                trajectory_blend_alpha=trajectory_blend_alpha,
                timestep_sampling_config=timestep_sampling_config,
                **_training_order_kwargs(trainer,train_config,control=True),
                **(dict(use_reference_images=train_config.get('use_reference_images',TRAINING_DEFAULTS['use_reference_images']),
                    train_vision_encoder=train_config.get('train_vision_encoder',TRAINING_DEFAULTS['train_vision_encoder']),
                    vision_encoder_path=train_config.get('vision_encoder_path',TRAINING_DEFAULTS['vision_encoder_path']),
                    vision_encoder_lr=train_config.get('vision_encoder_lr',TRAINING_DEFAULTS['vision_encoder_lr']),
                    gradient_routing_ve=train_config.get('gradient_routing_ve',TRAINING_DEFAULTS['gradient_routing_ve']),
                    param_tracking=train_config.get('param_tracking',TRAINING_DEFAULTS['param_tracking']),
                    param_tracking_interval=train_config.get('param_tracking_interval',TRAINING_DEFAULTS['param_tracking_interval']))
                    if getattr(trainer,'is_moss_image',False) else {}),
                resume_dataset_change_policy=train_config.get("resume_dataset_change_policy", TRAINING_DEFAULTS["resume_dataset_change_policy"]),
            )

            print("[TrainRunner] Training completed successfully!")

            run.status = "completed"
            run.completed_at = datetime.utcnow()
            training_db.commit()

        elif network_type == 'vae_decoder':
            # Decoder-only VAE fine-tune (design.md Phase 1).
            #
            # This branch deliberately does NOT touch any of the diffusion
            # plumbing above it (dtype forcing, noise process/prediction target
            # detection, samplers, latent/TE caches): a VAE trainer has no
            # denoiser, no scheduler and no text encoder. It reuses only the
            # pieces that hang off the TrainingRun row -- the dataset items
            # already loaded above, the .stop_training sentinel, the checkpoint
            # routes and the TrainingMetrics chart channel.
            print("[TrainRunner] Training method: VAE decoder fine-tune")
            from core.training.vae.vae_config import (
                VaeConfigError, resolve_vae_training_config,
            )
            from core.training.vae.vae_trainer import VaeTrainer

            try:
                vae_cfg = resolve_vae_training_config(
                    process_config, base_model_path=run.base_model_path or "")
            except VaeConfigError as e:
                # A refused configuration is a user error, not a crash: report it
                # verbatim on the run so the UI shows the actionable message.
                print(f"[TrainRunner] VAE training config REFUSED: {e}")
                run.status = "failed"
                run.error_message = str(e)
                training_db.commit()
                sys.exit(1)

            print(f"[TrainRunner] VAE config: {vae_cfg}")

            # Flatten the dataset wrappers back into a plain item list; the VAE
            # dataset only needs image_path (train_runner.py:549-556).
            vae_items = [item for ds in training_datasets for item in ds.items]
            print(f"[TrainRunner] VAE training items: {len(vae_items)}")

            run.total_steps = int(vae_cfg["total_steps"])
            run.status = "running"
            training_db.commit()
            print("[TrainRunner] Status updated to 'running'")

            def vae_progress_callback(phase: str, step: int, total: int,
                                      epoch: int = 0, loss: float = None,
                                      lr: float = None):
                progress_reporter.publish(
                    phase, step, total, epoch, loss, lr)

            trainer = VaeTrainer(
                vae_cfg,
                output_dir=run.output_dir,
                run_name=run.run_name,
                run_id=run_id,
                progress_callback=vae_progress_callback,
            )
            try:
                from core.training.checkpoint_upload import configure as configure_upload
                configure_upload(trainer, process_config.get("save", {}))
                stopped = trainer.train(vae_items)
            finally:
                trainer.cleanup()

            if stopped:
                print("[TrainRunner] VAE training stopped by user")
                run.status = "stopped"
                run.phase_detail = "Stopped by user"
                run.completed_at = datetime.utcnow()
                training_db.commit()
            else:
                print("[TrainRunner] Training completed successfully!")
                run.status = "completed"
                run.completed_at = datetime.utcnow()
                training_db.commit()

        else:
            print(f"[TrainRunner] ERROR: Unsupported network type: {network_type}")
            sys.exit(1)

    except KeyboardInterrupt:
        # Scan and training stops share the same stopped status and exit code.
        print(f"[TrainRunner] Training stopped by user")

        run = training_db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        if run:
            run.status = "stopped"
            run.phase_detail = "Stopped by user"
            training_db.commit()
            stopped_status_saved = True

        # The parent distinguishes a user stop (2) from a failure (1).
        sys.exit(2)

    except Exception as e:
        print(f"[TrainRunner] ERROR: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()

        try:
            training_db.rollback()
            run = training_db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if run:
                run.status = "failed"
                run.error_message = str(e)
                training_db.commit()
        except Exception as status_error:
            training_db.rollback()
            print(f"[TrainRunner] WARNING: Could not persist failure status: {status_error}")

        sys.exit(1)

    finally:
        if progress_reporter is not None:
            progress_reporter.close()
        training_db.close()
        datasets_db.close()

        if log_file:
            print(f"[TrainRunner] Closing training log file...")
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()

        if stopped_status_saved:
            _stopped_worker_ready_to_exit = True


if __name__ == "__main__":
    main()
