"""ACE Music V1 Flash plan-stage LoRA training (design: docs/plans/ACE_MUSIC_V1_FLASH_INTEGRATION.md §12)."""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import torch

ACE_MUSIC_TRAINING_PROTOCOL_VERSION = "ace-music-plan-v1"
LYRICS_CAPTION_TYPE = "lyrics"


def caption_types(train_config: dict) -> list[str]:
    """Caption types a plan example reads besides the training caption."""
    from core.models.ace_music.plan_training import META_CAPTION_TYPES
    from api.param_defaults import TRAINING_DEFAULTS
    plan_type = str(train_config.get("ace_music_plan_caption_type",
                                     TRAINING_DEFAULTS["ace_music_plan_caption_type"]) or "").strip()
    return list(dict.fromkeys([*META_CAPTION_TYPES, *([plan_type] if plan_type else [])]))


def load_components(trainer) -> None:
    """Load the language model and its tokenizer only; the DiT and decoder stay on disk."""
    from api.param_defaults import TRAINING_DEFAULTS
    config = trainer.config or {}
    objective = str(config.get("ace_music_training_objective", TRAINING_DEFAULTS["ace_music_training_objective"]))
    if objective != "plan":
        raise ValueError(f"ACE Music training objective {objective!r} is not available; only 'plan' is")
    if getattr(trainer, "trains_base_weights", False):
        raise ValueError("ACE Music trains plan-stage LoRA only; full fine-tuning is not implemented")
    if getattr(trainer, "train_text_encoder", False):
        raise ValueError("ACE Music's prompt is read by the language model being trained; "
                         "train_text_encoder must be false")
    if getattr(trainer, "attention_backend", "native") != "native":
        raise ValueError("ACE Music training supports native attention only")
    from core.models.ace_music.loader import LOOP_DEPTH, load_ace_music_lm
    components = load_ace_music_lm(trainer.model_path, trainer.weight_dtype, depth=LOOP_DEPTH)
    lm = components["lm"]
    trainer.transformer = lm
    trainer.transformer_original = lm
    trainer.tokenizer = components["lm_tokenizer"]
    trainer.vae = None
    trainer.text_encoder = None
    trainer.text_encoder_2 = None
    trainer.tokenizer_2 = None
    trainer.unet = None
    trainer.scheduler = None
    trainer.noise_scheduler = None
    trainer.vae_latent_channels = 128
    trainer.ace_music_model_identity = {**components["model_identity"], "loop_depth": LOOP_DEPTH}
    lm.requires_grad_(False)
    lm.gradient_checkpointing = bool(getattr(trainer, "gradient_checkpointing", False))
    lm.to(trainer.device)


def _caption(item: dict, caption_type: str) -> str:
    entry = (item.get("_captions_by_type") or {}).get(caption_type) or {}
    return str(entry.get("content") or "").strip()


def _unaugmented_caption(item: dict) -> str:
    """The training caption with only its deterministic processing: tag normalization and category order."""
    if "raw_caption" not in item:
        return str(item.get("caption") or "").strip()
    raw = str(item.get("raw_caption") or "")
    if not item.get("is_tags_format", True):
        return raw.strip()
    from core.training.caption_processor import process_caption, process_caption_with_tag_data
    config = item.get("_caption_processing_config") or {}
    deterministic = {"normalize_tags": config.get("normalize_tags", True),
                     "category_order": config.get("category_order")}
    try:
        tag_data = json.loads(item["tag_data"]) if item.get("tag_data") else None
    except ValueError:
        tag_data = None
    path = str(item.get("image_path") or "")
    if tag_data:
        return process_caption_with_tag_data(tag_data, 0, path, deterministic).strip()
    return process_caption(raw, 0, path, tag_group_dir=config.get("tag_group_dir", "taglist"),
                           **deterministic).strip()


def _item_fields(item: dict, plan_caption_type: str) -> dict:
    """Everything a plan example reads except the request caption, which caption augmentation varies."""
    from core.models.ace_music.plan_training import META_CAPTION_TYPES
    return {
        "caption": _unaugmented_caption(item),
        "lyrics": str(item.get(LYRICS_CAPTION_TYPE) or "").strip(),
        "plan_caption": _caption(item, plan_caption_type) if plan_caption_type else "",
        "duration": item.get("duration"),
        "meta": {key: _caption(item, key) for key in META_CAPTION_TYPES},
    }


def _item_name(item: dict) -> str:
    return str(item.get("audio_path") or item.get("image_path") or "")


def _use_abc(item: dict, epoch: int) -> bool:
    """The prompt's ``use_abc`` flag, split evenly and reproducibly per item and epoch.

    The plan never depends on the flag, and generation sends either value, so both prompts are trained.
    """
    return hashlib.sha256(f"{_item_name(item)}\0{epoch}".encode()).digest()[0] & 1 == 1


def prepare_plan_items(trainer, datasets, epoch: int = 0) -> list[dict]:
    """Build one epoch's plan examples from the items' current captions.

    The request is the processed caption, so tag shuffle and dropout augment it; the plan target is the
    unaugmented caption (or the plan caption type), so the model never learns to write a shuffled or
    dropped caption.
    """
    from api.param_defaults import TRAINING_DEFAULTS
    from core.models.ace_music.plan_training import build_plan_example
    plan_type = str((trainer.config or {}).get("ace_music_plan_caption_type",
                                               TRAINING_DEFAULTS["ace_music_plan_caption_type"]) or "").strip()
    examples, dropped, plan_captions, emptied = [], Counter(), 0, 0
    for dataset in datasets:
        for item in dataset.items:
            trainer._check_stop_requested()
            fields = _item_fields(item, plan_type)
            if not fields["caption"]:
                raise ValueError(f"ACE Music plan training needs a caption for {_item_name(item)}")
            request = str(item.get("caption") or "").strip()
            if not request:
                request = fields["caption"]
                emptied += 1
            duration = fields["duration"]
            try:
                example = build_plan_example(
                    trainer.tokenizer, caption=request, lyrics=fields["lyrics"],
                    plan_caption=fields["plan_caption"] or fields["caption"],
                    duration_seconds=float(duration) if duration is not None else None, meta=fields["meta"],
                    use_abc=_use_abc(item, epoch))
            except ValueError as exc:
                raise ValueError(f"{_item_name(item)}: {exc}") from exc
            dropped.update(example["dropped"])
            plan_captions += bool(fields["plan_caption"])
            examples.append(example)
    if not examples:
        raise ValueError("ACE Music plan training found no training examples")
    if plan_type:
        print(f"{trainer.log_prefix} ACE Music plan caption type {plan_type!r}: present on "
              f"{plan_captions} of {len(examples)} items; the others use the training caption")
    if emptied:
        print(f"{trainer.log_prefix} ACE Music: tag/token dropout emptied the request caption of {emptied} "
              f"item(s); they use the unaugmented caption this epoch")
    if dropped:
        summary = ", ".join(f"{key} on {count} item(s)" for key, count in sorted(dropped.items()))
        print(f"{trainer.log_prefix} ACE Music plan fields left out for unusable values: {summary}")
    return examples


def _refresh_examples(trainer, datasets, built_for: int):
    """Per-epoch caption reprocessing through the datasets' ``reload_for_epoch``; ``None`` keeps the examples."""
    state = {"epoch": built_for}

    def refresh(epoch):
        reloaded = False
        for dataset in datasets:
            if not hasattr(dataset, "reload_for_epoch"):
                continue
            items = dataset.reload_for_epoch(epoch_num=epoch, run_id=trainer.run_id)
            if items is not None:
                dataset.items = items
                reloaded = True
        if not reloaded and epoch == state["epoch"]:
            return None
        state["epoch"] = epoch
        return prepare_plan_items(trainer, datasets, epoch)
    return refresh


def _dataset_fingerprint(trainer, datasets) -> dict:
    from api.param_defaults import TRAINING_DEFAULTS
    plan_type = str((trainer.config or {}).get("ace_music_plan_caption_type",
                                               TRAINING_DEFAULTS["ace_music_plan_caption_type"]) or "").strip()
    rows = sorted(json.dumps([_item_name(item), _item_fields(item, plan_type)], sort_keys=True, default=str)
                  for dataset in datasets for item in dataset.items)
    digest = hashlib.sha256("\0".join(rows).encode()).hexdigest()
    return {"total_item_count": len(rows), "image_paths_hash": digest}


def _pad_id(tokenizer) -> int:
    pad = tokenizer.pad_token_id
    return int(pad if pad is not None else tokenizer.convert_tokens_to_ids("<|endoftext|>"))


def plan_step(lm, batch: dict) -> torch.Tensor:
    from core.models.ace_music.plan_training import plan_loss
    loss = plan_loss(lm, batch["input_ids"], batch["labels"])
    if not torch.isfinite(loss):
        raise FloatingPointError("ACE Music plan training produced a non-finite loss")
    return loss


def train_plan_loop(trainer, *, datasets, batch_size=1, gradient_accumulation_steps=1, **kwargs):
    """Token-native plan-stage loop; it never enters image/latent cache code."""
    from core.models.ace_music.plan_training import collate
    from core.training.concept_batch_order import ConceptOrderConfig
    from core.training.concept_support import validate_concept_order
    from core.training.ops.token_lm_loop import resume_adapter_weights, run_token_lm_loop
    from api.param_defaults import TRAINING_DEFAULTS
    config = trainer.config or {}
    concept = ConceptOrderConfig.parse(kwargs.pop("concept_batch_order", config.get("concept_batch_order")))
    validate_concept_order("ace_music", concept,
                           text_encoding_mode=config.get("text_encoding_mode", TRAINING_DEFAULTS["text_encoding_mode"]))
    if batch_size < 1 or gradient_accumulation_steps < 1:
        raise ValueError("ACE Music batch size and gradient accumulation must be positive")
    examples = prepare_plan_items(trainer, datasets)
    pad_id = _pad_id(trainer.tokenizer)

    def collate_batch(rows):
        input_ids, labels = collate(rows, pad_id)
        return {"input_ids": input_ids, "labels": labels}

    names = ("num_epochs", "total_steps", "save_every_n_steps", "max_grad_norm", "optimizer_type",
             "lr_scheduler_type", "progress_callback", "update_total_steps_callback", "resume_from_checkpoint",
             "max_step_saves_to_keep", "max_optimizer_saves_to_keep")
    return run_token_lm_loop(
        trainer, label="ACE Music", examples=examples, collate=collate_batch, compute_loss=plan_step,
        refresh_examples=_refresh_examples(trainer, datasets, built_for=0),
        datasets=datasets, dataset_fingerprint=_dataset_fingerprint(trainer, datasets),
        resume_weights=lambda request: resume_adapter_weights(trainer, request, label="ACE Music"),
        batch_size=batch_size, gradient_accumulation_steps=gradient_accumulation_steps,
        **{name: kwargs[name] for name in names if name in kwargs})
