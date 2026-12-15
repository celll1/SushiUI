"""YuE2 Phase-A score-planner training contracts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import hashlib
import re

import torch

from core.models.yue2.vendor.protocol import ABC_END, ABC_START, CONTEXT, EOD, SongRequest


YUE2_TRAINING_PROTOCOL_VERSION = "yue2-abc-ar-v1"


@dataclass(frozen=True)
class YuE2ARExample:
    input_ids: torch.LongTensor
    labels: torch.LongTensor
    attention_mask: torch.LongTensor
    target_tokens: int


def build_abc_ar_example(
    tokenizer,
    *,
    style: str,
    lyrics: str,
    abc: str,
    cot: str = "full",
    context: int = CONTEXT,
    allow_truncated_targets: bool = False,
) -> YuE2ARExample:
    """Build native protocol tokens and supervise only ABC content plus ABC_END."""
    if cot not in {"full", "melody"}:
        raise ValueError("YuE2 abc_ar training requires cot='full' or 'melody'")
    if not isinstance(style, str) or not style.strip():
        raise ValueError("YuE2 abc_ar training requires a non-empty style")
    if not isinstance(lyrics, str) or not lyrics.strip():
        raise ValueError("YuE2 abc_ar training requires non-empty structured lyrics")
    if not isinstance(abc, str) or not abc.strip():
        raise ValueError("YuE2 abc_ar training requires a non-empty ABC score")
    request = SongRequest(style=style.strip(), lyrics=lyrics.strip(), cot=cot)
    prefix = [EOD] + list(tokenizer.encode(request.text())) + [ABC_START]
    target = list(tokenizer.encode(abc.strip())) + [ABC_END]
    if any(type(token) is not int or not 0 <= token < EOD for token in target[:-1]):
        raise ValueError("ABC token IDs must remain inside the ordinary text vocabulary")
    available = context - len(prefix)
    if available < 1:
        raise ValueError("YuE2 conditioning prefix leaves no room for an ABC target")
    if len(target) > available:
        if not allow_truncated_targets:
            raise ValueError(
                f"YuE2 ABC target exceeds context ({len(prefix)} prefix + {len(target)} target > {context})"
            )
        target = target[:available]
        target[-1] = ABC_END
    ids = torch.tensor(prefix + target, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    labels[len(prefix):] = ids[len(prefix):]
    return YuE2ARExample(ids, labels, torch.ones_like(ids), len(target))


def collate_abc_ar(examples: Sequence[YuE2ARExample], pad_token_id: int = EOD) -> dict[str, torch.Tensor]:
    if not examples:
        raise ValueError("Cannot collate an empty YuE2 batch")
    longest = max(example.input_ids.numel() for example in examples)
    batch = len(examples)
    input_ids = torch.full((batch, longest), pad_token_id, dtype=torch.long)
    labels = torch.full((batch, longest), -100, dtype=torch.long)
    attention_mask = torch.zeros((batch, longest), dtype=torch.long)
    for row, example in enumerate(examples):
        length = example.input_ids.numel()
        input_ids[row, :length] = example.input_ids
        labels[row, :length] = example.labels
        attention_mask[row, :length] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def train_abc_ar_step(transformer, batch: dict[str, torch.Tensor]):
    """Run the ordinary causal-LM loss without cache or NAR/VAE work."""
    output = transformer(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        use_cache=False,
        logits_to_keep=0,
        return_dict=True,
    )
    if output.loss is None or not torch.isfinite(output.loss):
        raise FloatingPointError("YuE2 abc_ar produced a non-finite loss")
    return output.loss


def load_components(trainer) -> None:
    """Load the complete single file and stage only the AR planner on device."""
    objective = str((trainer.config or {}).get("yue2_training_objective", "abc_ar"))
    if objective != "abc_ar":
        raise ValueError(
            f"YuE2 objective {objective!r} is not released yet; Phase A supports only 'abc_ar'"
        )
    if getattr(trainer, "train_text_encoder", False):
        raise ValueError("YuE2 embeds its tokenizer/AR model; train_text_encoder must be false")
    from core.models.yue2.loader import load_yue2_from_path

    components = load_yue2_from_path(trainer.model_path, trainer.weight_dtype)
    trainer.transformer = components["transformer"]
    trainer.transformer_original = trainer.transformer
    trainer.tokenizer = components["tokenizer"]
    full_finetune = bool(getattr(trainer, "trains_base_weights", False))
    trainer.yue2_frozen_vae = components["vae"] if full_finetune else None
    trainer.vae = None
    trainer.text_encoder = None
    trainer.text_encoder_2 = None
    trainer.tokenizer_2 = None
    trainer.unet = None
    trainer.scheduler = None
    trainer.noise_scheduler = None
    trainer.vae_latent_channels = 64
    trainer.yue2_model_identity = components["model_identity"]
    trainer.transformer.requires_grad_(False)
    if getattr(trainer, "gradient_checkpointing", False):
        trainer.transformer.gradient_checkpointing_enable()
    # The complete file is resumable, but abc_ar never executes NAR or VAE.
    from core.models.yue2.pipeline import ar_modules, move
    move(ar_modules(trainer.transformer), trainer.device)


def _abc_path(item: dict) -> Path:
    source = Path(item.get("audio_path") or item.get("image_path") or "")
    if source.suffix.lower() == ".abc":
        return source
    return source.with_suffix(".abc")


def prepare_abc_items(trainer, datasets) -> list[YuE2ARExample]:
    """Resolve dataset rows into immutable native-token examples before training."""
    examples: list[YuE2ARExample] = []
    allow_truncated = bool((trainer.config or {}).get("yue2_allow_truncated_targets", False))
    cot = str((trainer.config or {}).get("yue2_abc_mode", "full"))
    for dataset in datasets:
        for item in dataset.items:
            trainer._check_stop_requested()
            score = _abc_path(item)
            if not score.is_file():
                raise ValueError(f"YuE2 abc_ar requires sibling ABC score: {score}")
            sidecar = score.with_suffix(".yue2.json")
            if sidecar.is_file() and not allow_truncated:
                import json
                try:
                    truncated = json.loads(sidecar.read_text(encoding="utf-8")).get("truncated", {})
                except (OSError, ValueError) as exc:
                    raise ValueError(f"Invalid YuE2 sidecar beside {score}") from exc
                if truncated.get("abc"):
                    raise ValueError(
                        f"YuE2 ABC target was truncated during generation: {score}; "
                        "set yue2_allow_truncated_targets only after reviewing it"
                    )
            examples.append(build_abc_ar_example(
                trainer.tokenizer,
                style=str(item.get("caption") or ""),
                lyrics=str(item.get("lyrics") or ""),
                abc=score.read_text(encoding="utf-8-sig"),
                cot=cot,
                allow_truncated_targets=allow_truncated,
            ))
    if not examples:
        raise ValueError("YuE2 abc_ar found no training examples")
    return examples


def _dataset_fingerprint(datasets) -> dict:
    from core.training.caption_processor import unaugmented_item_caption
    rows = []
    for dataset in datasets:
        for item in dataset.items:
            score = _abc_path(item).resolve()
            content = hashlib.sha256(score.read_bytes()).hexdigest()
            rows.append("\0".join((str(score), content, unaugmented_item_caption(item),
                                     str(item.get("lyrics") or ""))))
    rows.sort()
    digest = hashlib.sha256("\0".join(rows).encode()).hexdigest()
    return {"total_item_count": len(rows), "image_paths_hash": digest}


def _resume_weights(trainer, resume_from_checkpoint):
    if not getattr(trainer, "trains_base_weights", False):
        from core.training.ops.token_lm_loop import resume_adapter_weights
        return resume_adapter_weights(trainer, resume_from_checkpoint, label="YuE2")
    loaded = Path(getattr(trainer, "_loaded_checkpoint_path", "") or "")
    if not loaded.is_file():
        raise ValueError("YuE2 full-finetune resume was not loaded as the base model")
    match = re.search(r"_step_(\d+)", loaded.name)
    if match is None:
        raise ValueError(f"Cannot determine YuE2 resume step from {loaded.name}")
    from safetensors import safe_open
    with safe_open(loaded, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    if metadata.get("yue2_training_scope") != "abc_ar_full" \
            or metadata.get("yue2_training_protocol") != YUE2_TRAINING_PROTOCOL_VERSION:
        raise ValueError("YuE2 full-finetune resume checkpoint has an incompatible contract")
    return int(match.group(1))


def train_abc_ar_loop(trainer, *, datasets, batch_size=1, gradient_accumulation_steps=1,
                      optimizer_type="adamw", **kwargs):
    """Token-native ABC planner loop; it never enters image/latent cache code."""
    from core.training.concept_batch_order import ConceptOrderConfig
    from core.training.concept_support import validate_concept_order
    from core.training.ops.token_lm_loop import reload_datasets, run_token_lm_loop
    from api.param_defaults import TRAINING_DEFAULTS
    concept = ConceptOrderConfig.parse(kwargs.pop("concept_batch_order", (trainer.config or {}).get("concept_batch_order")))
    validate_concept_order("yue2", concept,
        text_encoding_mode=(trainer.config or {}).get("text_encoding_mode", TRAINING_DEFAULTS["text_encoding_mode"]))
    if batch_size < 1 or gradient_accumulation_steps < 1:
        raise ValueError("YuE2 batch size and gradient accumulation must be positive")
    if getattr(trainer, "trains_base_weights", False):
        if batch_size != 1:
            raise ValueError("YuE2 full_finetune requires physical batch_size=1")
        allowed = {"adamw8bit", "adamw8bit_ringbuffer", "lion8bit_ringbuffer", "adafactor"}
        if str(optimizer_type).lower() not in allowed:
            raise ValueError(
                f"YuE2 full_finetune requires a memory-bounded optimizer; got {optimizer_type!r}"
            )
    examples = prepare_abc_items(trainer, datasets)
    loop_args = {name: kwargs[name] for name in _LOOP_ARGUMENTS if name in kwargs}
    return run_token_lm_loop(
        trainer, label="YuE2", examples=examples, collate=collate_abc_ar, compute_loss=train_abc_ar_step,
        datasets=datasets, dataset_fingerprint=_dataset_fingerprint(datasets),
        refresh_examples=lambda epoch: (prepare_abc_items(trainer, datasets)
                                        if reload_datasets(trainer, datasets, epoch) else None),
        resume_weights=lambda request: _resume_weights(trainer, request),
        batch_size=batch_size, gradient_accumulation_steps=gradient_accumulation_steps,
        optimizer_type=optimizer_type, **loop_args)


_LOOP_ARGUMENTS = ("num_epochs", "total_steps", "save_every_n_steps", "max_grad_norm", "lr_scheduler_type",
                   "progress_callback", "update_total_steps_callback", "resume_from_checkpoint",
                   "max_step_saves_to_keep", "max_optimizer_saves_to_keep")
