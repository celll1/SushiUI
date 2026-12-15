"""Training examples and loss for the ACE Music language model's plan stage.

The target is the plan exactly as the model writes it: ``<think>\\n`` + the YAML of its fields with sorted
keys and PyYAML's default folding + ``</think>``.
"""
from __future__ import annotations

import math
import re

import torch
import yaml
from torch.nn import functional as F

from .vendor import protocol as p

META_CAPTION_TYPES = ("bpm", "keyscale", "timesignature", "language")
KEYSCALE = re.compile(r"[A-G][#b♭♯]? +(major|minor)")


def plan_fields(caption: str, duration_seconds: float | None, meta: dict) -> tuple[dict, list[str]]:
    """Plan fields from an item's values; unusable values are dropped and named in the second result."""
    fields, dropped = {"caption": caption.strip()}, []
    if duration_seconds is not None and math.isfinite(duration_seconds) and duration_seconds > 0:
        fields["duration"] = min(p.MAX_DURATION_SECONDS, max(1, round(duration_seconds)))
    raw = {key: str(meta.get(key) or "").strip() for key in META_CAPTION_TYPES}
    if raw["bpm"]:
        try:
            bpm = float(raw["bpm"])
        except ValueError:
            bpm = float("nan")
        if math.isfinite(bpm) and 0 < bpm <= 300:
            fields["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
        else:
            dropped.append("bpm")
    if raw["keyscale"]:
        if KEYSCALE.fullmatch(raw["keyscale"]):
            note, mode = raw["keyscale"].split()
            fields["keyscale"] = f"{note[0]}{note[1:].replace('b', '♭').replace('♯', '#')} {mode}"
        else:
            dropped.append("keyscale")
    if raw["timesignature"]:
        if re.fullmatch(r"[1-9][0-9]?", raw["timesignature"]):
            fields["timesignature"] = int(raw["timesignature"])
        else:
            dropped.append("timesignature")
    if raw["language"]:
        if raw["language"] in p.TRAINING_LANGUAGES or raw["language"] in ("zxx", "unknown"):
            fields["language"] = raw["language"]
        else:
            dropped.append("language")
    return fields, dropped


def plan_text(fields: dict) -> str:
    return "<think>\n" + yaml.dump(fields, sort_keys=True, allow_unicode=True) + "</think>"


def build_plan_example(tokenizer, *, caption: str, lyrics: str, plan_caption: str | None, duration_seconds,
                       meta: dict, use_abc: bool = False) -> dict:
    """``input_ids`` of chat + plan with ``labels`` -100 over the chat; raises when the plan is too long."""
    if not caption.strip():
        raise ValueError("An ACE Music plan example needs a caption")
    fields, dropped = plan_fields(plan_caption or caption, duration_seconds, meta)
    chat = tokenizer.encode(p.chat_for(caption, lyrics or "", use_abc), add_special_tokens=False)
    target = tokenizer.encode(plan_text(fields), add_special_tokens=False)
    if len(target) > p.PLAN_TOKENS:
        raise ValueError(f"The plan has {len(target)} tokens; the plan stage writes at most {p.PLAN_TOKENS}")
    return {"input_ids": chat + target, "labels": [-100] * len(chat) + target, "dropped": dropped,
            "fields": fields}


def collate(examples: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded batch; padding sits after every real token, so causal rows are unaffected."""
    length = max(len(example["input_ids"]) for example in examples)
    ids = torch.full((len(examples), length), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), length), -100, dtype=torch.long)
    for row, example in enumerate(examples):
        count = len(example["input_ids"])
        ids[row, :count] = torch.tensor(example["input_ids"])
        labels[row, :count] = torch.tensor(example["labels"])
    return ids, labels


def plan_loss(lm, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross-entropy over the labelled positions; logits only where a label follows."""
    hidden = lm(input_ids)
    targets = labels[:, 1:]
    rows, cols = (targets != -100).nonzero(as_tuple=True)
    logits = lm.logits(hidden[:, :-1][rows, cols]).float()
    return F.cross_entropy(logits, targets[rows, cols])
