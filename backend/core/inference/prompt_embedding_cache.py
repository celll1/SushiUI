"""Small CPU LRU for generation prompt-conditioning tensors."""

from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from typing import Any, Hashable
import weakref

import torch


def move_conditioning(value: Any, device: str | torch.device, *, copy=False) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, copy=copy)
    if isinstance(value, dict):
        return {key: move_conditioning(item, device, copy=copy) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(move_conditioning(item, device, copy=copy) for item in value)
    if isinstance(value, list):
        return [move_conditioning(item, device, copy=copy) for item in value]
    return value


def encode_conditioning_schedule(schedule, encode):
    if len(schedule.values) == 1:
        return schedule.map(encode)
    return schedule.map(lambda texts: move_conditioning(encode(texts), "cpu"))


class PromptEmbeddingCache:
    """Bounded cache isolated by the live text-encoder object.

    The weak reference prevents cached tensors from extending a model's
    lifetime. Callers still provide a complete, architecture-specific key for
    every conditioning input that can change an embedding.
    """

    def __init__(self, max_entries: int = 16):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self._entries: OrderedDict[
            tuple[int, Hashable], tuple[weakref.ReferenceType, Any]
        ] = OrderedDict()
        self._lock = RLock()

    def get(
        self,
        encoder: object,
        key: Hashable,
        device: str | torch.device,
    ) -> tuple[Any, bool]:
        entry_key = (id(encoder), key)
        with self._lock:
            entry = self._entries.get(entry_key)
            if entry is None:
                return None, False
            encoder_ref, stored = entry
            if encoder_ref() is not encoder:
                del self._entries[entry_key]
                return None, False
            self._entries.move_to_end(entry_key)
            return move_conditioning(stored, device, copy=True), True

    def contains(self, encoder: object, key: Hashable) -> bool:
        entry_key = (id(encoder), key)
        with self._lock:
            entry = self._entries.get(entry_key)
            if entry is None:
                return False
            encoder_ref, _stored = entry
            if encoder_ref() is not encoder:
                del self._entries[entry_key]
                return False
            return True

    def put(self, encoder: object, key: Hashable, value: Any) -> None:
        entry_key = (id(encoder), key)
        stored = move_conditioning(value, "cpu", copy=True)
        cache_ref = weakref.ref(self)
        def remove_dead_owner(dead_ref, owner_id=id(encoder)):
            cache = cache_ref()
            if cache is not None:
                cache._remove_owner(owner_id, dead_ref)

        with self._lock:
            self._entries[entry_key] = (weakref.ref(encoder, remove_dead_owner), stored)
            self._entries.move_to_end(entry_key)
            dead = [item_key for item_key, (ref, _value) in self._entries.items()
                    if ref() is None]
            for item_key in dead:
                self._entries.pop(item_key, None)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def _remove_owner(self, owner_id: int, dead_ref: weakref.ReferenceType) -> None:
        with self._lock:
            stale = [
                key for key, (encoder_ref, _value) in self._entries.items()
                if key[0] == owner_id and encoder_ref is dead_ref
            ]
            for key in stale:
                self._entries.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


generation_prompt_cache = PromptEmbeddingCache(max_entries=8)


def tokenizer_cache_key(tokenizer: object) -> tuple:
    """Stable tokenizer settings that affect token IDs and prompt templates."""
    try:
        tokenizer_length = len(tokenizer)
    except (TypeError, AttributeError):
        tokenizer_length = None
    return (
        type(tokenizer).__module__,
        type(tokenizer).__qualname__,
        str(getattr(tokenizer, "name_or_path", "")),
        getattr(tokenizer, "vocab_size", None),
        tokenizer_length,
        getattr(tokenizer, "model_max_length", None),
        str(getattr(tokenizer, "chat_template", "")),
    )


def conditioning_cache_key(
    namespace: str,
    model_key: str | None,
    tokenizer: object,
    device: str | torch.device,
    dtype: torch.dtype,
    *conditioning_parts: Hashable,
) -> tuple:
    """Common identity envelope around architecture-specific conditioning inputs."""
    return (
        namespace,
        model_key,
        tokenizer_cache_key(tokenizer),
        str(device),
        str(dtype),
        conditioning_parts,
    )
