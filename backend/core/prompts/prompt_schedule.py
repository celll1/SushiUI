"""Resolve prompt edits before tokenization and switch conditioning at step boundaries."""

import re
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Generic, NamedTuple, TypeVar

from .prompt_parser import prompt_has_negative_weight


_WHEN = re.compile(r"\s*(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*")


@dataclass(frozen=True)
class _Edit:
    step: int
    before: tuple
    after: tuple


def _parse(prompt: str, steps: int, boundaries: set[int]) -> tuple:
    # Only colons directly inside a balanced square group can delimit an edit.
    stack = [("", [[]])]
    start = 0
    index = 0
    while index < len(prompt):
        char = prompt[index]
        if char == "\\":
            index += 2
            continue
        opener, parts = stack[-1]
        if char in "[(":
            parts[-1].append(prompt[start:index])
            stack.append((char, [[]]))
        elif char == ":" and opener == "[":
            parts[-1].append(prompt[start:index])
            parts.append([])
        elif (opener, char) in (("[", "]"), ("(", ")")):
            parts[-1].append(prompt[start:index])
            stack.pop()
            when = "".join(parts[-1]) if len(parts) in (2, 3) and all(
                isinstance(node, str) for node in parts[-1]
            ) else ""
            if opener == "[" and _WHEN.fullmatch(when):
                value = Decimal(when.strip())
                step = int(value * steps if value < 1 else min(value, steps + 1))
                boundaries.add(step)
                before = tuple(parts[0]) if len(parts) == 3 else ()
                stack[-1][1][-1].append(_Edit(step, before, tuple(parts[-2])))
            else:
                stack[-1][1][-1].append(_group(opener, parts, char))
        else:
            index += 1
            continue
        index += 1
        start = index
    stack[-1][1][-1].append(prompt[start:])
    while len(stack) > 1:
        opener, parts = stack.pop()
        stack[-1][1][-1].append(_group(opener, parts, ""))
    return tuple(stack[0][1][0])


def _group(opener, parts, closer):
    nodes = [opener]
    for index, part in enumerate(parts):
        if index:
            nodes.append(":")
        nodes.extend(part)
    nodes.append(closer)
    return tuple(nodes)


def _render(nodes: tuple, step: int) -> str:
    fragments = []
    pending = list(reversed(nodes))
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            fragments.append(node)
        elif isinstance(node, _Edit):
            pending.extend(reversed(node.before if step < node.step else node.after))
        else:
            pending.extend(reversed(node))
    return "".join(fragments)


class PromptTexts(NamedTuple):
    positive: str
    negative: str
    nag_negative: str

    @property
    def has_negative_weight(self) -> bool:
        return any(prompt_has_negative_weight(text) for text in self)


T = TypeVar("T")
U = TypeVar("U")


@dataclass(frozen=True)
class StepSchedule(Generic[T]):
    """Values indexed by zero-based sampler step, with exclusive segment ends."""

    ends: tuple[int, ...]
    values: tuple[T, ...]

    def at_step(self, step: int) -> T:
        return self.values[self._index(step)]

    def _index(self, step: int) -> int:
        return min(bisect_right(self.ends, step), len(self.values) - 1)

    def map(self, encode: Callable[[T], U]) -> "StepSchedule[U]":
        encoded = {}
        for value in self.values:
            if value not in encoded:
                encoded[value] = encode(value)
        return StepSchedule(self.ends, tuple(encoded[value] for value in self.values))

    def cursor(self) -> "ConditioningCursor[T]":
        return ConditioningCursor(self)


class ConditioningCursor(Generic[T]):
    def __init__(self, schedule: StepSchedule[T]):
        self.schedule = schedule
        self.index = 0

    @property
    def current(self) -> T:
        return self.schedule.values[self.index]

    def advance(self, step: int, *caches) -> bool:
        index = self.schedule._index(step)
        if self.index == index:
            return False
        self.index = index
        for cache in caches:
            if cache is not None:
                cache.invalidate()
        return True


def build_prompt_schedule(
    steps: int, positive: str, negative: str = "", nag_negative: str = "",
) -> StepSchedule[PromptTexts]:
    """Build a joint schedule for the three text inputs used by conditioning."""
    boundaries = set()
    templates = tuple(_parse(text, steps, boundaries) for text in (positive, negative, nag_negative))
    ends = []
    values = []
    start = 0
    for end in [*sorted(boundary for boundary in boundaries if 0 < boundary < steps), steps]:
        texts = PromptTexts(*(_render(template, start) for template in templates))
        if values and texts == values[-1]:
            ends[-1] = end
        else:
            ends.append(end)
            values.append(texts)
        start = end
    return StepSchedule(tuple(ends), tuple(values))
