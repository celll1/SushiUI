"""Tile-bounded fine graphs with a shared full-canvas hybrid middle stage."""
from dataclasses import dataclass

import torch

from .hybrid_modules import HybridExecution
from .hybrid_spec import legacy_topology, validate_hybrid_spec
from .runtime import run_rewired_stream


def stage_bounds(spec):
    spec = validate_hybrid_spec(spec)
    regions = spec['regions']
    if (len(spec['streams']) != 1 or len(regions) != 1 or spec.get('parent_grid')
            or spec.get('phase_regions') or spec.get('preserve_output')):
        raise ValueError('Stagewise execution requires one native hybrid middle region')
    region = regions[0]
    first, last = region['start_block'], region['end_block']
    count = spec['streams'][0]['block_count']
    if not 0 < first < last < count or region['down_factor'] != [2, 2]:
        raise ValueError('Stagewise execution requires fine stages around a 2x2 coarse region')
    for skip in spec['skips']:
        source, target = skip['source_after'], skip['destination_before']
        local = source < first and target >= last
        coarse = first <= source < target < last
        if not (local or coarse):
            raise ValueError('Stagewise skip crosses an unsupported stage boundary')
        if skip.get('storage', 'gpu') == 'recompute':
            raise ValueError('Stagewise retained inputs do not support skip encoder replay')
    return first, last, count


def _crop(value, box):
    return value[:, box.top:box.bottom, box.left:box.right]


def _assemble(values, boxes, shape):
    result = values[0].new_empty(shape)
    for value, box in zip(values, boxes, strict=True):
        result[:, box.top:box.bottom, box.left:box.right] = value
    return result


def _leaf(value):
    return None if value is None else value.detach().requires_grad_(value.requires_grad)


def _propagate(values, gradients):
    selected = [(v, g) for v, g in zip(values, gradients, strict=True)
                if v is not None and v.requires_grad and g is not None]
    if selected:
        torch.autograd.backward([v for v, _ in selected], [g for _, g in selected])


@dataclass
class Entry:
    output: torch.Tensor | None
    skips: dict
    leaves: dict | None = None


class StagewiseGraph:
    """Own one update's graphs; suffix losses are differentiated immediately."""
    def __init__(self, owner, hidden, conditions, boxes, callbacks, *, handoff=False, overlap=None):
        self.owner, self.callbacks = owner, callbacks
        self.bounds = stage_bounds(owner._residual_unet_spec)
        self.modules = owner.rewiring_modules
        if hidden.ndim != 4 or not hidden.shape[1] or not hidden.shape[2]:
            raise ValueError('Stagewise hidden input must be BHWD')
        self.height, self.width = hidden.shape[1:3]
        self.boxes = tuple(boxes)
        self._validate_boxes()
        if overlap is not None:
            if handoff or torch.is_grad_enabled():
                raise ValueError('Stagewise fine overlap requires inference')
            self.boxes = overlap.inputs
        self.original = (hidden, *conditions)
        self.handoff = handoff
        self.shared = tuple(_leaf(v) for v in self.original) if handoff else self.original
        self.closed = False
        self.next_tile = 0
        self.entries = []
        assembled = torch.zeros_like(hidden, dtype=torch.float32) if overlap is not None else None
        for index, box in enumerate(self.boxes):
            value, skips = self._run(_crop(self.shared[0], box), self.shared[1:], box,
                                     0, self.bounds[0])
            if overlap is not None:
                overlap.add_features(assembled, index, value)
            self.entries.append(Entry(value if overlap is None else None, skips))
        if overlap is None:
            assembled = _assemble([e.output.detach() if handoff else e.output for e in self.entries],
                                  self.boxes, hidden.shape)
        else:
            assembled = assembled.to(value.dtype)
            del value
        self.middle_input = _leaf(assembled).requires_grad_(True) if handoff else assembled
        middle, leftovers = self._run(self.middle_input, self.shared[1:], None,
                                      self.bounds[0], self.bounds[1])
        if leftovers:
            raise ValueError('Coarse skips must close inside the middle stage')
        self.middle = middle
        self.middle_leaf = _leaf(middle) if handoff else middle

    def _validate_boxes(self):
        if not self.boxes:
            raise ValueError('Stagewise execution requires supervised tiles')
        area = 0
        for i, box in enumerate(self.boxes):
            if (not 0 <= box.top < box.bottom <= self.height
                    or not 0 <= box.left < box.right <= self.width
                    or any(x % 2 for x in (box.top, box.left, box.bottom, box.right))):
                raise ValueError('Stagewise tiles must align to the 2x2 parent grid')
            for previous in self.boxes[:i]:
                if (max(box.top, previous.top) < min(box.bottom, previous.bottom)
                        and max(box.left, previous.left) < min(box.right, previous.right)):
                    raise ValueError('Stagewise tile cores must not overlap')
            area += box.height * box.width
        if area != self.height * self.width:
            raise ValueError('Stagewise tiles must cover the full canvas exactly once')

    def _run(self, hidden, conditions, box, first, last, skips=None):
        context, execute, coarse = self.callbacks(conditions, box)
        checkpoint = any(getattr(b, 'gradient_checkpoint_mode', 'none') != 'none'
                         for b in self.owner.blocks)
        offload = any(getattr(b, 'gradient_checkpoint_mode', 'none') in ('cpu_offload', 'async_cpu_offload')
                      for b in self.owner.blocks)
        execution = HybridExecution(self.modules, 'main', checkpoint_modules=checkpoint,
                                    checkpoint_offload=offload)
        execution.saved = {} if skips is None else dict(skips)
        h, w = hidden.shape[1:3]
        value = run_rewired_stream(hidden.reshape(hidden.shape[0], h*w, hidden.shape[-1]),
            legacy_topology(self.modules.declaration), 'main', h, w, 0, context,
            execute, coarse, extensions=execution, owner=self.owner,
            detail_condition=conditions[0].reshape(hidden.shape[0], -1, hidden.shape[-1]).mean(1),
            checkpoint_detail=checkpoint, _stage=(first, last))
        return value.reshape(hidden.shape), execution.saved

    def suffix(self, index, finish, *, rows=None):
        if self.closed:
            raise RuntimeError('Stagewise graphs have already been consumed')
        box = self.boxes[index]
        conditions = self.shared[1:]
        hidden = _crop(self.middle_leaf, box)
        entry = self.entries[index]
        if self.handoff:
            if entry.leaves is None:
                entry.leaves = {name: _leaf(value) for name, value in entry.skips.items()}
            skips = entry.leaves
        else:
            skips = entry.skips
        if rows is not None:
            hidden = hidden[rows]
            conditions = tuple(None if c is None else c[rows] for c in conditions)
            skips = {k:v[rows] for k,v in skips.items()}
        output, leftovers = self._run(hidden, conditions, box, self.bounds[1], self.bounds[2], skips)
        if leftovers:
            raise ValueError('Fine skips must close inside each suffix')
        return finish(output, box, conditions)

    def backward_tile(self, index, loss):
        if not self.handoff or self.closed or index != self.next_tile:
            raise RuntimeError('Stagewise suffix graphs must be consumed once in order')
        loss.backward()
        self.next_tile += 1

    def finish_backward(self):
        if not self.handoff or self.closed or self.next_tile != len(self.boxes):
            raise RuntimeError('All suffix losses must complete before stage handoff')
        _propagate([self.middle], [self.middle_leaf.grad])
        self.middle = self.middle_leaf = None
        for entry, box in zip(self.entries, self.boxes, strict=True):
            values = [entry.output, *entry.skips.values()]
            gradients = [None if self.middle_input.grad is None else _crop(self.middle_input.grad, box)]
            gradients += [entry.leaves[name].grad for name in entry.skips]
            _propagate(values, gradients)
            entry.output = None
            entry.skips.clear()
            entry.leaves = None
        _propagate(self.original, [None if v is None else v.grad for v in self.shared])
        self.entries.clear()
        self.middle_input = None
        self.original = self.shared = ()
        self.callbacks = None
        self.closed = True
