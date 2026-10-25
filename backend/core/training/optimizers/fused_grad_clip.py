"""Per-parameter outlier clipping for fused and ordinary optimizer steps.

``max_grad_norm`` is a GLOBAL norm: it needs every gradient in hand before it can
scale any of them. The fused backward pass applies each parameter's update as
soon as that parameter's gradient exists, so the global norm is not knowable in
time and the trainer sets ``max_grad_norm=0.0`` there -- no clipping at all.

What IS knowable inside the hook is the parameter's own complete gradient. This
clips against that parameter's own running scale rather than an absolute number
the operator would have to guess, because the failure it addresses is relative:
a gradient thousands of times the usual one. On ordinary steps it precedes
the independent global-norm clip.

It matters for a sign-based optimizer too. Lion's step size is already bounded
by the learning rate, but its MOMENTUM is not: ``m <- b2*m + (1-b2)*g`` at
b2=0.99 carries an outlier for the several hundred steps it takes to decay, and
the sign of every update in that window follows it.

Two rules the hot path is built on:

* nothing may leave the device. A ``.item()`` here is one host sync per
  parameter per step, inside the backward pass;
* reuse the norm accumulator's reduction when available; only the final scale
  touches the full gradient again. Cold-start and safe-division decisions stay
  in device scalar operations. Their GPU launch cost is workload-dependent.
"""

from typing import Dict, List, Optional

import torch

CLIPPER_ATTR = "_sushiui_fused_grad_clip"

#: EMA decay for a parameter's running gradient scale. Not a served parameter:
#: the scale it tracks moves on the timescale of training, not of a run's
#: configuration, and a second knob here would only be another number to guess.
_SCALE_DECAY = 0.99

def _nonzero_denominator(value):
    return torch.where(value > 0, value, torch.ones_like(value))


class FusedGradClipper:
    """Clips each parameter's gradient to ``factor`` x its own running scale.

    One instance per run, attached to the optimizer (the only object in scope at
    all four fused hook sites -- see ``fused_grad_norm.attach_grad_observer``).
    """

    def __init__(self, factor: float, warmup_steps: int,
                 decay: float = _SCALE_DECAY, monitor_only: bool = False):
        if not factor > 0 and not monitor_only:
            raise ValueError(
                f"a fused gradient clip needs a positive factor, got {factor!r} "
                f"(0 means the feature is off and no clipper is built)")
        self.factor = float(factor)
        self.monitor_only = bool(monitor_only)
        # Architecture runtime hooks may preserve named scales across resume.
        self.warmup_steps = max(0, int(warmup_steps))
        self.decay = float(decay)
        # id(param) -> (running scale, updates seen). The scale is a 0-dim
        # device tensor so the hot path never leaves the device.
        self._scale: Dict[int, torch.Tensor] = {}
        self._seen: Dict[int, int] = {}
        # id(param) -> a stable small integer, so the worst offender can be
        # named from an argmax without a per-parameter host sync.
        self._index: Dict[int, int] = {}
        self._names: List[str] = []
        self._clipped: Optional[torch.Tensor] = None
        self._worst_ratio: Optional[torch.Tensor] = None
        self._worst_index: Optional[torch.Tensor] = None
        self._observed: List[tuple] = []

    def reset_scales(self) -> None:
        """Forget every running scale, restarting warmup for all parameters.

        For a caller that has just changed what the gradients mean -- ReLoRA
        merges its adapters into the base and re-initialises them.
        """
        self._scale.clear()
        self._seen.clear()

    def name_parameters(self, names_by_id: Dict[int, str]) -> None:
        """Give the clipper the parameter names it reports offenders by."""
        for key, name in names_by_id.items():
            if key not in self._index:
                self._index[key] = len(self._names)
                self._names.append(name)

    def _slot(self, param: torch.nn.Parameter) -> int:
        key = id(param)
        index = self._index.get(key)
        if index is None:
            index = len(self._names)
            self._index[key] = index
            self._names.append(f"<unnamed parameter {index}>")
        return index

    def _reset_counters(self, device: torch.device) -> None:
        self._clipped = torch.zeros((), dtype=torch.float32, device=device)
        self._worst_ratio = torch.zeros((), dtype=torch.float32, device=device)
        self._worst_index = torch.full((), -1.0, dtype=torch.float32, device=device)

    @staticmethod
    def _recorded_norm(optimizer, param) -> Optional[torch.Tensor]:
        """This step's norm from the grad-norm accumulator, if it took one.

        Both readers run at the same four hook sites and the recorder runs
        first, so on a step it is enabled the reduction has already happened;
        repeating it is a second full pass over the gradient for no new
        information. Returns None when the accumulator is off for this step.
        """
        if optimizer is None:
            return None
        from .fused_grad_norm import get_grad_norm_accumulator

        accumulator = get_grad_norm_accumulator(optimizer)
        if accumulator is None or not accumulator.enabled:
            return None
        raw = getattr(accumulator, "raw_norm", None)
        norm = raw(param) if callable(raw) else None
        if norm is not None:
            return norm
        square = accumulator.squared(param)
        return None if square is None else square.sqrt().to(dtype=torch.float32)

    def clip(self, param: torch.nn.Parameter, optimizer=None) -> None:
        """Scale ``param.grad`` down if it is an outlier for this parameter.

        Called from the fused hooks with the gradient complete and before the
        update. In place, and device-resident throughout.
        """
        grad = param.grad
        if grad is None:
            return
        key = id(param)
        norm = self._recorded_norm(optimizer, param)
        if norm is None:
            from .fused_grad_norm import gradient_norm
            norm = gradient_norm(grad)
        scale = self._scale.get(key)
        if scale is None:
            scale = norm.detach().clone()
            self._scale[key] = scale
            self._seen[key] = 1
            self._observed.append((self._slot(param), norm.detach(),
                                   torch.ones_like(norm)))
            return
        seen = self._seen[key] = self._seen.get(key, 0) + 1
        # Zero-initialized branches need their first nonzero gradient to learn a scale.
        unseeded = scale == 0
        scale.copy_(torch.where(unseeded, norm, scale))
        ratio = norm / _nonzero_denominator(scale)
        self._observed.append((self._slot(param), norm.detach(), ratio.detach()))
        if self.monitor_only:
            scale.mul_(self.decay).add_(norm, alpha=1.0 - self.decay)
            return
        if seen <= self.warmup_steps:
            # Still learning what "usual" is for this parameter. Clipping
            # against a scale built from a handful of gradients would be
            # clipping against noise.
            scale.mul_(self.decay).add_(norm, alpha=1.0 - self.decay)
            return

        if self._clipped is None:
            self._reset_counters(norm.device)
        previous = scale.clone()
        threshold = previous.mul(self.factor)
        ratio = norm / _nonzero_denominator(previous)
        # <= 1 leaves the gradient untouched; the multiply is unconditional so
        # no branch here can force a host sync.
        factor = (threshold / _nonzero_denominator(norm)).clamp(max=1.0)
        factor = torch.where(unseeded | (norm == 0), torch.ones_like(factor), factor)
        grad.mul_(factor.to(grad.dtype))

        was_clipped = (factor < 1.0).to(torch.float32)
        self._clipped.add_(was_clipped)
        spike = ratio.mul_(was_clipped)
        beat = (spike > self._worst_ratio).to(torch.float32)
        self._worst_index.mul_(1.0 - beat).add_(beat, alpha=float(self._slot(param)))
        torch.maximum(self._worst_ratio, spike, out=self._worst_ratio)
        # A clipped step contributes the PREVIOUS scale, not the threshold it was
        # cut to. Feeding the threshold back in would multiply the scale by
        # (decay + (1-decay)*factor) on every clipped step -- 1.07x at the
        # defaults -- so a sustained burst would walk the bar up behind itself
        # and defeat the clip in a few hundred steps. This way a burst leaves the
        # scale flat, while an unclipped gradient still tracks it in both
        # directions.
        contribution = previous.sub_(norm).mul_(was_clipped).add_(norm)
        scale.mul_(self.decay).add_(contribution, alpha=1.0 - self.decay)

    def clip_many(self, parameters, optimizer) -> bool:
        """Batch ordinary CUDA scalar work; return False for the sequential path."""
        from .fused_grad_norm import get_grad_norm_accumulator

        params = [p for p in parameters if p.grad is not None]
        if not params:
            return True
        accumulator = get_grad_norm_accumulator(optimizer)
        if (self.monitor_only or accumulator is None
                or not getattr(accumulator, '_ordinary_finite', False)
                or len({id(p) for p in params}) != len(params)):
            return False
        device = params[0].grad.device
        if device.type != 'cuda' or any(
                p.grad.device != device or p.grad.layout != torch.strided
                or id(p) not in self._scale for p in params):
            return False
        if (any(self._scale[id(p)].device != device for p in params)
                or len({p.grad.untyped_storage().data_ptr() for p in params}) != len(params)):
            return False
        seen = [self._seen.get(id(p), 0) + 1 for p in params]
        phases = {count > self.warmup_steps for count in seen}
        if len(phases) != 1:
            return False
        norms = [accumulator.raw_norm(p) for p in params]
        if any(norm is None for norm in norms):
            return False
        norm = torch.stack(norms)
        scale = torch.stack([self._scale[id(p)] for p in params])
        unseeded = scale == 0
        scale = torch.where(unseeded, norm, scale)
        ratio = norm / _nonzero_denominator(scale)
        slots = [self._slot(p) for p in params]
        self._observed.extend((slot, value.detach(), relative.detach())
                              for slot, value, relative in zip(slots, norms, ratio.unbind()))
        if next(iter(phases)):
            if self._clipped is None:
                self._reset_counters(device)
            previous = scale.clone()
            threshold = previous.mul(self.factor)
            factor = (threshold / _nonzero_denominator(norm)).clamp(max=1.0)
            factor = torch.where(unseeded | (norm == 0), torch.ones_like(factor), factor)
            torch._foreach_mul_([p.grad for p in params],
                               [value.to(p.grad.dtype) for p, value in zip(params, factor.unbind())])
            was_clipped = (factor < 1.0).to(torch.float32)
            self._clipped.add_(was_clipped.sum())
            spike = ratio.mul(was_clipped)
            worst, index = spike.max(dim=0)
            beat = (worst > self._worst_ratio).to(torch.float32)
            slot_values = torch.tensor(slots, dtype=torch.float32, device=device)
            self._worst_index.mul_(1.0 - beat).add_(slot_values[index] * beat)
            torch.maximum(self._worst_ratio, worst, out=self._worst_ratio)
            contribution = previous.sub_(norm).mul_(was_clipped).add_(norm)
            scale.mul_(self.decay).add_(contribution, alpha=1.0 - self.decay)
        else:
            scale.mul_(self.decay).add_(norm, alpha=1.0 - self.decay)
        for param, value, count in zip(params, scale.unbind(), seen):
            self._scale[id(param)] = value
            self._seen[id(param)] = count
        return True

    def take_step_summary(self, *, include_topk: bool = False) -> Optional[Dict[str, object]]:
        """What this step clipped or observed, then reset.

        Returns None when nothing was clipped, which is the case on every step
        of a healthy run.
        """
        observations = self._observed
        self._observed = []
        topk = None
        if include_topk and observations:
            values = torch.stack([torch.stack((norm, ratio))
                                  for _, norm, ratio in observations]).float().cpu().tolist()
            rows = [dict(parameter=self._names[index], norm=pair[0], ratio=pair[1])
                    for (index, _, _), pair in zip(observations, values)]
            topk = {
                "by_norm": sorted(rows, key=lambda row: row["norm"], reverse=True)[:5],
                "by_ratio": sorted(rows, key=lambda row: row["ratio"], reverse=True)[:5],
            }
        if self._clipped is None:
            return {"pre_clip_top_parameters": topk} if topk is not None else None
        counters = torch.stack([self._clipped, self._worst_ratio, self._worst_index])
        self._clipped = None
        self._worst_ratio = None
        self._worst_index = None
        clipped, worst_ratio, worst_index = counters.tolist()
        if clipped <= 0:
            return {"pre_clip_top_parameters": topk} if topk is not None else None
        index = int(worst_index)
        result = {
            "clipped_parameters": int(clipped),
            "worst_ratio": float(worst_ratio),
            "worst_parameter": (self._names[index]
                                if 0 <= index < len(self._names) else None),
        }
        if topk is not None:
            result["pre_clip_top_parameters"] = topk
        return result


def attach_fused_grad_clipper(optimizer, clipper: Optional[FusedGradClipper]) -> None:
    setattr(optimizer, CLIPPER_ATTR, clipper)


def get_fused_grad_clipper(optimizer) -> Optional[FusedGradClipper]:
    return getattr(optimizer, CLIPPER_ATTR, None)


def apply_fused_grad_clip(optimizer, param: torch.nn.Parameter) -> None:
    """Clip ``param``'s gradient, if ``optimizer`` carries a clipper.

    Called from every fused hook site AFTER the norm is recorded, so the charted
    gradient norm stays the one the backward pass actually produced -- a spike
    the operator needs to see, not the value that was let through.
    """
    clipper = getattr(optimizer, CLIPPER_ATTR, None)
    if clipper is not None:
        clipper.clip(param, optimizer)
