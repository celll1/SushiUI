"""Two-bucket MNT gradient cosine estimated from independent bilinear projections.

Store two k×k sketches per 2-D parameter and cache shape-specific projections,
without retaining full gradients. Left/right independence avoids positive bias
for square gradients; each role is fixed across both buckets. A private RNG
keeps diagnostics from changing training draws. The cosine ratio remains an
estimate even though the sketched inner product is unbiased.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import math
import torch


class GradTimestepCosineProbe:
    """Two-bucket sketched gradient accumulator, split by timestep.

    Lifecycle per MNT window::

        probe.begin_window()
        for each MNT iteration:
            probe.begin_pass(t)          # picks the bucket for this pass
            ... backward ...             # probe.observe(param) fires per parameter
        metrics = probe.finish_window()  # cosines, or {} if the window was unusable
    """

    #: bucket index for passes at or below the split point, and above it
    LOW, HIGH = 0, 1

    def __init__(
        self,
        t_split: float,
        sketch_dim: Optional[int] = None,
        seed: int = 0,
        components: Optional[Dict[int, str]] = None,
    ):
        self.t_split = float(t_split)
        from api.param_defaults import TRAINING_DEFAULTS
        self.k = int(TRAINING_DEFAULTS["grad_timestep_cosine_sketch_dim"] if sketch_dim is None else sketch_dim)
        if not 1 <= self.k <= 64:
            raise ValueError("gradient cosine sketch dimension must be between 1 and 64")
        self.seed = int(seed)
        self.components = components or {}
        # (side, size, device, dtype) -> projection matrix
        self._proj: Dict[Any, torch.Tensor] = {}
        # bucket -> id(param) -> sketch
        self._acc: Dict[int, Dict[int, torch.Tensor]] = {self.LOW: {}, self.HIGH: {}}
        self._bucket: Optional[int] = None
        self._passes = [0, 0]
        self._scale = 1.
        self._handles = []
        self._optimizers = []

    def _projection(self, size: int, device, dtype, side="left") -> torch.Tensor:
        """Cache a role-specific Gaussian projection without consuming training RNG."""
        key = (side, size, str(device), dtype)
        cached = self._proj.get(key)
        if cached is not None:
            return cached
        gen = torch.Generator(device="cpu")
        gen.manual_seed((self.seed * 1_000_003 + size + (104729 if side == "right" else 0)) & 0x7FFFFFFF)
        mat = torch.randn(size, self.k, generator=gen, dtype=torch.float32)
        mat = (mat / (self.k ** 0.5)).to(device=device, dtype=dtype)
        self._proj[key] = mat
        return mat

    def begin_window(self) -> None:
        self._acc = {self.LOW: {}, self.HIGH: {}}
        self._bucket = None
        self._passes = [0, 0]

    def begin_pass(self, t_value: float, gradient_scale: float = 1.) -> None:
        self._scale = float(gradient_scale)
        self._bucket = self.LOW if float(t_value) <= self.t_split else self.HIGH
        self._passes[self._bucket] += 1

    def attach_ordinary(self, parameters) -> int:
        seen = set()
        for parameter in parameters:
            if not parameter.requires_grad or parameter.ndim != 2 or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            def hook(gradient, parameter=parameter):
                self.observe_gradient(parameter, gradient)
            self._handles.append(parameter.register_hook(hook))
        return len(self._handles)

    def attach_fused(self, optimizer) -> None:
        import weakref
        from ..optimizers.fused_grad_norm import attach_grad_observer
        attach_grad_observer(optimizer, self)
        self._optimizers.append(weakref.ref(optimizer))

    def close(self) -> None:
        from ..optimizers.fused_grad_norm import OBSERVER_ATTR, attach_grad_observer
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for reference in self._optimizers:
            optimizer = reference()
            if optimizer is not None and getattr(optimizer, OBSERVER_ATTR, None) is self:
                attach_grad_observer(optimizer, None)
        self._optimizers.clear()
        self._proj.clear()
        self.begin_window()

    def observe(self, param: torch.Tensor) -> None:
        try:
            self.observe_gradient(param, param.grad)
        except Exception:
            return

    def observe_gradient(self, param: torch.Tensor, grad) -> None:
        """Observe a pass before accumulation/clipping without modifying its gradient."""
        if self._bucket is None:
            return
        try:
            if grad is None or grad.dim() != 2:
                return
            with torch.no_grad():
                g = grad.detach()
                # Upcast only the small sketch, never the full gradient.
                left = self._projection(g.shape[0], g.device, g.dtype)
                right = self._projection(g.shape[1], g.device, g.dtype, side="right")
                sketch = (left.t() @ g @ right).float() / self._scale  # [k, k]
                store = self._acc[self._bucket]
                key = id(param)
                prev = store.get(key)
                store[key] = sketch if prev is None else prev + sketch
        except Exception:
            return

    def finish_window(self) -> Dict[str, float]:
        """Cosine between the two buckets' accumulated gradients, per component.

        Returns {} when either bucket saw no pass -- which happens whenever the
        window's draws all landed on one side of the split, and is normal at
        small MNT without stratification. A cosine from one bucket is not a
        number worth logging.
        """
        if min(self._passes) == 0:
            return {}
        low, high = self._acc[self.LOW], self._acc[self.HIGH]
        shared = [k for k in low if k in high]
        if not shared:
            return {}

        groups: Dict[str, list] = {"all": shared}
        for key in shared:
            groups.setdefault(self.components.get(key, "other"), []).append(key)

        out: Dict[str, float] = {}
        for name, keys in groups.items():
            dot = 0.0
            nl = 0.0
            nh = 0.0
            for key in keys:
                a, b = low[key], high[key]
                dot += float((a * b).sum())
                nl += float((a * a).sum())
                nh += float((b * b).sum())
            if nl <= 0.0 or nh <= 0.0 or not all(math.isfinite(value) for value in (dot, nl, nh)):
                continue
            out[f"grad_cos_t_{name}"] = max(-1., min(1., dot / ((nl ** 0.5) * (nh ** 0.5))))
        out["grad_cos_t_npass_low"] = float(self._passes[self.LOW])
        out["grad_cos_t_npass_high"] = float(self._passes[self.HIGH])
        return out
