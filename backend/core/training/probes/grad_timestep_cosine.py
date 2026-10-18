"""Read-only low/high-timestep gradient cosines using bilinear sketches.

For each two-dimensional gradient G, store L.T @ G @ R with independent
Gaussian projection domains for the two sides. Projections share by shape,
side and device; private CPU generators leave training RNG streams unchanged.
Only the small sketch is upcast to FP32. Non-matrix leaves are skipped.

Fused hooks can call observe(param); incoming-gradient hooks can pass the
fresh contribution through observe_gradient(param, grad). Neither modifies
the gradient. The reported cosine is an estimate, not a training objective.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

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
        sketch_dim: int = 8,
        seed: int = 0,
        components: Optional[Dict[int, str]] = None,
    ):
        self.t_split = float(t_split)
        self.k = max(1, int(sketch_dim))
        self.seed = int(seed)
        self.components = components or {}
        # (size, device, dtype, side) -> projection matrix
        self._proj: Dict[Any, torch.Tensor] = {}
        # bucket -> id(param) -> sketch
        self._acc: Dict[int, Dict[int, torch.Tensor]] = {self.LOW: {}, self.HIGH: {}}
        self._bucket: Optional[int] = None
        self._passes = [0, 0]

    def _projection(self, size: int, device, dtype, *, side: int = 0) -> torch.Tensor:
        """Return a private side-specific Gaussian without advancing training RNG."""
        key = (size, str(device), dtype, side)
        cached = self._proj.get(key)
        if cached is not None:
            return cached
        gen = torch.Generator(device="cpu")
        gen.manual_seed((self.seed * 1_000_003 + size + side * 97_409) & 0x7FFFFFFF)
        mat = torch.randn(size, self.k, generator=gen, dtype=torch.float32)
        mat = (mat / (self.k ** 0.5)).to(device=device, dtype=dtype)
        self._proj[key] = mat
        return mat

    def begin_window(self) -> None:
        self._acc = {self.LOW: {}, self.HIGH: {}}
        self._bucket = None
        self._passes = [0, 0]

    def begin_pass(self, t_value: float) -> None:
        self._bucket = self.LOW if float(t_value) <= self.t_split else self.HIGH
        self._passes[self._bucket] += 1

    def observe(self, param: torch.Tensor) -> None:
        """Observe the fused hook's current gradient without propagating failures."""
        try:self.observe_gradient(param,param.grad)
        except Exception:return

    def observe_gradient(self,param,grad,*,scale=1.0) -> None:
        """Sketch one incoming gradient; callers retain ownership of its tensor."""
        if self._bucket is None:
            return
        try:
            if grad is None or grad.dim() != 2:
                return
            with torch.no_grad():
                g = grad.detach()
                # Keep the full gradient in its own dtype; only the small sketch uses FP32.
                left = self._projection(g.shape[0], g.device, g.dtype)
                right = self._projection(g.shape[1], g.device, g.dtype, side=1)
                sketch = (left.t() @ g @ right).float()  # [k, k]
                if scale != 1.0:sketch.div_(scale)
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
            if nl <= 0.0 or nh <= 0.0:
                continue
            out[f"grad_cos_t_{name}"] = dot / ((nl ** 0.5) * (nh ** 0.5))
        out["grad_cos_t_npass_low"] = float(self._passes[self.LOW])
        out["grad_cos_t_npass_high"] = float(self._passes[self.HIGH])
        return out
