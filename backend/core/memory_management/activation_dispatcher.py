"""Proactive per-bucket activation-offload dispatcher for training.

Aspect-ratio bucketing mixes buckets (e.g. 3072x1536) at per-bucket batch sizes.
Activation memory scales as ``static + coef * (bs * latent_volume)`` (the
coefficient is aspect-independent within ~3% across buckets), so the training
peak can be PREDICTED before the forward pass and the activation CPU offload can
be dispatched only where it pays off.

LATENT VOLUME, NOT AREA. The regression variable and the bucket key are the FULL
latent extent ``latent_h * latent_w * latent_t``, where ``latent_t`` is the
temporal extent of a 5-D video latent ``[B, C, T, H', W']`` and is 1 for a 4-D
image latent ``[B, C, H', W']``. Activation is linear in the transformer's packed
sequence length, and for a video arch the clip length moves that length directly:
MiniMax-H3 at 384x640 measures 2.36 GB at a 22-frame clip and 8.90 GB at a
124-frame one (S = 1947 vs 9487; ``act = 0.632 + 8.72e-4*S`` GB, R^2 1.0000).
Keying on area alone put those two in the SAME bucket, so a measurement cached
from one answered for the other and mis-sized it by 3.8x. The latent volume is
the quantity available generically at the dispatch site that is proportional to
the sequence length's dominant (video-row) term; the sequence's constant text /
audio rows are absorbed by the fit's intercept. LTX-2.3 uses the same 5-D layout
and had the same defect. For image architectures ``latent_t`` is identically 1,
so the volume IS the area and every prediction is arithmetically unchanged.

This matters on Windows WDDM, where exceeding dedicated VRAM does not raise
``torch.cuda.OutOfMemoryError`` -- the driver silently spills to shared host
memory and the step becomes 10-100x slower. Reactive OOM recovery never fires
there, so the decision must be made proactively from a memory prediction rather
than from a caught exception.

Three modes per (bucket, bs):
  - ``fast``     : predicted peak fits with margin -> offload OFF (no iter cost)
  - ``offload``  : doesn't fit, but fits WITH activation offload
  - ``escalate`` : even offload won't fit (caller decides what to do; currently
                   runs with offload and logs a warning)

The predictor starts from a conservative seed coefficient and is refined by
PASSIVE online calibration: the measured peak of each executed step is recorded
under the mode it ran in. No extra calibration step is ever run (that would
pollute gradients and waste compute), so the cache fills in as buckets recur.

The shipped invariants and measured MiniMax-H3 fit are retained above; the
machine-local PoC work log is not a runtime dependency.
"""

import contextlib
import weakref
from dataclasses import dataclass
from typing import Optional

import torch

_GB = 1024 ** 3


@dataclass
class _AsyncSavedTensor:
    cpu: torch.Tensor
    device: torch.device
    d2h_ready: Optional[torch.cuda.Event] = None
    future: object = None
    index: int = -1
    source: object = None
    version: int = -1


class AsyncActivationOffloader:
    """Bounded pinned arena and CUDA streams for saved activations.

    The arena is retained across steps but reset only after both transfer
    streams synchronize. If a step exceeds the fixed arena, later tensors use
    the synchronous pageable path instead of growing pinned host residency.
    """

    def __init__(self, budget_bytes: int):
        if budget_bytes <= 0:
            raise ValueError("activation offload pinned budget must be positive")
        self.budget_bytes = int(budget_bytes)
        self._arena: Optional[torch.Tensor] = None
        self._offset = 0
        self._device: Optional[torch.device] = None
        self._d2h_stream = None
        self._h2d_stream = None
        self._active = False
        self._generation = 0
        self.allocation_failure: Optional[str] = None
        self.staging = None
        self.stats = {}

    def begin(self, stats=None) -> None:
        if self._active:
            raise RuntimeError("async activation offloader context is already active")
        self._active = True
        self._generation += 1
        self._offset = 0
        self.stats = stats if stats is not None else {}

    def _ensure_runtime(self, device: torch.device) -> bool:
        if self.allocation_failure is not None:
            return False
        if self._device is not None and device != self._device:
            raise RuntimeError(
                f"async activation offloader is bound to {self._device}, got {device}"
            )
        if self._arena is None:
            try:
                self._arena = torch.empty(
                    self.budget_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
                )
            except RuntimeError as exc:
                self.allocation_failure = str(exc)
                return False
            self._device = torch.device(device)
            self._d2h_stream = torch.cuda.Stream(device=device)
            self._h2d_stream = torch.cuda.Stream(device=device)
        if self.staging is None and self.budget_bytes >= 8*1024**2:
            from .activation_staging import ActivationStaging
            self.staging = ActivationStaging(self._arena, self._device,
                self._d2h_stream, self._h2d_stream, self.stats)
        return True

    def pack(self, tensor: torch.Tensor, source: Optional[torch.Tensor] = None) -> Optional[_AsyncSavedTensor]:
        # ``source`` is the autograd-saved tensor when ``tensor`` is a view of it;
        # it keeps the in-place modification check tied to an object that lives on.
        source = tensor if source is None else source
        if not self._active or not self._ensure_runtime(tensor.device):
            return None
        nbytes = tensor.numel() * tensor.element_size()
        alignment = max(256, tensor.element_size())
        offset = (self._offset + alignment - 1) // alignment * alignment
        persistent = self.budget_bytes if self.staging is None else self.budget_bytes-2*self.staging.size
        if offset + nbytes > persistent:
            if self.staging is not None:
                saved = _AsyncSavedTensor(cpu=None, device=tensor.device,
                    source=weakref.ref(source), version=source._version)
                if self.staging.pack(tensor, saved):
                    self.staging.register(saved)
                    return saved
            return None
        raw = self._arena.narrow(0, offset, nbytes)
        cpu = raw.view(tensor.dtype).view(tensor.shape)
        producer_done = torch.cuda.current_stream(tensor.device).record_event()
        with torch.cuda.stream(self._d2h_stream):
            self._d2h_stream.wait_event(producer_done)
            cpu.copy_(tensor, non_blocking=True)
            ready = self._d2h_stream.record_event()
        tensor.record_stream(self._d2h_stream)
        self._offset = offset + nbytes
        saved = _AsyncSavedTensor(cpu=cpu, device=tensor.device, d2h_ready=ready,
            source=weakref.ref(source), version=source._version)
        if self.staging is not None:
            self.staging.register(saved)
        return saved

    def register_pageable(self, cpu, device):
        saved = _AsyncSavedTensor(cpu=cpu, device=device)
        self.staging.register(saved)
        return saved

    def unpack(self, saved: _AsyncSavedTensor) -> torch.Tensor:
        source = saved.source() if saved.source is not None else None
        if source is not None and source._version != saved.version:
            raise RuntimeError("An asynchronously saved activation was modified in place")
        if self.staging is not None:
            return self.staging.unpack(saved)
        current = torch.cuda.current_stream(saved.device)
        with torch.cuda.stream(self._h2d_stream):
            self._h2d_stream.wait_event(saved.d2h_ready)
            restored = torch.empty(
                saved.cpu.shape, dtype=saved.cpu.dtype, device=saved.device
            )
            restored.copy_(saved.cpu, non_blocking=True)
            ready = self._h2d_stream.record_event()
        current.wait_event(ready)
        restored.record_stream(current)
        return restored

    def end(self) -> None:
        if not self._active:
            return
        try:
            if self.staging is not None:
                self.staging.close()
        finally:
            self.staging = None
            if self._d2h_stream is not None:
                self._d2h_stream.synchronize()
            if self._h2d_stream is not None:
                self._h2d_stream.synchronize()
            self._offset = 0
            self._active = False

    @property
    def arena_bytes(self) -> int:
        return 0 if self._arena is None else self._arena.numel()


def _offload_eligible(t, threshold_bytes, checkpoint_inputs):
    return (t.is_cuda and (checkpoint_inputs or t.is_floating_point() and not t.is_leaf)
        and t.numel()>0 and t.numel()*t.element_size()>=threshold_bytes)


@contextlib.contextmanager
def offload_activations(enabled: bool, threshold_bytes: int = 4 * 1024 * 1024,
                        use_pinned: bool = False, stats: dict = None,
                        transfer_mode: str = "sync",
                        async_engine: Optional[AsyncActivationOffloader] = None,
                        pinned_budget_bytes: int = 2 * _GB,
                        manage_engine: bool = True, checkpoint_inputs: bool = False):
    """Offload large saved activations to CPU during forward, restore in backward.

    ``sync`` uses blocking pageable copies. ``async`` uses a fixed pinned arena,
    bounded pageable staging and one speculative GPU restore. Oversized saves
    retain the synchronous fallback.
    Both preserve tensor values. ``enabled=False`` is a no-op (zero overhead).

    ``manage_engine=False`` borrows an active engine whose owner covers backward.
    ``checkpoint_inputs=True`` also stages leaf/nonfloating inputs; gapped inputs
    restore contiguous because checkpoint body recomputation selects fresh kernels.

    Must wrap BOTH the forward and the backward pass: ``saved_tensors_hooks``
    packs on save (forward) and unpacks on use (backward).

    ``use_pinned`` defaults to False (PAGEABLE CPU) on purpose. The copies here are
    synchronous (``non_blocking=False``), so page-locked (pinned) memory gives NO
    transfer-speed benefit -- and PyTorch's CachingHostAllocator keeps every freed
    pinned block cached per size and never returns it to the OS (empty_cache does not
    free host memory). With aspect-ratio bucketing the offloaded activations take on
    many distinct shapes (bucket x bs x per-layer x variable caption length), so the
    pinned cache accumulates one block set per shape and "shared GPU memory" grows
    monotonically and never shrinks for small batches -- risking a host-RAM crash.
    Pageable CPU tensors are freed back to the normal allocator and do not accumulate
    as shared GPU memory. Async mode instead retains one fixed-shape pinned byte arena,
    so bucket-shape variation cannot grow pinned residency beyond its configured cap.

    ``stats`` (optional): a dict whose ``"bytes"`` key is incremented by the byte
    volume actually packed to CPU. This is the MEASURED offloadable volume for this
    step, fed back into ``ActivationDispatcher.record`` so the per-bucket offloadable
    fit is calibrated from real transfers instead of a fixed residual fraction.
    """
    if not enabled:
        yield
        return
    if transfer_mode not in {"sync", "async"}:
        raise ValueError("activation offload transfer_mode must be 'sync' or 'async'")
    if not manage_engine and (transfer_mode!="async" or async_engine is None or not async_engine._active):
        raise RuntimeError("Borrowed activation offload requires an active async engine")
    if transfer_mode == "async":
        engine = async_engine or AsyncActivationOffloader(pinned_budget_bytes)
        if manage_engine:engine.begin(stats)
    else:
        engine = None

    generation=None if engine is None else engine._generation
    saved_tensors = {}

    def remember(tensor, key, saved):
        def expired(reference):
            if saved_tensors.get(key, (None,))[0] is reference:
                saved_tensors.pop(key, None)
        saved_tensors[key] = (weakref.ref(tensor, expired), saved)
        return saved

    def pack_dense(t: torch.Tensor, source: torch.Tensor):
        """Transfer a saved view; the caller selects its restored layout."""
        nbytes = t.numel() * t.element_size()
        if engine is not None:
            saved = engine.pack(t, source)
            if saved is not None:
                if stats is not None:
                    stats["bytes"] = stats.get("bytes", 0) + nbytes
                    stats["async_bytes"] = stats.get("async_bytes", 0) + nbytes
                return ("async_cpu", saved)
        cpu = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=use_pinned)
        cpu.copy_(t, non_blocking=False)
        if stats is not None:
            stats["bytes"] = stats.get("bytes", 0) + nbytes
            if engine is not None:
                stats["sync_fallback_bytes"] = stats.get("sync_fallback_bytes", 0) + nbytes
        if engine is not None and engine.staging is not None:
            return ("async_cpu", engine.register_pageable(cpu, t.device))
        return ("cpu", cpu, t.device)

    def pack(t: torch.Tensor):
        if _offload_eligible(t,threshold_bytes,checkpoint_inputs):
            key = (id(t), t._version)
            previous = saved_tensors.get(key)
            if previous is not None and previous[0]() is t:
                if stats is not None:
                    stats["deduplicated_bytes"] = stats.get("deduplicated_bytes", 0) + t.numel() * t.element_size()
                return previous[1]
            # Backward kernels may depend on a saved tensor's strides (SDPA's
            # memory-efficient attention output gives NaN or illegal accesses when
            # restored contiguous). Transfer the memory-order view and permute back.
            order = sorted(range(t.dim()), key=lambda d: (-t.stride(d), d))
            dense = t.permute(order)
            if not dense.is_contiguous():
                if checkpoint_inputs:
                    return remember(t,key,("checkpoint_input",pack_dense(t,t)))
                return ("gpu", t)
            inverse = [order.index(d) for d in range(t.dim())]
            return remember(t, key, ("permuted", pack_dense(dense, t), inverse))
        return ("gpu", t)

    def unpack_dense(p):
        if p[0] == "async_cpu":
            if not manage_engine and (not engine._active or engine._generation!=generation):
                raise RuntimeError("Borrowed activation offload expired before backward")
            return engine.unpack(p[1])
        return p[1].to(p[2], non_blocking=False)

    def unpack(p):
        if p[0] == "checkpoint_input":return unpack_dense(p[1])
        if p[0] == "permuted":
            return unpack_dense(p[1]).permute(p[2])
        return p[1]

    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield
    finally:
        try:
            if engine is not None and manage_engine:
                engine.end()
        finally:
            # Weakref callbacks close a cycle; completed copies must not wait for GC.
            saved_tensors.clear()


class ActivationDispatcher:
    """Predicts per-bucket training peak and dispatches activation offload.

    All sizes are in GB. The dispatcher holds no GPU state; it only reads
    ``torch.cuda.mem_get_info()`` / ``max_memory_allocated()`` via the caller.
    """

    def __init__(
        self,
        budget_gb: float,
        margin_gb: float = 1.0,
        seed_coef: float = 24.0e-6,
        residual_frac: float = 0.85,
        threshold_bytes: int = 4 * 1024 * 1024,
        use_cross_bucket_fit: bool = True,
        cold_extra_gb: float = 0.,
    ):
        """
        Args:
            budget_gb: Total VRAM usable by this process (captured once as
                allocated + driver-free at startup = total minus system reserve).
                Decisions compare predicted activation against (budget - resident).
            margin_gb: Safety headroom kept free to avoid WDDM spill.
            seed_coef: Initial GB per (bs * latent-voxel), i.e. per
                ``lh*lw*lt``; self-calibrated from measured peaks so it
                generalises across the many aspect (and clip-length) buckets.
            residual_frac: COLD-START FALLBACK ONLY. Fraction of activation assumed
                to remain on GPU WITH offload, used to estimate offloadable volume
                (= base_act * (1 - residual_frac)) ONLY until >=2 measured offload
                samples exist for the 2-term offloadable fit. Once measured samples
                accumulate, the calibrated per-bucket offloadable model supersedes it.
            threshold_bytes: Min saved-tensor size to offload.
        """
        self.budget = budget_gb
        self.margin = margin_gb
        self.seed_coef = seed_coef
        self.residual_frac = residual_frac
        self.threshold_bytes = threshold_bytes
        self.use_cross_bucket_fit = bool(use_cross_bucket_fit)
        self.cold_extra_gb = float(cold_extra_gb)
        # (lh, lw, lt, bs) -> measured base (non-offloaded) activation in GB. PRIMARY
        # predictor: exact per-bucket measurement (cannot run away globally).
        # `lt` (latent temporal extent, 1 for image archs) is part of the key because
        # activation is linear in it: without it two clip lengths share a bucket and
        # the cached measurement of one silently answers for the other.
        self._act_cache = {}
        self._measured_base = set()
        self._offloaded_act_cache = {}
        # Per-sample activation samples (latent_volume, activation_GB_per_sample) from
        # measured steps, used to fit a 2-TERM model for UNSEEN buckets:
        #     act_per_sample ~= a + b * latent_volume        (volume = lh*lw*lt)
        # The constant `a` captures the per-sample overhead that does NOT scale with
        # the latent extent (text/vision-encoder activations, fixed buffers, and for
        # video the constant text/audio rows of the packed sequence); `b` is the
        # genuine per-voxel cost. A single per-voxel coefficient (act/volume) wrongly
        # folds `a` into the slope -> tiny buckets (where `a` dominates) inflate it
        # to absurd values (e.g. 240e-6 -> 130GB predicted for a large bucket) and
        # cause needless splitting of mid buckets that actually fit. seed_coef is the
        # slope fallback until >=2 samples exist.
        self._samples = []  # list of (volume, act_per_sample_gb)
        # Measured OFFLOADABLE volume per sample (volume, offloadable_GB_per_sample)
        # from steps that actually ran WITH offload. Fit with the same 2-term model as
        # the base activation so unseen buckets get a calibrated offloadable estimate
        # instead of the flat residual_frac assumption. Empty until the first offload
        # step reports a measured packed-byte volume.
        self._offload_samples = []  # list of (volume, offloadable_per_sample_gb)
        # Exact per-bucket measured offloadable volume (lh, lw, lt, bs) -> GB.
        self._offload_cache = {}

    # ``lt`` is a TRAILING keyword on every public method with a default of 1 so
    # that existing positional call sites (all of which are image-shaped, or
    # predate the temporal term) keep working unchanged and keep meaning exactly
    # what they meant: a latent with no temporal extent.
    @staticmethod
    def _bucket(lh: int, lw: int, bs: int, lt: int = 1):
        """The bucket key. Must contain every factor the prediction scales with."""
        return (int(lh), int(lw), max(1, int(lt)), int(bs))

    @staticmethod
    def _volume(lh: int, lw: int, lt: int = 1) -> int:
        """Full per-sample latent extent. ``lt=1`` -> the latent AREA, so image
        architectures produce the identical number they always did."""
        return int(lh) * int(lw) * max(1, int(lt))

    def mark_overflow(self, lh: int, lw: int, bs: int, lt: int = 1) -> None:
        """A step at this bucket overflowed (raised OOM). Its true activation
        exceeds the headroom, so cache a value large enough to force 'escalate'
        next time -- otherwise the bucket would full-attempt and OOM-retry on
        every occurrence. Use a fixed large GB so it doesn't depend on a budget.

        The flag is per CLIP LENGTH as well as per spatial bucket: a 124-frame
        clip overflowing says nothing about a 22-frame one at the same canvas."""
        key = self._bucket(lh, lw, bs, lt)
        self._act_cache[key] = max(self._act_cache.get(key, 0.0), 1.0e6)
        self._measured_base.discard(key)
        self._offloaded_act_cache.pop(key, None)

    @staticmethod
    def _fit_2term(pts, seed_slope):
        """Least-squares fit of ``y = a + b*volume`` over ``pts`` = [(volume, y), ...].
        Returns (a, b), both clamped >= 0. Falls back to (0, seed_slope) until two
        distinct-volume samples exist. Shared by the base-activation fit and the
        offloadable-volume fit so both predictors use identical machinery."""
        n = len(pts)
        if n < 2:
            return 0.0, seed_slope
        sx = sum(a for a, _ in pts)
        sy = sum(y for _, y in pts)
        sxx = sum(a * a for a, _ in pts)
        sxy = sum(a * y for a, y in pts)
        denom = n * sxx - sx * sx
        if denom <= 0:                      # all same area -> use mean as constant
            return max(0.0, sy / n), seed_slope
        b = (n * sxy - sx * sy) / denom
        a = (sy - b * sx) / n
        b = max(0.0, b)
        a = max(0.0, a)
        return a, b

    def _fit(self):
        """Base-activation fit (kept for compatibility); delegates to _fit_2term."""
        return self._fit_2term(self._samples, self.seed_coef)

    def base_act(self, lh: int, lw: int, bs: int, lt: int = 1) -> float:
        """Predicted base (non-offloaded) activation GB: exact if the bucket was
        measured, else the 2-term fit (bs * (a + b*volume))."""
        cached = self._act_cache.get(self._bucket(lh, lw, bs, lt))
        if cached is not None:
            return cached
        if not self.use_cross_bucket_fit:
            return self.cold_extra_gb + bs * self.seed_coef * self._volume(lh, lw, lt)
        a, b = self._fit_2term(self._samples, self.seed_coef)
        return bs * (a + b * self._volume(lh, lw, lt))

    def predicted_offloadable(self, lh: int, lw: int, bs: int, lt: int = 1) -> float:
        """Predicted GB that activation offload can move to CPU for this bucket.

        - Exact per-bucket measurement if this (lh, lw, lt, bs) ran with offload.
        - Else the calibrated 2-term offloadable fit once >=2 offload samples exist.
        - Else (cold start, no measured offload sample yet) the residual_frac
          fallback: base_act * (1 - residual_frac). This is the ONLY remaining use
          of residual_frac and is superseded as soon as measurements accumulate.
        """
        key = self._bucket(lh, lw, bs, lt)
        cached = self._offload_cache.get(key)
        if cached is not None:
            return cached
        if not self.use_cross_bucket_fit:
            # mark_overflow() caches a 1e6 GB sentinel without adding to _measured_base;
            # never scale that sentinel into a bogus multi-terabyte host-RAM estimate.
            if key in self._measured_base:
                act_est = self._act_cache[key]
            else:
                act_est = bs * self.seed_coef * self._volume(lh, lw, lt)
            return max(0.0, act_est) * max(0.0, 1.0 - self.residual_frac)
        if len(self._offload_samples) < 2:
            if key in self._measured_base:
                act_est = self._act_cache[key]
            else:
                a, b = self._fit_2term(self._samples, self.seed_coef)
                act_est = bs * (a + b * self._volume(lh, lw, lt))
            return max(0.0, act_est) * max(0.0, 1.0 - self.residual_frac)
        # Seed slope 0: until the samples have volume spread, the fit degenerates to
        # a volume-independent constant (mean offloadable per sample). Extrapolation
        # to larger buckets stays flat, i.e. UNDER-predicts offloadable, which errs
        # on the safe (escalate) side rather than promising an offload that fails.
        a, b = self._fit_2term(self._offload_samples, 0.0)
        return bs * (a + b * self._volume(lh, lw, lt))

    def decide(self, lh: int, lw: int, bs: int, headroom_gb: float, lt: int = 1) -> str:
        """Return 'fast' / 'offload' / 'escalate'. headroom_gb = GB this process can
        still allocate right now (driver-free + reusable cache - margin), computed
        live by the caller so it adapts to co-located processes (e.g. inference)."""
        act = self.base_act(lh, lw, bs, lt)
        if act <= headroom_gb:
            return "fast"
        measured_residual = self._offloaded_act_cache.get(self._bucket(lh, lw, bs, lt))
        if measured_residual is not None:
            return 'offload' if measured_residual <= headroom_gb else 'escalate'
        # Prefer pure offload whenever the calibrated post-offload footprint fits:
        # peak_with_offload ~= base_act - offloadable. Micro-batching (escalate) is
        # only chosen when even offload leaves the bucket over headroom, because
        # splitting serializes the batch and lowers per-image throughput.
        offloadable = self.predicted_offloadable(lh, lw, bs, lt)
        if act - offloadable <= headroom_gb:
            return "offload"
        return "escalate"

    def plan_micro_bs(self, lh: int, lw: int, bs: int, headroom_gb: float,
                      lt: int = 1, *, fixed_reserve_gb: float = 0.) -> int:
        """Largest micro-batch M in [1, bs] whose offloaded activation fits the
        live headroom. ``bs`` and M count model rows; the caller maps M to
        primary samples. ``fixed_reserve_gb`` does not shrink with the chunks."""
        headroom = headroom_gb
        # Per-sample post-offload (resident) activation = base - offloadable, using
        # the calibrated offloadable model (residual_frac only at cold start).
        base_ps = self.base_act(lh, lw, bs, lt) / bs
        off_ps = self.predicted_offloadable(lh, lw, bs, lt) / bs
        per_sample = base_ps - off_ps
        if fixed_reserve_gb > 0:
            residual = self.base_act(lh, lw, bs, lt) - self.predicted_offloadable(lh, lw, bs, lt)
            fixed = min(fixed_reserve_gb, max(0., residual))
            headroom -= fixed
            if headroom <= 0:
                return 1
            per_sample = (residual - fixed) / bs
        if per_sample <= 0:
            return bs
        if headroom <= 0:
            return 1
        m = int(headroom // per_sample)
        return max(1, min(bs, m))

    def record(self, lh: int, lw: int, bs: int, mode: str, peak_gb: float,
               resident_gb: float, executed_bs: int = None,
               offloaded_gb: float = None,
               measured_threshold_bytes: int = None, lt: int = 1,
               recover_base_from_offload: bool = True) -> None:
        """Cache the measured base activation and offloadable volume for this bucket.

        The GPU-resident activation is ``peak - resident_at_dispatch``. ``mode`` is
        "base" (ran without offload -> resident activation IS the base cost) or
        "offload" (resident activation is the part that stayed on GPU).

        ``offloaded_gb`` (from ``offload_activations`` stats) is a WHOLE-STEP
        quantity: the total volume packed to CPU across the entire nominal batch
        ``bs`` (the offload context stays active across all micro-chunks of a
        split step). It is therefore normalized by ``bs`` -- never by
        ``executed_bs`` -- both for the offloadable fit and for the per-chunk
        share added back when recovering the base cost. A measured 0 (offload ran
        but nothing exceeded the threshold) is a valid measurement and is
        distinguished from ``None`` (no measurement -> residual_frac fallback).
        Base-cost recovery is value-exact for full-batch offload; for a
        micro-split it assumes packed volume is uniform across chunks.

        ``measured_threshold_bytes``: the ``threshold_bytes`` the step actually
        ran with. The offloadable volume depends on the threshold, so
        measurements taken at a LOWERED threshold (fused-escalate rung, reactive
        offload retry) must NOT calibrate the default-threshold predictor --
        otherwise decide() would promise an offload the default threshold cannot
        deliver and the bucket would oscillate offload->OOM->escalate. Such
        measurements still recover the base cost (base = resident + offloaded
        holds at any threshold) but are excluded from the offloadable fit/cache.
        ``None`` means "measured at the default threshold" (calibrating).

        ``lt``: latent temporal extent of the step's latents (1 for image archs).
        It multiplies the regression variable and joins the cache key, so a
        measurement taken on one clip length never answers for another.

        ``recover_base_from_offload=False`` serves sequential region backward,
        where packed bytes are cumulative traffic rather than simultaneous
        activation. Such a step can measure offload effectiveness only when a
        prior non-offloaded measurement established that exact bucket's base.

        For a micro-split step the peak reflects ``executed_bs`` samples, so scale
        up to the full ``bs`` (activation is ~linear in batch) -- this lets a split
        bucket learn it actually fits and stop splitting next time.
        """
        eb = executed_bs or bs
        volume = self._volume(lh, lw, lt)
        act = peak_gb - resident_gb                  # GPU-resident activation
        if act <= 0 or eb <= 0 or volume <= 0:
            return
        if mode == "offload":
            at_default = (measured_threshold_bytes is None
                          or measured_threshold_bytes == self.threshold_bytes)
            if at_default:
                self._offloaded_act_cache[self._bucket(lh, lw, bs, lt)] = act * (bs / eb)
            if not recover_base_from_offload:
                # Sequential region backward accumulates transfer bytes across
                # regions although only one region is live. Do not reinterpret
                # that cumulative traffic as a simultaneous base footprint.
                key = self._bucket(lh, lw, bs, lt)
                known_base = self._act_cache.get(key)
                if known_base is not None and key in self._measured_base and at_default:
                    resident_full = act * (bs / eb)
                    observed = max(0.0, known_base - resident_full)
                    self._offload_cache[key] = observed
                    self._offload_samples.append((volume, observed / bs))
                    if len(self._offload_samples) > 128:
                        self._offload_samples.pop(0)
                return
            if offloaded_gb is not None and offloaded_gb >= 0:
                # Base cost = per-chunk resident activation + this chunk's share of
                # the whole-step packed volume (offloaded_gb covers all bs samples).
                act = act + offloaded_gb * (eb / bs)
                # Calibrate the offloadable fit only from default-threshold runs.
                at_default = (measured_threshold_bytes is None
                              or measured_threshold_bytes == self.threshold_bytes)
                if at_default:
                    off_ps = offloaded_gb / bs       # whole-step volume / full batch
                    self._offload_samples.append((volume, off_ps))
                    if len(self._offload_samples) > 128:
                        self._offload_samples.pop(0)
                    self._offload_cache[self._bucket(lh, lw, bs, lt)] = off_ps * bs
            elif self.residual_frac > 0:
                act = act / self.residual_frac       # recover non-offloaded cost
        # Feed (volume, per-sample activation) into the 2-term fit (unseen-bucket
        # predictor). KEEP spilled measurements: on WDDM a spill makes
        # max_memory_allocated report the real (unified) peak, the very signal that
        # this shape needs offload/split next time.
        aps = act / eb                               # activation per sample
        self._samples.append((volume, aps))
        if len(self._samples) > 128:
            self._samples.pop(0)
        # Exact per-bucket cache: full-batch activation = bs * per-sample.
        self._act_cache[self._bucket(lh, lw, bs, lt)] = aps * bs
        if mode == 'base':
            self._measured_base.add(self._bucket(lh, lw, bs, lt))
