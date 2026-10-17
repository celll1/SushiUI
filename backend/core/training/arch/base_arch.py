"""
ArchHandler ABC — the architecture axis of the training refactor.

Training has TWO orthogonal axes (see tmp/TRAINING_REFACTOR_PLAN.md §0):

  * MODE      — subclass hierarchy (BaseTrainer -> FullParameterTrainer /
                LoRATrainer -> ReLoRATrainer, ControlNetTrainer) + the
                ``adapters/`` layer (trainable-param / checkpoint logic).
  * ARCHITECTURE — modeled here by COMPOSITION: an ArchHandler object held by
                the trainer as ``trainer.arch``, replacing the 111 ``if
                self.is_<arch>`` branches with single-dispatch on a registry.

Ownership boundary (plan R3 — MUST be respected):

  * ``adapters/`` OWN trainable-parameter injection and checkpoint save/load
    (mode x arch). They hold ``self.trainer`` and reach into trainer state.
  * ``ArchHandler`` OWNS load / encode / train-step / sample (arch only). It is
    READ-mostly on the trainer: it reads ``trainer.unet / vae / is_sdxl / ...``
    and calls back into the shared spine, but it does NOT duplicate adapter
    responsibilities (no LoRA injection, no checkpoint writing).

  Both objects hold a back-reference to the same trainer (the SAME contract the
  adapters layer already uses, base_adapter.py:23). The handler stays stateless
  w.r.t. trainer mutation: canonical methods take ``trainer`` explicitly so the
  eventual body-move (plan A.3) is a rename+repack, not a rewrite.

Math lives in ``ops/`` (and the existing ``core/models/<arch>/*_pipeline_ops``);
handlers are THIN orchestrators (plan A.4, pain point #4).

This module is P0 scaffolding: signatures + context dataclasses only. No bodies
are moved here yet (that is P3-P7). Nothing calls these methods until later
phases flip the base_trainer dispatchers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import (Any, Callable, Dict, FrozenSet, List, Mapping, Optional,
                    Sequence, Tuple)

import torch
from api.param_defaults import TRAINING_DEFAULTS as _TRAINING_DEFAULTS
# The phase-reason prose is re-exported: every arch module imports it from here.
from core.adapters.capability import (ADAPTER_PAIRS as _ADAPTER_PAIRS,
                                      AXIS_GENERATION, AXIS_TRAINING,
                                      PHASE2_PENDING, PHASE3_PENDING,
                                      PHASE3_PENDING_DENSE_ONLY,
                                      QUANTIZED_ADDITIVE_PENDING,
                                      QUANTIZED_ADDITIVE_SHIPPED,
                                      declared_pairs, decompose_refusal_reason,
                                      training_refusal_reason)
from core.adapters.spec import ALGORITHM_LORA, FAMILY_NAMES
from core.adapters.spec import ALGORITHMS as ADAPTER_ALGORITHMS


# ---------------------------------------------------------------------------
# Context dataclasses — freeze the CURRENT keyword bundles so the P6/P7 move is
# a mechanical rename+repack (plan A.3). Field sets are the UNION across every
# arch, extracted verbatim from the real call sites (line refs below).
# ---------------------------------------------------------------------------


@dataclass
class TrainStepContext:
    """Bundles every kwarg passed to ``train_step_<arch>`` from
    ``_execute_forward_backward`` (base_trainer.py:5957-6149).

    The union of arguments across all arch branches (5989-6123). Per-arch
    train_step methods read only the subset they need today; the dispatcher
    populates the rest as ``None`` / defaults. ``loss_scale`` is applied by the
    shared spine AFTER train_step returns (base_trainer.py:6133), so it rides in
    the context but is not consumed by the arch's forward.
    """

    latents: torch.Tensor                                   # mnt_latents (5959); flux2 uses packed
    text_embeddings: Optional[torch.Tensor] = None          # SD/SDXL/controlnet/flux2 (prompt_embeds)
    encoder_features: Optional[torch.Tensor] = None         # lens/ideogram4/krea2 (5023/6035/6048)
    text_embeds: Optional[torch.Tensor] = None              # minit2i (6060)
    ming_batch: Optional[Any] = None
    sensenova_prefix: Optional[Any] = None                  # immutable prompt DynamicCache (B1)
    sensenova_text_batch: Optional[List[Dict[str, Any]]] = None

    attention_mask: Optional[Any] = None                    # mnt_attention_mask (5961) - tensor OR anima dict
    encoder_mask: Optional[torch.Tensor] = None             # lens/ideogram4/krea2 (encoder_mask)
    pooled_embeddings: Optional[torch.Tensor] = None        # SD/SDXL/controlnet (mnt_pooled_embeddings)
    time_ids: Optional[torch.Tensor] = None                 # SD/SDXL/controlnet (mnt_time_ids)
    anima_aux: Dict[str, Any] = field(default_factory=dict)  # anima (6009)

    timesteps: Optional[torch.Tensor] = None
    alphas_cumprod_cached: Optional[torch.Tensor] = None

    latent_h: Optional[int] = None
    latent_w: Optional[int] = None

    repa_pixels: Optional[torch.Tensor] = None              # mnt_repa_pixels (5972)

    img_ids: Optional[torch.Tensor] = None
    txt_ids: Optional[torch.Tensor] = None
    guidance: Optional[torch.Tensor] = None
    reference_latents_nested: Optional[list] = None

    use_condition_images: bool = False
    condition_images: Optional[torch.Tensor] = None

    # --- aligned CFG null condition (strategy §5) ---
    # CPU boolean [B], sampled ONCE per assembled optimization batch before any
    # MNT repetition, so every MNT transform of an item carries the same label,
    # and sliced alongside the batch by the OOM micro-batching path. None when
    # the run does not train an aligned null.
    cfg_drop_mask: Optional[torch.Tensor] = None

    debug_save_path: Optional[Path] = None
    debug_captions: Optional[List[str]] = None
    debug_reference_image_paths: Optional[List[Optional[str]]] = None
    profile_vram: bool = False

    loss_scale: float = 1.0


@dataclass
class SampleContext:
    """Bundles the ``_dispatch_sample`` arguments (base_trainer.py:9252-9320).

    Every per-arch ``_generate_sample_<arch>`` / ``generate_sample`` reads a
    subset of these (see the branch table at 9277-9320). Frozen verbatim so the
    P7 move is a repack.
    """

    prompt: str
    width: int
    height: int
    num_inference_steps: int
    guidance_scale: float
    seed: int
    sampler: str = _TRAINING_DEFAULTS["sample_sampler"]
    negative_prompt: str = ""
    reference_image_path: Optional[str] = None
    condition_image_path: Optional[str] = None
    current_step: int = 0
    schedule_type: str = _TRAINING_DEFAULTS["sample_schedule_type"]
    cfg_schedule_type: str = _TRAINING_DEFAULTS["sample_cfg_schedule_type"]
    cfg_schedule_min: float = _TRAINING_DEFAULTS["sample_cfg_schedule_min"]
    cfg_schedule_max: Optional[float] = _TRAINING_DEFAULTS["sample_cfg_schedule_max"]
    cfg_schedule_power: float = _TRAINING_DEFAULTS["sample_cfg_schedule_power"]
    cfg_rescale_snr_alpha: float = _TRAINING_DEFAULTS["sample_cfg_rescale_snr_alpha"]
    dynamic_threshold_percentile: float = _TRAINING_DEFAULTS["sample_dynamic_threshold_percentile"]
    dynamic_threshold_mimic_scale: float = _TRAINING_DEFAULTS["sample_dynamic_threshold_mimic_scale"]
    nag_enable: bool = _TRAINING_DEFAULTS["sample_nag_enable"]
    nag_scale: float = _TRAINING_DEFAULTS["sample_nag_scale"]
    nag_tau: float = _TRAINING_DEFAULTS["sample_nag_tau"]
    nag_alpha: float = _TRAINING_DEFAULTS["sample_nag_alpha"]
    nag_sigma_end: float = _TRAINING_DEFAULTS["sample_nag_sigma_end"]
    nag_negative_prompt: str = _TRAINING_DEFAULTS["sample_nag_negative_prompt"]
    sensenova_timestep_shift: float = _TRAINING_DEFAULTS["sensenova_sample_timestep_shift"]
    sensenova_img_cfg_scale: float = _TRAINING_DEFAULTS["sensenova_sample_img_cfg_scale"]
    sensenova_cfg_norm: str = _TRAINING_DEFAULTS["sensenova_sample_cfg_norm"]
    # Optional. If set, an arch's sample() calls it as
    # step_progress_callback(completed_steps, total_steps) once per completed
    # denoising step; archs that don't wire it simply never call it.
    step_progress_callback: Optional[Callable[[int, int], None]] = None
    # Chimera-only explicit probe. Receives scalar-only records; ordinary and
    # scheduled samples leave it unset and pay no diagnostic reductions.
    cfg_probe_callback: Optional[Callable[[Dict[str, Any]], None]] = None


# ---------------------------------------------------------------------------
# Adapter selection (LyCORIS design boundary 3: the registry, not the trainer,
# says which adapter an architecture uses)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoRAAdapterPlan:
    """The adapter class an architecture uses plus the arguments it takes beyond
    the four every adapter takes (``trainer, rank, alpha, dtype``).

    Class and kwargs stay separable so a caller can compare a plan without
    constructing an adapter, which is what lets the registry gate run on CPU
    with no model.
    """

    adapter_cls: type
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def build(self, trainer, lora_rank: int, lora_alpha: int, lora_dtype):
        return self.adapter_cls(trainer, lora_rank, lora_alpha, lora_dtype,
                                **self.kwargs)

    @property
    def log_detail(self) -> str:
        if not self.kwargs:
            return ""
        return " (" + ", ".join(f"{k}={v}" for k, v in self.kwargs.items()) + ")"


#: "Initial DoRA" column of the design doc's architecture-feasibility table
#: (``docs/guides/LYCORIS_ADAPTER_DESIGN.md``), verbatim.
DORA_VERDICTS = ("dense", "dense_only", "deferred", "refused")


@dataclass(frozen=True)
class AdapterCapability:
    """Which ``(algorithm, weight_decompose)`` pairs ONE architecture supports.

    A declaration WITH GATES, deliberately in two halves: ``additive_family``
    and ``initial_dora`` record the design-doc verdict, while ``supported`` and
    ``trainable`` come from the two tables in
    ``core.adapters.capability``.

    TWO AXES. ``supported`` is what GENERATES here; ``trainable`` is what a
    trainer may construct, save and resume here. ``require()`` takes the axis as
    a mandatory argument so no caller can enable training by reading the
    generation row.
    """

    additive_family: bool
    initial_dora: str
    supported: FrozenSet[Tuple[str, bool]]
    refusals: Mapping[Tuple[str, bool], str]
    #: LoHa/LoKr/DoRA over a weight-only quantized base. Says nothing about
    #: ordinary LoRA, which IS allowed over one in both generation and training
    #: (``core.adapters.is_lora_wrappable_linear``; ``reject_quantized_base``
    #: gates full fine-tuning and exempts LoRA on purpose). True only where the
    #: architecture has no dense configuration, so enabling the family at all
    #: IS the quantized-base case; ``quantized_base_reason`` carries the scope
    #: either way.
    quantized_base_additive_family: bool
    quantized_base_reason: str = ""
    #: "Yes, later gate", read on the TRAINING axis: the family generates here
    #: but a trainer may not construct it, because the gate is this
    #: architecture's own rather than the general Phase 2 step. The sentence
    #: saying which gate is ``capability.TRAINING_REFUSAL_REASONS``.
    additive_gated: bool = False
    #: The TRAINING axis. Defaults to nothing trainable so a hand-built matrix
    #: cannot open training by omission; ``declare_adapter_capability`` fills it
    #: from ``TRAINABLE_ADAPTER_PAIRS``.
    trainable: FrozenSet[Tuple[str, bool]] = frozenset()
    trainable_refusals: Mapping[Tuple[str, bool], str] = field(
        default_factory=dict)

    def __post_init__(self) -> None:
        if self.initial_dora not in DORA_VERDICTS:
            raise ValueError(
                f"initial_dora={self.initial_dora!r} is not one of {DORA_VERDICTS}")
        object.__setattr__(self, "supported", frozenset(self.supported))
        object.__setattr__(self, "refusals",
                           MappingProxyType(dict(self.refusals)))
        object.__setattr__(self, "trainable", frozenset(self.trainable))
        trainable_refusals = dict(self.trainable_refusals)
        for pair in _ADAPTER_PAIRS:
            if pair not in self.trainable and not trainable_refusals.get(pair):
                trainable_refusals[pair] = (
                    f"{FAMILY_NAMES.get(pair, pair)} adapters cannot be trained "
                    f"on this architecture")
        object.__setattr__(self, "trainable_refusals",
                           MappingProxyType(trainable_refusals))
        untrainable = sorted(self.trainable - self.supported)
        if untrainable:
            raise ValueError(
                f"adapter pairs {untrainable} are declared trainable but do not "
                f"generate here; a checkpoint no loader accepts is not a feature")
        missing = [p for p in _ADAPTER_PAIRS
                   if p not in self.supported and not self.refusals.get(p)]
        if missing:
            raise ValueError(
                f"adapter pairs {missing} are neither supported nor given a "
                f"refusal reason")
        overlap = sorted(self.supported & set(self.refusals))
        if overlap:
            raise ValueError(f"adapter pairs {overlap} are both supported and refused")
        if not self.quantized_base_additive_family and not self.quantized_base_reason:
            raise ValueError("quantized_base_additive_family=False needs a reason")

    def _axis(self, axis: str) -> Tuple[FrozenSet[Tuple[str, bool]],
                                        Mapping[Tuple[str, bool], str]]:
        if axis == AXIS_GENERATION:
            return self.supported, self.refusals
        if axis == AXIS_TRAINING:
            return self.trainable, self.trainable_refusals
        raise ValueError(
            f"axis {axis!r} is not one of "
            f"({AXIS_GENERATION!r}, {AXIS_TRAINING!r})")

    def supports(self, algorithm: str, weight_decompose: bool = False,
                 axis: str = AXIS_GENERATION) -> bool:
        pairs, _refusals = self._axis(axis)
        return (algorithm, bool(weight_decompose)) in pairs

    def refusal_reason(self, algorithm: str, weight_decompose: bool = False,
                       axis: str = AXIS_GENERATION) -> Optional[str]:
        """Why the pair is refused on ``axis``, or ``None`` when it is allowed."""
        pairs, refusals = self._axis(axis)
        pair = (algorithm, bool(weight_decompose))
        if pair in pairs:
            return None
        return refusals.get(
            pair, f"adapter algorithm {algorithm!r} is not recognized")

    def require(self, algorithm: str, weight_decompose: bool, axis: str) -> None:
        """Raise unless the pair is allowed on ``axis``.

        ``axis`` is mandatory: the generation and training rows open
        separately, and defaulting to either is how a flip on one silently
        becomes a flip on the other.
        """
        reason = self.refusal_reason(algorithm, weight_decompose, axis=axis)
        if reason is not None:
            raise ValueError(reason)


def declare_adapter_capability(
    arch: str,
    *,
    additive_family: bool,
    initial_dora: str,
    additive_reason: str,
    quantized_base_reason: str,
    quantized_base_additive_family: bool = False,
    additive_gated: bool = False,
) -> AdapterCapability:
    """Build one architecture's matrix from its design-doc verdict.

    What is ENABLED is not decided here: it is read from the two tables in
    ``core.adapters.capability``, which generation reads too (it may not import
    this package -- see that module). A flip is one edit to a table; this
    refuses exactly what the table does not enable, so a refusal cannot be
    dropped without the pair being enabled in the same edit.
    """
    supported = declared_pairs(arch, AXIS_GENERATION)
    trainable = declared_pairs(arch, AXIS_TRAINING)
    refusals: Dict[Tuple[str, bool], str] = {}
    for algorithm, decompose in _ADAPTER_PAIRS:
        if (algorithm, decompose) in supported:
            continue
        # DoHa/DoKr are blocked twice over -- by the decomposition AND by the
        # additive algebra underneath it -- unless that algebra is enabled here,
        # in which case saying so would be false.
        if not decompose:
            reason = additive_reason
        else:
            reason = decompose_refusal_reason(arch, algorithm)
            if algorithm != ALGORITHM_LORA and (algorithm, False) not in supported:
                # Blocked twice over: by the decomposition AND by the algebra
                # under it.
                reason = f"{reason}; and {additive_reason}"
        refusals[(algorithm, decompose)] = f"{arch}: {reason}"

    trainable_refusals: Dict[Tuple[str, bool], str] = {}
    for pair in _ADAPTER_PAIRS:
        if pair in trainable:
            continue
        # A pair that does not generate here cannot be trained here either, and
        # the generation reason is the one that actually blocks it.
        if pair in supported:
            reason = (decompose_refusal_reason(arch, pair[0]) if pair[1]
                      else training_refusal_reason(arch))
            trainable_refusals[pair] = (
                f"{arch}: {FAMILY_NAMES[pair]} adapters cannot be trained -- "
                f"{reason}")
        else:
            trainable_refusals[pair] = refusals[pair]

    return AdapterCapability(
        additive_family=additive_family,
        initial_dora=initial_dora,
        supported=supported,
        refusals=refusals,
        quantized_base_additive_family=quantized_base_additive_family,
        quantized_base_reason=f"{arch}: {quantized_base_reason}",
        additive_gated=additive_gated,
        trainable=trainable,
        trainable_refusals=trainable_refusals,
    )


#: ``ArchHandler``'s default: an architecture that declares no matrix supports
#: nothing, matching ``lora_adapter_class()``, which also refuses by default.
NO_ADAPTER_CAPABILITY = AdapterCapability(
    additive_family=False,
    initial_dora="refused",
    supported=frozenset(),
    refusals={pair: "this architecture declares no adapter capability matrix"
              for pair in _ADAPTER_PAIRS},
    quantized_base_additive_family=False,
    quantized_base_reason="this architecture declares no adapter capability matrix",
    trainable=frozenset(),
    trainable_refusals={
        pair: "this architecture declares no adapter capability matrix"
        for pair in _ADAPTER_PAIRS},
)


def resolve_scope_csv(trainer, key: str, default: str) -> str:
    """An arch's LoRA scope string: trainer attribute, then run config, then the
    architecture's own default. Empty string means "unset" at every tier."""
    return (getattr(trainer, key, "")
            or trainer.config.get(key, "")
            or default)



# Forward-ref only for typing; avoids a hard import cycle with wiring.py.
try:  # pragma: no cover - typing convenience
    from core.training.components.wiring import ComponentWiringSpec, TemporalSpec
except Exception:  # pragma: no cover
    ComponentWiringSpec = Any  # type: ignore
    TemporalSpec = Any  # type: ignore


class ArchHandler(ABC):
    """Per-architecture handler bound to a trainer via composition.

    Subclasses set ``name`` (== the ``_build_cache_namespace`` arch string, plan
    R6) and ``wiring`` (a ComponentWiringSpec, plan A.4). All canonical methods
    take ``trainer`` explicitly (handler stays stateless w.r.t. trainer state).

    P0/P1: every method is a stub raising NotImplementedError. Bodies are moved
    from base_trainer.py in phases P3-P7; nothing calls them until then.
    """

    #: Registry key — MUST equal the arch string from _build_cache_namespace
    #: (base_trainer.py:9821-9838). Cache-stability invariant (plan R6).
    name: str = ""

    #: Component-wiring spec (components/wiring.py). Placeholder in P0/P1.
    wiring: "ComponentWiringSpec" = None  # type: ignore

    #: Minimum PIXEL-dimension alignment this arch requires, i.e. every training
    #: image's width/height must be a multiple of this. Default 8 = the VAE
    #: downscale factor (SD/SDXL, latent = pixel/8). Patchified DiTs additionally
    #: patchify the latent by patch_spatial (=2), so their pixel dims must be a
    #: multiple of vae_scale(8) * patch_spatial(2) = 16, and their patchify asserts
    #: on non-conforming dims (e.g. Anima). Used by the no-bucketing area-fit and
    #: the resolution-curriculum refit to align dims to the ARCH's requirement,
    #: not just to /8. Overridden to 16 by every patchified DiT handler below.
    pixel_align: int = 8

    #: Number of repeated DiT blocks when this architecture supports selecting
    #: a checkpointed prefix by count. None means the generic partial-depth
    #: controls are unsupported and explicit values must be refused.
    dit_checkpoint_block_count: Optional[int] = None

    #: Whether the architecture implements complete-coverage DiT partition
    #: training. This is narrower than merely having image tokens.
    supports_dit_partition_training: bool = False

    def dit_partition_adapter(self):
        return None

    #: Sequence axis of ONE item's text embedding, i.e. of the ``[1, ...]``
    #: tensor ``encode_caption`` returns, as consumed by the batch-assembly
    #: collation in ``BaseTrainer._collate_text_embeddings``.
    #:
    #: 1 is right for ``[1, L, D]`` (SD/SDXL/Z-Image/MiniT2I/FLUX.2/...) AND for
    #: Krea 2's ``[1, L, num_layers, D]``. Lens and Ideogram 4 stack layers
    #: FIRST (``[1, num_layers, L, D]``), so for them axis 1 is num_layers --
    #: reading it as the length makes every item in a batch report the same
    #: value, skips the padding branch, and lets ``torch.cat`` raise on any
    #: batch whose captions tokenise to different L. They override this to 2.
    text_seq_axis: int = 1

    #: TEMPORAL analogue of ``pixel_align`` (Phase 6a): the arch's clip-length
    #: grid, latent-frame closed form, fixed frame rate (if any), default
    #: training clip lengths and canvas envelope, declared once in
    #: ``core.models.components.wiring.TemporalSpec`` and shared with the
    #: GENERATION side (route validation, ``/schema/arch-capabilities``).
    #:
    #: ``None`` for every image / audio architecture — that is also what makes
    #: it the video predicate the trainer branches on
    #: (``BaseTrainer._temporal_spec()``), instead of an ``is_<arch>`` flag that
    #: has to be extended for each new video arch.
    temporal: Optional["TemporalSpec"] = None

    #: Token identifying the SPATIAL TILING configuration this arch's video VAE
    #: uses to encode a training clip, folded into the clip cache key.
    #:
    #: Tiling is not a determinism nicety: on MiniMax-H3, flipping the shipped
    #: tiling flags with everything else held fixed moved the latents by
    #: rel-RMS 0.355 (384x384) / 0.0952 (640x384). A cached latent produced
    #: under one policy is NOT interchangeable with generation under the other,
    #: so the policy has to be part of the key.
    #:
    #: ``None`` means "this arch does not configure tiling for clip encode",
    #: which is true of LTX-2.3 (``ltx2_ops.vae_encode_clip`` calls
    #: ``vae.encode`` with whatever the loader set) and keeps its keys
    #: unchanged. An arch that pins a policy sets a stable string here.
    clip_vae_tiling_policy: Optional[str] = None

    #: Token identifying the AUDIO preprocessing chain of a window-level clip
    #: record (Phase 6b). ``None`` for an arch whose clip record holds only a
    #: video latent — which keeps LTX-2.3's keys unchanged — and a stable string
    #: for one whose record also holds the window's audio latent
    #: (``vae_encode_clip_audio`` below). Part of the clip cache key for the same
    #: reason the tiling policy is: two records built by different audio chains
    #: are different data and must not share an address.
    clip_audio_prep_version: Optional[str] = None

    #: Trainer attribute the wiring's ``latent_io`` module paths are rooted at.
    #: ``None`` = the trainer itself, which is what SD/SDXL's ``"unet.conv_in"``
    #: spelling needs; every DiT roots its paths at the transformer.
    latent_io_root_attr: Optional[str] = "transformer"

    #: Timestep convention this architecture's ``train_step`` noise-mixing
    #: formula uses: which end of the trainer's ``[0,1]`` ``timestep_sampler``
    #: output is a CLEAN (noise-free) latent.
    #:
    #:   ``"t0"`` -- sampler ``t=0`` is clean, ``t=1`` is pure noise. The
    #:   SD3/FLUX/Z-Image-style convention (``noisy = (1-t)*latents + t*noise``)
    #:   used by every architecture in this codebase except the two below.
    #:   ``"t1"`` -- sampler ``t=1`` is clean, ``t=0`` is pure noise
    #:   (``noisy = t*latents + (1-t)*noise``). SenseNova and MiniT2I.
    #:
    #: This is NOT a distribution choice -- it fixes what a
    #: ``timestep_sampling.mean`` biased toward 0 or 1 actually MEANS for a
    #: given architecture: the same ``mean=-0.8`` concentrates sampling near
    #: the CLEAN side under ``"t0"`` and near the NOISE side under ``"t1"``.
    #: Declared here as the architecture's fixed default. SD15ArchHandler /
    #: SDXLArchHandler override ``resolve_timestep_convention()`` instead,
    #: because that ONE handler flips between the two conventions depending on
    #: the run's ``noise_process`` (the ddpm/flow branches in
    #: ``ops/sd_sdxl_ops.py`` use opposite ends of the sampler range).
    timestep_convention: str = "t0"

    def validate_runtime_latent(self, trainer, value) -> None:
        raise ValueError('This architecture has no checkpoint encoding-buffer geometry contract')

    def guidance_loss_refusal(self, trainer: Any) -> Optional[str]:
        """Why the loaded checkpoint cannot take the guidance-target loss, else None.

        The capability table answers per architecture; this answers for a
        variant only known after loading (e.g. a guidance-distilled checkpoint).
        """
        return None

    def resolve_timestep_convention(self, trainer: Any = None) -> str:
        """Returns ``"t0"`` or ``"t1"`` -- see ``timestep_convention``.

        Default: the class attribute, independent of trainer state. Overridden
        only by handlers whose convention depends on trainer runtime config
        (SD15/SDXL: ``trainer.noise_process``).
        """
        return self.timestep_convention

    #: Which velocity this architecture's ``train_step`` regresses onto, i.e.
    #: the ``velocity_sign`` its predictions must be handed to
    #: ``ops/x0_recovery.predict_x0`` with. The two admitted strings are
    #: ``ops.x0_recovery.VELOCITY_SIGNS``:
    #:
    #:   ``"eps_minus_x0"`` -- ``v = noise - x0`` (=> ``x0 = z - t*v``), the
    #:   usual flow-matching sign. ``"x0_minus_eps"`` -- ``v = x0 - noise``
    #:   (=> ``x0 = z + t*v``), the inverted one.
    #:
    #:   ``None`` -- this architecture's network does not emit a velocity, so no
    #:   sign applies. MiniT2I and SenseNova emit x_0 directly and build their
    #:   target as a SCALED difference against the noisy sample, not against the
    #:   noise, so any sign declared for them would be a value ``predict_x0``
    #:   would silently misuse. ``None`` is also the unset default: a new handler
    #:   that forgets to declare fails ``velocity_sign_declaration_test.py``
    #:   rather than inheriting a plausible sign.
    #:
    #: The declaration exists because a wrong sign is silent -- no exception, no
    #: NaN, a tensor off by ``2*t*v``. Callers read it here instead of
    #: hardcoding a literal per call site.
    velocity_sign: Optional[str] = None

    # Opt-in continuation of named gradients, RNG and encoding buffers.
    training_runtime_contract: Optional[str] = None

    #: Whether this architecture's ``train_step`` folds
    #: ``trainer.reconstruction_loss_weight`` into the loss. ``False`` -- the
    #: unset default -- makes ``BaseTrainer._warn_unused_loss_weighting_keys``
    #: report a configured weight as dropped instead of dropping it silently.
    #: Orthogonal to the run's forward: a ControlNet run never consumes the
    #: weight whatever this says, because its forward is
    #: ``train_step_controlnet``. Pinned against ``ops/`` by
    #: ``unused_loss_regularization_warning_test.py``.
    consumes_reconstruction_loss_weight: bool = False

    #: Whether this architecture's ``train_step`` folds the crop-decode
    #: auxiliary loss (``ops/crop_decode_loss.compute_crop_decode_loss``) into
    #: the loss. ``False`` -- the unset default -- suppresses the "Crop decode
    #: auxiliary loss: ENABLED" line and reports the configured weight as
    #: dropped instead. Same forward caveat as above: a ControlNet run never
    #: consumes it. Pinned against ``ops/`` by
    #: ``unused_loss_regularization_warning_test.py``.
    consumes_crop_decode_loss: bool = False

    #: Whether this architecture's ``train_step`` hands the convergence
    #: diagnostics a decodable single-step x_0. The one producer is
    #: ``ops/crop_decode_loss.compute_crop_decode_loss``, so this is true exactly
    #: of the architectures that reach that op -- under the widened
    #: ``crop_decode_or_x0_capture_needed`` gate, not the crop-decode weight.
    #: ``False`` -- the unset default -- makes ``train()`` say so on the
    #: "Convergence diagnostics: ENABLED" line rather than promise latent
    #: metrics that cannot appear. Same forward caveat as above: a ControlNet
    #: run supplies nothing on any architecture. Pinned against ``ops/`` by
    #: ``convergence_diagnostics_test.py``.
    supplies_predicted_latent: bool = False

    #: At which stage this architecture can build the SAME null condition its
    #: inference CFG uncond branch uses, or ``None`` when it cannot build one at
    #: all. Three admitted values:
    #:
    #:   ``None``        no aligned null exists here. An explicitly supplied
    #:                   ``cfg_uncond_drop_rate`` -- INCLUDING ``0.0`` -- is
    #:                   refused before the model loads, never accepted and
    #:                   ignored. Mirrored for the API process by
    #:                   ``api/arch_capabilities.CFG_NULL_STAGE_BY_ARCH``, which
    #:                   `cfg_null_resolver_test.py` pins against this value.
    #:   ``"collated"``  the null is a rewrite of already-encoded, batched
    #:                   conditioning (``apply_cfg_null_collated``).
    #:   ``"encode"``    the null has to be built while encoding the item,
    #:                   because the inference baseline differs in the token
    #:                   sequence itself (``encode_prompt_cfg_null``).
    #:   ``"caption"``   inference null is the ordinary empty-caption encode;
    #:                   BaseTrainer routes it through ``encode_caption("")``.
    #:
    #: This is a capability declaration, not the implementation: a handler that
    #: sets a collated/encode stage must also override its named hook.
    cfg_null_stage: Optional[str] = None

    #: Whether this handler's ``generate_sample`` actually forwards
    #: ``SampleContext.step_progress_callback`` into the arch's sample loop.
    #: The capability table (``api.arch_capabilities``) only says whether
    #: ``sample()`` runs at all, not whether it drives this callback -- an
    #: arch can pass the capability check and still never move the bar past
    #: its start position. Trainer-side ``emit_start()`` gates on BOTH.
    #: Flip this to ``True`` on a handler only once its ``generate_sample``
    #: actually calls ``step_progress_callback``.
    wires_sample_step_progress: bool = False

    def __init__(self, trainer: Any = None):
        # Optional back-reference (same contract as BaseLoRAAdapter). Canonical
        # methods still take ``trainer`` explicitly; this is a convenience only.
        self.trainer = trainer

    #: Which ``(algorithm, weight_decompose)`` pairs this architecture supports.
    #: Every registered handler overrides it; no caller yet (Phase 2/3).
    adapter_capability: AdapterCapability = NO_ADAPTER_CAPABILITY

    def lora_adapter_class(self) -> type:
        """This architecture's ``BaseLoRAAdapter`` subclass.

        Overrides import it inside the method, not at module scope: this
        package is imported from ``base_trainer``, i.e. while
        ``core.training`` is still initialising.
        """
        raise NotImplementedError(
            f"{type(self).__name__} (arch '{self.name}') declares no LoRA "
            f"adapter class, so LoRA training cannot be dispatched for it."
        )

    def lora_adapter_kwargs(self, trainer) -> Dict[str, Any]:
        """Constructor arguments beyond ``(trainer, rank, alpha, dtype)``.

        Where an architecture resolves its scope strings from the run config.
        Insertion order is also the order the trainer logs them in.
        """
        return {}

    def lora_adapter_plan(self, trainer) -> LoRAAdapterPlan:
        return LoRAAdapterPlan(self.lora_adapter_class(),
                               self.lora_adapter_kwargs(trainer))

    @abstractmethod
    def load_components(self, trainer) -> None:
        """Was ``_load_<arch>_components`` (base_trainer.py:1122+)."""
        raise NotImplementedError

    def resolve_wiring(self, trainer) -> "ComponentWiringSpec":
        """This RUN's wiring, before any swap is folded in.

        The arch constant for every architecture whose latent geometry is fixed
        by the architecture. MiniT2I overrides it because ITS geometry is a
        per-checkpoint config value (pixel 3ch/patch 16 vs latent 4-or-16ch/patch
        2), so the constant describes only one of its two shapes.
        """
        return self.wiring

    #: Whether this architecture's forward actually reads ``trainer.tread_config``
    #: / ``blockskip_config``. Both are built centrally for every run, so only the
    #: handler knows whether they mean anything here — and a REPA tap can only
    #: collide with a block-loop feature the architecture consumes.
    consumes_block_loop_features: bool = False

    def repa_tap(self, trainer) -> "RepaTapPoint":
        """Where REPA reads this architecture's intermediate image tokens.

        An architecture is REPA-capable only once it answers this AND its
        forward stashes ``_repa_tap_out`` at ``_repa_tap_depth`` (by assignment
        in a block loop we own, or by a hook where we do not); both live with
        the architecture because the module carrying the tap, the block count
        and the hidden width all differ. Refusing by default is what keeps
        ``repa_enable`` from being accepted and silently ignored.
        """
        from core.training.repa import refuse_repa

        refuse_repa(self.name)

    def check_vae_compatibility(self, facts, *, trainer=None,
                                base_model_path=None):
        """``(compatible, reason)`` for a candidate VAE against this arch (§7.4).

        Delegates to the shared gate, which answers from the arch's declared
        wiring. Overridden only by an arch whose declaration cannot answer for
        the checkpoint in hand.
        """
        from core.models.common.vae_source import check_vae_compatibility

        return check_vae_compatibility(facts, self.name)

    def apply_vae_swap(self, trainer, resolved, module=None) -> Any:
        """Install ``resolved`` (a ``ResolvedVAE``) as this run's VAE and resize
        the backbone's latent I/O to its channel count. Returns a ``ResizeReport``.

        ONE implementation for every architecture (design §8.1): the only
        per-arch inputs are the declared ``LatentIOSpec`` and where its module
        paths are rooted. Call BEFORE the optimizer is built —
        ``resize_latent_io`` rebinds Parameters.

        ``module``: an already-materialised VAE for ``resolved``, when the
        caller had to build one earlier (a loader that must hand the VAE to the
        pipeline constructor); avoids reading the weights a second time.
        """
        from core.models.components.latent_io import resize_latent_io

        wiring = self.resolve_wiring(trainer)
        spec = getattr(wiring, "latent_io", None)
        if spec is None:
            raise ValueError(
                f"arch '{self.name}' declares no latent I/O, so its VAE cannot "
                f"be swapped")

        config = getattr(trainer, "config", None) or {}
        from core.training.vae_swap import initialization_mode
        requested_init = initialization_mode(config, self.name)
        init = "zero" if module is not None else requested_init

        trainer.vae = module if module is not None else resolved.load_module(
            torch_dtype=getattr(trainer, "vae_dtype", None))
        root = (trainer if self.latent_io_root_attr is None
                else getattr(trainer, self.latent_io_root_attr))
        report = resize_latent_io(root, spec, resolved.latent_channels,
                                  new_channel_init=init)
        trainer.wiring = wiring.replace(
            latent_channels=resolved.latent_channels,
            vae_norm=resolved.norm,
            vae_norm_pack=resolved.norm_pack,
        )
        # Read by the latent cache namespace, the save-side declaration and
        # strict_validation.
        trainer.vae_identity = resolved
        trainer.vae_latent_channels = resolved.latent_channels
        return report

    def calibrate_before_training(self, trainer, datasets, bucket_manager) -> None:
        """A one-off calibration that needs the run's DATASETS, run once from
        ``train()`` before the first step. No-op for every architecture whose
        schedule is fixed by its checkpoint alone.
        """
        return None

    @abstractmethod
    def setup_block_swap(self, trainer) -> None:
        """Was ``setup_<arch>_block_swap`` — wrapper construction only; the
        optimizer/fused validation stays central (plan R2)."""
        raise NotImplementedError

    def depth_blocks(self, trainer) -> Optional[Sequence[Any]]:
        """The architecture's blocks in FORWARD order, for layer-wise LR decay.

        The one source of "depth" (D17 of docs/guides/LR_SCHEDULER_DESIGN.md):
        entry ``j`` is depth ``j``, and an optimizer group's parameters are
        split and scaled by it. An entry is one block, or an iterable of blocks
        that share a depth -- Ideogram 4 runs a conditional and an
        unconditional copy of one stack, whose layer ``j`` is the same depth in
        both.

        ``None`` = this architecture defines no total order over depth, which
        is what U-Net skip connections are: `lr_layer_decay` is refused for it
        in ``api/arch_capabilities.py``, and this returning None is the code
        saying the same thing.
        """
        return None

    @abstractmethod
    def setup_attention_backend(self, trainer) -> None:
        """Was ``_setup_attention_backend_<arch>`` (per-arch body)."""
        raise NotImplementedError

    @abstractmethod
    def encode_prompt(self, trainer, prompt, *, requires_grad: bool = False):
        """Was the per-arch ``_encode_prompt_*`` body. Returns embeds, or
        ``(embeds, pooled)`` for pooled archs (SDXL)."""
        raise NotImplementedError

    def encode_prompt_cfg_null(self, trainer, prompt, *,
                               requires_grad: bool = False, **kwargs):
        """The ``cfg_null=True`` branch of ``encode_prompt``: build the prompt
        encoding the architecture's INFERENCE uncond branch would build, rather
        than encoding ``prompt``.

        Spelled as its own method instead of an ``encode_prompt(..., cfg_null)``
        flag so a handler that has not implemented the encode stage REFUSES
        rather than swallowing an unrecognised keyword. Only a handler with
        ``cfg_null_stage == "encode"`` may override it.

        ``kwargs`` carries whatever the arch's own ``encode_prompt`` accepts
        beyond the prompt (SenseNova: ``reference_image_paths``). They are
        forwarded rather than dropped so the override can REFUSE a conditioning
        its null does not represent, instead of quietly building a different
        one.
        """
        self._reject_cfg_null("encode_prompt_cfg_null", "encode")

    def apply_cfg_null_collated(self, trainer, conditioning, auxiliary,
                                drop_mask):
        """Rewrite the rows of an ALREADY-ENCODED, already-collated batch that
        ``drop_mask`` selects into the architecture's inference null condition,
        and return the rewritten ``(conditioning, auxiliary)``.

        ``drop_mask`` is a CPU boolean mask: the one draw sampled per assembled
        optimization batch on the first MNT transform, and (when
        ``cfg_uncond_drop_per_mnt`` is on) independently redrawn per later
        transform (``BaseTrainer.cfg_drop_mask_for_mnt``) -- always THIS
        forward's own label, never assumed shared with any other MNT
        transform of the same batch. Only a handler with
        ``cfg_null_stage == "collated"`` may override it.
        """
        self._reject_cfg_null("apply_cfg_null_collated", "collated")

    def guidance_null_condition(self, trainer):
        """For the guidance-target teacher: ``(conditioning, auxiliary)`` rows ->
        the same rows as the inference null, through this stage's own rewrite.
        None when guidance is off, so the ops body skips the teacher.
        """
        from core.training import guidance_loss
        if not guidance_loss.active(trainer.config):
            return None

        def null(conditioning, auxiliary):
            every_row = torch.ones(conditioning.shape[0], dtype=torch.bool, device=conditioning.device)
            return self.apply_cfg_null_collated(trainer, conditioning, auxiliary, every_row)
        return null

    def apply_cfg_null_step(self, trainer, ctx, conditioning, auxiliary):
        """THE call site of the collated hook: a handler's own ``train_step``.

        Every ``cfg_null_stage == "collated"`` handler calls this first and
        passes the result on to its ops body, so the rewrite happens at one
        level for all of them -- before the ops body's device/dtype moves, so
        the clone is a host-side copy rather than a device one, and before any
        arch-specific reshaping of the conditioning.
        """
        if getattr(ctx, "cfg_drop_mask", None) is None:
            return conditioning, auxiliary
        return self.apply_cfg_null_collated(trainer, conditioning, auxiliary,
                                            ctx.cfg_drop_mask)

    def _reject_cfg_null(self, hook: str, stage: str):
        raise NotImplementedError(
            f"{type(self).__name__} (arch '{self.name}') declares "
            f"cfg_null_stage={self.cfg_null_stage!r} and does not implement "
            f"{hook}(), which belongs to the '{stage}' stage. An aligned CFG "
            f"null condition is not available for this architecture."
        )

    def collate_aux(self, trainer, batch) -> dict:
        """Was ``_collate_<arch>_aux`` (e.g. ``_collate_anima_aux``).

        No-op default: most archs carry no auxiliary batch payload. Anima
        overrides to assemble the LLM-adapter side payload (source_mask, t5 ids).
        """
        return {}

    @abstractmethod
    def vae_encode(self, trainer, image_tensor, *, image=None, width: int = None,
                   height: int = None, vae_device=None, debug_preprocessing: bool = False):
        """The per-arch branch of ``BaseTrainer.encode_image`` (P5).

        Called by the ``encode_image`` wrapper, which keeps the shared pre-amble
        (resize/crop/micro-cond stash, numpy->tensor) and shared post-amble
        (final ``latents.to(training_dtype, cpu)``) VERBATIM. For the 7 VAE archs
        the wrapper runs this INSIDE ``with torch.no_grad()`` and passes
        ``image_tensor`` already staged on ``vae_device``/``vae_dtype``; the body
        returns raw ``latents`` (still on the VAE device). Pixel-space / minit2i
        (dispatched BEFORE the shared VAE staging, since it may have no VAE) is
        fully self-contained and returns the final CPU tensor directly.
        ``image`` (PIL) is used by the Lens/Ideogram4/Krea2 branches."""
        raise NotImplementedError

    def vae_encode_clip_audio(self, trainer, video_path: str, start_time: float,
                              duration: float):
        """The AUDIO latent of the same clip window ``vae_encode_clip`` encodes.

        Default ``None``: an arch whose clip record is video-only (LTX-2.3 —
        which trains video-only with a grad-free dummy audio branch) never
        produces one, and the cache record then carries exactly the fields it
        always had. MiniMax-H3 overrides it, because its audio rows are part of
        the SAME packed sequence its video rows are and its LoRA targets are
        shared by both modalities.

        Cut by the SAME ``[start_time, start_time + duration)`` window as the
        frames, so A/V alignment is a construction property. ``None`` also means
        "this source has no audio", which the arch's train step must handle.
        """
        return None

    @abstractmethod
    def vae_decode(self, trainer, latents, *, latent_h: int, latent_w: int) -> torch.Tensor:
        """Latent->pixel decode (reused by sampling)."""
        raise NotImplementedError

    @abstractmethod
    def train_step(self, trainer, ctx: TrainStepContext) -> Tuple[float, float, float]:
        """Was ``train_step_<arch>`` (base_trainer.py:6155-8071).
        Returns (loss, pred_loss, recon_loss) — identical contract to today."""
        raise NotImplementedError

    def sample_metadata(self, trainer, sample):
        return {}

    @abstractmethod
    def sample(self, trainer, sample_ctx: SampleContext):
        """Was ``_generate_sample_<arch>`` / ``generate_sample``
        (base_trainer.py:8216-9777). Returns a PIL image or ``None``."""
        raise NotImplementedError
