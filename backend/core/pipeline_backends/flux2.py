
from core.inference.cancellation import GenerationCancelled
from typing import Dict, Any, Optional, List, Callable, Tuple, Mapping
from contextlib import nullcontext
from PIL import Image
import torch
import json
import os
import sys
import gc
import random
import weakref
from pathlib import Path
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionXLPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
    StableDiffusionControlNetPipeline,
    StableDiffusionXLControlNetPipeline,
    ControlNetModel
)
from config.settings import settings
from extensions.base_extension import BaseExtension
from core.model_loader import ModelLoader, ModelSource
from core.inference.prompt_embedding_cache import encode_conditioning_schedule, move_conditioning
from core.prompts.prompt_schedule import PromptTexts, build_prompt_schedule
from core.inference.schedulers import get_scheduler
from core.inference.custom_sampling import custom_sampling_loop, custom_img2img_sampling_loop, custom_inpaint_sampling_loop
from core.inference.callback_utils import callback_requests
from core.inference.schedule_utils import snapshot_schedule_scalars
from core.inference.flow_schedules import clone_flow_scheduler
from core.models.flux2.sampling_schedule import prepare_schedule
from core.models.flux2.vae_alignment import forward_with_noise as _aligned_forward, validate_noise_contract
from core.models.components.vae_registry import (
    normalize as _vae_normalize,
    denormalize as _vae_denormalize,
)
import time as _time
from core.inference.generation_timing import generation_timer


def _set_flux2_nag_negpip_backend(diffusers_backend: str) -> None:
    """Set ``_attention_backend`` on the 6 vendored NAG/NegPip Flux.2 processor classes.

    The vendored NAG/NegPip processors funnel every attention call through their
    ``_sdpa`` helper (``nag_flux2._sdpa``), which forwards ``self._attention_backend``
    to diffusers' ``dispatch_attention_fn``. All six classes read the per-class
    attribute, so setting it once on each class covers every instance the wrappers
    install. ``dispatch_attention_fn`` normalizes the string itself
    (``AttentionBackendName(backend)``), so the diffusers backend string is exactly
    what each ``_sdpa`` needs.

    Imported lazily so a FLUX.2 run that never touches NAG/NegPip pays nothing, and so
    an import hiccup inside those modules cannot break the default (registry) path.
    """
    from core.inference.nag_flux2 import (
        NAGFlux2AttnProcessor,
        NAGFlux2ParallelSelfAttnProcessor,
    )
    from core.inference.negpip_flux2 import (
        NegPipFlux2AttnProcessor,
        NegPipFlux2ParallelSelfAttnProcessor,
        NegPipNAGFlux2AttnProcessor,
        NegPipNAGFlux2ParallelSelfAttnProcessor,
    )
    for cls in (
        NAGFlux2AttnProcessor,
        NAGFlux2ParallelSelfAttnProcessor,
        NegPipFlux2AttnProcessor,
        NegPipFlux2ParallelSelfAttnProcessor,
        NegPipNAGFlux2AttnProcessor,
        NegPipNAGFlux2ParallelSelfAttnProcessor,
    ):
        cls._attention_backend = diffusers_backend


def _install_flux2_conduit_processors(transformer, canonical_backend, mode) -> int:
    """Install ConduitFlux2* processors on the NON-KV default attention modules.

    Gated on the CURRENT processor type so the reference-image KV-cache processors
    (Flux2KVAttnProcessor / Flux2KVParallelSelfAttnProcessor) are NOT clobbered --
    they stay on the diffusers registry (run native after the caller resets the
    diffusers global). Returns the count of modules migrated.
    """
    from diffusers.models.transformers.transformer_flux2 import (
        Flux2Attention,
        Flux2AttnProcessor,
        Flux2ParallelSelfAttention,
        Flux2ParallelSelfAttnProcessor,
    )
    from core.inference.conduit_flux2 import (
        ConduitFlux2AttnProcessor,
        ConduitFlux2ParallelSelfAttnProcessor,
    )
    migrated = 0
    for module in transformer.modules():
        proc = getattr(module, "processor", None)
        if isinstance(module, Flux2Attention) and type(proc) is Flux2AttnProcessor:
            module.set_processor(ConduitFlux2AttnProcessor(canonical_backend, mode))
            migrated += 1
        elif isinstance(module, Flux2ParallelSelfAttention) and type(proc) is Flux2ParallelSelfAttnProcessor:
            module.set_processor(ConduitFlux2ParallelSelfAttnProcessor(canonical_backend, mode))
            migrated += 1
    return migrated


def set_flux2_attention_backend(transformer, backend, attention_impl="diffusers") -> str:
    """Honor the selected attention backend for a FLUX.2 inference run.

    FLUX.2 uses diffusers' OWN attention registry (``dispatch_attention_fn``), which we
    keep intact (NOT rerouted through SushiUI's unified conduit) so diffusers' context-
    parallel + varlen machinery keeps working. Instead we drive that registry from the
    SAME canonical backend string the rest of SushiUI uses, setting two things from ONE
    source string:

      1. The DEFAULT processors (``Flux2AttnProcessor`` / ``Flux2ParallelSelfAttnProcessor``)
         via ``transformer.set_attention_backend`` -- this also sets diffusers' global
         active backend so the registry propagates to any processor left at ``None``.
      2. The vendored NAG / NegPip processor classes, whose ``_sdpa`` choke point reads
         the per-class ``_attention_backend`` attribute (see
         :func:`_set_flux2_nag_negpip_backend`).

    ``set_attention_backend`` is wrapped in try/except: some diffusers builds reject
    ``flash``/``sage`` (missing flash-attn / sageattention, unsupported head_dim, etc.),
    in which case we fall back to ``native`` for BOTH the default path and the NAG/NegPip
    processors. Selecting ``normal``/``none``/``native`` (or leaving it unset) maps to
    ``native`` and is byte-identical to the pre-wiring behavior (attention_type was
    previously ignored and FLUX.2 always ran native).

    Returns the diffusers backend string actually applied ("native" on any fallback).
    """
    from core.attention import normalize_backend, to_diffusers_backend

    canonical = normalize_backend(backend)

    # attention_impl='conduit' (new default): route the DEFAULT + NAG/NegPip attention
    # through SushiUI's unified conduit (enables conduit-only backends such as tq on FLUX.2).
    # attention_impl='diffusers': byte-identical legacy path via diffusers' registry.
    if attention_impl == "conduit":
        from core.attention import AttentionMode
        from core.inference.nag_flux2 import set_flux2_nag_negpip_conduit
        try:
            transformer.set_attention_backend("native")
        except Exception:
            pass
        migrated = _install_flux2_conduit_processors(transformer, canonical, AttentionMode.INFERENCE)
        # NAG/NegPip choke point (_sdpa) -> conduit, reading the CANONICAL string.
        _set_flux2_nag_negpip_backend(canonical)
        set_flux2_nag_negpip_conduit(True)
        print(f"[FLUX.2] Attention impl: conduit backend='{canonical}' "
              f"(requested '{backend}'); {migrated} default attn modules migrated")
        return f"conduit:{canonical}"

    # attention_impl='diffusers' (legacy): drive diffusers' own registry.
    from core.inference.nag_flux2 import set_flux2_nag_negpip_conduit
    set_flux2_nag_negpip_conduit(False)
    diffusers_backend = to_diffusers_backend(canonical)  # 'native' | 'flash' | 'sage'

    # (1) Default processors + diffusers' global active backend.
    applied = diffusers_backend
    try:
        transformer.set_attention_backend(diffusers_backend)
    except Exception as e:
        if diffusers_backend != "native":
            print(f"[FLUX.2] Attention backend '{diffusers_backend}' unavailable "
                  f"({e}); falling back to native")
            try:
                from api.generation_status import add_warning
                add_warning(
                    f"FLUX.2 attention backend '{diffusers_backend}' unavailable "
                    f"({e}); falling back to native",
                    code="attention_downgrade",
                )
            except Exception:
                pass
        applied = "native"
        try:
            transformer.set_attention_backend("native")
        except Exception:
            # Even native rejected (very old diffusers lacking the registry API):
            # leave diffusers' default in place -- dispatch stays native.
            pass

    # (2) NAG / NegPip processor class-attrs (choke point: nag_flux2._sdpa).
    _set_flux2_nag_negpip_backend(applied)

    print(f"[FLUX.2] Attention backend: {applied} "
          f"(requested '{backend}' -> canonical '{canonical}')")
    return applied


# Target sets per block class; the key stem is the module path with dots
# replaced, exactly as flux2_adapter writes it.
_FLUX2_TARGET_ATTRS = {
    "Flux2Attention": ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj",
                       "add_v_proj", "to_add_out"),
    "Flux2ParallelSelfAttention": ("to_qkv_mlp_proj", "to_out"),
    "Flux2FeedForward": ("linear_in", "linear_out"),
}


_FLUX2_LORA_PREFIXES = ("lora_transformer_", "lora_te_")


def _flux2_lora_stem(raw_stem: str) -> Optional[str]:
    """Suffix-stripped key -> stem, or None for a key that is not FLUX.2's."""
    return raw_stem if raw_stem.startswith(_FLUX2_LORA_PREFIXES) else None


def _flux2_lora_groups(tensors: Mapping[str, torch.Tensor]):
    """``(transformer groups, text-encoder groups)``: the COMPLETE factor groups,
    keyed by the stem the builder looks up.

    The builder reads these rather than raw keys, so the counter and the builder
    accept the same set of files -- a spelling one takes and the other does not
    is a file that declares N and applies 0.
    """
    from core.adapters import group_adapter_tensors

    groups = group_adapter_tensors(tensors, _flux2_lora_stem).groups
    unet = {s: g for s, g in groups.items() if s.startswith("lora_transformer_")}
    return unet, {s: g for s, g in groups.items() if s not in unet}


def _flux2_declared_counts(tensors: Mapping[str, torch.Tensor]):
    """``(transformer, text encoder)`` DECLARED branch counts; see
    ``core.adapters.groups.declared_groups`` for the half-pair term."""
    from core.adapters.groups import declared_groups

    stems = declared_groups(tensors, _flux2_lora_stem)
    unet = sum(1 for s in stems if s.startswith("lora_transformer_"))
    return unet, len(stems) - unet


def _flux2_transformer_lora_targets(transformer):
    """``(parent, slot, module_key)`` for every transformer LoRA target.

    ONE enumerator for both load and unload: a target can now hold more than one
    branch, and two hand-written traversals diverge the moment restore has to
    iterate what is actually installed rather than what a dict remembers.

    Selection is by BLOCK CLASS NAME, so an installed composite cannot be
    re-offered as a target: neither it, its base Linear nor its branches carry
    one of these class names. Callers still materialise the walk before mutating
    slots underneath ``named_modules``.

    ``slot`` is an attribute name except for ``Flux2Attention.to_out``, whose
    only address is the index 0. The parallel block's ``to_out`` is a plain
    Linear and is covered by the attribute pass.
    """
    for name, module in transformer.named_modules():
        attrs = _FLUX2_TARGET_ATTRS.get(module.__class__.__name__)
        if attrs is None:
            continue
        for attr_name in attrs:
            target = getattr(module, attr_name, None)
            if target is None or isinstance(target, torch.nn.ModuleList):
                continue
            yield module, attr_name, f"{name}.{attr_name}"
        to_out = getattr(module, "to_out", None)
        if isinstance(to_out, torch.nn.ModuleList) and len(to_out) > 0:
            yield to_out, 0, f"{name}.to_out.0"


_FLUX2_TE_GROUPS = (("mlp", ("gate_proj", "up_proj", "down_proj")),
                    ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")))


def _flux2_te_lora_targets(text_encoder):
    """``(parent, attr, module_key, lora_name)`` for every Qwen3 encoder target.

    Key codec is exactly the one ``flux2_adapter.apply_lora_to_text_encoders``
    writes: ``lora_te_model_layers_{i}_{mlp|self_attn}_{proj}``, where ``i`` is
    the position in ``text_encoder.model.layers`` -- the adapter enumerates the
    same list, so the index is the shared identifier and there is no dotted
    module path in the key.
    """
    layers = None
    if hasattr(text_encoder, "model") and hasattr(text_encoder.model, "layers"):
        layers = text_encoder.model.layers
    elif hasattr(text_encoder, "layers"):
        layers = text_encoder.layers
    if layers is None:
        return

    for layer_idx, layer in enumerate(layers):
        for group, attrs in _FLUX2_TE_GROUPS:
            parent = getattr(layer, group, None)
            if parent is None:
                continue
            for attr in attrs:
                if getattr(parent, attr, None) is None:
                    continue
                yield (parent, attr,
                       f"text_encoder.model.layers.{layer_idx}.{group}.{attr}",
                       f"lora_te_model_layers_{layer_idx}_{group}_{attr}")


def _flux2_te_component_targets(text_encoder):
    """(parent, slot, module_path) generator for AdapterComponent."""
    for parent, attr, module_key, _lora_name in _flux2_te_lora_targets(text_encoder):
        yield parent, attr, module_key


class Flux2Mixin:
    """Flux2Mixin: flux2 backend methods extracted verbatim from pipeline.py."""

    def _flux2_runtime_int8(self, params: Dict[str, Any], transformer,
                            progress_callback=None):
        """Apply the one-time in-place INT8 conversion, if this request asks for it.

        Returns the transformer (the SAME object -- the conversion replaces child
        modules in place and never builds a second one; a 3.6 GB bf16 Klein 4B
        would not tolerate the ``copy.deepcopy`` the legacy FP8 path uses, and a
        9B still less).

        ORDERING, which is load-bearing rather than incidental:

        * BEFORE the block-swap wrapper and ``create_flux_block_offloader``. The
          offloader captures references to each block's Linear modules and builds
          pinned CPU masters from their weights; converting afterwards would
          replace the modules it holds and strand it on the pre-conversion ones.
          Checked rather than assumed, because the failure is silent -- and
          checked as the converter's ``precheck``, i.e. only when a conversion is
          really about to touch the first layer. FLUX.2 clears
          ``_flux2_active_block_offloader`` in a ``finally`` after every
          generation, so an unconditional guard here happens to be safe today;
          it is not safe as a PATTERN (the identical-looking guard on LTX-2.3,
          whose offloader is persistent wrapper state, refused every second
          block-swap generation even with no quantization requested), and the
          safety of this one should not rest on a ``finally`` in three other
          functions. Same shape as ``_ideogram4_runtime_int8``'s
          ``runtime_int8_requested`` guard.
        * BEFORE staging. ``move_flux2_transformer_to_gpu`` is only reached in the
          NO-block-swap branch, so quantizing there would leave a block-swapped
          generation unquantized; here it happens on whatever device the module
          currently sits on (the converter is device-aware).
        * AFTER LoRA loading, which is where LoRAs are applied for FLUX.2. A
          LoRA-wrapped transformer is REFUSED by the converter (the wrappers hide
          the Linears, so the selection would differ from the offline audit) and
          the user gets a warning; that is the same contract Krea 2 has.
        """
        from core.vram_optimization import (
            _discard_runtime_quantization_cache,
            apply_runtime_int8_quantization,
        )

        if transformer is None:
            return transformer
        if str(params.get("unet_quantization") or "").lower() == "int8":
            _discard_runtime_quantization_cache(self.flux2_components, "transformer")
            if self.flux2_components is not None:
                transformer = self.flux2_components.get("transformer", transformer)

        # Checked, not asserted: `python -O` strips an assert, and this is the one
        # invariant whose violation is invisible (a conversion that "succeeded"
        # while the offloader still streams the pre-conversion weights).
        def _refuse_if_offloader_live():
            if getattr(self, "_flux2_active_block_offloader", None) is None:
                return
            raise RuntimeError(
                "FLUX.2 INT8 conversion was reached while a block offloader is still "
                "active. It must run BEFORE the offloader is created: the offloader "
                "holds references to each block's Linear modules, and the conversion "
                "replaces those modules, so afterwards it would stream the original "
                "bf16 weights into modules nothing reads.")

        model, _converted = apply_runtime_int8_quantization(
            self, transformer, "flux2", params.get("unet_quantization"),
            label="FLUX.2 Transformer", progress_callback=progress_callback,
            precheck=_refuse_if_offloader_live)
        if self.flux2_components is not None:
            self.flux2_components["transformer"] = model
        return model


    @staticmethod
    def _flux2_lora_warn(message: str, code: str) -> None:
        """Record a user-visible generation warning (best effort)."""
        try:
            from api.generation_status import add_warning
            add_warning(message, code=code)
        except Exception:
            pass

    @staticmethod
    def _flux2_resolve_lora_path(raw_path):
        from core.extensions.lora_manager import lora_manager

        return lora_manager._resolve_lora_path(raw_path)

    @staticmethod
    def _flux2_missing_lora(name, _raw_path):
        from core.adapters import AdapterFileMissing

        return AdapterFileMissing(
            f"LoRA '{name}' was requested but no such file exists in the "
            f"registered LoRA directories -- refusing to generate without it."
        )

    @staticmethod
    def _flux2_declared_branches(tensors: Mapping[str, torch.Tensor],
                                 components: Tuple[str, ...]) -> int:
        unet_declared, te_declared = _flux2_declared_counts(tensors)
        declared = 0
        if "transformer" in components:
            declared += unet_declared
        if "text_encoder" in components:
            declared += te_declared
        return declared

    @property
    def _flux2_lora_session(self):
        """The per-backend session, created on first use."""
        session = getattr(self, "_flux2_lora_session_instance", None)
        if session is None:
            from core.adapters import AdapterSession

            session = AdapterSession(
                resolve_path=self._flux2_resolve_lora_path,
                warn=self._flux2_lora_warn,
                architecture="flux2",
                # Bound on the composed PipelineManager, not on this
                # mixin; `getattr` keeps a bare-mixin unit test
                # constructible (adapter_key_normalization_gate).
                base_latent=getattr(self, "base_latent_identity", None),
                label="FLUX.2 LoRA",
                count_declared_branches=self._flux2_declared_branches,
                missing_file=self._flux2_missing_lora,
                prepare_file=self._flux2_prepare_lora_file,
                describe_zero_targets=self._flux2_zero_target_message,
            )
            self._flux2_lora_session_instance = session
        return session

    def _flux2_lora_components(self):
        """The transformer and Qwen3 text encoder, as separate components."""
        from core.adapters import AdapterComponent

        components = self.flux2_components or {}
        transformer = components.get("transformer")
        text_encoder = components.get("text_encoder")

        return [
            AdapterComponent(
                name="transformer",
                module=transformer,
                iter_targets=_flux2_transformer_lora_targets,
                build_branch=self._flux2_build_lora_branch,
            ),
            AdapterComponent(
                name="text_encoder",
                module=text_encoder,
                iter_targets=_flux2_te_component_targets,
                build_branch=self._flux2_build_lora_branch,
            ),
        ]

    @property
    def _flux2_lora_original_modules(self) -> Dict[str, torch.nn.Module]:
        session = self._flux2_lora_session
        return {**session.state("transformer").originals,
                **session.state("text_encoder").originals}

    @property
    def _flux2_lora_wrapped_modules(self) -> set:
        session = self._flux2_lora_session
        return (session.state("transformer").wrapped
                | session.state("text_encoder").wrapped)

    @property
    def _flux2_te_lora_wrapped(self) -> set:
        session = self._flux2_lora_session
        return session.state("text_encoder").wrapped

    def _flux2_lora_state(self):
        return self._flux2_lora_original_modules, self._flux2_lora_wrapped_modules

    def _flux2_prepare_lora_file(self, file):
        from core.adapters import AdapterIncompatible

        unet_keys_present = any(k.startswith("lora_transformer_") for k in file.tensors)
        te_keys_present = any(k.startswith("lora_te_") for k in file.tensors)

        sample = list(file.tensors.keys())[:5]
        if not unet_keys_present and not te_keys_present:
            message = (f"LoRA '{file.name}': no FLUX.2 LoRA tensors found (expected "
                       f"SushiUI-trained 'lora_transformer_*' and/or 'lora_te_*' keys). "
                       f"Sample keys in file: {sample}")
            print(f"[FLUX.2 LoRA] ERROR: {message}")
            self._flux2_lora_warn(message, code="lora_incompatible")
            raise AdapterIncompatible(message, code="lora_incompatible")

        apply_to_unet = file.config.get("apply_to_unet", True)
        apply_to_te = file.config.get("apply_to_text_encoder", True)

        unet_groups, te_groups = _flux2_lora_groups(file.tensors)
        unet_pairs, te_pairs = _flux2_declared_counts(file.tensors)

        if not apply_to_unet and apply_to_te:
            file.declared_branches = te_pairs
        elif apply_to_unet and not apply_to_te:
            file.declared_branches = unet_pairs
        elif not apply_to_unet and not apply_to_te:
            file.declared_branches = 0

        components = self.flux2_components or {}
        transformer = components.get("transformer")
        text_encoder = components.get("text_encoder")

        if text_encoder is None and te_keys_present:
            print(f"[FLUX.2 LoRA] WARNING: text encoder not loaded; lora_te_* tensors skipped")
            if not apply_to_unet:
                file.declared_branches = 0
            else:
                file.declared_branches = unet_pairs

        unet_hits = 0
        if transformer is not None and unet_keys_present:
            for _parent, _slot, module_path in _flux2_transformer_lora_targets(transformer):
                if f"lora_transformer_{module_path.replace('.', '_')}" in unet_groups:
                    unet_hits += 1

        te_hits = 0
        if text_encoder is not None and te_keys_present:
            for _parent, _slot, module_path in _flux2_te_component_targets(text_encoder):
                te_suffix = module_path[len("text_encoder."):].replace(".", "_")
                if f"lora_te_{te_suffix}" in te_groups:
                    te_hits += 1

        dead = []
        if transformer is not None and apply_to_unet and unet_keys_present and not unet_hits:
            dead.append(("transformer", unet_pairs))
        if text_encoder is not None and apply_to_te and te_keys_present and not te_hits:
            dead.append(("text encoder", te_pairs))

        if dead:
            detail = "; ".join(f"{label}: 0 of {pairs} down/up pairs applied" for label, pairs in dead)
            message = (f"LoRA '{file.name}': {detail}. Unrecognized key format or a "
                       f"different model. Sample keys in file: {sample}")
            print(f"[FLUX.2 LoRA] ERROR: {message}")
            self._flux2_lora_warn(message, code="lora_incompatible")
            raise AdapterIncompatible(message, code="lora_incompatible")

        return {
            "unet_keys_present": unet_keys_present,
            "te_keys_present": te_keys_present,
            "unet_hits": unet_hits,
            "te_hits": te_hits,
            "unet_pairs": unet_pairs,
            "te_pairs": te_pairs,
            "unet_groups": unet_groups,
            "te_groups": te_groups,
        }

    def _flux2_zero_target_message(self, file, counts):
        from core.adapters import AdapterIncompatible

        apply_to_unet = file.config.get("apply_to_unet", True)
        apply_to_te = file.config.get("apply_to_text_encoder", True)
        if not apply_to_unet and not apply_to_te:
            message = (f"LoRA '{file.name}' applied 0 modules: its tensors target only the "
                       f"component(s) disabled by apply_to_unet={apply_to_unet} / "
                       f"apply_to_text_encoder={apply_to_te}")
            print(f"[FLUX.2 LoRA] WARNING: {message}")
            self._flux2_lora_warn(message, code="lora_no_targets")
            return None
        if counts.mismatched > 0:
            return AdapterIncompatible(
                f"LoRA '{file.name}': only 0 of {file.declared_branches} declared branches "
                f"matched the loaded model ({counts.mismatched} shape mismatch); "
                f"refusing a partial application.",
                code="lora_partial",
            )
        return (
            f"LoRA '{file.name}': 0 of {file.declared_branches} down/up pairs applied to the "
            f"loaded FLUX.2 model ({counts.mismatched} skipped on shape mismatch) -- "
            f"unrecognized key format or a different model."
        )

    def _get_flux2_block_name(self, module_name: str) -> str:
        """Get the block name (DUAL{XX} or SING{XX}) from module name for layer-wise weight lookup."""
        import re

        if 'transformer_blocks' in module_name and 'single_transformer_blocks' not in module_name:
            match = re.search(r'transformer_blocks\.(\d+)', module_name)
            if match:
                block_num = int(match.group(1))
                return f"DUAL{block_num:02d}"

        match = re.search(r'single_transformer_blocks\.(\d+)', module_name)
        if match:
            block_num = int(match.group(1))
            return f"SING{block_num:02d}"

        return "BASE"

    def _flux2_build_lora_branch(self, request):
        """The branch for one target, ``None`` when this file names no key for it,
        or ``SHAPE_MISMATCH``. The algebra is the group's: ``build_adapter_branch``
        dispatches on the tensor names. Alpha precedence is the per-key tensor
        then the rank -- FLUX.2 checkpoints carry no file-level alpha tier.
        """
        from core.adapters import (
            PreparedBranch, build_adapter_branch, lora_branch_dtype,
            is_lora_wrappable_linear, SHAPE_MISMATCH,
        )

        base = request.base
        if not is_lora_wrappable_linear(base):
            return None

        file = request.file
        prepared = request.prepared or {}
        module_path = request.module_path

        if request.component == "transformer":
            if not file.config.get("apply_to_unet", True):
                return None
            lora_name = f"lora_transformer_{module_path.replace('.', '_')}"
            groups = prepared.get("unet_groups") or {}
            layer_weights = file.config.get("unet_layer_weights", {})
            block_weight = layer_weights.get(self._get_flux2_block_name(module_path), 1.0)
            strength = file.strength * block_weight
        elif request.component == "text_encoder":
            if not file.config.get("apply_to_text_encoder", True):
                return None
            te_suffix = module_path[len("text_encoder."):].replace(".", "_")
            lora_name = f"lora_te_{te_suffix}"
            groups = prepared.get("te_groups") or {}
            strength = file.strength
        else:
            return None

        # The groups ``prepare`` already parsed, not a second read of the raw
        # keys: a spelling the counter takes and this does not would declare N
        # and apply 0.
        group = groups.get(lora_name)
        if group is None:
            return None

        branch = build_adapter_branch(base, group,
                                      lora_dtype=lora_branch_dtype(base),
                                      lora_name=module_path)
        if branch is SHAPE_MISMATCH:
            print(f"[FLUX.2 LoRA] WARNING: {group.algorithm} factors at "
                  f"{module_path} do not fit Linear("
                  f"{getattr(base, 'in_features', None)} -> "
                  f"{getattr(base, 'out_features', None)}); skipping this module")
            return SHAPE_MISMATCH

        return PreparedBranch(branch, strength)

    def _load_lora_flux2(self, lora_configs: List[Dict]) -> int:
        components = self._flux2_lora_components()
        self._unload_lora_flux2()

        if not lora_configs:
            return 0

        if not self.flux2_components or (components[0].module is None and components[1].module is None):
            print("[FLUX.2 LoRA] WARNING: FLUX.2 components not loaded")
            return 0

        from copy import deepcopy
        from core.adapters import AdapterIncompatible
        from core.rewiring.adapters import resolve_adapter_topology
        from core.models.flux2.residual_unet import validate_topology_identity, restore_topology
        model = components[0].module
        base_topology = getattr(model, "_residual_unet_spec", None)
        files = self._flux2_lora_session.parse(lora_configs)
        try:
            if model is None:
                from core.rewiring.spec import read_checkpoint_metadata
                if any(read_checkpoint_metadata(file.metadata) is not None for file in files):
                    raise ValueError("Rewired Flux2 adapters require a loaded transformer")
                required = None
            else:
                required = resolve_adapter_topology(model, files, validate_topology_identity)
        except ValueError as exc:
            raise AdapterIncompatible(str(exc), code="lora_rewiring_incompatible") from exc
        result = self._flux2_lora_session.load(files, components)
        if required is not None:
            restore_topology(model, required)
            self._flux2_topology_restore = (weakref.ref(model), deepcopy(base_topology))
        self._flux2_report_lora_files(result, components)
        return result.applied

    def _flux2_report_lora_files(self, result, components) -> None:
        """FLUX.2 console breadcrumbs for loaded LoRAs."""
        for index, (file, counts) in enumerate(result.files):
            tf_applied = counts.per_component.get("transformer", (0, 0))[0]
            te_applied = counts.per_component.get("text_encoder", (0, 0))[0]
            print(f"[FLUX.2 LoRA] {index + 1}/{len(result.files)}: {file.name} "
                  f"wrapped={counts.applied} (transformer={tf_applied}, "
                  f"text_encoder={te_applied}) strength={file.strength}")

    def _restore_flux2_te_lora(self) -> int:
        """Put the Qwen3 text encoder's original Linears back. Idempotent."""
        components = [c for c in self._flux2_lora_components() if c.name == "text_encoder"]
        restored = self._flux2_lora_session.unload(components)
        if restored:
            print(f"[FLUX.2 LoRA] Restored {restored} Qwen3 text encoder modules")
        return restored

    def _flux2_te_quantization_with_lora(self, text_encoder_quantization):
        """Drop text-encoder quantization for a run that has a text-encoder LoRA."""
        if not text_encoder_quantization or text_encoder_quantization == "none":
            return text_encoder_quantization
        if not getattr(self, "_flux2_te_lora_wrapped", None):
            return text_encoder_quantization

        msg = (f"FLUX.2 text encoder quantization '{text_encoder_quantization}' was ignored: "
               f"a text-encoder LoRA is applied, and the quantizer would cast the adapter's "
               f"own weights to FP8 along with the base. The Qwen3 encoder runs at its full "
               f"weight precision for this generation, so VRAM use is higher than requested")
        print(f"[FLUX.2 LoRA] {msg}")
        self._flux2_lora_warn(msg, code="quantization_fallback")
        return None

    def _unload_lora_flux2(self) -> int:
        """Restore both components' modules to their pre-LoRA originals."""
        components = self._flux2_lora_components()
        try:
            return self._flux2_lora_session.unload(components)
        finally:
            saved = self.__dict__.pop("_flux2_topology_restore", None)
            if saved is not None and saved[0]() is not None:
                from core.models.flux2.residual_unet import restore_topology
                restore_topology(saved[0](), saved[1])

    def _flux2_rewiring_metadata(self, params, transformer, height, width):
        from api.error_handlers import ValidationError
        from core.inference.fbcache import fbcache_active
        from core.prompts.prompt_parser import prompt_has_negative_weight
        from core.rewiring.spec import digest, preview_plan
        topology = getattr(transformer, "_residual_unet_spec", None)
        if topology is None:
            params.pop("dit_rewiring_actual", None)
            return
        if params.get("ref_images"):
            raise ValidationError("Flux2 residual U-Net generation does not support reference image grids")
        if params.get("style_transfer") or params.get("style_transfers"):
            raise ValidationError("Flux2 residual U-Net generation does not support style injection")
        if fbcache_active(params):
            raise ValidationError("Flux2 residual U-Net generation does not support FBCache")
        if params.get("nag_enable"):
            raise ValidationError("Flux2 residual U-Net generation does not support NAG")
        for key in ("prompt", "negative_prompt", "nag_negative_prompt"):
            value = params.get(key) or ""
            prompts = value if isinstance(value, list) else [value]
            if any(prompt_has_negative_weight(prompt) for prompt in prompts):
                raise ValidationError("Flux2 residual U-Net generation does not support NegPip")
        from core.models.flux2.residual_unet import generation_token_stride
        stride = generation_token_stride(self.flux2_components.get("vae"))
        try:
            if height % stride or width % stride:
                raise ValueError("Flux2 rewiring requires the native packed token grid")
            preview_plan(topology, height // stride, width // stride)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        params["dit_rewiring_actual"] = {"spec": topology, "spec_sha256": digest(topology), "kv_cache": False}

    def _flux2_negative_attention_preflight(self, params):
        from api.error_handlers import ValidationError
        from core.inference.negative_attention import routed_negative_prompt
        from core.inference.negative_attention_flux2 import conflicts
        try:
            routed = routed_negative_prompt(params)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        refused = [] if routed is None else conflicts(params, self.flux2_components.get("transformer"))
        if refused:
            raise ValidationError("FLUX.2 negative attention routing cannot be combined with " + ", ".join(refused))

    def _flux2_negative_attention(self, params, transformer, conditioning, fbcache_target, fbcache):
        """Install routing for this generation, or None when the conditioning carries none."""
        routed = move_conditioning(conditioning.values[0][2], self.device)
        if routed is None:
            return None
        from core.inference.negative_attention import routing_alpha
        from core.inference.negative_attention_flux2 import Flux2NegativeAttention
        routing = Flux2NegativeAttention(transformer, params, routing_alpha(params),
                                         fbcache_target=fbcache_target, fbcache=fbcache)
        self._flux2_active_negative_attention = routing
        routing.set_segment(routed)
        return routing

    @staticmethod
    def _flux2_call(transformer_wrapper, exposure_noise, fp8):
        def call(**kwargs):
            with torch.no_grad(), (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if fp8 else nullcontext()):
                return _aligned_forward(transformer_wrapper, exposure_noise, return_dict=False, **kwargs)[0]
        return call

    def _flux2_cleanup(self, gen_succeeded=True, keep_te=False, keep_transformer=False, keep_vae=False):
        """Safety-net CPU offload for FLUX.2 components.

        On the happy path each generate function already offloads text_encoder,
        transformer and vae to CPU inline, and tears down its block-swap offloader.
        This helper is called from a `finally` block in every generate entry point
        so that an exception raised mid-generation (denoise loop, VAE decode, etc.)
        cannot leave the transformer (largest component) or TE resident on GPU.

        Idempotent: re-running after the happy-path cleanup is a cheap no-op
        (.to("cpu") on an already-CPU module, offloader.cleanup() on an
        already-cleaned-up offloader). Never raises - a failure here must not
        mask the original exception from the caller's try/except.

        Keep-models-hot (see core/keep_hot.py): ``gen_succeeded`` and the
        ``keep_*`` flags let a successful generation that opted into
        keep_models_hot skip forcing a component back to CPU here when the
        caller already decided (and is tracking via keep_hot.mark_resident)
        that it should stay GPU-resident for the next generation. On any
        failed generation (``gen_succeeded=False``) the keep flags are
        ignored entirely and every component is force-offloaded, exactly as
        before this feature existed -- never trust GPU residency after an
        exception. Defaults are chosen so a call with no arguments reproduces
        the pre-keep-hot behavior (force-offload everything).

        The block-swap offloader teardown is NEVER conditioned on the keep
        flags: ``keep_transformer`` can only be True when block swap was not
        active for this generation (see the keep-hot eligibility gate in each
        generate function), so whenever the transformer is kept hot,
        ``_flux2_active_block_offloader`` is already None here and this
        teardown is a no-op -- the two states never coexist.
        """
        try:
            if getattr(self, "_flux2_topology_restore", None) is not None:
                try:
                    self._unload_lora_flux2()
                except Exception as e:
                    print(f"[FLUX.2] cleanup: residual adapter restore failed: {e}")
            # Text-encoder LoRA wrappers are per-generation state, restored here
            # because this helper IS the finally of every generate entry point.
            # The transformer's wrappers keep their existing longer lifetime
            # (unloaded by the next generation's _unload_lora_flux2).
            try:
                self._restore_flux2_te_lora()
            except Exception as e:
                print(f"[FLUX.2] cleanup: text encoder LoRA restore failed: {e}")

            offloader = getattr(self, "_flux2_active_block_offloader", None)
            if offloader is not None:
                try:
                    offloader.cleanup()
                except Exception as e:
                    print(f"[FLUX.2] cleanup: block offloader teardown failed: {e}")
                self._flux2_active_block_offloader = None

            # Style-transfer attention processors: on the happy path these are already
            # restored in the generate function's try body (which also clears this attr
            # to None). If an exception fired mid-denoise, restore is skipped there, so
            # this safety net catches it here -- otherwise the style-stamped processors
            # would leak onto the persistent transformer and silently affect the NEXT
            # generation (see style_flux2 module docstring).
            style_saved = getattr(self, "_flux2_active_style_saved", None)
            if style_saved:
                try:
                    from core.inference.style_flux2 import restore_flux2_style_processors
                    restore_flux2_style_processors(style_saved)
                except Exception as e:
                    print(f"[FLUX.2] cleanup: style processor restore failed: {e}")
                self._flux2_active_style_saved = None

            routing = getattr(self, "_flux2_active_negative_attention", None)
            if routing is not None:
                try:
                    routing.restore()
                except Exception as e:
                    print(f"[FLUX.2] cleanup: negative attention processor restore failed: {e}")
                self._flux2_active_negative_attention = None

            _kh_skip = set()
            if gen_succeeded:
                if keep_te:
                    _kh_skip.add("text_encoder")
                if keep_transformer:
                    _kh_skip.add("transformer")
                if keep_vae:
                    _kh_skip.add("vae")

            components = getattr(self, "flux2_components", None) or {}
            for key in ("text_encoder", "transformer", "vae"):
                if key in _kh_skip:
                    continue
                comp = components.get(key)
                if comp is None:
                    continue
                try:
                    comp.to("cpu")
                except Exception as e:
                    print(f"[FLUX.2] cleanup: failed to offload {key} to CPU: {e}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[FLUX.2] cleanup: unexpected error during safety-net cleanup: {e}")

    def _generate_txt2img_flux2(self, params: Dict[str, Any], progress_callback=None, step_callback=None) -> tuple[Image.Image, int, int]:
        """Generate image from text using FLUX.2 Klein

        Args:
            params: Generation parameters
            progress_callback: Callback for progress (step, total_steps, latent)
            step_callback: Step callback (not used for FLUX.2)

        Returns:
            tuple: (image, actual_seed, actual_ancestral_seed)
        """
        if not self.flux2_components:
            raise RuntimeError("FLUX.2 components not loaded. Please load a FLUX.2 model first.")

        print("[FLUX.2] Starting txt2img generation")
        self._flux2_negative_attention_preflight(params)

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        # FLUX.2 has no cpu_text_encoding option (the text encoder always runs on
        # GPU), so unlike SD1.5/SDXL there is no is_cpu_inference gate for TE here.
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 0) or 0) > 0

        def _kh_offload_flux2():
            comps = getattr(self, "flux2_components", None) or {}
            for _kh_key in ("text_encoder", "transformer", "vae"):
                _kh_comp = comps.get(_kh_key)
                if _kh_comp is not None:
                    try:
                        _kh_comp.to("cpu")
                    except Exception:
                        pass

        invalidate_if_model_changed(self, params, offload_fn=_kh_offload_flux2)
        from core.vram_optimization import (
            offload_cached_runtime_quantization,
            restore_runtime_quantization_sources,
        )
        restore_runtime_quantization_sources(self.flux2_components)
        if _kh_is_block_swapped:
            offload_cached_runtime_quantization(self.flux2_components, "transformer")
            discard_resident(self, "transformer")

        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.flux2_components.get("text_encoder")
            if not _kh_has_loras and not _kh_is_block_swapped:
                _kh_components["transformer"] = self.flux2_components.get("transformer")
            _kh_components["vae"] = self.flux2_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_has_loras and not _kh_is_block_swapped
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False
        nag_wrapper = negpip_wrapper = fbcache_target = None

        try:
            import numpy as np

            self._load_lora_flux2(params.get("loras", []))

            transformer = self.flux2_components["transformer"]
            from api.param_defaults import GENERATION_DEFAULTS
            self._flux2_rewiring_metadata(params, transformer,
                params.get("height", GENERATION_DEFAULTS["height"]),
                params.get("width", GENERATION_DEFAULTS["width"]))
            vae = self.flux2_components["vae"]
            text_encoder = self.flux2_components["text_encoder"]
            tokenizer = self.flux2_components["tokenizer"]
            scheduler = clone_flow_scheduler(self.flux2_components["scheduler"])
            time_scale = float(scheduler.config.num_train_timesteps)
            validate_noise_contract(transformer, scheduler=scheduler)
            config = self.flux2_components.get("config", {})

            # Honor the selected attention backend for this run. FLUX.2 drives diffusers'
            # own attention registry (dispatch_attention_fn) from our canonical backend
            # string: default processors via transformer.set_attention_backend, and the
            # NAG/NegPip processor classes via their _attention_backend choke point. This
            # was previously always native (attention_type was ignored). try/except inside
            # the helper falls back to native if the diffusers build rejects flash/sage.
            attention_type = params.get("attention_type", settings.attention_type)
            attention_impl = params.get("attention_impl", getattr(settings, "attention_impl", "conduit"))
            set_flux2_attention_backend(transformer, attention_type, attention_impl)

            seed = params.get("seed", -1)
            if seed == -1:
                seed = random.randint(0, 2**32 - 1)

            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

            # Ancestral seed (for stochastic samplers)
            ancestral_seed = params.get("ancestral_seed", -1)
            if ancestral_seed == -1:
                actual_ancestral_seed = random.randint(0, 2147483647)
                print(f"[FLUX.2] Generated random ancestral seed: {actual_ancestral_seed}")
            else:
                actual_ancestral_seed = ancestral_seed
                print(f"[FLUX.2] Using specified ancestral seed: {ancestral_seed}")

            # FLUX.2 parameters
            prompt = params.get("prompt", "")
            negative_prompt = params.get("negative_prompt", "")
            height = params.get("height", 1024)
            width = params.get("width", 1024)
            from core.models.flux2.residual_unet import generation_token_stride
            stride=generation_token_stride(vae)
            height=max(stride,(int(height)//stride)*stride)
            width=max(stride,(int(width)//stride)*stride)
            num_inference_steps = params.get("steps", 50)
            guidance_scale = params.get("cfg_scale", 4.0)
            max_sequence_length = 512  # FLUX.2 uses Qwen3 with max 512 tokens

            is_distilled = config.get("is_distilled", False)
            from core.inference.custom_sampling import cfg_schedule_peak
            cfg_peak = cfg_schedule_peak(
                guidance_scale,
                params.get("cfg_schedule_type", "constant"),
                params.get("cfg_schedule_min", 1.0),
                params.get("cfg_schedule_max"),
            )
            do_classifier_free_guidance = cfg_peak > 1.0 and not is_distilled

            print(f"[FLUX.2] Generating {width}x{height} image")
            print(f"[FLUX.2] Steps: {num_inference_steps}, CFG: {guidance_scale}, Seed: {seed}")
            print(f"[FLUX.2] CFG enabled: {do_classifier_free_guidance}")
            print(f"[FLUX.2] Prompt: {prompt[:100]}...")

            # Import VRAM optimization functions
            from core.vram_optimization import (
                move_flux2_transformer_to_gpu
            )

            transformer_quantization = params.get("unet_quantization")  # Transformer (U-Net equivalent)
            text_encoder_quantization = params.get("text_encoder_quantization")  # Text Encoder (Qwen3)
            text_encoder_quantization = self._flux2_te_quantization_with_lora(text_encoder_quantization)

            print("[FLUX.2] Stage 1: Text encoding...")
            count = 1 + (num_inference_steps - 1) * scheduler.order
            conditioning, _kh_keep_te, nag_active = self._flux2_encode_schedule(
                count, text_encoder, tokenizer, prompt, negative_prompt, max_sequence_length,
                do_classifier_free_guidance, params, _kh_model_key, _kh_keep_te, text_encoder_quantization,
            )
            embeds, negpip_weights, _ = move_conditioning(conditioning.values[0], self.device)
            (prompt_embeds, text_ids, negative_prompt_embeds, negative_text_ids,
             nag_negative_prompt_embeds, nag_negative_text_ids) = embeds
            negpip_active = any(weights is not None for _, weights, _ in conditioning.values)
            cursor = conditioning.cursor()


            # ============================================================
            # Stage 1.5: Encode Reference Images (Image Edit)
            # ============================================================
            # Style transfer and Image-Edit reference images are mutually exclusive
            # (see core.inference.style_flux2 module docstring) -- style takes
            # precedence and ref_images is dropped for this generation when both
            # are requested.
            style_requested = bool((params.get("style_transfer") or {}).get("image"))
            # Style transfer's attention hook only replaces Flux2AttnProcessor /
            # ConduitFlux2AttnProcessor instances (see style_flux2 module docstring). If
            # NAG or NegPip already swapped in their own processor/wrapper, style would
            # silently no-op (its hook never sees the batch) while the NAG/NegPip machinery
            # still ran -- so NAG/NegPip takes precedence and style is dropped explicitly.
            if style_requested and (nag_active or negpip_active):
                print("[FLUX.2] Style transfer requested: disabling (NAG/NegPip is active and "
                      "takes precedence) for this generation -- the two features are mutually exclusive.")
                try:
                    from api.generation_status import add_warning
                    add_warning(
                        "FLUX.2 style transfer disabled: NAG/NegPip is active",
                        code="style_disabled_by_nag_negpip",
                    )
                except Exception:
                    pass
                style_requested = False
            ref_images = params.get("ref_images", []) if not style_requested else []
            if style_requested and params.get("ref_images"):
                print("[FLUX.2] Style transfer requested: ignoring ref_images (Image-Edit) "
                      "for this generation -- the two features are mutually exclusive.")
            ref_tokens = None
            ref_ids = None

            if ref_images:
                print(f"[FLUX.2 Image Edit] Encoding {len(ref_images)} reference image(s)...")
                ref_tokens, ref_ids = self.encode_flux2_image_refs(
                    ref_images, device=self.device, keep_vae_resident=_kh_keep_vae)
                if ref_tokens is not None:
                    ref_tokens = ref_tokens.to(prompt_embeds.dtype)
                    ref_ids = ref_ids.to(self.device)
                    print(f"[FLUX.2 Image Edit] Reference tokens: {ref_tokens.shape}, IDs: {ref_ids.shape}")

            print("[FLUX.2] Stage 2: Preparing latents...")

            # VAE scale factor (8) * patch size (2) = 16
            from core.models.flux2.residual_unet import generation_token_stride
            vae_scale_factor = generation_token_stride(vae)//2
            patch_size = 2

            # Ensure height/width divisible by vae_scale_factor * patch_size
            latent_height = 2 * (int(height) // (vae_scale_factor * patch_size))
            latent_width = 2 * (int(width) // (vae_scale_factor * patch_size))

            # FLUX.2 has 32 latent channels, but patchified to 128
            num_channels_latents = int(vae.config.latent_channels)

            latent_shape = (1, num_channels_latents * 4, latent_height // 2, latent_width // 2)
            latents = torch.randn(latent_shape, generator=generator, device=self.device, dtype=prompt_embeds.dtype)
            from core.inference.initial_noise import perturb
            latents = perturb(latents, subpixels=4)

            latent_ids = self._flux2_prepare_latent_ids(latents).to(self.device)

            # Pack latents: (B, C, H, W) -> (B, H*W, C)
            latents = self._flux2_pack_latents(latents)
            exposure_noise = (latents.clone() if getattr(getattr(transformer, "vae_latent_bridge", None),
                "noise_alignment", None) is not None else None)

            print(f"[FLUX.2] Latents shape: {latents.shape}, Latent IDs shape: {latent_ids.shape}")

            print("[FLUX.2] Stage 3: Denoising loop...")
            _t_denoise = _time.perf_counter()

            # One-time in-place INT8 conversion (unet_quantization="int8"). MUST be
            # here: before the block offloader is built (it captures the Linear
            # modules this replaces) and before staging (move_flux2_transformer_to_gpu
            # is only reached in the no-block-swap branch below). No-op for every
            # other value and for an already-converted / already-quantized model.
            transformer = self._flux2_runtime_int8(
                params, transformer, progress_callback=progress_callback)

            # Block Swap setup
            enable_block_swap = params.get("enable_block_swap", False)
            blocks_to_swap = params.get("blocks_to_swap", 0) if enable_block_swap else 0
            use_pinned_memory = params.get("use_pinned_memory", False)
            block_swap_h2d_only = params.get("block_swap_h2d_only", False)
            block_swap_ring_size = int(params.get("block_swap_ring_size", 2))
            block_offloader = None

            if enable_block_swap and blocks_to_swap > 0:
                print(f"[FLUX.2] Block Swap enabled: {blocks_to_swap} blocks to swap")
                from core.memory_management import create_flux_block_offloader
                from core.models.flux2_block_swap_wrapper import Flux2BlockSwapWrapper

                block_offloader = create_flux_block_offloader(
                    transformer=transformer,
                    blocks_to_swap=blocks_to_swap,
                    device=torch.device(self.device),
                    target_dtype=torch.bfloat16,
                    use_pinned_memory=use_pinned_memory,
                    supports_backward=False,
                    h2d_only=block_swap_h2d_only,
                    ring_size=block_swap_ring_size,
                )

                block_offloader.prepare_block_devices_before_forward()
                # Adapters are already installed (stage 1): the sweep above put
                # a LyCORIS branch's bare parameters on the device for good.
                self._flux2_lora_session.warn_unoffloaded_branches("transformer")
                # Track the active offloader on self so the finally-block safety net
                # (_flux2_cleanup) can tear it down even if an exception is raised
                # before the normal-path cleanup below runs.
                self._flux2_active_block_offloader = block_offloader

                # NAG / NegPip now compose with Block Swap: install the matching attention
                # processors and build ONE unified wrapper holding both the offloader and
                # the single-stream processors.
                #   NAG + NegPip -> Flux2NegPipNAGWrapper (signed V folded into NAG's V)
                #   NAG only     -> Flux2NAGWrapper
                #   NegPip only  -> Flux2NegPipWrapper (signed text-V, no extra forward)
                #   plain        -> Flux2BlockSwapWrapper
                if nag_active and negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipNAGWrapper
                    nag_wrapper = Flux2NegPipNAGWrapper(
                        transformer,
                        negpip_weights,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                        block_offloader=block_offloader,
                    )
                    transformer_wrapper = nag_wrapper
                    print("[FLUX.2] NAG + NegPip + Block Swap enabled")
                elif nag_active:
                    from core.inference.nag_flux2 import Flux2NAGWrapper
                    nag_wrapper = Flux2NAGWrapper(
                        transformer,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                        block_offloader=block_offloader,
                    )
                    transformer_wrapper = nag_wrapper
                    print(f"[FLUX.2] NAG + Block Swap enabled: scale={params.get('nag_scale', 5.0)}, "
                          f"tau={params.get('nag_tau', 2.5)}, alpha={params.get('nag_alpha', 0.25)}")
                elif negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipWrapper
                    negpip_wrapper = Flux2NegPipWrapper(
                        transformer, negpip_weights, block_offloader=block_offloader
                    )
                    transformer_wrapper = negpip_wrapper
                    print("[FLUX.2] NegPip + Block Swap enabled")
                else:
                    # Wrap transformer (block swap only)
                    transformer_wrapper = Flux2BlockSwapWrapper(transformer, block_offloader)
                    print("[FLUX.2] Using Block Swap wrapper for denoising")
            else:
                # No Block Swap - ensure ALL weights are on GPU
                # This is important when switching from Block Swap ON to OFF
                from core.memory_management.block_offloading import weighs_to_device
                if transformer_quantization not in (None, "", "none") or not is_resident(self, "transformer", _kh_model_key):
                    transformer = move_flux2_transformer_to_gpu(
                        transformer, transformer_quantization,
                        cache_owner=self.flux2_components,
                        cache_identity=repr((_kh_model_key, attention_type, attention_impl)),
                    )
                for block in transformer.transformer_blocks:
                    weighs_to_device(block, torch.device(self.device))
                for block in transformer.single_transformer_blocks:
                    weighs_to_device(block, torch.device(self.device))
                transformer_wrapper = transformer

                # NAG / NegPip (no block swap): swap in a forward wrapper (installs
                # attention processors; built with no offloader here). The same wrappers
                # compose with block swap in the branch above. Restored after the loop via
                # nag_wrapper.restore() / negpip_wrapper.restore().
                #   NAG + NegPip -> Flux2NegPipNAGWrapper (signed V folded into NAG's V)
                #   NAG only     -> Flux2NAGWrapper
                #   NegPip only  -> Flux2NegPipWrapper (signed text-V, no extra forward)
                if nag_active and negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipNAGWrapper
                    nag_wrapper = Flux2NegPipNAGWrapper(
                        transformer,
                        negpip_weights,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                    )
                    transformer_wrapper = nag_wrapper
                    print("[FLUX.2] NAG + NegPip enabled")
                elif nag_active:
                    from core.inference.nag_flux2 import Flux2NAGWrapper
                    nag_wrapper = Flux2NAGWrapper(
                        transformer,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                    )
                    transformer_wrapper = nag_wrapper
                    print(f"[FLUX.2] NAG enabled: scale={params.get('nag_scale', 5.0)}, "
                          f"tau={params.get('nag_tau', 2.5)}, alpha={params.get('nag_alpha', 0.25)}")
                elif negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipWrapper
                    negpip_wrapper = Flux2NegPipWrapper(transformer, negpip_weights)
                    transformer_wrapper = negpip_wrapper

            # First Block Cache (FBCache): dynamic per-step image-residual reuse. Mutually
            # exclusive with (a) Spectrum (same trajectory redundancy; combining compounds
            # error), (b) Block Swap (a cache hit skips the block loops -> desyncs the
            # per-block swap rotation), and (c) style transfer (its capture-forward +
            # inject_kv steps would run through the FBCache wrappers at the same step_idx,
            # storing the REF pass's residual and corrupting the COND pass -- see
            # core.inference.style_flux2). Active only when ALL of these are off. When
            # active, we must route through the unified Flux2BlockSwapWrapper
            # (offloader=None) so its custom forward intercepts the dual+single block
            # loops; the raw diffusers forward (fast path) does not. If NAG/NegPip already
            # installed a wrapper above, reuse it.
            if style_requested:
                print("[FLUX.2] FBCache disabled: style transfer is active (capture-forward cache pollution)")
                try:
                    from api.generation_status import add_warning
                    add_warning(
                        "FLUX.2 FBCache disabled: style transfer is active",
                        code="style_disables_fbcache",
                    )
                except Exception:
                    pass
                fbcache = None
            else:
                fbcache = self._flux2_build_fbcache(
                    params, enable_block_swap and blocks_to_swap > 0
                )
            if fbcache is not None:
                from core.models.flux2_block_swap_wrapper import Flux2BlockSwapWrapper
                _unified = getattr(transformer_wrapper, "_unified", None)
                if isinstance(transformer_wrapper, Flux2BlockSwapWrapper):
                    fbcache_target = transformer_wrapper
                elif isinstance(_unified, Flux2BlockSwapWrapper):
                    # NAG/NegPip wrapper delegates forward to its internal _unified
                    # Flux2BlockSwapWrapper (whose forward has the FBCache branch); attach
                    # there so the NAG/NegPip wrapper is preserved (do NOT replace it).
                    fbcache_target = _unified
                else:
                    fbcache_target = Flux2BlockSwapWrapper(transformer, block_offloader=None)
                    transformer_wrapper = fbcache_target
                fbcache_target._fbcache = fbcache
            else:
                fbcache_target = None
            negative_attention = self._flux2_negative_attention(
                params, transformer, conditioning, fbcache_target, fbcache)

            image_seq_len = latents.shape[1]
            prepare_schedule(scheduler, num_inference_steps, image_seq_len, self.device)
            timesteps = scheduler.timesteps
            timestep_scalars = snapshot_schedule_scalars(timesteps)
            scheduler.set_begin_index(0)

            # Determine input dtype for transformer (FP8 quantized uses BF16 input)
            transformer_has_fp8 = False
            for module in transformer.modules():
                if hasattr(module, 'weight') and module.weight is not None:
                    if module.weight.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
                        transformer_has_fp8 = True
                        break

            if transformer_has_fp8:
                transformer_input_dtype = torch.bfloat16
            else:
                transformer_input_dtype = transformer.dtype

            print(f"[FLUX.2] Transformer FP8 detection: {transformer_has_fp8}, input dtype = {transformer_input_dtype}")

            # Training-free reference-style transfer setup (no-op / None when no
            # style reference / style reference list is attached -- byte-identical
            # default path below). Gated on style_requested, which the NAG/NegPip
            # precedence check above may already have forced to False (see Stage 1.5).
            # ``style_refs`` is populated (and style_cfg/style_ref_x0/style_eps_ref
            # left None) ONLY when ``params["style_transfers"]`` carries 2+
            # references -- a single reference (via either key) always resolves
            # through the style_cfg/style_ref_x0/style_eps_ref triple, so that
            # code path (both here and in the per-step branch below) is untouched.
            style_refs = None
            style_combine_mode = "stack"
            if style_requested:
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = self._flux2_style_configs(
                    params, transformer, height, width, self.device
                )
            else:
                style_cfg, style_ref_x0, style_eps_ref = None, None, None
            style_processors: List[Any] = []
            style_saved_processors: List[Any] = []
            if style_cfg is not None or style_refs is not None:
                from core.attention import AttentionMode, normalize_backend
                from core.inference.style_flux2 import install_flux2_style_processors
                style_canonical_backend = normalize_backend(params.get("attention_type", settings.attention_type))
                style_processors, style_saved_processors = install_flux2_style_processors(
                    transformer, style_canonical_backend, AttentionMode.INFERENCE
                )
                print(f"[FLUX.2] Style transfer active: {len(style_processors)} attention modules stamped")
                # Stash for _flux2_cleanup's exception safety net (see Bug 1): if an
                # exception fires mid-denoise, the happy-path restore below (in the try
                # body) is skipped, and this attr tells cleanup to restore instead. On the
                # happy path this is cleared back to None right after the in-try restore.
                self._flux2_active_style_saved = style_saved_processors
                # CFG-decoupled style guidance (style_guidance_scale) needs a real
                # uncond/cond CFG split to decouple lambda from (see
                # _flux2_style_step); a distilled model (do_classifier_free_guidance
                # False) has no uncond pass at all, so the knob is a silent no-op
                # there. Single-ref only (style_cfg is None on the multi-ref path).
                if (
                    style_cfg is not None
                    and style_cfg.style_guidance_scale is not None
                    and style_cfg.style_guidance_scale > 0
                    and not do_classifier_free_guidance
                ):
                    print("[FLUX.2] style_guidance_scale has no effect: model is distilled "
                          "(no classifier-free guidance split to decouple from)")
                    try:
                        from api.generation_status import add_warning
                        add_warning(
                            "FLUX.2 style_guidance_scale ignored: distilled model has no CFG split",
                            code="style_guidance_scale_needs_cfg",
                        )
                    except Exception:
                        pass

            # Denoising loop
            # Spectrum output-mode acceleration (forecast per-step model output). Also
            # yields to style transfer: Spectrum records the final noise_pred and skips
            # transformer+CFG on forecast steps, which would starve the style-active steps
            # of the REF/COND/UNCOND forwards _flux2_style_step depends on.
            spectrum = None
            if params.get("spectrum_enable", False):
                if style_requested:
                    print("[FLUX.2] Spectrum disabled: style transfer is active")
                    try:
                        from api.generation_status import add_warning
                        add_warning(
                            "FLUX.2 Spectrum disabled: style transfer is active",
                            code="style_disables_spectrum",
                        )
                    except Exception:
                        pass
                else:
                    from core.inference.spectrum_forecaster import build_output_forecaster
                    spectrum = build_output_forecaster(params, len(timesteps), label="FLUX.2")
            total_steps = len(timesteps)
            for i, t in enumerate(timesteps):
                t_scalar = timestep_scalars[i]
                if self.cancel_requested:
                    print("[FLUX.2] Generation cancelled")
                    self.cancel_requested = False
                    # Cleanup block offloader if used
                    if block_offloader is not None:
                        block_offloader.cleanup()
                    raise GenerationCancelled("Generation cancelled by user")

                if cursor.advance(i, spectrum, fbcache):
                    embeds, weights, routed = move_conditioning(cursor.current, self.device)
                    (prompt_embeds, text_ids, negative_prompt_embeds, negative_text_ids,
                     nag_negative_prompt_embeds, nag_negative_text_ids) = embeds
                    if negpip_active:
                        (negpip_wrapper or nag_wrapper).set_token_weights(weights)
                    if negative_attention is not None:
                        negative_attention.set_segment(routed)

                current_guidance_scale = guidance_scale
                if do_classifier_free_guidance:
                    from core.inference.custom_sampling import calculate_dynamic_cfg
                    current_guidance_scale = calculate_dynamic_cfg(
                        sigma=1.0 - i / max(total_steps - 1, 1),
                        sigma_max=1.0,
                        cfg_base=float(guidance_scale),
                        cfg_schedule_type=str(params.get("cfg_schedule_type", "constant")),
                        cfg_schedule_min=float(params.get("cfg_schedule_min", 1.0) or 1.0),
                        cfg_schedule_max=params.get("cfg_schedule_max"),
                        cfg_schedule_power=float(params.get("cfg_schedule_power", 2.0) or 2.0),
                        denoise_progress=i / max(total_steps - 1, 1),
                    )

                # Expand timestep
                preview_pred_x0 = None  # set by the eval branch; None on Spectrum skip steps
                # Spectrum: forecast the model output on skip steps (skip transformer + CFG)
                spectrum_skip = spectrum is not None and not spectrum.is_anchor(i)
                if spectrum_skip:
                    noise_pred = spectrum.forecast(i)
                else:
                    timestep = t.expand(latents.shape[0]).to(latents.dtype)

                    # FBCache: hand the wrapper the current step index (warmup + per-step gate).
                    if fbcache_target is not None:
                        fbcache_target._fbcache_step = i

                    if style_refs is not None:
                        # Multi-reference (N>1): step-active if ANY ref's own
                        # StyleTransferConfig is step-active (mirrors the
                        # single-ref gate below, applied per-ref instead of
                        # globally -- see _flux2_style_step_multi).
                        style_active_step = any(
                            cfg_i.is_step_active(i, total_steps) for cfg_i, _, _ in style_refs
                        )
                    else:
                        style_active_step = style_cfg is not None and style_cfg.is_step_active(i, total_steps)
                    if style_active_step:
                        # Training-free reference-style transfer: bypasses the Image-Edit
                        # ref-token concat + batched-CFG fast path below (mutually exclusive
                        # with NAG/NegPip/FBCache -- see core.inference.style_flux2).
                        style_guidance_vec = None
                        if not do_classifier_free_guidance:
                            style_guidance_vec = torch.full(
                                (latents.shape[0],), guidance_scale,
                                device=latents.device, dtype=transformer_input_dtype,
                            )
                        if style_refs is not None:
                            noise_pred = self._flux2_style_step_multi(
                                transformer_wrapper, style_refs, style_combine_mode, style_processors,
                                i, total_steps, t, t_scalar / time_scale, latents, prompt_embeds, text_ids,
                                negative_prompt_embeds, negative_text_ids, latent_ids,
                                do_classifier_free_guidance, current_guidance_scale, style_guidance_vec,
                                transformer_input_dtype,
                                exposure_noise=exposure_noise,
                            )
                        else:
                            noise_pred = self._flux2_style_step(
                                transformer_wrapper, style_cfg, style_ref_x0, style_eps_ref, style_processors,
                                i, total_steps, t, t_scalar / time_scale, latents, prompt_embeds, text_ids,
                                negative_prompt_embeds, negative_text_ids, latent_ids,
                                do_classifier_free_guidance, current_guidance_scale, style_guidance_vec,
                                transformer_input_dtype,
                                exposure_noise=exposure_noise,
                            )
                    else:
                        latent_model_input = latents.to(transformer_input_dtype)
                        latent_image_ids = latent_ids

                        # Concatenate reference tokens/IDs if present (Image Edit)
                        if ref_tokens is not None:
                            # Temporarily move to GPU for concatenation
                            ref_tokens = ref_tokens.to(device=latent_model_input.device, dtype=transformer_input_dtype)
                            ref_ids = ref_ids.to(device=latent_image_ids.device)
                            latent_model_input = torch.cat([latent_model_input, ref_tokens], dim=1)
                            latent_image_ids = torch.cat([latent_image_ids, ref_ids], dim=1)

                        if negative_attention is not None:
                            # A routed row carries extra text tokens, so a CFG pair runs as two forwards.
                            noise_pred = negative_attention.predict(
                                self._flux2_call(transformer_wrapper, exposure_noise, transformer_has_fp8),
                                latent_model_input, timestep / time_scale, latent_image_ids,
                                prompt_embeds, text_ids,
                                (negative_prompt_embeds, negative_text_ids) if do_classifier_free_guidance else None,
                                current_guidance_scale, guidance_scale,
                            )[:, :latents.shape[1]]
                        # Batch CFG: Concatenate unconditional and conditional for single forward pass
                        elif do_classifier_free_guidance:
                            # Double the batch: [uncond, cond]
                            latent_model_input_doubled = torch.cat([latent_model_input, latent_model_input], dim=0)
                            timestep_doubled = torch.cat([timestep, timestep], dim=0)
                            prompt_embeds_combined = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
                            text_ids_combined = torch.cat([negative_text_ids, text_ids], dim=0)
                            if nag_wrapper is not None:
                                # CFG+NAG: text batch [cfg_neg, cfg_pos, nag_neg]; image stays 2x
                                prompt_embeds_combined = torch.cat([prompt_embeds_combined, nag_negative_prompt_embeds], dim=0)
                                text_ids_combined = torch.cat([text_ids_combined, nag_negative_text_ids], dim=0)
                            latent_image_ids_doubled = torch.cat([latent_image_ids, latent_image_ids], dim=0)

                            # Single forward pass for both unconditional and conditional
                            # For FP8 quantized models, use autocast for mixed precision
                            with torch.no_grad():
                                if transformer_has_fp8:
                                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                        noise_pred_combined = _aligned_forward(transformer_wrapper, exposure_noise,
                                            hidden_states=latent_model_input_doubled,
                                            timestep=timestep_doubled / time_scale,
                                            guidance=None,
                                            encoder_hidden_states=prompt_embeds_combined,
                                            txt_ids=text_ids_combined,
                                            img_ids=latent_image_ids_doubled,
                                            return_dict=False,
                                        )[0]
                                else:
                                    noise_pred_combined = _aligned_forward(transformer_wrapper, exposure_noise,
                                        hidden_states=latent_model_input_doubled,
                                        timestep=timestep_doubled / time_scale,
                                        guidance=None,
                                        encoder_hidden_states=prompt_embeds_combined,
                                        txt_ids=text_ids_combined,
                                        img_ids=latent_image_ids_doubled,
                                        return_dict=False,
                                    )[0]

                            # Extract generation part only (remove reference tokens)
                            if ref_tokens is not None:
                                seq_len = latents.shape[1]
                                noise_pred_combined = noise_pred_combined[:, :seq_len, :]

                            # Split and apply CFG formula
                            noise_pred_uncond, noise_pred_cond = noise_pred_combined.chunk(2, dim=0)
                            noise_pred = noise_pred_uncond + current_guidance_scale * (noise_pred_cond - noise_pred_uncond)
                        else:
                            # Distilled model: Use guidance vector (not CFG)
                            guidance_vec = torch.full(
                                (latent_model_input.shape[0],),
                                guidance_scale,
                                device=latent_model_input.device,
                                dtype=latent_model_input.dtype
                            )
                            # NAG (distilled): text batch [pos, nag_neg]; image stays 1x
                            _nag_enc = prompt_embeds
                            _nag_tids = text_ids
                            if nag_wrapper is not None:
                                _nag_enc = torch.cat([prompt_embeds, nag_negative_prompt_embeds], dim=0)
                                _nag_tids = torch.cat([text_ids, nag_negative_text_ids], dim=0)
                            # For FP8 quantized models, use autocast for mixed precision
                            with torch.no_grad():
                                if transformer_has_fp8:
                                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                        noise_pred = _aligned_forward(transformer_wrapper, exposure_noise,
                                            hidden_states=latent_model_input,
                                            timestep=timestep / time_scale,
                                            guidance=guidance_vec,
                                            encoder_hidden_states=_nag_enc,
                                            txt_ids=_nag_tids,
                                            img_ids=latent_image_ids,
                                            return_dict=False,
                                        )[0]
                                else:
                                    noise_pred = _aligned_forward(transformer_wrapper, exposure_noise,
                                        hidden_states=latent_model_input,
                                        timestep=timestep / time_scale,
                                        guidance=guidance_vec,
                                        encoder_hidden_states=_nag_enc,
                                        txt_ids=_nag_tids,
                                        img_ids=latent_image_ids,
                                        return_dict=False,
                                    )[0]

                            # Extract generation part only (remove reference tokens)
                            if ref_tokens is not None:
                                seq_len = latents.shape[1]
                                noise_pred = noise_pred[:, :seq_len, :]

                    # Predicted clean latent for preview, computed from the
                    # pre-step latents + noise_pred. x_t = (1-σ)·x_0 + σ·noise,
                    # v = noise - x_0, σ = t / time_scale -> pred_x0 = x_t - σ·v.
                    # The progress callback receives this as the 5th positional
                    # arg (pred_original_sample) and the factory uses it when
                    # preview_predicted_x0=True (defaulted on for FLUX.2 below).
                    preview_pred_x0 = None
                    if callback_requests(
                        progress_callback, "wants_predicted_x0", i, len(timesteps)
                    ):
                        try:
                            sigma = (
                                t.float() / time_scale if isinstance(t, torch.Tensor)
                                else float(t) / time_scale
                            )
                            preview_pred_x0 = (
                                latents.float() - sigma * noise_pred.float()
                            ).to(latents.dtype)
                        except Exception:
                            pass

                    # Scheduler step
                    if spectrum is not None:
                        spectrum.record(i, noise_pred)
                latents_dtype = latents.dtype
                latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)

                # Progress callback (step is 0-indexed, generation_utils will add +1 for display)
                if progress_callback:
                    try:
                        progress_callback(i, len(timesteps), latents, None, preview_pred_x0)
                    except Exception as e:
                        print(f"[FLUX.2] Progress callback error: {e}")

                if (i + 1) % 10 == 0 or i == len(timesteps) - 1:
                    print(f"[FLUX.2] Step {i + 1}/{len(timesteps)}")

            # FBCache cleanup: detach the cache + step so it never leaks into a later forward.
            if fbcache_target is not None:
                print(f"[FBCache] FLUX.2 summary: {fbcache.n_hits} hit(s), {fbcache.n_miss} miss(es)")
                fbcache_target._fbcache = None
                fbcache_target._fbcache_step = 0

            # Cleanup block offloader and offload transformer to CPU
            if block_offloader is not None:
                block_offloader.cleanup()
                self._flux2_active_block_offloader = None
            if nag_wrapper is not None:
                nag_wrapper.restore()
                nag_wrapper = None
            if negpip_wrapper is not None:
                negpip_wrapper.restore()
                negpip_wrapper = None
            if negative_attention is not None:
                negative_attention.restore()
                self._flux2_active_negative_attention = None
            if style_saved_processors:
                from core.inference.style_flux2 import restore_flux2_style_processors
                restore_flux2_style_processors(style_saved_processors)
                # Happy path: already restored above, so clear the exception-safety-net
                # attr (set at install time) to make _flux2_cleanup's finally-block
                # restore a no-op (see Bug 1 fix in _flux2_cleanup).
                self._flux2_active_style_saved = None
            # Offload transformer to CPU (unless kept hot -- only possible when
            # block swap was NOT active this generation, see keep-hot setup above;
            # this is also transformer's keep-hot exit point, it is not touched
            # again in this generation).
            if not _kh_keep_transformer:
                transformer.to("cpu")
                torch.cuda.empty_cache()

            if ref_tokens is not None:
                del ref_tokens, ref_ids
                torch.cuda.empty_cache()

            generation_timer.add("denoise", _time.perf_counter() - _t_denoise)
            print("[FLUX.2] Stage 4: VAE decoding...")
            _t_decode = _time.perf_counter()
            if not is_resident(self, "vae", _kh_model_key):
                vae = vae.to(self.device)

            # Unpack latents with IDs
            latents = self._flux2_unpack_latents_with_ids(latents, latent_ids)

            # Unpatchify, then denormalise on the VAE's own 2x2-packed domain
            # (the two packings are independent -- design §8.4).
            latents = self._flux2_unpatchify_latents(latents)
            latents = _vae_denormalize(latents, vae)

            # Decode - convert latents to VAE dtype (bfloat16 -> float32)
            latents = latents.to(dtype=vae.dtype)
            with torch.no_grad():
                self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))
                image = vae.decode(latents, return_dict=False)[0]

            image = (image / 2 + 0.5).clamp(0, 1)
            _cf = getattr(self, "_color_flatten_strength", 0)
            if _cf and _cf > 0:
                from core.inference.color_flatten import flatten_chroma
                image = flatten_chroma(image, _cf)
            image = image.cpu().permute(0, 2, 3, 1).float().numpy()
            image = (image[0] * 255).astype(np.uint8)
            pil_image = Image.fromarray(image)

            # Offload VAE to CPU (unless kept hot -- this is VAE's keep-hot exit
            # point for this generation)
            if not _kh_keep_vae:
                vae.to("cpu")
                torch.cuda.empty_cache()

            generation_timer.add("vae_decode", _time.perf_counter() - _t_decode)
            print("[FLUX.2] Generation completed")
            _kh_gen_succeeded = True
            return pil_image, seed, actual_ancestral_seed

        except Exception as e:
            print(f"[FLUX.2] Generation error: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"FLUX.2 generation failed: {str(e)}")
        finally:
            from core.inference.fbcache import clear_model_fbcache
            clear_model_fbcache(fbcache_target)
            for wrapper in (negpip_wrapper, nag_wrapper):
                if wrapper is not None:
                    wrapper.restore()
            if not _kh_gen_succeeded:
                clear_resident(self)
            else:
                if _kh_keep_te:
                    mark_resident(self, "text_encoder", _kh_model_key)
                else:
                    discard_resident(self, "text_encoder")
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    discard_resident(self, "transformer")
                if _kh_keep_vae:
                    mark_resident(self, "vae", _kh_model_key)
                else:
                    discard_resident(self, "vae")
            self._flux2_cleanup(
                gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te,
                keep_transformer=_kh_keep_transformer,
                keep_vae=_kh_keep_vae,
            )

    @staticmethod
    def _flux2_edit_start(steps, strength):
        return min(max(int(steps * (1 - strength)), 1), steps - 1)

    def _flux2_encode_schedule(
        self, steps, text_encoder, tokenizer, prompt, negative_prompt, max_length,
        do_cfg, params, model_key, keep_encoder, quantization,
    ):
        from core.inference.cancellation import raise_if_cancelled
        from core.inference.negative_attention import routed_negative_prompt, routing_enabled

        use_nag = bool(params.get("nag_enable")) and float(params.get("nag_scale", 5.0)) > 1.0
        nag_text = (params.get("nag_negative_prompt") or negative_prompt or "") if use_nag else ""
        schedule = build_prompt_schedule(steps, prompt, negative_prompt or "", nag_text)
        kept = keep_encoder
        routing = routing_enabled(params)
        routed_on = routed_negative_prompt(params) is not None

        def encode(texts):
            """-> (embeds, NegPip weights, routed entry or None when routing is inactive)."""
            nonlocal kept
            raise_if_cancelled()
            # Routing moves the Negative Prompt out of CFG's unconditional branch.
            negative = "" if routing else texts.negative
            routed = texts.negative if routed_on and texts.negative.strip() else None
            local_params = {**params, "_resolved_nag_prompt": texts.nag_negative,
                            "_resolved_routed_prompt": routed}
            embeds, kept, nag_on, _ = self._flux2_encode_conditioning(
                text_encoder, tokenizer, texts.positive, negative, max_length, do_cfg,
                local_params, model_key, keep_encoder, quantization,
            )
            if routed_on:
                return embeds[:6], None, self._flux2_routed_entry(
                    texts.positive, routed, embeds, tokenizer, max_length)
            weights = None
            if PromptTexts(texts.positive, negative if do_cfg else "", texts.nag_negative).has_negative_weight:
                weights = self._build_flux2_negpip_weights(
                    texts.positive, negative, tokenizer, embeds[0], embeds[0].dtype,
                    do_cfg, nag_on, texts.nag_negative, max_length,
                )
            return embeds, weights, None

        encoded = encode_conditioning_schedule(schedule, encode)
        return encoded, kept, use_nag

    @staticmethod
    def _flux2_routed_entry(positive, routed, embeds, tokenizer, max_length):
        """Per-segment input of ``Flux2NegativeAttention.set_segment``."""
        contexts = embeds[6] if routed is not None else None
        weights = (None, None)
        if PromptTexts(positive, routed or "", "").has_negative_weight:
            from core.inference.negpip_flux2 import build_flux2_signed_weight_vector

            def vector(text, length):
                return build_flux2_signed_weight_vector(
                    text, length, tokenizer, embeds[0].device, embeds[0].dtype, max_length=max_length)

            weights = (vector(positive, embeds[0].shape[1]),
                       None if contexts is None else vector(routed, contexts[0].shape[1]))
        return dict(negative=None if contexts is None else contexts[:2],
                    null=None if contexts is None else contexts[2:], weights=weights)

    def _build_flux2_negpip_weights(self, prompt, negative_prompt, tokenizer,
                                    prompt_embeds, dtype, do_cfg, nag_active,
                                    nag_negative_prompt, max_sequence_length=512):
        """Signed per-token weight tensor [txt_b, seq] matching the transformer text batch."""
        from core.inference.negpip_flux2 import build_flux2_negpip_weights
        device = prompt_embeds.device
        return build_flux2_negpip_weights(
            prompt, negative_prompt or "", tokenizer, device, dtype,
            embed_seq_len=prompt_embeds.shape[1],
            nag_negative_prompt=nag_negative_prompt,
            do_cfg=do_cfg, nag_active=nag_active,
            max_length=max_sequence_length,
        )

    def _flux2_encode_conditioning(
        self,
        text_encoder,
        tokenizer,
        prompt: str,
        negative_prompt: str,
        max_sequence_length: int,
        do_classifier_free_guidance: bool,
        params: Dict[str, Any],
        model_key: str,
        keep_text_encoder: bool,
        text_encoder_quantization,
    ):
        """Own every text encode and its staging for one Flux2 request."""
        from core.inference.prompt_embedding_cache import (
            conditioning_cache_key, generation_prompt_cache,
        )
        from core.keep_hot import discard_resident, is_resident
        from core.vram_optimization import move_flux2_text_encoder_to_gpu

        nag_active = bool(params.get("nag_enable", False)) \
            and float(params.get("nag_scale", 5.0)) > 1.0
        nag_neg_prompt = params.get("_resolved_nag_prompt", params.get("nag_negative_prompt") or negative_prompt or "")
        routed_prompt = params.get("_resolved_routed_prompt")
        use_negpip = PromptTexts(prompt, (negative_prompt or "") if do_classifier_free_guidance else "",
                                 nag_neg_prompt if nag_active else "").has_negative_weight
        if routed_prompt is not None:
            from core.prompts.prompt_parser import prompt_has_negative_weight
            use_negpip = use_negpip or prompt_has_negative_weight(routed_prompt)
        encoder_dtype = getattr(text_encoder, "dtype", None)
        if encoder_dtype is None:
            encoder_dtype = next(text_encoder.parameters()).dtype
        cache_key = conditioning_cache_key(
            "flux2", model_key, tokenizer, self.device, encoder_dtype,
            prompt,
            negative_prompt if do_classifier_free_guidance else None,
            nag_neg_prompt if nag_active else None,
            do_classifier_free_guidance,
            nag_active, use_negpip,
            int(max_sequence_length),
            (9, 18, 27),
            str(text_encoder_quantization),
            routed_prompt,
        )
        cached, cache_hit = generation_prompt_cache.get(
            text_encoder, cache_key, self.device,
        )
        was_resident = is_resident(self, "text_encoder", model_key)
        if cache_hit:
            if not keep_text_encoder:
                text_encoder.to("cpu")
                discard_resident(self, "text_encoder")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return cached, (keep_text_encoder and was_resident), nag_active, nag_neg_prompt

        if text_encoder_quantization not in (None, "", "none") or not was_resident:
            text_encoder = move_flux2_text_encoder_to_gpu(
                text_encoder,
                text_encoder_quantization,
                cache_owner=self.flux2_components,
                cache_identity=model_key,
            )

        prompt_embeds, text_ids = self._flux2_encode_prompt(
            text_encoder, tokenizer, prompt, max_sequence_length, skip_emphasis=use_negpip,
        )
        negative_prompt_embeds = negative_text_ids = None
        if do_classifier_free_guidance:
            negative_prompt_embeds, negative_text_ids = self._flux2_encode_prompt(
                text_encoder, tokenizer, negative_prompt, max_sequence_length, skip_emphasis=use_negpip,
            )
        nag_negative_prompt_embeds = nag_negative_text_ids = None
        if nag_active:
            nag_negative_prompt_embeds, nag_negative_text_ids = self._flux2_encode_prompt(
                text_encoder, tokenizer, nag_neg_prompt, max_sequence_length, skip_emphasis=use_negpip,
            )
        result = (
            prompt_embeds,
            text_ids,
            negative_prompt_embeds,
            negative_text_ids,
            nag_negative_prompt_embeds,
            nag_negative_text_ids,
        )
        if routed_prompt is not None:
            # 7th item: (negative embeds, ids, empty-prompt embeds, ids) for routing.
            routed = self._flux2_encode_prompt(
                text_encoder, tokenizer, routed_prompt, max_sequence_length, skip_emphasis=use_negpip,
            )
            null = ((negative_prompt_embeds, negative_text_ids)
                    if do_classifier_free_guidance and negative_prompt == "" else
                    self._flux2_encode_prompt(text_encoder, tokenizer, "", max_sequence_length,
                                              skip_emphasis=use_negpip))
            result += ((*routed, *null),)
        generation_prompt_cache.put(text_encoder, cache_key, result)

        if not keep_text_encoder:
            text_encoder.to("cpu")
            discard_resident(self, "text_encoder")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return result, keep_text_encoder, nag_active, nag_neg_prompt

    def _flux2_encode_prompt(
        self,
        text_encoder,
        tokenizer,
        prompt: str,
        max_sequence_length: int = 512,
        hidden_states_layers: tuple = (9, 18, 27),
        *, skip_emphasis=False,
    ):
        """Encode prompt using Qwen3 text encoder

        FLUX.2 extracts hidden states from layers 9, 18, 27 of Qwen3 and concatenates them.
        """
        _t_phase = _time.perf_counter()
        device = text_encoder.device

        has_fp8_weights = False
        for module in text_encoder.modules():
            if hasattr(module, 'weight') and module.weight is not None:
                if module.weight.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
                    has_fp8_weights = True
                    break

        # For FP8 quantized models, use BF16 for output dtype (not FP8)
        if has_fp8_weights:
            dtype = torch.bfloat16
        else:
            dtype = text_encoder.dtype

        print(f"[FLUX.2] FP8 weight detection: has_fp8_weights = {has_fp8_weights}, output dtype = {dtype}")

        from core.prompts.prompt_parser import parse_prompt_attention

        parse_weights = any(char in prompt for char in "()[]\\")
        clean = "".join(text for text, _ in parse_prompt_attention(prompt)) if parse_weights else prompt
        messages = [{"role": "user", "content": clean}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        # Tokenize
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_sequence_length,
        )

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        # Forward pass
        # For FP8 quantized Text Encoder, use autocast for mixed precision
        with torch.no_grad():
            if has_fp8_weights:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    output = text_encoder(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        use_cache=False,
                    )
            else:
                output = text_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )

        out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
        out = out.to(dtype=dtype, device=device)

        # Reshape: (B, num_layers, seq_len, hidden_dim) -> (B, seq_len, num_layers * hidden_dim)
        batch_size, num_channels, seq_len, hidden_dim = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

        if parse_weights and not skip_emphasis:
            from core.inference.negpip_flux2 import build_flux2_signed_weight_vector
            weights = build_flux2_signed_weight_vector(
                prompt, seq_len, tokenizer, device, dtype, max_length=max_sequence_length,
            )
            prompt_embeds = prompt_embeds * weights[None, :, None]
        text_ids = self._flux2_prepare_text_ids(prompt_embeds).to(device)

        generation_timer.add("text_encode", _time.perf_counter() - _t_phase)
        return prompt_embeds, text_ids

    def _flux2_prepare_text_ids(self, x: torch.Tensor):
        """Prepare 4D position IDs for text embeddings"""
        B, L, _ = x.shape
        out_ids = []

        for i in range(B):
            t = torch.arange(1)
            h = torch.arange(1)
            w = torch.arange(1)
            l = torch.arange(L)
            coords = torch.cartesian_prod(t, h, w, l)
            out_ids.append(coords)

        return torch.stack(out_ids)

    def _flux2_prepare_latent_ids(self, latents: torch.Tensor):
        """Prepare 4D position IDs for latents"""
        batch_size, _, height, width = latents.shape

        t = torch.arange(1)
        h = torch.arange(height)
        w = torch.arange(width)
        l = torch.arange(1)

        latent_ids = torch.cartesian_prod(t, h, w, l)
        latent_ids = latent_ids.unsqueeze(0).expand(batch_size, -1, -1)

        return latent_ids

    def _flux2_pack_latents(self, latents: torch.Tensor):
        """Pack latents: (B, C, H, W) -> (B, H*W, C)"""
        batch_size, num_channels, height, width = latents.shape
        latents = latents.reshape(batch_size, num_channels, height * width).permute(0, 2, 1)
        return latents

    def _flux2_unpack_latents_with_ids(self, x: torch.Tensor, x_ids: torch.Tensor):
        """Unpack latents using position IDs"""
        x_list = []
        for data, pos in zip(x, x_ids):
            _, ch = data.shape
            h_ids = pos[:, 1].to(torch.int64)
            w_ids = pos[:, 2].to(torch.int64)

            h = torch.max(h_ids) + 1
            w = torch.max(w_ids) + 1

            flat_ids = h_ids * w + w_ids

            out = torch.zeros((h * w, ch), device=data.device, dtype=data.dtype)
            out.scatter_(0, flat_ids.unsqueeze(1).expand(-1, ch), data)

            out = out.view(h, w, ch).permute(2, 0, 1)
            x_list.append(out)

        return torch.stack(x_list, dim=0)

    def _flux2_patchify_latents(self, latents: torch.Tensor):
        """Patchify latents for 2x2 patches"""
        batch_size, num_channels, height, width = latents.shape
        latents = latents.view(batch_size, num_channels, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 1, 3, 5, 2, 4)
        latents = latents.reshape(batch_size, num_channels * 4, height // 2, width // 2)
        return latents

    def _flux2_unpatchify_latents(self, latents: torch.Tensor):
        """Unpatchify latents from 2x2 patches"""
        batch_size, num_channels, height, width = latents.shape
        latents = latents.reshape(batch_size, num_channels // 4, 2, 2, height, width)
        latents = latents.permute(0, 1, 4, 2, 5, 3)
        latents = latents.reshape(batch_size, num_channels // 4, height * 2, width * 2)
        return latents

    def _flux2_build_fbcache(self, params, block_swap_on: bool):
        """Build a FirstBlockCache for FLUX.2, or None when inactive/guarded.

        FBCache is mutually exclusive with Spectrum (same trajectory-redundancy target) and
        Block Swap (a cache hit skips the block loops, desyncing the per-block swap rotation),
        so it is force-disabled (with a logged reason) when either is enabled."""
        from core.inference.fbcache import build_fbcache, fbcache_active
        if not fbcache_active(params):
            return None
        if params.get("spectrum_enable", False):
            print("[FBCache] FLUX.2 disabled: Spectrum is enabled (same redundancy target)")
            return None
        if block_swap_on:
            print("[FBCache] FLUX.2 disabled: Block Swap is enabled (layer skip desyncs rotation)")
            return None
        return build_fbcache(params, label="FLUX.2")


    def _flux2_prepare_style_reference(self, style_image: Image.Image, height: int, width: int, device) -> torch.Tensor:
        """VAE-encode + patchify + BatchNorm-normalize a style reference image to the
        EXACT SAME packed-token layout as the target latents (same ``height``/``width``
        -> same grid), reusing the target's own ``latent_ids``/``img_ids`` (NOT the
        Image-Edit ``ref_ids`` scheme, whose separate rope "time" axis offset would
        desync the reference's positions from the target -- StyleAligned-style transfer
        needs the reference at the SAME rope positions as the target it's stylizing).
        Mirrors the encode steps in ``encode_flux2_image_refs`` (patchify + BN norm)
        without that method's multi-image / separate-position-id machinery."""
        vae = self.flux2_components["vae"]
        vae_device = next(vae.parameters()).device
        vae_dtype = next(vae.parameters()).dtype

        img = style_image.convert("RGB").resize((int(width), int(height)), Image.LANCZOS)
        import numpy as np
        img_array = np.array(img).astype(np.float32) / 255.0
        img_array = (img_array - 0.5) * 2.0
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.to(device=vae_device, dtype=vae_dtype)

        with torch.no_grad():
            latent = vae.encode(img_tensor).latent_dist.mode()
            latent = _vae_normalize(latent, vae)
            latent = self._flux2_patchify_latents(latent)

        ref_x0 = self._flux2_pack_latents(latent).to(device=device, dtype=torch.float32)
        return ref_x0

    def _flux2_style_triple(
        self, style_dict: Dict[str, Any], transformer, height: int, width: int, device, seed, ref_index: int = 0,
    ):
        """Build a single (StyleTransferConfig, ref_x0, eps_ref) triple from one
        style_transfer dict. ``axes_dims`` is filled in from the loaded
        transformer's own RoPE config (``axes_dims_rope``, default
        ``(32, 32, 32, 32)`` -- sums to ``attention_head_dim`` == 128).

        ``ref_index`` decorrelates the fixed re-noising noise tensor across
        multiple simultaneous references (each ref would otherwise draw the
        EXACT same noise from the ``seed+991`` offset, since that offset does
        not depend on which reference is being prepared). ``ref_index=0``
        (the default, used by the single-ref path) reproduces the pre-multi-ref
        ``seed+991`` offset exactly.
        """
        from diffusers.utils.torch_utils import randn_tensor
        from core.inference.reference_style import style_config_from_dict

        cfg = style_config_from_dict(style_dict)
        transformer_config = getattr(transformer, "config", None)
        axes_dims = tuple(transformer_config.axes_dims_rope) if transformer_config is not None else (32, 32, 32, 32)
        cfg.axes_dims = axes_dims

        ref_x0 = self._flux2_prepare_style_reference(style_dict["image"], height, width, device)

        ref_seed = None if seed is None or seed < 0 else (int(seed) + 991 + ref_index) % (2**32)
        generator = torch.Generator(device=device).manual_seed(ref_seed) if ref_seed is not None else None
        eps_ref = randn_tensor(ref_x0.shape, generator=generator, device=device, dtype=ref_x0.dtype)
        return cfg, ref_x0, eps_ref

    def _flux2_style_config(self, params: Dict[str, Any], transformer, height: int, width: int, device):
        """Build a (StyleTransferConfig, ref_x0, eps_ref) triple from
        ``params["style_transfer"]`` (assembled by
        ``generation_utils.process_controlnet_configs``), or ``(None, None, None)``
        when no style reference is attached. Single-reference path,
        BYTE-IDENTICAL to the pre-multi-ref implementation (delegates to
        ``_flux2_style_triple`` with ``ref_index=0``, which reproduces the
        original ``seed+991`` re-noising offset exactly)."""
        style_dict = params.get("style_transfer")
        if not style_dict or not style_dict.get("image"):
            return None, None, None

        seed = params.get("seed", -1)
        return self._flux2_style_triple(style_dict, transformer, height, width, device, seed, ref_index=0)

    def _flux2_style_configs(self, params: Dict[str, Any], transformer, height: int, width: int, device):
        """Build the full style-transfer configuration for FLUX.2 generation,
        covering both the single-reference path (legacy ``(style_cfg,
        style_ref_x0, style_eps_ref)`` triple, exactly as ``_flux2_style_config``
        would return) and the multi-reference path (``style_refs``, a list of
        per-ref triples, populated ONLY when ``params["style_transfers"]`` has
        more than one entry). A single-entry ``style_transfers`` list is
        intentionally routed through the single-ref triple instead (``style_refs``
        stays ``None``), so the pre-multi-ref code path executes byte-identically
        end to end.

        Returns ``(style_cfg, style_ref_x0, style_eps_ref, style_refs,
        style_combine_mode)``.
        """
        style_list = params.get("style_transfers")
        if style_list and len(style_list) > 1:
            seed = params.get("seed", -1)
            combine_mode = str(params.get("style_combine_mode", "stack") or "stack")
            refs = []
            for idx, style_dict in enumerate(style_list):
                if not style_dict or not style_dict.get("image"):
                    continue
                refs.append(
                    self._flux2_style_triple(style_dict, transformer, height, width, device, seed, ref_index=idx)
                )
            if len(refs) > 1:
                return None, None, None, refs, combine_mode
            if len(refs) == 1:
                cfg, x0, eps = refs[0]
                return cfg, x0, eps, None, combine_mode
            return None, None, None, None, combine_mode

        style_cfg, style_ref_x0, style_eps_ref = self._flux2_style_config(params, transformer, height, width, device)
        return style_cfg, style_ref_x0, style_eps_ref, None, "stack"

    def _flux2_style_step(
        self,
        transformer_wrapper,
        style_cfg,
        style_ref_x0: torch.Tensor,
        style_eps_ref: torch.Tensor,
        style_processors: List[Any],
        step_idx: int,
        total_steps: int,
        t,
        sigma_now: float,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        negative_prompt_embeds,
        negative_text_ids,
        latent_ids: torch.Tensor,
        do_classifier_free_guidance: bool,
        guidance_scale: float,
        guidance_vec,
        transformer_input_dtype,
        exposure_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One style-active denoise step for FLUX.2: a REF capture forward (the style
        reference re-noised to this step's CURRENT sigma, using the TARGET's own
        prompt_embeds/text_ids/latent_ids so the image-token offsets line up exactly)
        stashes post-RoPE image-token Q/K/V per block; the COND forward then reads/
        injects them via ``inject_kv``. The UNCOND forward (when CFG is active) is
        always run with the style context disarmed (untouched), matching the Krea2
        wiring. Bypasses the Image-Edit ref-token concatenation, NAG, NegPip and
        FBCache fast paths for this step (see ``core.inference.style_flux2`` module
        docstring for why); block swap still applies since ``transformer_wrapper`` is
        called unchanged. ``guidance_vec`` is ``None`` on the CFG path (the model's
        guidance-embed input is unused when true CFG is active) and the distilled
        guidance tensor otherwise -- passed to BOTH the capture and cond forward so
        the reference sees the same guidance-embed conditioning as the target.

        Noising convention (verified against this loop's own scheduler stepping,
        ``pipeline_backends/flux2.py``'s ``t_value = timesteps[0]/1000`` + linear
        interpolation): flow-matching ``x_t = (1 - sigma) * x0 + sigma * eps``,
        ``sigma = t / time_scale``, matching Krea2's identical convention.
        """
        time_scale = float(self.flux2_components["scheduler"].config.num_train_timesteps)
        from core.inference.reference_style import StyleContext
        from core.inference.style_flux2 import set_flux2_style_context

        ref_t = (1.0 - sigma_now) * style_ref_x0 + sigma_now * style_eps_ref
        progress = style_cfg.step_progress(step_idx, total_steps)

        text_seq_len = text_ids.shape[1]
        image_seq_len = latents.shape[1]
        timestep = t.expand(latents.shape[0]).to(transformer_input_dtype) / time_scale

        capture_ctx = StyleContext(mode="capture", config=style_cfg, progress=progress)
        capture_ctx.img_start = text_seq_len
        capture_ctx.img_end = text_seq_len + image_seq_len
        set_flux2_style_context(style_processors, capture_ctx)
        with torch.no_grad():
            _aligned_forward(transformer_wrapper, style_eps_ref,
                hidden_states=ref_t.to(transformer_input_dtype),
                timestep=timestep,
                guidance=guidance_vec,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )

        inject_ctx = StyleContext(mode="inject", config=style_cfg, store=capture_ctx.store, progress=progress)
        inject_ctx.img_start = capture_ctx.img_start
        inject_ctx.img_end = capture_ctx.img_end
        set_flux2_style_context(style_processors, inject_ctx)
        with torch.no_grad():
            noise_pred_cond = _aligned_forward(transformer_wrapper, exposure_noise,
                hidden_states=latents.to(transformer_input_dtype),
                timestep=timestep,
                guidance=guidance_vec,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]
        set_flux2_style_context(style_processors, None)

        # --- CFG-decoupled style guidance (FLUX.2) --- see the SDXL prototype
        # (core.inference.custom_sampling) for the full derivation; identical
        # mechanism, adapted to this function's own combine below. Disabled by
        # default (style_cfg.style_guidance_scale is None/<=0): this block is
        # skipped and noise_pred_cond stays exactly the styled cond pred above
        # (cond_s) -- byte-identical to before this feature (zero extra forwards).
        #
        # Only applicable when ``do_classifier_free_guidance`` is True -- i.e. a
        # real uncond/cond CFG split exists for this generation (non-distilled
        # model, guidance_scale > 1.0). When the model is distilled
        # (``do_classifier_free_guidance`` False), FLUX.2 has no uncond pass at
        # all: ``guidance_scale`` feeds the transformer's own distilled
        # guidance-embed input instead of a classic CFG combine, so there is no
        # (uncond, cond) delta for a SECOND lambda-scaled delta to decouple
        # from -- style_guidance_scale has no defined effect there and is left
        # a no-op (warned about once at generation setup; see the style_cfg
        # setup block above the denoise loop).
        #
        # Enabled (>0) AND CFG-active: run one extra cond forward -- SAME
        # latents/timestep/guidance/encoder_hidden_states/txt_ids/img_ids as the
        # styled cond forward above -- with the style context already cleared
        # (line above) to get the cond prediction WITHOUT style (cond_ns), then
        # rewrite noise_pred_cond so the UNCHANGED combine below
        # (noise_pred = uncond + cfg*(cond - uncond)) reproduces the
        # style-guidance target:
        #   uncond + cfg*(cond_ns - uncond) + lambda*(cond_s - cond_ns)
        # Algebra: let cond' = cond_ns + (lambda/cfg)*(cond_s - cond_ns).
        # Substituting into the combine:
        #   uncond + cfg*(cond' - uncond)
        # = uncond + cfg*(cond_ns - uncond) + cfg*(lambda/cfg)*(cond_s - cond_ns)
        # = uncond + cfg*(cond_ns - uncond) + lambda*(cond_s - cond_ns)
        # which is exactly the target above -- so assigning
        # noise_pred_cond = cond' lets the untouched combine line below produce
        # style guidance decoupled from cfg. cfg is guarded (>1e-6) even though
        # do_classifier_free_guidance implies guidance_scale > 1.0 here; if it
        # were ever ~0 we skip the rewrite and keep noise_pred_cond = cond_s.
        if (
            do_classifier_free_guidance
            and style_cfg.style_guidance_scale is not None
            and style_cfg.style_guidance_scale > 0
        ):
            cond_s = noise_pred_cond
            with torch.no_grad():
                cond_ns = _aligned_forward(transformer_wrapper, exposure_noise,
                    hidden_states=latents.to(transformer_input_dtype),
                    timestep=timestep,
                    guidance=guidance_vec,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_ids,
                    return_dict=False,
                )[0]
            lam = style_cfg.style_guidance_scale
            if guidance_scale > 1e-6:
                noise_pred_cond = cond_ns + (lam / guidance_scale) * (cond_s - cond_ns)

        if do_classifier_free_guidance:
            with torch.no_grad():
                noise_pred_uncond = _aligned_forward(transformer_wrapper, exposure_noise,
                    hidden_states=latents.to(transformer_input_dtype),
                    timestep=timestep,
                    guidance=None,
                    encoder_hidden_states=negative_prompt_embeds,
                    txt_ids=negative_text_ids,
                    img_ids=latent_ids,
                    return_dict=False,
                )[0]
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
        else:
            noise_pred = noise_pred_cond
        return noise_pred

    def _flux2_style_step_multi(
        self,
        transformer_wrapper,
        style_refs: List[Tuple[Any, torch.Tensor, torch.Tensor]],
        style_combine_mode: str,
        style_processors: List[Any],
        step_idx: int,
        total_steps: int,
        t,
        sigma_now: float,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        negative_prompt_embeds,
        negative_text_ids,
        latent_ids: torch.Tensor,
        do_classifier_free_guidance: bool,
        guidance_scale: float,
        guidance_vec,
        transformer_input_dtype,
        exposure_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Multi-reference (N>1) generalization of ``_flux2_style_step``: one REF
        capture forward PER reference (each with ITS OWN ``StyleTransferConfig``
        -- block_range, strengths, freq curve, step gating -- all independent),
        skipping refs that are not step-active at this step (mirrors the
        single-ref caller's ``style_cfg.is_step_active`` gate, applied per-ref
        instead of globally). The COND forward then reads ALL active refs'
        stores via a single ``StyleContext(mode="inject", refs=...,
        combine_mode=...)`` (see ``reference_style.StyleContext.collect_block_refs``
        / ``inject_kv_multi``). The UNCOND forward (CFG) is always run with the
        style context disarmed, same as the single-ref path. Only ever called
        when ``len(style_refs) > 1`` -- the denoise loop's ``style_refs is not
        None`` branch routes ``len(style_refs) <= 1`` through the byte-identical
        ``_flux2_style_step`` instead (see ``_flux2_style_configs``).
        """
        time_scale = float(self.flux2_components["scheduler"].config.num_train_timesteps)
        from core.inference.reference_style import StyleContext
        from core.inference.style_flux2 import set_flux2_style_context

        text_seq_len = text_ids.shape[1]
        image_seq_len = latents.shape[1]
        timestep = t.expand(latents.shape[0]).to(transformer_input_dtype) / time_scale

        active_refs = []
        overall_progress = 0.0
        for cfg_i, x0_i, eps_i in style_refs:
            if not cfg_i.is_step_active(step_idx, total_steps):
                continue
            progress_i = cfg_i.step_progress(step_idx, total_steps)
            overall_progress = progress_i
            ref_t = (1.0 - sigma_now) * x0_i + sigma_now * eps_i

            capture_ctx_i = StyleContext(mode="capture", config=cfg_i, progress=progress_i)
            capture_ctx_i.img_start = text_seq_len
            capture_ctx_i.img_end = text_seq_len + image_seq_len
            set_flux2_style_context(style_processors, capture_ctx_i)
            with torch.no_grad():
                _aligned_forward(transformer_wrapper, eps_i,
                    hidden_states=ref_t.to(transformer_input_dtype),
                    timestep=timestep,
                    guidance=guidance_vec,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_ids,
                    return_dict=False,
                )
            active_refs.append((capture_ctx_i.store, cfg_i))

        if active_refs:
            inject_ctx = StyleContext(
                mode="inject", config=active_refs[0][1], refs=active_refs,
                combine_mode=style_combine_mode, progress=overall_progress,
            )
            inject_ctx.img_start = text_seq_len
            inject_ctx.img_end = text_seq_len + image_seq_len
            set_flux2_style_context(style_processors, inject_ctx)
        else:
            # No ref is step-active this step (mirrors the single-ref path's
            # ``style_active_step`` gate never even entering this function in
            # that case) -- run the cond forward with the style context
            # disarmed, i.e. a plain forward.
            set_flux2_style_context(style_processors, None)

        with torch.no_grad():
            noise_pred_cond = _aligned_forward(transformer_wrapper, exposure_noise,
                hidden_states=latents.to(transformer_input_dtype),
                timestep=timestep,
                guidance=guidance_vec,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]
        set_flux2_style_context(style_processors, None)

        if do_classifier_free_guidance:
            with torch.no_grad():
                noise_pred_uncond = _aligned_forward(transformer_wrapper, exposure_noise,
                    hidden_states=latents.to(transformer_input_dtype),
                    timestep=timestep,
                    guidance=None,
                    encoder_hidden_states=negative_prompt_embeds,
                    txt_ids=negative_text_ids,
                    img_ids=latent_ids,
                    return_dict=False,
                )[0]
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
        else:
            noise_pred = noise_pred_cond
        return noise_pred

    def encode_flux2_image_refs(
        self,
        images: List[Image.Image],
        device: str = "cuda",
        keep_vae_resident: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode reference images for FLUX.2 Image Edit feature

        This encodes reference images into latent tokens with position IDs,
        allowing them to be used as sequence-level conditioning in the transformer.
        Reference images are concatenated with generation latents in the sequence dimension.

        Args:
            images: List of reference images (max 10)
            device: Device to encode on

        Returns:
            ref_tokens: [1, K, 128] Encoded reference image tokens
            ref_ids: [1, K, 4] Position IDs [t, h, w, l]
                     Returns (None, None) if no images provided
        """
        if not images:
            return None, None

        if not self.flux2_components:
            raise RuntimeError("FLUX.2 components not loaded")

        import numpy as np

        # Pixel limits based on number of images
        limit_pixels = 2024**2 if len(images) == 1 else 1024**2

        vae = self.flux2_components["vae"].to(device)
        vae_device = next(vae.parameters()).device
        vae_dtype = next(vae.parameters()).dtype

        print(f"[FLUX.2 Image Edit] Encoding {len(images)} reference image(s)...")

        # Preprocess and encode each image
        encoded_refs = []
        for idx, img in enumerate(images[:10]):  # Max 10 images
            img = img.convert("RGB")

            # Resize to fit pixel limit (preserve aspect ratio)
            w, h = img.size
            if w * h > limit_pixels:
                scale = (limit_pixels / (w * h)) ** 0.5
                new_w = int(w * scale)
                new_h = int(h * scale)
                img = img.resize((new_w, new_h), Image.LANCZOS)
                print(f"[FLUX.2 Image Edit] Image {idx+1}: Resized from {w}x{h} to {new_w}x{new_h}")

            # Crop to multiple of 16
            w, h = img.size
            from core.models.flux2.residual_unet import generation_token_stride
            stride = generation_token_stride(vae)
            new_w = max(stride,(w // stride) * stride)
            new_h = max(stride,(h // stride) * stride)
            left = (w - new_w) // 2
            top = (h - new_h) // 2
            img = img.crop((left, top, left + new_w, top + new_h))

            img_array = np.array(img).astype(np.float32) / 255.0
            img_array = (img_array - 0.5) * 2.0
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
            img_tensor = img_tensor.to(device=vae_device, dtype=vae_dtype)

            # VAE encode
            with torch.no_grad():
                latent_dist = vae.encode(img_tensor).latent_dist
                encoded = latent_dist.sample()

                # Normalise, then patchify: (1, 32, H, W) -> (1, 128, H/2, W/2)
                encoded = _vae_normalize(encoded, vae)
                encoded = self._flux2_patchify_latents(encoded)

                encoded_refs.append(encoded[0])  # [128, H, W]
                print(f"[FLUX.2 Image Edit] Image {idx+1}: Encoded to latent {encoded[0].shape}")

        ref_tokens_list = []
        ref_ids_list = []

        scale = 10  # Time offset scale
        for idx, encoded in enumerate(encoded_refs):
            c, h, w = encoded.shape

            # Time offset: 10, 20, 30, ...
            t_coord = torch.tensor([scale + scale * idx], dtype=torch.long, device=device)

            # Position IDs: [t, h, w, l]
            t_ids = t_coord.expand(h * w)
            h_ids = torch.arange(h, device=device).repeat_interleave(w)
            w_ids = torch.arange(w, device=device).repeat(h)
            l_ids = torch.zeros(h * w, dtype=torch.long, device=device)

            pos_ids = torch.stack([t_ids, h_ids, w_ids, l_ids], dim=1)  # [H*W, 4]

            # Flatten spatial dimensions
            tokens = encoded.view(c, -1).permute(1, 0)  # [H*W, 128]

            ref_tokens_list.append(tokens)
            ref_ids_list.append(pos_ids)

        # Concatenate all references
        ref_tokens = torch.cat(ref_tokens_list, dim=0)  # [K, 128]
        ref_ids = torch.cat(ref_ids_list, dim=0)        # [K, 4]

        ref_tokens = ref_tokens.unsqueeze(0)  # [1, K, 128]
        ref_ids = ref_ids.unsqueeze(0)        # [1, K, 4]

        print(f"[FLUX.2 Image Edit] Total reference tokens: {ref_tokens.shape[1]}, shape: {ref_tokens.shape}")

        if not keep_vae_resident:
            vae.to("cpu")
            torch.cuda.empty_cache()

        return ref_tokens, ref_ids

    def _generate_img2img_flux2(self, params: Dict[str, Any], init_image: Image.Image, progress_callback=None, step_callback=None) -> tuple[Image.Image, int, int]:
        """Generate image from image using FLUX.2 Klein

        FLUX.2 supports image conditioning by encoding input images to latents
        and using them as reference during denoising.

        Args:
            params: Generation parameters
            init_image: Input PIL image
            progress_callback: Callback for progress
            step_callback: Step callback (not used)

        Returns:
            tuple: (image, actual_seed, actual_ancestral_seed)
        """
        if not self.flux2_components:
            raise RuntimeError("FLUX.2 components not loaded. Please load a FLUX.2 model first.")

        print("[FLUX.2] Starting img2img generation")
        self._flux2_negative_attention_preflight(params)

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 0) or 0) > 0

        def _kh_offload_flux2():
            comps = getattr(self, "flux2_components", None) or {}
            for _kh_key in ("text_encoder", "transformer", "vae"):
                _kh_comp = comps.get(_kh_key)
                if _kh_comp is not None:
                    try:
                        _kh_comp.to("cpu")
                    except Exception:
                        pass

        invalidate_if_model_changed(self, params, offload_fn=_kh_offload_flux2)
        from core.vram_optimization import (
            offload_cached_runtime_quantization,
            restore_runtime_quantization_sources,
        )
        restore_runtime_quantization_sources(self.flux2_components)
        if _kh_is_block_swapped:
            offload_cached_runtime_quantization(self.flux2_components, "transformer")
            discard_resident(self, "transformer")

        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.flux2_components.get("text_encoder")
            if not _kh_has_loras and not _kh_is_block_swapped:
                _kh_components["transformer"] = self.flux2_components.get("transformer")
            _kh_components["vae"] = self.flux2_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_has_loras and not _kh_is_block_swapped
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False
        nag_wrapper = negpip_wrapper = fbcache_target = None

        try:
            import numpy as np

            self._load_lora_flux2(params.get("loras", []))

            transformer = self.flux2_components["transformer"]
            self._flux2_rewiring_metadata(params, transformer,
                (init_image.height // 16) * 16, (init_image.width // 16) * 16)
            vae = self.flux2_components["vae"]
            text_encoder = self.flux2_components["text_encoder"]
            tokenizer = self.flux2_components["tokenizer"]
            scheduler = clone_flow_scheduler(self.flux2_components["scheduler"])
            time_scale = float(scheduler.config.num_train_timesteps)
            validate_noise_contract(transformer, scheduler=scheduler)
            config = self.flux2_components.get("config", {})

            # Honor the selected attention backend for this run. FLUX.2 drives diffusers'
            # own attention registry (dispatch_attention_fn) from our canonical backend
            # string: default processors via transformer.set_attention_backend, and the
            # NAG/NegPip processor classes via their _attention_backend choke point. This
            # was previously always native (attention_type was ignored). try/except inside
            # the helper falls back to native if the diffusers build rejects flash/sage.
            attention_type = params.get("attention_type", settings.attention_type)
            attention_impl = params.get("attention_impl", getattr(settings, "attention_impl", "conduit"))
            set_flux2_attention_backend(transformer, attention_type, attention_impl)

            seed = params.get("seed", -1)
            if seed == -1:
                seed = random.randint(0, 2**32 - 1)

            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

            # Ancestral seed
            ancestral_seed = params.get("ancestral_seed", -1)
            if ancestral_seed == -1:
                actual_ancestral_seed = random.randint(0, 2147483647)
            else:
                actual_ancestral_seed = ancestral_seed

            # Parameters
            prompt = params.get("prompt", "")
            negative_prompt = params.get("negative_prompt", "")
            denoising_strength = params.get("denoising_strength", 0.75)
            num_inference_steps = params.get("steps", 50)
            guidance_scale = params.get("cfg_scale", 4.0)
            max_sequence_length = 512

            width, height = init_image.size

            # VAE scale factor
            from core.models.flux2.residual_unet import generation_token_stride
            vae_scale_factor = generation_token_stride(vae)//2
            patch_size = 2
            multiple_of = vae_scale_factor * patch_size

            # Resize if needed
            width = (width // multiple_of) * multiple_of
            height = (height // multiple_of) * multiple_of
            if init_image.size != (width, height):
                init_image = init_image.resize((width, height), Image.Resampling.LANCZOS)

            print(f"[FLUX.2] img2img: {width}x{height}, strength: {denoising_strength}")

            is_distilled = config.get("is_distilled", False)
            from core.inference.custom_sampling import cfg_schedule_peak
            cfg_peak = cfg_schedule_peak(
                guidance_scale,
                params.get("cfg_schedule_type", "constant"),
                params.get("cfg_schedule_min", 1.0),
                params.get("cfg_schedule_max"),
            )
            do_classifier_free_guidance = cfg_peak > 1.0 and not is_distilled

            # Import VRAM optimization functions
            from core.vram_optimization import (
                move_flux2_transformer_to_gpu
            )

            transformer_quantization = params.get("unet_quantization")
            text_encoder_quantization = self._flux2_te_quantization_with_lora(
                params.get("text_encoder_quantization"))

            print("[FLUX.2] Stage 1: Text encoding...")
            count = 1 + (num_inference_steps - 1) * scheduler.order
            count -= self._flux2_edit_start(count, denoising_strength)
            conditioning, _kh_keep_te, nag_active = self._flux2_encode_schedule(
                count, text_encoder, tokenizer, prompt, negative_prompt, max_sequence_length,
                do_classifier_free_guidance, params, _kh_model_key, _kh_keep_te, text_encoder_quantization,
            )
            embeds, negpip_weights, _ = move_conditioning(conditioning.values[0], self.device)
            (prompt_embeds, text_ids, negative_prompt_embeds, negative_text_ids,
             nag_negative_prompt_embeds, nag_negative_text_ids) = embeds
            negpip_active = any(weights is not None for _, weights, _ in conditioning.values)
            cursor = conditioning.cursor()


            # ============================================================
            # Stage 1.5: Encode Reference Images (Image Edit)
            # ============================================================
            # Style transfer and Image-Edit reference images are mutually exclusive
            # (see core.inference.style_flux2 module docstring) -- style takes
            # precedence and ref_images is dropped for this generation when both
            # are requested.
            style_requested = bool((params.get("style_transfer") or {}).get("image"))
            # Style transfer's attention hook only replaces Flux2AttnProcessor /
            # ConduitFlux2AttnProcessor instances (see style_flux2 module docstring). If
            # NAG or NegPip already swapped in their own processor/wrapper, style would
            # silently no-op (its hook never sees the batch) while the NAG/NegPip machinery
            # still ran -- so NAG/NegPip takes precedence and style is dropped explicitly.
            if style_requested and (nag_active or negpip_active):
                print("[FLUX.2] Style transfer requested: disabling (NAG/NegPip is active and "
                      "takes precedence) for this generation -- the two features are mutually exclusive.")
                try:
                    from api.generation_status import add_warning
                    add_warning(
                        "FLUX.2 style transfer disabled: NAG/NegPip is active",
                        code="style_disabled_by_nag_negpip",
                    )
                except Exception:
                    pass
                style_requested = False
            ref_images = params.get("ref_images", []) if not style_requested else []
            if style_requested and params.get("ref_images"):
                print("[FLUX.2] Style transfer requested: ignoring ref_images (Image-Edit) "
                      "for this generation -- the two features are mutually exclusive.")
            ref_tokens = None
            ref_ids = None

            if ref_images:
                print(f"[FLUX.2 Image Edit] Encoding {len(ref_images)} reference image(s)...")
                ref_tokens, ref_ids = self.encode_flux2_image_refs(
                    ref_images, device=self.device, keep_vae_resident=_kh_keep_vae)
                if ref_tokens is not None:
                    ref_tokens = ref_tokens.to(prompt_embeds.dtype)
                    ref_ids = ref_ids.to(self.device)
                    print(f"[FLUX.2 Image Edit] Reference tokens: {ref_tokens.shape}, IDs: {ref_ids.shape}")

            print("[FLUX.2] Stage 2: Encoding input image...")
            if not is_resident(self, "vae", _kh_model_key):
                vae = vae.to(self.device)

            # Preprocess image
            image_tensor = torch.from_numpy(np.array(init_image)).float() / 255.0
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
            image_tensor = (image_tensor - 0.5) * 2  # Normalize to [-1, 1]
            image_tensor = image_tensor.to(self.device, dtype=vae.dtype)

            # Encode
            with torch.no_grad():
                latent_dist = vae.encode(image_tensor).latent_dist
                init_latents = latent_dist.mode()  # Use mode for img2img

            # Normalise, then patchify
            init_latents = _vae_normalize(init_latents, vae)
            init_latents = self._flux2_patchify_latents(init_latents)

            if not _kh_keep_vae:
                vae.to("cpu")
                torch.cuda.empty_cache()

            print("[FLUX.2] Stage 3: Preparing latents...")

            latent_ids = self._flux2_prepare_latent_ids(init_latents).to(self.device)

            # Pack latents
            init_latents = self._flux2_pack_latents(init_latents)

            image_seq_len = init_latents.shape[1]
            prepare_schedule(scheduler, num_inference_steps, image_seq_len, self.device)
            timesteps = scheduler.timesteps

            t_start = self._flux2_edit_start(len(timesteps), denoising_strength)
            timesteps = timesteps[t_start:]
            timestep_scalars = snapshot_schedule_scalars(timesteps)

            t_value = timestep_scalars[0] / time_scale
            noise = torch.randn(init_latents.shape, generator=generator, device=init_latents.device, dtype=init_latents.dtype)
            latents = (1 - t_value) * init_latents + t_value * noise
            exposure_noise = noise

            print(f"[FLUX.2] Denoising from step {t_start} ({len(timesteps)} steps, t={t_value:.4f})")

            print("[FLUX.2] Stage 4: Denoising loop...")
            _t_denoise = _time.perf_counter()

            # One-time in-place INT8 conversion (unet_quantization="int8"). MUST be
            # here: before the block offloader is built (it captures the Linear
            # modules this replaces) and before staging (move_flux2_transformer_to_gpu
            # is only reached in the no-block-swap branch below). No-op for every
            # other value and for an already-converted / already-quantized model.
            transformer = self._flux2_runtime_int8(
                params, transformer, progress_callback=progress_callback)

            # Block Swap setup
            enable_block_swap = params.get("enable_block_swap", False)
            blocks_to_swap = params.get("blocks_to_swap", 0) if enable_block_swap else 0
            use_pinned_memory = params.get("use_pinned_memory", False)
            block_swap_h2d_only = params.get("block_swap_h2d_only", False)
            block_swap_ring_size = int(params.get("block_swap_ring_size", 2))
            block_offloader = None

            if enable_block_swap and blocks_to_swap > 0:
                print(f"[FLUX.2] Block Swap enabled: {blocks_to_swap} blocks to swap")
                from core.memory_management import create_flux_block_offloader
                from core.models.flux2_block_swap_wrapper import Flux2BlockSwapWrapper

                block_offloader = create_flux_block_offloader(
                    transformer=transformer,
                    blocks_to_swap=blocks_to_swap,
                    device=torch.device(self.device),
                    target_dtype=torch.bfloat16,
                    use_pinned_memory=use_pinned_memory,
                    supports_backward=False,
                    h2d_only=block_swap_h2d_only,
                    ring_size=block_swap_ring_size,
                )
                block_offloader.prepare_block_devices_before_forward()
                # Adapters are already installed (stage 1): the sweep above put
                # a LyCORIS branch's bare parameters on the device for good.
                self._flux2_lora_session.warn_unoffloaded_branches("transformer")
                # Track the active offloader on self so the finally-block safety net
                # (_flux2_cleanup) can tear it down even if an exception is raised
                # before the normal-path cleanup below runs.
                self._flux2_active_block_offloader = block_offloader
                # NAG / NegPip now compose with Block Swap: install the matching attention
                # processors and build ONE unified wrapper holding both the offloader and
                # the single-stream processors.
                #   NAG + NegPip -> Flux2NegPipNAGWrapper (signed V folded into NAG's V)
                #   NAG only     -> Flux2NAGWrapper
                #   NegPip only  -> Flux2NegPipWrapper (signed text-V, no extra forward)
                #   plain        -> Flux2BlockSwapWrapper
                if nag_active and negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipNAGWrapper
                    nag_wrapper = Flux2NegPipNAGWrapper(
                        transformer,
                        negpip_weights,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                        block_offloader=block_offloader,
                    )
                    transformer_wrapper = nag_wrapper
                    print("[FLUX.2] NAG + NegPip + Block Swap enabled")
                elif nag_active:
                    from core.inference.nag_flux2 import Flux2NAGWrapper
                    nag_wrapper = Flux2NAGWrapper(
                        transformer,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                        block_offloader=block_offloader,
                    )
                    transformer_wrapper = nag_wrapper
                    print(f"[FLUX.2] NAG + Block Swap enabled: scale={params.get('nag_scale', 5.0)}, "
                          f"tau={params.get('nag_tau', 2.5)}, alpha={params.get('nag_alpha', 0.25)}")
                elif negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipWrapper
                    negpip_wrapper = Flux2NegPipWrapper(
                        transformer, negpip_weights, block_offloader=block_offloader
                    )
                    transformer_wrapper = negpip_wrapper
                    print("[FLUX.2] NegPip + Block Swap enabled")
                else:
                    transformer_wrapper = Flux2BlockSwapWrapper(transformer, block_offloader)
                    print("[FLUX.2] Using Block Swap wrapper for denoising")
            else:
                # No Block Swap - ensure ALL weights are on GPU
                from core.memory_management.block_offloading import weighs_to_device
                if transformer_quantization not in (None, "", "none") or not is_resident(self, "transformer", _kh_model_key):
                    transformer = move_flux2_transformer_to_gpu(
                        transformer, transformer_quantization,
                        cache_owner=self.flux2_components,
                        cache_identity=repr((_kh_model_key, attention_type, attention_impl)),
                    )
                for block in transformer.transformer_blocks:
                    weighs_to_device(block, torch.device(self.device))
                for block in transformer.single_transformer_blocks:
                    weighs_to_device(block, torch.device(self.device))
                transformer_wrapper = transformer

                # NAG / NegPip (no block swap): swap in a forward wrapper (installs
                # attention processors; built with no offloader here). The same wrappers
                # compose with block swap in the branch above. Restored after the loop via
                # nag_wrapper.restore() / negpip_wrapper.restore().
                #   NAG + NegPip -> Flux2NegPipNAGWrapper (signed V folded into NAG's V)
                #   NAG only     -> Flux2NAGWrapper
                #   NegPip only  -> Flux2NegPipWrapper (signed text-V, no extra forward)
                if nag_active and negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipNAGWrapper
                    nag_wrapper = Flux2NegPipNAGWrapper(
                        transformer,
                        negpip_weights,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                    )
                    transformer_wrapper = nag_wrapper
                    print("[FLUX.2] NAG + NegPip enabled")
                elif nag_active:
                    from core.inference.nag_flux2 import Flux2NAGWrapper
                    nag_wrapper = Flux2NAGWrapper(
                        transformer,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                    )
                    transformer_wrapper = nag_wrapper
                    print(f"[FLUX.2] NAG enabled: scale={params.get('nag_scale', 5.0)}, "
                          f"tau={params.get('nag_tau', 2.5)}, alpha={params.get('nag_alpha', 0.25)}")
                elif negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipWrapper
                    negpip_wrapper = Flux2NegPipWrapper(transformer, negpip_weights)
                    transformer_wrapper = negpip_wrapper

            # First Block Cache (FBCache): dynamic per-step image-residual reuse. Mutually
            # exclusive with Spectrum and Block Swap (see _flux2_build_fbcache), and also with
            # style transfer (its capture-forward + inject_kv steps would run through the
            # FBCache wrappers at the same step_idx, storing the REF pass's residual and
            # corrupting the COND pass -- see core.inference.style_flux2). When active, route
            # through the unified Flux2BlockSwapWrapper (offloader=None) so its custom
            # forward intercepts the dual+single block loops (the raw diffusers forward /
            # fast path does not). Reuse the NAG/NegPip wrapper if one was installed above.
            if style_requested:
                print("[FLUX.2] FBCache disabled: style transfer is active (capture-forward cache pollution)")
                try:
                    from api.generation_status import add_warning
                    add_warning(
                        "FLUX.2 FBCache disabled: style transfer is active",
                        code="style_disables_fbcache",
                    )
                except Exception:
                    pass
                fbcache = None
            else:
                fbcache = self._flux2_build_fbcache(
                    params, enable_block_swap and blocks_to_swap > 0
                )
            if fbcache is not None:
                from core.models.flux2_block_swap_wrapper import Flux2BlockSwapWrapper
                _unified = getattr(transformer_wrapper, "_unified", None)
                if isinstance(transformer_wrapper, Flux2BlockSwapWrapper):
                    fbcache_target = transformer_wrapper
                elif isinstance(_unified, Flux2BlockSwapWrapper):
                    # NAG/NegPip wrapper delegates forward to its internal _unified
                    # Flux2BlockSwapWrapper (whose forward has the FBCache branch); attach
                    # there so the NAG/NegPip wrapper is preserved (do NOT replace it).
                    fbcache_target = _unified
                else:
                    fbcache_target = Flux2BlockSwapWrapper(transformer, block_offloader=None)
                    transformer_wrapper = fbcache_target
                fbcache_target._fbcache = fbcache
            else:
                fbcache_target = None
            negative_attention = self._flux2_negative_attention(
                params, transformer, conditioning, fbcache_target, fbcache)

            scheduler.set_begin_index(t_start)

            # Determine input dtype for transformer (FP8 quantized uses BF16 input)
            transformer_has_fp8 = False
            for module in transformer.modules():
                if hasattr(module, 'weight') and module.weight is not None:
                    if module.weight.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
                        transformer_has_fp8 = True
                        break

            if transformer_has_fp8:
                transformer_input_dtype = torch.bfloat16
            else:
                transformer_input_dtype = transformer.dtype

            print(f"[FLUX.2] Transformer FP8 detection: {transformer_has_fp8}, input dtype = {transformer_input_dtype}")

            # Training-free reference-style transfer setup (no-op / None when no
            # style reference / style reference list is attached -- byte-identical
            # default path below). Gated on style_requested, which the NAG/NegPip
            # precedence check above may already have forced to False (see Stage 1.5).
            # ``style_refs`` is populated (and style_cfg/style_ref_x0/style_eps_ref
            # left None) ONLY when ``params["style_transfers"]`` carries 2+
            # references -- a single reference (via either key) always resolves
            # through the style_cfg/style_ref_x0/style_eps_ref triple, so that
            # code path (both here and in the per-step branch below) is untouched.
            style_refs = None
            style_combine_mode = "stack"
            if style_requested:
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = self._flux2_style_configs(
                    params, transformer, height, width, self.device
                )
            else:
                style_cfg, style_ref_x0, style_eps_ref = None, None, None
            style_processors: List[Any] = []
            style_saved_processors: List[Any] = []
            if style_cfg is not None or style_refs is not None:
                from core.attention import AttentionMode, normalize_backend
                from core.inference.style_flux2 import install_flux2_style_processors
                style_canonical_backend = normalize_backend(params.get("attention_type", settings.attention_type))
                style_processors, style_saved_processors = install_flux2_style_processors(
                    transformer, style_canonical_backend, AttentionMode.INFERENCE
                )
                print(f"[FLUX.2] Style transfer active: {len(style_processors)} attention modules stamped")
                # Stash for _flux2_cleanup's exception safety net (see Bug 1): if an
                # exception fires mid-denoise, the happy-path restore below (in the try
                # body) is skipped, and this attr tells cleanup to restore instead. On the
                # happy path this is cleared back to None right after the in-try restore.
                self._flux2_active_style_saved = style_saved_processors
                # CFG-decoupled style guidance (style_guidance_scale) needs a real
                # uncond/cond CFG split to decouple lambda from (see
                # _flux2_style_step); a distilled model (do_classifier_free_guidance
                # False) has no uncond pass at all, so the knob is a silent no-op
                # there. Single-ref only (style_cfg is None on the multi-ref path).
                if (
                    style_cfg is not None
                    and style_cfg.style_guidance_scale is not None
                    and style_cfg.style_guidance_scale > 0
                    and not do_classifier_free_guidance
                ):
                    print("[FLUX.2] style_guidance_scale has no effect: model is distilled "
                          "(no classifier-free guidance split to decouple from)")
                    try:
                        from api.generation_status import add_warning
                        add_warning(
                            "FLUX.2 style_guidance_scale ignored: distilled model has no CFG split",
                            code="style_guidance_scale_needs_cfg",
                        )
                    except Exception:
                        pass

            # Spectrum output-mode acceleration (forecast per-step model output). Also
            # yields to style transfer: Spectrum records the final noise_pred and skips
            # transformer+CFG on forecast steps, which would starve the style-active steps
            # of the REF/COND/UNCOND forwards _flux2_style_step depends on.
            spectrum = None
            if params.get("spectrum_enable", False):
                if style_requested:
                    print("[FLUX.2] Spectrum disabled: style transfer is active")
                    try:
                        from api.generation_status import add_warning
                        add_warning(
                            "FLUX.2 Spectrum disabled: style transfer is active",
                            code="style_disables_spectrum",
                        )
                    except Exception:
                        pass
                else:
                    from core.inference.spectrum_forecaster import build_output_forecaster
                    spectrum = build_output_forecaster(params, len(timesteps), label="FLUX.2")
            total_steps = len(timesteps)
            for i, t in enumerate(timesteps):
                t_scalar = timestep_scalars[i]
                if self.cancel_requested:
                    print("[FLUX.2] Generation cancelled")
                    self.cancel_requested = False
                    if block_offloader is not None:
                        block_offloader.cleanup()
                    raise GenerationCancelled("Generation cancelled by user")

                if cursor.advance(i, spectrum, fbcache):
                    embeds, weights, routed = move_conditioning(cursor.current, self.device)
                    (prompt_embeds, text_ids, negative_prompt_embeds, negative_text_ids,
                     nag_negative_prompt_embeds, nag_negative_text_ids) = embeds
                    if negpip_active:
                        (negpip_wrapper or nag_wrapper).set_token_weights(weights)
                    if negative_attention is not None:
                        negative_attention.set_segment(routed)

                current_guidance_scale = guidance_scale
                if do_classifier_free_guidance:
                    from core.inference.custom_sampling import calculate_dynamic_cfg
                    current_guidance_scale = calculate_dynamic_cfg(
                        sigma=1.0 - i / max(total_steps - 1, 1),
                        sigma_max=1.0,
                        cfg_base=float(guidance_scale),
                        cfg_schedule_type=str(params.get("cfg_schedule_type", "constant")),
                        cfg_schedule_min=float(params.get("cfg_schedule_min", 1.0) or 1.0),
                        cfg_schedule_max=params.get("cfg_schedule_max"),
                        cfg_schedule_power=float(params.get("cfg_schedule_power", 2.0) or 2.0),
                        denoise_progress=i / max(total_steps - 1, 1),
                    )

                preview_pred_x0 = None  # set by the eval branch; None on Spectrum skip steps
                # Spectrum: forecast the model output on skip steps (skip transformer + CFG)
                spectrum_skip = spectrum is not None and not spectrum.is_anchor(i)
                if spectrum_skip:
                    noise_pred = spectrum.forecast(i)
                else:
                    timestep = t.expand(latents.shape[0]).to(latents.dtype)

                    # FBCache: hand the wrapper the current step index (warmup + per-step gate).
                    if fbcache_target is not None:
                        fbcache_target._fbcache_step = i

                    if style_refs is not None:
                        # Multi-reference (N>1): step-active if ANY ref's own
                        # StyleTransferConfig is step-active (mirrors the
                        # single-ref gate below, applied per-ref instead of
                        # globally -- see _flux2_style_step_multi).
                        style_active_step = any(
                            cfg_i.is_step_active(i, total_steps) for cfg_i, _, _ in style_refs
                        )
                    else:
                        style_active_step = style_cfg is not None and style_cfg.is_step_active(i, total_steps)
                    if style_active_step:
                        # Training-free reference-style transfer: bypasses the Image-Edit
                        # ref-token concat + batched-CFG fast path below (mutually exclusive
                        # with NAG/NegPip/FBCache -- see core.inference.style_flux2).
                        style_guidance_vec = None
                        if not do_classifier_free_guidance:
                            style_guidance_vec = torch.full(
                                (latents.shape[0],), guidance_scale,
                                device=latents.device, dtype=transformer_input_dtype,
                            )
                        if style_refs is not None:
                            noise_pred = self._flux2_style_step_multi(
                                transformer_wrapper, style_refs, style_combine_mode, style_processors,
                                i, total_steps, t, t_scalar / time_scale, latents, prompt_embeds, text_ids,
                                negative_prompt_embeds, negative_text_ids, latent_ids,
                                do_classifier_free_guidance, current_guidance_scale, style_guidance_vec,
                                transformer_input_dtype,
                                exposure_noise=exposure_noise,
                            )
                        else:
                            noise_pred = self._flux2_style_step(
                                transformer_wrapper, style_cfg, style_ref_x0, style_eps_ref, style_processors,
                                i, total_steps, t, t_scalar / time_scale, latents, prompt_embeds, text_ids,
                                negative_prompt_embeds, negative_text_ids, latent_ids,
                                do_classifier_free_guidance, current_guidance_scale, style_guidance_vec,
                                transformer_input_dtype,
                                exposure_noise=exposure_noise,
                            )
                    else:
                        latent_model_input = latents.to(transformer_input_dtype)
                        latent_image_ids = latent_ids

                        # Concatenate reference tokens/IDs if present (Image Edit)
                        if ref_tokens is not None:
                            # Temporarily move to GPU for concatenation
                            ref_tokens = ref_tokens.to(device=latent_model_input.device, dtype=transformer_input_dtype)
                            ref_ids = ref_ids.to(device=latent_image_ids.device)
                            latent_model_input = torch.cat([latent_model_input, ref_tokens], dim=1)
                            latent_image_ids = torch.cat([latent_image_ids, ref_ids], dim=1)

                        if negative_attention is not None:
                            # A routed row carries extra text tokens, so a CFG pair runs as two forwards.
                            noise_pred = negative_attention.predict(
                                self._flux2_call(transformer_wrapper, exposure_noise, transformer_has_fp8),
                                latent_model_input, timestep / time_scale, latent_image_ids,
                                prompt_embeds, text_ids,
                                (negative_prompt_embeds, negative_text_ids) if do_classifier_free_guidance else None,
                                current_guidance_scale, guidance_scale,
                            )[:, :latents.shape[1]]
                        # Batch CFG: Concatenate unconditional and conditional for single forward pass
                        elif do_classifier_free_guidance:
                            # Double the batch: [uncond, cond]
                            latent_model_input_doubled = torch.cat([latent_model_input, latent_model_input], dim=0)
                            timestep_doubled = torch.cat([timestep, timestep], dim=0)
                            prompt_embeds_combined = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
                            text_ids_combined = torch.cat([negative_text_ids, text_ids], dim=0)
                            if nag_wrapper is not None:
                                # CFG+NAG: text batch [cfg_neg, cfg_pos, nag_neg]; image stays 2x
                                prompt_embeds_combined = torch.cat([prompt_embeds_combined, nag_negative_prompt_embeds], dim=0)
                                text_ids_combined = torch.cat([text_ids_combined, nag_negative_text_ids], dim=0)
                            latent_image_ids_doubled = torch.cat([latent_image_ids, latent_image_ids], dim=0)

                            # Single forward pass for both unconditional and conditional
                            # For FP8 quantized models, use autocast for mixed precision
                            with torch.no_grad():
                                if transformer_has_fp8:
                                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                        noise_pred_combined = _aligned_forward(transformer_wrapper, exposure_noise,
                                            hidden_states=latent_model_input_doubled,
                                            timestep=timestep_doubled / time_scale,
                                            guidance=None,
                                            encoder_hidden_states=prompt_embeds_combined,
                                            txt_ids=text_ids_combined,
                                            img_ids=latent_image_ids_doubled,
                                            return_dict=False,
                                        )[0]
                                else:
                                    noise_pred_combined = _aligned_forward(transformer_wrapper, exposure_noise,
                                        hidden_states=latent_model_input_doubled,
                                        timestep=timestep_doubled / time_scale,
                                        guidance=None,
                                        encoder_hidden_states=prompt_embeds_combined,
                                        txt_ids=text_ids_combined,
                                        img_ids=latent_image_ids_doubled,
                                        return_dict=False,
                                    )[0]

                            # Extract generation part only (remove reference tokens)
                            if ref_tokens is not None:
                                seq_len = latents.shape[1]
                                noise_pred_combined = noise_pred_combined[:, :seq_len, :]

                            # Split and apply CFG formula
                            noise_pred_uncond, noise_pred_cond = noise_pred_combined.chunk(2, dim=0)
                            noise_pred = noise_pred_uncond + current_guidance_scale * (noise_pred_cond - noise_pred_uncond)
                        else:
                            # Distilled model: Use guidance vector (not CFG)
                            guidance_vec = torch.full(
                                (latent_model_input.shape[0],),
                                guidance_scale,
                                device=latent_model_input.device,
                                dtype=latent_model_input.dtype
                            )
                            # NAG (distilled): text batch [pos, nag_neg]; image stays 1x
                            _nag_enc = prompt_embeds
                            _nag_tids = text_ids
                            if nag_wrapper is not None:
                                _nag_enc = torch.cat([prompt_embeds, nag_negative_prompt_embeds], dim=0)
                                _nag_tids = torch.cat([text_ids, nag_negative_text_ids], dim=0)
                            # For FP8 quantized models, use autocast for mixed precision
                            with torch.no_grad():
                                if transformer_has_fp8:
                                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                        noise_pred = _aligned_forward(transformer_wrapper, exposure_noise,
                                            hidden_states=latent_model_input,
                                            timestep=timestep / time_scale,
                                            guidance=guidance_vec,
                                            encoder_hidden_states=_nag_enc,
                                            txt_ids=_nag_tids,
                                            img_ids=latent_image_ids,
                                            return_dict=False,
                                        )[0]
                                else:
                                    noise_pred = _aligned_forward(transformer_wrapper, exposure_noise,
                                        hidden_states=latent_model_input,
                                        timestep=timestep / time_scale,
                                        guidance=guidance_vec,
                                        encoder_hidden_states=_nag_enc,
                                        txt_ids=_nag_tids,
                                        img_ids=latent_image_ids,
                                        return_dict=False,
                                    )[0]

                            # Extract generation part only (remove reference tokens)
                            if ref_tokens is not None:
                                seq_len = latents.shape[1]
                                noise_pred = noise_pred[:, :seq_len, :]

                    # Step
                    if spectrum is not None:
                        spectrum.record(i, noise_pred)
                latents_dtype = latents.dtype
                latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)

                # Progress callback (step is 0-indexed, generation_utils will add +1 for display)
                if progress_callback:
                    try:
                        progress_callback(i, len(timesteps), latents)
                    except Exception:
                        pass

            # FBCache cleanup: detach the cache + step so it never leaks into a later forward.
            if fbcache_target is not None:
                print(f"[FBCache] FLUX.2 summary: {fbcache.n_hits} hit(s), {fbcache.n_miss} miss(es)")
                fbcache_target._fbcache = None
                fbcache_target._fbcache_step = 0

            # Cleanup block offloader and offload transformer to CPU (img2img)
            if block_offloader is not None:
                block_offloader.cleanup()
                self._flux2_active_block_offloader = None
            if nag_wrapper is not None:
                nag_wrapper.restore()
                nag_wrapper = None
            if negpip_wrapper is not None:
                negpip_wrapper.restore()
                negpip_wrapper = None
            if negative_attention is not None:
                negative_attention.restore()
                self._flux2_active_negative_attention = None
            if style_saved_processors:
                from core.inference.style_flux2 import restore_flux2_style_processors
                restore_flux2_style_processors(style_saved_processors)
                # Happy path: already restored above, so clear the exception-safety-net
                # attr (set at install time) to make _flux2_cleanup's finally-block
                # restore a no-op (see Bug 1 fix in _flux2_cleanup).
                self._flux2_active_style_saved = None
            # Offload transformer to CPU (unless kept hot -- only possible when
            # block swap was NOT active this generation; also transformer's
            # keep-hot exit point, it is not touched again in this generation).
            if not _kh_keep_transformer:
                transformer.to("cpu")
                torch.cuda.empty_cache()

            if ref_tokens is not None:
                del ref_tokens, ref_ids
                torch.cuda.empty_cache()

            generation_timer.add("denoise", _time.perf_counter() - _t_denoise)
            print("[FLUX.2] Stage 5: VAE decoding...")
            _t_decode = _time.perf_counter()
            if not is_resident(self, "vae", _kh_model_key):
                vae = vae.to(self.device)

            latents = self._flux2_unpack_latents_with_ids(latents, latent_ids)

            # Unpatchify, then denormalize
            latents = self._flux2_unpatchify_latents(latents)
            latents = _vae_denormalize(latents, vae)

            with torch.no_grad():
                self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))
                image = vae.decode(latents, return_dict=False)[0]

            image = (image / 2 + 0.5).clamp(0, 1)
            _cf = getattr(self, "_color_flatten_strength", 0)
            if _cf and _cf > 0:
                from core.inference.color_flatten import flatten_chroma
                image = flatten_chroma(image, _cf)
            image = image.cpu().permute(0, 2, 3, 1).float().numpy()
            image = (image[0] * 255).astype(np.uint8)
            pil_image = Image.fromarray(image)

            # Offload VAE to CPU (unless kept hot -- this is VAE's keep-hot exit
            # point for this generation)
            if not _kh_keep_vae:
                vae.to("cpu")
                torch.cuda.empty_cache()

            generation_timer.add("vae_decode", _time.perf_counter() - _t_decode)
            print("[FLUX.2] img2img generation completed")
            _kh_gen_succeeded = True
            return pil_image, seed, actual_ancestral_seed

        except Exception as e:
            print(f"[FLUX.2] img2img error: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"FLUX.2 img2img failed: {str(e)}")
        finally:
            from core.inference.fbcache import clear_model_fbcache
            clear_model_fbcache(fbcache_target)
            for wrapper in (negpip_wrapper, nag_wrapper):
                if wrapper is not None:
                    wrapper.restore()
            if not _kh_gen_succeeded:
                clear_resident(self)
            else:
                if _kh_keep_te:
                    mark_resident(self, "text_encoder", _kh_model_key)
                else:
                    discard_resident(self, "text_encoder")
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    discard_resident(self, "transformer")
                if _kh_keep_vae:
                    mark_resident(self, "vae", _kh_model_key)
                else:
                    discard_resident(self, "vae")
            self._flux2_cleanup(
                gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te,
                keep_transformer=_kh_keep_transformer,
                keep_vae=_kh_keep_vae,
            )

    def _generate_inpaint_flux2(
        self,
        params: Dict[str, Any],
        init_image: Image.Image,
        mask_image: Image.Image,
        progress_callback=None,
        step_callback=None
    ) -> tuple[Image.Image, int, int]:
        """Generate inpainted image using FLUX.2 Klein

        FLUX.2 inpainting works by blending masked regions during denoising.

        Args:
            params: Generation parameters
            init_image: Input PIL image
            mask_image: Mask PIL image (white = inpaint, black = keep)
            progress_callback: Callback for progress
            step_callback: Step callback (not used)

        Returns:
            tuple: (image, actual_seed, actual_ancestral_seed)
        """
        if not self.flux2_components:
            raise RuntimeError("FLUX.2 components not loaded. Please load a FLUX.2 model first.")

        print("[FLUX.2] Starting inpaint generation")
        self._flux2_negative_attention_preflight(params)

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 0) or 0) > 0

        def _kh_offload_flux2():
            comps = getattr(self, "flux2_components", None) or {}
            for _kh_key in ("text_encoder", "transformer", "vae"):
                _kh_comp = comps.get(_kh_key)
                if _kh_comp is not None:
                    try:
                        _kh_comp.to("cpu")
                    except Exception:
                        pass

        invalidate_if_model_changed(self, params, offload_fn=_kh_offload_flux2)
        from core.vram_optimization import (
            offload_cached_runtime_quantization,
            restore_runtime_quantization_sources,
        )
        restore_runtime_quantization_sources(self.flux2_components)
        if _kh_is_block_swapped:
            offload_cached_runtime_quantization(self.flux2_components, "transformer")
            discard_resident(self, "transformer")

        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.flux2_components.get("text_encoder")
            if not _kh_has_loras and not _kh_is_block_swapped:
                _kh_components["transformer"] = self.flux2_components.get("transformer")
            _kh_components["vae"] = self.flux2_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_has_loras and not _kh_is_block_swapped
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False
        nag_wrapper = negpip_wrapper = fbcache_target = None

        try:
            import numpy as np

            self._load_lora_flux2(params.get("loras", []))

            transformer = self.flux2_components["transformer"]
            self._flux2_rewiring_metadata(params, transformer,
                (init_image.height // 16) * 16, (init_image.width // 16) * 16)
            vae = self.flux2_components["vae"]
            text_encoder = self.flux2_components["text_encoder"]
            tokenizer = self.flux2_components["tokenizer"]
            scheduler = clone_flow_scheduler(self.flux2_components["scheduler"])
            time_scale = float(scheduler.config.num_train_timesteps)
            validate_noise_contract(transformer, scheduler=scheduler)
            config = self.flux2_components.get("config", {})

            # Honor the selected attention backend for this run. FLUX.2 drives diffusers'
            # own attention registry (dispatch_attention_fn) from our canonical backend
            # string: default processors via transformer.set_attention_backend, and the
            # NAG/NegPip processor classes via their _attention_backend choke point. This
            # was previously always native (attention_type was ignored). try/except inside
            # the helper falls back to native if the diffusers build rejects flash/sage.
            attention_type = params.get("attention_type", settings.attention_type)
            attention_impl = params.get("attention_impl", getattr(settings, "attention_impl", "conduit"))
            set_flux2_attention_backend(transformer, attention_type, attention_impl)

            seed = params.get("seed", -1)
            if seed == -1:
                seed = random.randint(0, 2**32 - 1)

            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

            # Ancestral seed
            ancestral_seed = params.get("ancestral_seed", -1)
            if ancestral_seed == -1:
                actual_ancestral_seed = random.randint(0, 2147483647)
            else:
                actual_ancestral_seed = ancestral_seed

            # Parameters
            prompt = params.get("prompt", "")
            negative_prompt = params.get("negative_prompt", "")
            denoising_strength = params.get("denoising_strength", 1.0)
            num_inference_steps = params.get("steps", 50)
            guidance_scale = params.get("cfg_scale", 4.0)
            mask_blur = params.get("mask_blur", 4)
            max_sequence_length = 512

            width, height = init_image.size

            from core.models.flux2.residual_unet import generation_token_stride
            vae_scale_factor = generation_token_stride(vae)//2
            patch_size = 2
            multiple_of = vae_scale_factor * patch_size

            # Resize if needed
            width = (width // multiple_of) * multiple_of
            height = (height // multiple_of) * multiple_of
            if init_image.size != (width, height):
                init_image = init_image.resize((width, height), Image.Resampling.LANCZOS)
                mask_image = mask_image.resize((width, height), Image.Resampling.LANCZOS)

            print(f"[FLUX.2] inpaint: {width}x{height}, strength: {denoising_strength}")

            if mask_blur > 0:
                from PIL import ImageFilter
                mask_image = mask_image.filter(ImageFilter.GaussianBlur(radius=mask_blur))

            is_distilled = config.get("is_distilled", False)
            from core.inference.custom_sampling import cfg_schedule_peak
            cfg_peak = cfg_schedule_peak(
                guidance_scale,
                params.get("cfg_schedule_type", "constant"),
                params.get("cfg_schedule_min", 1.0),
                params.get("cfg_schedule_max"),
            )
            do_classifier_free_guidance = cfg_peak > 1.0 and not is_distilled

            # Import VRAM optimization functions
            from core.vram_optimization import (
                move_flux2_transformer_to_gpu
            )

            transformer_quantization = params.get("unet_quantization")
            text_encoder_quantization = self._flux2_te_quantization_with_lora(
                params.get("text_encoder_quantization"))

            print("[FLUX.2] Stage 1: Text encoding...")
            count = 1 + (num_inference_steps - 1) * scheduler.order
            count -= self._flux2_edit_start(count, denoising_strength)
            conditioning, _kh_keep_te, nag_active = self._flux2_encode_schedule(
                count, text_encoder, tokenizer, prompt, negative_prompt, max_sequence_length,
                do_classifier_free_guidance, params, _kh_model_key, _kh_keep_te, text_encoder_quantization,
            )
            embeds, negpip_weights, _ = move_conditioning(conditioning.values[0], self.device)
            (prompt_embeds, text_ids, negative_prompt_embeds, negative_text_ids,
             nag_negative_prompt_embeds, nag_negative_text_ids) = embeds
            negpip_active = any(weights is not None for _, weights, _ in conditioning.values)
            cursor = conditioning.cursor()


            # ============================================================
            # Stage 1.5: Encode Reference Images (Image Edit)
            # ============================================================
            # Style transfer and Image-Edit reference images are mutually exclusive
            # (see core.inference.style_flux2 module docstring) -- style takes
            # precedence and ref_images is dropped for this generation when both
            # are requested.
            style_requested = bool((params.get("style_transfer") or {}).get("image"))
            # Style transfer's attention hook only replaces Flux2AttnProcessor /
            # ConduitFlux2AttnProcessor instances (see style_flux2 module docstring). If
            # NAG or NegPip already swapped in their own processor/wrapper, style would
            # silently no-op (its hook never sees the batch) while the NAG/NegPip machinery
            # still ran -- so NAG/NegPip takes precedence and style is dropped explicitly.
            if style_requested and (nag_active or negpip_active):
                print("[FLUX.2] Style transfer requested: disabling (NAG/NegPip is active and "
                      "takes precedence) for this generation -- the two features are mutually exclusive.")
                try:
                    from api.generation_status import add_warning
                    add_warning(
                        "FLUX.2 style transfer disabled: NAG/NegPip is active",
                        code="style_disabled_by_nag_negpip",
                    )
                except Exception:
                    pass
                style_requested = False
            ref_images = params.get("ref_images", []) if not style_requested else []
            if style_requested and params.get("ref_images"):
                print("[FLUX.2] Style transfer requested: ignoring ref_images (Image-Edit) "
                      "for this generation -- the two features are mutually exclusive.")
            ref_tokens = None
            ref_ids = None

            if ref_images:
                print(f"[FLUX.2 Image Edit] Encoding {len(ref_images)} reference image(s)...")
                ref_tokens, ref_ids = self.encode_flux2_image_refs(
                    ref_images, device=self.device, keep_vae_resident=_kh_keep_vae)
                if ref_tokens is not None:
                    ref_tokens = ref_tokens.to(prompt_embeds.dtype)
                    ref_ids = ref_ids.to(self.device)
                    print(f"[FLUX.2 Image Edit] Reference tokens: {ref_tokens.shape}, IDs: {ref_ids.shape}")

            print("[FLUX.2] Stage 2: Encoding input image and mask...")
            if not is_resident(self, "vae", _kh_model_key):
                vae = vae.to(self.device)

            # Preprocess image
            image_tensor = torch.from_numpy(np.array(init_image)).float() / 255.0
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
            image_tensor = (image_tensor - 0.5) * 2
            image_tensor = image_tensor.to(self.device, dtype=vae.dtype)

            # Encode
            with torch.no_grad():
                latent_dist = vae.encode(image_tensor).latent_dist
                init_latents = latent_dist.mode()

            mask_tensor = torch.from_numpy(np.array(mask_image.convert("L"))).float() / 255.0
            mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

            # Resize mask to latent size
            latent_h = height // vae_scale_factor
            latent_w = width // vae_scale_factor
            mask_latent = torch.nn.functional.interpolate(
                mask_tensor, size=(latent_h, latent_w), mode='bilinear', align_corners=False
            )
            mask_latent = mask_latent.to(self.device, dtype=init_latents.dtype)

            # Normalise, then patchify. `init_latents` stays unnormalised because
            # only the position IDs (a shape) are derived from it.
            init_latents_normalized = self._flux2_patchify_latents(
                _vae_normalize(init_latents, vae))
            init_latents = self._flux2_patchify_latents(init_latents)

            if not _kh_keep_vae:
                vae.to("cpu")
                torch.cuda.empty_cache()

            print("[FLUX.2] Stage 3: Preparing latents...")

            # Patchify mask (same spatial transform as latents)
            # Mask for patchified latents needs special handling
            mask_patchified = torch.nn.functional.interpolate(
                mask_latent, size=(latent_h // 2, latent_w // 2), mode='bilinear', align_corners=False
            )

            latent_ids = self._flux2_prepare_latent_ids(init_latents).to(self.device)

            # Pack latents
            init_latents_packed = self._flux2_pack_latents(init_latents_normalized)

            # Pack mask (1, 1, H/2, W/2) -> (1, H*W/4, 1)
            mask_packed = mask_patchified.reshape(1, 1, -1).permute(0, 2, 1)

            image_seq_len = init_latents_packed.shape[1]
            prepare_schedule(scheduler, num_inference_steps, image_seq_len, self.device)
            timesteps = scheduler.timesteps

            t_start = self._flux2_edit_start(len(timesteps), denoising_strength)
            timesteps = timesteps[t_start:]
            timestep_scalars = snapshot_schedule_scalars(timesteps)

            t_value = timestep_scalars[0] / time_scale
            noise = torch.randn(init_latents_packed.shape, generator=generator, device=init_latents_packed.device, dtype=init_latents_packed.dtype)
            latents = (1 - t_value) * init_latents_packed + t_value * noise
            exposure_noise = noise

            print(f"[FLUX.2] Inpainting from step {t_start} ({len(timesteps)} steps, t={t_value:.4f})")

            print("[FLUX.2] Stage 4: Denoising loop with mask blending...")
            _t_denoise = _time.perf_counter()

            # One-time in-place INT8 conversion (unet_quantization="int8"). MUST be
            # here: before the block offloader is built (it captures the Linear
            # modules this replaces) and before staging (move_flux2_transformer_to_gpu
            # is only reached in the no-block-swap branch below). No-op for every
            # other value and for an already-converted / already-quantized model.
            transformer = self._flux2_runtime_int8(
                params, transformer, progress_callback=progress_callback)

            # Block Swap setup
            enable_block_swap = params.get("enable_block_swap", False)
            blocks_to_swap = params.get("blocks_to_swap", 0) if enable_block_swap else 0
            use_pinned_memory = params.get("use_pinned_memory", False)
            block_swap_h2d_only = params.get("block_swap_h2d_only", False)
            block_swap_ring_size = int(params.get("block_swap_ring_size", 2))
            block_offloader = None

            if enable_block_swap and blocks_to_swap > 0:
                print(f"[FLUX.2] Block Swap enabled: {blocks_to_swap} blocks to swap")
                from core.memory_management import create_flux_block_offloader
                from core.models.flux2_block_swap_wrapper import Flux2BlockSwapWrapper

                block_offloader = create_flux_block_offloader(
                    transformer=transformer,
                    blocks_to_swap=blocks_to_swap,
                    device=torch.device(self.device),
                    target_dtype=torch.bfloat16,
                    use_pinned_memory=use_pinned_memory,
                    supports_backward=False,
                    h2d_only=block_swap_h2d_only,
                    ring_size=block_swap_ring_size,
                )
                block_offloader.prepare_block_devices_before_forward()
                # Adapters are already installed (stage 1): the sweep above put
                # a LyCORIS branch's bare parameters on the device for good.
                self._flux2_lora_session.warn_unoffloaded_branches("transformer")
                # Track the active offloader on self so the finally-block safety net
                # (_flux2_cleanup) can tear it down even if an exception is raised
                # before the normal-path cleanup below runs.
                self._flux2_active_block_offloader = block_offloader
                # NAG / NegPip now compose with Block Swap: install the matching attention
                # processors and build ONE unified wrapper holding both the offloader and
                # the single-stream processors.
                #   NAG + NegPip -> Flux2NegPipNAGWrapper (signed V folded into NAG's V)
                #   NAG only     -> Flux2NAGWrapper
                #   NegPip only  -> Flux2NegPipWrapper (signed text-V, no extra forward)
                #   plain        -> Flux2BlockSwapWrapper
                if nag_active and negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipNAGWrapper
                    nag_wrapper = Flux2NegPipNAGWrapper(
                        transformer,
                        negpip_weights,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                        block_offloader=block_offloader,
                    )
                    transformer_wrapper = nag_wrapper
                    print("[FLUX.2] NAG + NegPip + Block Swap enabled")
                elif nag_active:
                    from core.inference.nag_flux2 import Flux2NAGWrapper
                    nag_wrapper = Flux2NAGWrapper(
                        transformer,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                        block_offloader=block_offloader,
                    )
                    transformer_wrapper = nag_wrapper
                    print(f"[FLUX.2] NAG + Block Swap enabled: scale={params.get('nag_scale', 5.0)}, "
                          f"tau={params.get('nag_tau', 2.5)}, alpha={params.get('nag_alpha', 0.25)}")
                elif negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipWrapper
                    negpip_wrapper = Flux2NegPipWrapper(
                        transformer, negpip_weights, block_offloader=block_offloader
                    )
                    transformer_wrapper = negpip_wrapper
                    print("[FLUX.2] NegPip + Block Swap enabled")
                else:
                    transformer_wrapper = Flux2BlockSwapWrapper(transformer, block_offloader)
                    print("[FLUX.2] Using Block Swap wrapper for denoising")
            else:
                # No Block Swap - ensure ALL weights are on GPU
                from core.memory_management.block_offloading import weighs_to_device
                if transformer_quantization not in (None, "", "none") or not is_resident(self, "transformer", _kh_model_key):
                    transformer = move_flux2_transformer_to_gpu(
                        transformer, transformer_quantization,
                        cache_owner=self.flux2_components,
                        cache_identity=repr((_kh_model_key, attention_type, attention_impl)),
                    )
                for block in transformer.transformer_blocks:
                    weighs_to_device(block, torch.device(self.device))
                for block in transformer.single_transformer_blocks:
                    weighs_to_device(block, torch.device(self.device))
                transformer_wrapper = transformer

                # NAG / NegPip (no block swap): swap in a forward wrapper (installs
                # attention processors; built with no offloader here). The same wrappers
                # compose with block swap in the branch above. Restored after the loop via
                # nag_wrapper.restore() / negpip_wrapper.restore().
                #   NAG + NegPip -> Flux2NegPipNAGWrapper (signed V folded into NAG's V)
                #   NAG only     -> Flux2NAGWrapper
                #   NegPip only  -> Flux2NegPipWrapper (signed text-V, no extra forward)
                if nag_active and negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipNAGWrapper
                    nag_wrapper = Flux2NegPipNAGWrapper(
                        transformer,
                        negpip_weights,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                    )
                    transformer_wrapper = nag_wrapper
                    print("[FLUX.2] NAG + NegPip enabled")
                elif nag_active:
                    from core.inference.nag_flux2 import Flux2NAGWrapper
                    nag_wrapper = Flux2NAGWrapper(
                        transformer,
                        nag_scale=params.get("nag_scale", 5.0),
                        nag_tau=params.get("nag_tau", 2.5),
                        nag_alpha=params.get("nag_alpha", 0.25),
                    )
                    transformer_wrapper = nag_wrapper
                    print(f"[FLUX.2] NAG enabled: scale={params.get('nag_scale', 5.0)}, "
                          f"tau={params.get('nag_tau', 2.5)}, alpha={params.get('nag_alpha', 0.25)}")
                elif negpip_active:
                    from core.inference.negpip_flux2 import Flux2NegPipWrapper
                    negpip_wrapper = Flux2NegPipWrapper(transformer, negpip_weights)
                    transformer_wrapper = negpip_wrapper

            # First Block Cache (FBCache): dynamic per-step image-residual reuse. Mutually
            # exclusive with Spectrum and Block Swap (see _flux2_build_fbcache), and also with
            # style transfer (its capture-forward + inject_kv steps would run through the
            # FBCache wrappers at the same step_idx, storing the REF pass's residual and
            # corrupting the COND pass -- see core.inference.style_flux2). When active, route
            # through the unified Flux2BlockSwapWrapper (offloader=None) so its custom
            # forward intercepts the dual+single block loops (the raw diffusers forward /
            # fast path does not). Reuse the NAG/NegPip wrapper if one was installed above.
            if style_requested:
                print("[FLUX.2] FBCache disabled: style transfer is active (capture-forward cache pollution)")
                try:
                    from api.generation_status import add_warning
                    add_warning(
                        "FLUX.2 FBCache disabled: style transfer is active",
                        code="style_disables_fbcache",
                    )
                except Exception:
                    pass
                fbcache = None
            else:
                fbcache = self._flux2_build_fbcache(
                    params, enable_block_swap and blocks_to_swap > 0
                )
            if fbcache is not None:
                from core.models.flux2_block_swap_wrapper import Flux2BlockSwapWrapper
                _unified = getattr(transformer_wrapper, "_unified", None)
                if isinstance(transformer_wrapper, Flux2BlockSwapWrapper):
                    fbcache_target = transformer_wrapper
                elif isinstance(_unified, Flux2BlockSwapWrapper):
                    # NAG/NegPip wrapper delegates forward to its internal _unified
                    # Flux2BlockSwapWrapper (whose forward has the FBCache branch); attach
                    # there so the NAG/NegPip wrapper is preserved (do NOT replace it).
                    fbcache_target = _unified
                else:
                    fbcache_target = Flux2BlockSwapWrapper(transformer, block_offloader=None)
                    transformer_wrapper = fbcache_target
                fbcache_target._fbcache = fbcache
            else:
                fbcache_target = None
            negative_attention = self._flux2_negative_attention(
                params, transformer, conditioning, fbcache_target, fbcache)

            scheduler.set_begin_index(t_start)

            # Determine input dtype for transformer (FP8 quantized uses BF16 input)
            transformer_has_fp8 = False
            for module in transformer.modules():
                if hasattr(module, 'weight') and module.weight is not None:
                    if module.weight.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
                        transformer_has_fp8 = True
                        break

            if transformer_has_fp8:
                transformer_input_dtype = torch.bfloat16
            else:
                transformer_input_dtype = transformer.dtype

            print(f"[FLUX.2] Transformer FP8 detection: {transformer_has_fp8}, input dtype = {transformer_input_dtype}")

            # Training-free reference-style transfer setup (no-op / None when no
            # style reference / style reference list is attached -- byte-identical
            # default path below). Gated on style_requested, which the NAG/NegPip
            # precedence check above may already have forced to False (see Stage 1.5).
            # ``style_refs`` is populated (and style_cfg/style_ref_x0/style_eps_ref
            # left None) ONLY when ``params["style_transfers"]`` carries 2+
            # references -- a single reference (via either key) always resolves
            # through the style_cfg/style_ref_x0/style_eps_ref triple, so that
            # code path (both here and in the per-step branch below) is untouched.
            style_refs = None
            style_combine_mode = "stack"
            if style_requested:
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = self._flux2_style_configs(
                    params, transformer, height, width, self.device
                )
            else:
                style_cfg, style_ref_x0, style_eps_ref = None, None, None
            style_processors: List[Any] = []
            style_saved_processors: List[Any] = []
            if style_cfg is not None or style_refs is not None:
                from core.attention import AttentionMode, normalize_backend
                from core.inference.style_flux2 import install_flux2_style_processors
                style_canonical_backend = normalize_backend(params.get("attention_type", settings.attention_type))
                style_processors, style_saved_processors = install_flux2_style_processors(
                    transformer, style_canonical_backend, AttentionMode.INFERENCE
                )
                print(f"[FLUX.2] Style transfer active: {len(style_processors)} attention modules stamped")
                # Stash for _flux2_cleanup's exception safety net (see Bug 1): if an
                # exception fires mid-denoise, the happy-path restore below (in the try
                # body) is skipped, and this attr tells cleanup to restore instead. On the
                # happy path this is cleared back to None right after the in-try restore.
                self._flux2_active_style_saved = style_saved_processors
                # CFG-decoupled style guidance (style_guidance_scale) needs a real
                # uncond/cond CFG split to decouple lambda from (see
                # _flux2_style_step); a distilled model (do_classifier_free_guidance
                # False) has no uncond pass at all, so the knob is a silent no-op
                # there. Single-ref only (style_cfg is None on the multi-ref path).
                if (
                    style_cfg is not None
                    and style_cfg.style_guidance_scale is not None
                    and style_cfg.style_guidance_scale > 0
                    and not do_classifier_free_guidance
                ):
                    print("[FLUX.2] style_guidance_scale has no effect: model is distilled "
                          "(no classifier-free guidance split to decouple from)")
                    try:
                        from api.generation_status import add_warning
                        add_warning(
                            "FLUX.2 style_guidance_scale ignored: distilled model has no CFG split",
                            code="style_guidance_scale_needs_cfg",
                        )
                    except Exception:
                        pass

            # Spectrum output-mode acceleration (forecast per-step model output). Also
            # yields to style transfer: Spectrum records the final noise_pred and skips
            # transformer+CFG on forecast steps, which would starve the style-active steps
            # of the REF/COND/UNCOND forwards _flux2_style_step depends on.
            spectrum = None
            if params.get("spectrum_enable", False):
                if style_requested:
                    print("[FLUX.2] Spectrum disabled: style transfer is active")
                    try:
                        from api.generation_status import add_warning
                        add_warning(
                            "FLUX.2 Spectrum disabled: style transfer is active",
                            code="style_disables_spectrum",
                        )
                    except Exception:
                        pass
                else:
                    from core.inference.spectrum_forecaster import build_output_forecaster
                    spectrum = build_output_forecaster(params, len(timesteps), label="FLUX.2")
            total_steps = len(timesteps)
            for i, t in enumerate(timesteps):
                t_scalar = timestep_scalars[i]
                if self.cancel_requested:
                    print("[FLUX.2] Generation cancelled")
                    self.cancel_requested = False
                    if block_offloader is not None:
                        block_offloader.cleanup()
                    raise GenerationCancelled("Generation cancelled by user")

                if cursor.advance(i, spectrum, fbcache):
                    embeds, weights, routed = move_conditioning(cursor.current, self.device)
                    (prompt_embeds, text_ids, negative_prompt_embeds, negative_text_ids,
                     nag_negative_prompt_embeds, nag_negative_text_ids) = embeds
                    if negpip_active:
                        (negpip_wrapper or nag_wrapper).set_token_weights(weights)
                    if negative_attention is not None:
                        negative_attention.set_segment(routed)

                current_guidance_scale = guidance_scale
                if do_classifier_free_guidance:
                    from core.inference.custom_sampling import calculate_dynamic_cfg
                    current_guidance_scale = calculate_dynamic_cfg(
                        sigma=1.0 - i / max(total_steps - 1, 1),
                        sigma_max=1.0,
                        cfg_base=float(guidance_scale),
                        cfg_schedule_type=str(params.get("cfg_schedule_type", "constant")),
                        cfg_schedule_min=float(params.get("cfg_schedule_min", 1.0) or 1.0),
                        cfg_schedule_max=params.get("cfg_schedule_max"),
                        cfg_schedule_power=float(params.get("cfg_schedule_power", 2.0) or 2.0),
                        denoise_progress=i / max(total_steps - 1, 1),
                    )

                preview_pred_x0 = None  # set by the eval branch; None on Spectrum skip steps
                # Spectrum: forecast the model output on skip steps (skip transformer + CFG)
                spectrum_skip = spectrum is not None and not spectrum.is_anchor(i)
                if spectrum_skip:
                    noise_pred = spectrum.forecast(i)
                else:
                    timestep = t.expand(latents.shape[0]).to(latents.dtype)

                    # FBCache: hand the wrapper the current step index (warmup + per-step gate).
                    if fbcache_target is not None:
                        fbcache_target._fbcache_step = i

                    if style_refs is not None:
                        # Multi-reference (N>1): step-active if ANY ref's own
                        # StyleTransferConfig is step-active (mirrors the
                        # single-ref gate below, applied per-ref instead of
                        # globally -- see _flux2_style_step_multi).
                        style_active_step = any(
                            cfg_i.is_step_active(i, total_steps) for cfg_i, _, _ in style_refs
                        )
                    else:
                        style_active_step = style_cfg is not None and style_cfg.is_step_active(i, total_steps)
                    if style_active_step:
                        # Training-free reference-style transfer: bypasses the Image-Edit
                        # ref-token concat + batched-CFG fast path below (mutually exclusive
                        # with NAG/NegPip/FBCache -- see core.inference.style_flux2).
                        style_guidance_vec = None
                        if not do_classifier_free_guidance:
                            style_guidance_vec = torch.full(
                                (latents.shape[0],), guidance_scale,
                                device=latents.device, dtype=transformer_input_dtype,
                            )
                        if style_refs is not None:
                            noise_pred = self._flux2_style_step_multi(
                                transformer_wrapper, style_refs, style_combine_mode, style_processors,
                                i, total_steps, t, t_scalar / time_scale, latents, prompt_embeds, text_ids,
                                negative_prompt_embeds, negative_text_ids, latent_ids,
                                do_classifier_free_guidance, current_guidance_scale, style_guidance_vec,
                                transformer_input_dtype,
                                exposure_noise=exposure_noise,
                            )
                        else:
                            noise_pred = self._flux2_style_step(
                                transformer_wrapper, style_cfg, style_ref_x0, style_eps_ref, style_processors,
                                i, total_steps, t, t_scalar / time_scale, latents, prompt_embeds, text_ids,
                                negative_prompt_embeds, negative_text_ids, latent_ids,
                                do_classifier_free_guidance, current_guidance_scale, style_guidance_vec,
                                transformer_input_dtype,
                                exposure_noise=exposure_noise,
                            )
                    else:
                        latent_model_input = latents.to(transformer_input_dtype)
                        latent_image_ids = latent_ids

                        # Concatenate reference tokens/IDs if present (Image Edit)
                        if ref_tokens is not None:
                            # Temporarily move to GPU for concatenation
                            ref_tokens = ref_tokens.to(device=latent_model_input.device, dtype=transformer_input_dtype)
                            ref_ids = ref_ids.to(device=latent_image_ids.device)
                            latent_model_input = torch.cat([latent_model_input, ref_tokens], dim=1)
                            latent_image_ids = torch.cat([latent_image_ids, ref_ids], dim=1)

                        if negative_attention is not None:
                            # A routed row carries extra text tokens, so a CFG pair runs as two forwards.
                            noise_pred = negative_attention.predict(
                                self._flux2_call(transformer_wrapper, exposure_noise, transformer_has_fp8),
                                latent_model_input, timestep / time_scale, latent_image_ids,
                                prompt_embeds, text_ids,
                                (negative_prompt_embeds, negative_text_ids) if do_classifier_free_guidance else None,
                                current_guidance_scale, guidance_scale,
                            )[:, :latents.shape[1]]
                        # Batch CFG: Concatenate unconditional and conditional for single forward pass
                        elif do_classifier_free_guidance:
                            # Double the batch: [uncond, cond]
                            latent_model_input_doubled = torch.cat([latent_model_input, latent_model_input], dim=0)
                            timestep_doubled = torch.cat([timestep, timestep], dim=0)
                            prompt_embeds_combined = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
                            text_ids_combined = torch.cat([negative_text_ids, text_ids], dim=0)
                            if nag_wrapper is not None:
                                # CFG+NAG: text batch [cfg_neg, cfg_pos, nag_neg]; image stays 2x
                                prompt_embeds_combined = torch.cat([prompt_embeds_combined, nag_negative_prompt_embeds], dim=0)
                                text_ids_combined = torch.cat([text_ids_combined, nag_negative_text_ids], dim=0)
                            latent_image_ids_doubled = torch.cat([latent_image_ids, latent_image_ids], dim=0)

                            # Single forward pass for both unconditional and conditional
                            # For FP8 quantized models, use autocast for mixed precision
                            with torch.no_grad():
                                if transformer_has_fp8:
                                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                        noise_pred_combined = _aligned_forward(transformer_wrapper, exposure_noise,
                                            hidden_states=latent_model_input_doubled,
                                            timestep=timestep_doubled / time_scale,
                                            guidance=None,
                                            encoder_hidden_states=prompt_embeds_combined,
                                            txt_ids=text_ids_combined,
                                            img_ids=latent_image_ids_doubled,
                                            return_dict=False,
                                        )[0]
                                else:
                                    noise_pred_combined = _aligned_forward(transformer_wrapper, exposure_noise,
                                        hidden_states=latent_model_input_doubled,
                                        timestep=timestep_doubled / time_scale,
                                        guidance=None,
                                        encoder_hidden_states=prompt_embeds_combined,
                                        txt_ids=text_ids_combined,
                                        img_ids=latent_image_ids_doubled,
                                        return_dict=False,
                                    )[0]

                            # Extract generation part only (remove reference tokens)
                            if ref_tokens is not None:
                                seq_len = latents.shape[1]
                                noise_pred_combined = noise_pred_combined[:, :seq_len, :]

                            # Split and apply CFG formula
                            noise_pred_uncond, noise_pred_cond = noise_pred_combined.chunk(2, dim=0)
                            noise_pred = noise_pred_uncond + current_guidance_scale * (noise_pred_cond - noise_pred_uncond)
                        else:
                            # Distilled model: Use guidance vector (not CFG)
                            guidance_vec = torch.full(
                                (latent_model_input.shape[0],),
                                guidance_scale,
                                device=latent_model_input.device,
                                dtype=latent_model_input.dtype
                            )
                            # NAG (distilled): text batch [pos, nag_neg]; image stays 1x
                            _nag_enc = prompt_embeds
                            _nag_tids = text_ids
                            if nag_wrapper is not None:
                                _nag_enc = torch.cat([prompt_embeds, nag_negative_prompt_embeds], dim=0)
                                _nag_tids = torch.cat([text_ids, nag_negative_text_ids], dim=0)
                            # For FP8 quantized models, use autocast for mixed precision
                            with torch.no_grad():
                                if transformer_has_fp8:
                                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                        noise_pred = _aligned_forward(transformer_wrapper, exposure_noise,
                                            hidden_states=latent_model_input,
                                            timestep=timestep / time_scale,
                                            guidance=guidance_vec,
                                            encoder_hidden_states=_nag_enc,
                                            txt_ids=_nag_tids,
                                            img_ids=latent_image_ids,
                                            return_dict=False,
                                        )[0]
                                else:
                                    noise_pred = _aligned_forward(transformer_wrapper, exposure_noise,
                                        hidden_states=latent_model_input,
                                        timestep=timestep / time_scale,
                                        guidance=guidance_vec,
                                        encoder_hidden_states=_nag_enc,
                                        txt_ids=_nag_tids,
                                        img_ids=latent_image_ids,
                                        return_dict=False,
                                    )[0]

                            # Extract generation part only (remove reference tokens)
                            if ref_tokens is not None:
                                seq_len = latents.shape[1]
                                noise_pred = noise_pred[:, :seq_len, :]

                    # Step
                    if spectrum is not None:
                        spectrum.record(i, noise_pred)
                latents_dtype = latents.dtype
                latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)

                # Blend with original in unmasked regions
                # Noise original latents to current timestep using Flow Matching interpolation
                if i < len(timesteps) - 1:
                    # Flow Matching: normalize timestep [0, 1000] -> [0.0, 1.0]
                    t_value = timestep_scalars[i + 1] / time_scale
                    # Linear interpolation: x_t = (1 - t) * x_0 + t * noise
                    init_latents_noised = (1 - t_value) * init_latents_packed + t_value * noise
                else:
                    init_latents_noised = init_latents_packed

                # Blend: mask=1 -> use new latents, mask=0 -> use original
                latents = mask_packed * latents + (1 - mask_packed) * init_latents_noised

                # Progress callback (step is 0-indexed, generation_utils will add +1 for display)
                if progress_callback:
                    try:
                        progress_callback(i, len(timesteps), latents)
                    except Exception:
                        pass

            # FBCache cleanup: detach the cache + step so it never leaks into a later forward.
            if fbcache_target is not None:
                print(f"[FBCache] FLUX.2 summary: {fbcache.n_hits} hit(s), {fbcache.n_miss} miss(es)")
                fbcache_target._fbcache = None
                fbcache_target._fbcache_step = 0

            # Cleanup block offloader and offload transformer to CPU (inpaint)
            if block_offloader is not None:
                block_offloader.cleanup()
                self._flux2_active_block_offloader = None
            if nag_wrapper is not None:
                nag_wrapper.restore()
                nag_wrapper = None
            if negpip_wrapper is not None:
                negpip_wrapper.restore()
                negpip_wrapper = None
            if negative_attention is not None:
                negative_attention.restore()
                self._flux2_active_negative_attention = None
            if style_saved_processors:
                from core.inference.style_flux2 import restore_flux2_style_processors
                restore_flux2_style_processors(style_saved_processors)
                # Happy path: already restored above, so clear the exception-safety-net
                # attr (set at install time) to make _flux2_cleanup's finally-block
                # restore a no-op (see Bug 1 fix in _flux2_cleanup).
                self._flux2_active_style_saved = None
            # Offload transformer to CPU (unless kept hot -- only possible when
            # block swap was NOT active this generation; also transformer's
            # keep-hot exit point, it is not touched again in this generation).
            if not _kh_keep_transformer:
                transformer.to("cpu")
                torch.cuda.empty_cache()

            if ref_tokens is not None:
                del ref_tokens, ref_ids
                torch.cuda.empty_cache()

            generation_timer.add("denoise", _time.perf_counter() - _t_denoise)
            print("[FLUX.2] Stage 5: VAE decoding...")
            _t_decode = _time.perf_counter()
            if not is_resident(self, "vae", _kh_model_key):
                vae = vae.to(self.device)

            latents = self._flux2_unpack_latents_with_ids(latents, latent_ids)

            # Unpatchify, then denormalize
            latents = self._flux2_unpatchify_latents(latents)
            latents = _vae_denormalize(latents, vae)

            with torch.no_grad():
                self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))
                image = vae.decode(latents, return_dict=False)[0]

            image = (image / 2 + 0.5).clamp(0, 1)
            _cf = getattr(self, "_color_flatten_strength", 0)
            if _cf and _cf > 0:
                from core.inference.color_flatten import flatten_chroma
                image = flatten_chroma(image, _cf)
            image = image.cpu().permute(0, 2, 3, 1).float().numpy()
            image = (image[0] * 255).astype(np.uint8)
            pil_image = Image.fromarray(image)

            # Offload VAE to CPU (unless kept hot -- this is VAE's keep-hot exit
            # point for this generation)
            if not _kh_keep_vae:
                vae.to("cpu")
                torch.cuda.empty_cache()

            generation_timer.add("vae_decode", _time.perf_counter() - _t_decode)
            print("[FLUX.2] inpaint generation completed")
            _kh_gen_succeeded = True
            return pil_image, seed, actual_ancestral_seed

        except Exception as e:
            print(f"[FLUX.2] inpaint error: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"FLUX.2 inpaint failed: {str(e)}")
        finally:
            from core.inference.fbcache import clear_model_fbcache
            clear_model_fbcache(fbcache_target)
            for wrapper in (negpip_wrapper, nag_wrapper):
                if wrapper is not None:
                    wrapper.restore()
            if not _kh_gen_succeeded:
                clear_resident(self)
            else:
                if _kh_keep_te:
                    mark_resident(self, "text_encoder", _kh_model_key)
                else:
                    discard_resident(self, "text_encoder")
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    discard_resident(self, "transformer")
                if _kh_keep_vae:
                    mark_resident(self, "vae", _kh_model_key)
                else:
                    discard_resident(self, "vae")
            self._flux2_cleanup(
                gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te,
                keep_transformer=_kh_keep_transformer,
                keep_vae=_kh_keep_vae,
            )
