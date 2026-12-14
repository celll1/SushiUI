
from core.inference.cancellation import GenerationCancelled
from typing import Dict, Any, Optional, List, Callable
from PIL import Image
import torch
import json
import os
import sys
import gc
import random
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
from core.prompts.prompt_schedule import build_prompt_schedule
from core.inference.schedulers import get_scheduler
from core.inference.custom_sampling import custom_sampling_loop, custom_img2img_sampling_loop, custom_inpaint_sampling_loop
from core.inference.callback_utils import callback_requests
from core.inference.schedule_utils import snapshot_schedule_scalars
from core.inference.flow_schedules import clone_flow_scheduler, edit_timesteps
from core.models.zimage_sampling import prepare_schedule
import time as _time
from core.inference.generation_timing import generation_timer
from core.models.components.vae_registry import normalize, denormalize


def _is_lora_target(module) -> bool:
    """True for a Linear this backend's LoRA loader may wrap.

    A thin delegation to the shared predicate, kept as a MODULE-LEVEL function
    for the same two reasons ``pipeline_backends/acestep._is_lora_target``
    is: first, Z-Image can now own ``Int8Linear``/``Fp8Linear`` layers (a
    weight-only quantized checkpoint, or the in-place conversion
    ``_zimage_runtime_int8`` performs on request), and those are ``nn.Module``s
    but NOT ``nn.Linear`` subclasses -- the inline ``isinstance(x, nn.Linear)``
    tests this replaced would have skipped every one of them silently, reporting
    a smaller "Applied LoRA to N modules" count that reads like a narrower LoRA;
    second, ``quantized_capability_parity_test`` locates an arch's predicate BY
    NAME in this module and exercises it on real
    ``Int8Linear``/``Fp8Linear``/``nn.Linear`` instances, which an inline test
    cannot be checked through.
    """
    from core.adapters import is_lora_wrappable_linear

    return is_lora_wrappable_linear(module)


def _zimage_lora_candidate(module) -> bool:
    """A wrappable Linear, OR the composite an earlier LoRA already installed.

    ``_is_lora_target`` deliberately excludes adapter wrappers; without this
    second case a second selected LoRA would skip every occupied target and
    report zero matches as if its keys were wrong.
    """
    from core.adapters import CompositeAdapterLayer

    return _is_lora_target(module) or isinstance(module, CompositeAdapterLayer)


def _zimage_lora_targets(transformer):
    """``(parent, slot, module_path)`` for every LoRA target under ``transformer``.

    ONE enumerator for both load and unload. Restore has to iterate what is
    actually installed, and a second traversal written out by hand is how a
    Phase 0 audit got "unloaded 28" out of 27 wrapped modules. ``slot`` is an
    attribute name except for ``to_out``, whose only address is the index 0.

    Callers materialise this before mutating: the walk reads ``named_modules``,
    and replacing slots underneath it is how a traversal starts descending into
    wrappers it just installed.
    """
    for attn_name, attn_module in transformer.named_modules():
        if "ZImageAttention" not in attn_module.__class__.__name__:
            continue
        for attr_name in ("to_q", "to_k", "to_v"):
            if hasattr(attn_module, attr_name):
                yield attn_module, attr_name, f"{attn_name}.{attr_name}"
        to_out = getattr(attn_module, "to_out", None)
        if isinstance(to_out, torch.nn.ModuleList) and len(to_out) > 0:
            yield to_out, 0, f"{attn_name}.to_out.0"


def _zimage_lora_key_stems(module_path: str) -> List[str]:
    """Checkpoint key stems that may carry the LoRA branch of one transformer
    submodule, in priority order.

    ``module_path`` is the dotted path inside ``ZImageTransformer2DModel``
    (e.g. ``layers.0.attention.to_q``), identical on both sides: the trainer
    walks the same unwrapped model this loader does.

    - ``lora_transformer_<flattened>`` is what ``ZImageLoRAAdapter`` writes; see
      its ``save_checkpoint`` for why that codec is repaired here, not there.
    - ``transformer.<dotted>`` is the spelling this loader accepted before;
      kept so files already on disk keep applying.
    """
    return [
        f"lora_transformer_{module_path.replace('.', '_')}",
        f"transformer.{module_path}",
    ]


#: The two stem spellings ``_zimage_lora_key_stems`` produces.
_ZIMAGE_LORA_PREFIXES = ("lora_transformer_", "transformer.")


def _zimage_declared_branches(tensors, _components) -> int:
    """Complete groups whatever their prefix -- the session default counted every
    ``.lora_down.weight`` key the same way -- plus HALF groups under Z-Image's
    OWN stems only, so a truncated file is still refused while a foreign file's
    half key cannot over-declare. See ``declared_groups``.
    """
    from core.adapters.groups import group_adapter_tensors
    from core.adapters.spec import ALGORITHM_UNKNOWN

    result = group_adapter_tensors(tensors)
    return len(result.groups) + sum(
        1 for stem, group in result.partial.items()
        if group.algorithm != ALGORITHM_UNKNOWN
        and stem.startswith(_ZIMAGE_LORA_PREFIXES))


def _zimage_lora_group(state_dict: Dict[str, Any], module_path: str):
    """The first candidate stem's COMPLETE factor group, or None.

    Probes the table per stem instead of grouping the file once because the call
    site has a per-target signature and Z-Image passes no ``prepare_file`` hook
    to hang a single grouping off; a whole-file grouping would be the cheaper
    shape if it had one.

    ``_SUFFIXES_LONGEST_FIRST`` order is irrelevant here and only here: this
    builds exact ``stem + suffix`` keys rather than stripping a suffix off a
    key, so no suffix can shadow a longer one.
    """
    from core.adapters import ADAPTER_SUFFIXES, TensorGroup

    for stem in _zimage_lora_key_stems(module_path):
        group = TensorGroup(stem)
        for suffix, name in ADAPTER_SUFFIXES.items():
            tensor = state_dict.get(f"{stem}{suffix}")
            if tensor is not None:
                group.tensors[name] = tensor
        if not group.missing():
            return group
    return None


def _zimage_lora_metadata_alpha(metadata: Optional[Dict[str, str]]) -> Optional[float]:
    """Alpha from safetensors metadata, for files carrying no per-key ``.alpha``.

    ``ZImageLoRAAdapter.save_checkpoint`` records rank/alpha in metadata only;
    without this an ``alpha != rank`` LoRA would apply at scale 1.0 instead of
    the scale it was trained at.
    """
    for key in ("lora_alpha", "ss_network_alpha"):
        raw = (metadata or {}).get(key)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return None


def _zimage_zero_target_message(file, counts) -> str:
    """The zero-target refusal text: it names Z-Image's own two key stems.

    The session owns the DECISION to refuse; the text is Z-Image's because the
    only actionable part of it is the key convention this loader expects.
    """
    stems = _zimage_lora_key_stems("layers.0.attention.to_q")
    return (
        f"LoRA '{file.name}': 0 of {file.declared_branches} down/up pairs applied to the "
        f"loaded Z-Image transformer ({counts.mismatched} skipped on shape mismatch) -- "
        f"unrecognized key format or a different model. Expected key stems like "
        f"'{stems[0]}' or '{stems[1]}'. "
        f"Sample keys in file: {list(file.tensors.keys())[:5]}"
    )


class ZImageMixin:
    """ZImageMixin: zimage backend methods extracted verbatim from pipeline.py."""

    def _zimage_runtime_int8(self, params: Dict[str, Any], progress_callback=None):
        """Apply the one-time in-place INT8 conversion, if this request asks for it.

        No-op for every ``unet_quantization`` value other than ``"int8"`` (the
        FP8 values keep going through ``move_zimage_transformer_to_gpu``), for an
        already-converted transformer, and for a checkpoint that already carries
        weight-only quantized Linears. See
        ``vram_optimization.apply_runtime_int8_quantization`` for the full
        contract. The conversion replaces child modules in place and never builds
        a second module -- a 6.15 G-parameter DiT would not tolerate the
        ``copy.deepcopy`` the legacy FP8 path uses.

        SCOPE. Only ``zimage_components["transformer"]`` is converted. The Qwen3
        text encoder and the VAE are separate component objects this walk cannot
        reach; ``text_encoder_quantization`` remains its own, unrelated parameter
        and this changes nothing about it.

        ORDERING, which is load-bearing rather than incidental. Called in each of
        the three generate paths at the point the quantization parameters are
        read, which is:

        * AFTER adapter selection in every generation path. Conversion refuses
          current LoRA wrappers, whose hidden Linears would change the selection.
        * BEFORE the block-swap branch and ``create_block_offloader_for_model``.
          The offloader captures references to each block's Linear modules and
          builds pinned CPU masters from their weights; converting afterwards
          would replace the modules it holds and strand it on the pre-conversion
          ones.
        * BEFORE staging. ``move_zimage_transformer_to_gpu`` is only reached in
          the NO-block-swap branch, so quantizing there would leave a
          block-swapped generation unquantized. Here it happens on whatever
          device the module currently sits on (the converter is device-aware).

        THE STALE OFFLOADER, passed as ``precheck`` so it can only fire when a
        conversion is really about to touch the first layer. Z-Image's offloader
        is attached as ``transformer._block_offloader`` and is NEVER cleared --
        ``_zimage_cleanup`` says so explicitly, and the transformer's own
        ``forward`` calls ``self._block_offloader.wait_for_block(...)`` whenever
        the attribute is present. So an offloader from an earlier block-swap
        generation is live state holding references to the PRE-conversion
        Linears, and leaving it attached across a conversion would have it stream
        bf16 weights into modules nothing reads while the blocks it manages never
        come back to GPU.
        Unlike FLUX.2 and Ideogram 4 this does not REFUSE, because refusing would
        be the LTX-2.3 false-advice defect verbatim: the offloader is stale by
        construction at this point (this hook runs before this generation's
        offloader is created, in all three paths), a block-swap request is about
        to overwrite it a few lines later anyway, and a non-block-swap request
        wants it gone. It is torn down instead, and ONLY on the request that
        really converts -- a request that converts nothing leaves every attribute
        exactly as it found it.
        """
        from core.vram_optimization import (
            _discard_runtime_quantization_cache,
            apply_runtime_int8_quantization,
        )

        components = getattr(self, "zimage_components", None)
        if not components:
            return None
        if str(params.get("unet_quantization") or "").lower() == "int8":
            _discard_runtime_quantization_cache(components, "transformer")
        transformer = components.get("transformer")
        if transformer is None:
            return None

        def _drop_stale_block_offloader():
            offloader = getattr(transformer, "_block_offloader", None)
            if offloader is None:
                return
            print("[Z-Image] INT8 conversion: tearing down the block offloader left by an "
                  "earlier generation before replacing the Linear modules it holds "
                  "references to")
            try:
                offloader.cleanup()
            except Exception as e:
                print(f"[Z-Image] block offloader cleanup failed ({e}); detaching anyway")
            try:
                delattr(transformer, "_block_offloader")
            except Exception:
                transformer._block_offloader = None

        model, converted = apply_runtime_int8_quantization(
            self, transformer, "zimage", params.get("unet_quantization"),
            label="Z-Image Transformer", progress_callback=progress_callback,
            precheck=_drop_stale_block_offloader)

        # The converter mutates in place and returns the SAME object, so the
        # component reference stays valid; re-assigned anyway so a future
        # converter that returned a new module could not silently strand it.
        components["transformer"] = model

        if converted or getattr(self, "_runtime_int8_partial", False):
            # ``converted`` is False for a PARTIAL conversion too (the
            # CUDA-OOM-at-layer-N path the converter designs for), and the
            # half-converted state is exactly the one that needs this cleanup
            # most -- hence the latch as well as the flag.
            #
            # ``AdapterSession`` caches each wrapped module's pre-LoRA Linear so
            # restore can put it back. Its entries after a conversion would be
            # PRE-conversion bf16 Linears, alive precisely because that dict
            # holds them, and restoring one over an Int8Linear would silently
            # un-quantize that layer. The session discards each entry as restore
            # lands it, so this normally finds nothing; it stays as the guard for
            # the half-restored state, where the map still owes entries.
            stale = getattr(self, "_zimage_lora_original_modules", None)
            if stale:
                print(f"[Z-Image] dropping {len(stale)} cached pre-conversion LoRA base "
                      f"module(s) after the INT8 conversion")
                stale.clear()
        return model

    # -- LoRA lifetime -------------------------------------------------------
    #
    # Owned by ``core.adapters.AdapterSession``: it resolves, parses and plans
    # every selected file against the live transformer BEFORE mutating a slot,
    # then installs the whole request or none of it, and holds the weakref-keyed
    # bookkeeping. What stays here is only what is Z-Image's -- target
    # enumeration, the key codec, and how one branch is built.

    def _zimage_resolve_lora_path(self, raw_path):
        """LoRAManager resolution, plus the console breadcrumb on a miss.

        The searched directories are console-only; the refusal that follows
        carries the basename alone, because it rides into the PNG text chunk.
        """
        from core.extensions.lora_manager import lora_manager

        resolved = lora_manager._resolve_lora_path(raw_path)
        if resolved is None:
            print(f"[Z-Image LoRA]   Searched in: {lora_manager.lora_dir}")
            print(f"[Z-Image LoRA]   Additional dirs: {lora_manager.additional_dirs}")
        return resolved

    @property
    def _zimage_lora_session(self):
        """The per-backend session, created on first use.

        The mixin has no ``__init__`` of its own, so this cannot be a constructor
        assignment.
        """
        session = getattr(self, "_zimage_lora_session_instance", None)
        if session is None:
            from core.adapters import AdapterSession

            session = AdapterSession(
                resolve_path=self._zimage_resolve_lora_path,
                warn=self._zimage_lora_warn,
                architecture="zimage",
                # Bound on the composed PipelineManager, not on this
                # mixin; `getattr` keeps a bare-mixin unit test
                # constructible (adapter_key_normalization_gate).
                base_latent=getattr(self, "base_latent_identity", None),
                label="Z-Image LoRA",
                count_declared_branches=_zimage_declared_branches,
                describe_zero_targets=_zimage_zero_target_message,
            )
            self._zimage_lora_session_instance = session
        return session

    def _zimage_lora_components(self):
        """The one component Z-Image LoRAs touch.

        Rebuilt from ``zimage_components`` on every call, so a model swap reaches
        the session's weakref reset instead of being remembered here.
        """
        from core.adapters import AdapterComponent

        components = getattr(self, "zimage_components", None) or {}
        return [AdapterComponent(
            name="transformer",
            module=components.get("transformer"),
            iter_targets=_zimage_lora_targets,
            is_candidate=_zimage_lora_candidate,
            build_branch=self._zimage_build_lora_branch,
        )]

    @property
    def _zimage_lora_original_modules(self):
        """Module path -> the pre-LoRA Linear of the transformer in hand.

        Deliberately read WITHOUT the reload check: ``_zimage_runtime_int8``
        inspects and clears this map, and the reload gate has to be able to
        observe a stale one rather than one that resets itself on being looked
        at. ``AdapterSession.bind`` performs the reset on the load and unload
        paths instead.
        """
        return self._zimage_lora_session.state("transformer").originals

    @property
    def _zimage_lora_wrapped_modules(self):
        return self._zimage_lora_session.state("transformer").wrapped

    def _load_lora_zimage(self, lora_configs: List[Dict]):
        """Load LoRAs for the Z-Image transformer.

        Each target Linear is covered ONCE by a ``CompositeAdapterLayer``
        (forward-time addition, never a weight merge) and each selected LoRA adds
        a NAMED BRANCH to it, so two LoRAs over the same module sum. Nothing is
        installed until every file has been resolved, parsed and validated.

        Raises:
            AdapterFileMissing (a FileNotFoundError) / AdapterLoadFailed /
            AdapterIncompatible (both RuntimeErrors), each carrying its warning
            ``code``. A requested-but-ineffective LoRA must not produce a
            successful generation.
        """
        components = self._zimage_lora_components()
        if components[0].module is None:
            self._zimage_lora_session.bind(components[0])
            if lora_configs:
                print("[Z-Image LoRA] WARNING: Z-Image components not loaded")
            return
        saved = getattr(self, "_zimage_topology_restore", None)
        if saved is not None and saved[0]() is not components[0].module:
            self._unload_lora_zimage()
        if lora_configs:
            print(f"[Z-Image LoRA] Loading {len(lora_configs)} LoRA(s)...")
        from copy import deepcopy
        import weakref
        from core.adapters import AdapterIncompatible
        from core.rewiring.adapters import resolve_adapter_topology
        from core.models.zimage_residual_unet import restore_topology, validate_topology_identity
        model = components[0].module
        base_topology = getattr(model, "_residual_unet_spec", None)
        files = self._zimage_lora_session.parse(lora_configs)
        try:
            required = resolve_adapter_topology(model, files, validate_topology_identity)
        except ValueError as exc:
            raise AdapterIncompatible(str(exc), code="lora_rewiring_incompatible") from exc
        applied = self._zimage_lora_session.load(files, components).applied
        restore_topology(model, required)
        if not hasattr(self, "_zimage_topology_restore"):
            self._zimage_topology_restore = (weakref.ref(model), deepcopy(base_topology))
        return applied

    @staticmethod
    def _zimage_lora_warn(message: str, code: str) -> None:
        """Record a user-visible generation warning (best effort).

        The session cannot do this itself: ``core.adapters`` may not import
        ``api`` (``adapter_layering_test``), so the backend passes this in as the
        warning callback.
        """
        try:
            from api.generation_status import add_warning
            add_warning(message, code=code)
        except Exception:
            pass

    def _zimage_build_lora_branch(self, request):
        """Build the branch for one target, or say why there is none.

        Returns ``None`` (this file carries nothing for the target),
        ``SHAPE_MISMATCH`` (skipped rather than assigned: ``.data = tensor``
        would replace the parameter wholesale and only fail later, inside the
        denoise loop), or the branch itself. Nothing is installed here.
        """
        from core.adapters import (SHAPE_MISMATCH, PreparedBranch,
                                   build_adapter_branch, lora_branch_dtype)

        group = _zimage_lora_group(request.file.tensors, request.module_path)
        if group is None:
            return None

        base = request.base
        # The dtype must NOT be taken from the base weight. Over an Int8Linear
        # base ``base.weight.dtype`` is torch.int8, so the branch would be
        # quantized to 8 uniform levels; over an Fp8Linear base it would be
        # rounded to e4m3. ``lora_branch_dtype`` returns the base's real dtype
        # for an ordinary bf16/fp16 nn.Linear, so this is byte-identical on an
        # unquantized checkpoint.
        branch = build_adapter_branch(
            base, group,
            metadata_alpha=_zimage_lora_metadata_alpha(request.file.metadata),
            lora_dtype=lora_branch_dtype(base),
            lora_name=request.module_path)
        if branch is SHAPE_MISMATCH:
            print(f"[Z-Image LoRA] WARNING: {group.algorithm} factors at "
                  f"{request.module_path} do not fit Linear("
                  f"{getattr(base, 'in_features', None)} -> "
                  f"{getattr(base, 'out_features', None)}); skipping this module")
            return SHAPE_MISMATCH

        # Strength is folded into the branch's own scale by ``add_branch``, never
        # multiplied onto its delta -- a post-multiply is different arithmetic and
        # loses bit-identity with the single-LoRA numerics this replaces.
        return PreparedBranch(branch, request.file.strength)

    def _unload_lora_zimage(self):
        """Restore the original Linear layers, composites and branches and all."""
        try:
            return self._zimage_lora_session.unload(self._zimage_lora_components())
        finally:
            saved = self.__dict__.pop("_zimage_topology_restore", None)
            if saved is not None and saved[0]() is not None:
                from core.models.zimage_residual_unet import restore_topology
                restore_topology(saved[0](), saved[1])

    def _zimage_finish_generation(self, **options):
        try:
            self._unload_lora_zimage()
        finally:
            self._zimage_cleanup(**options)

    def _zimage_negative_attention_preflight(self, params):
        from core.inference.negative_attention import routed_negative_prompt
        if routed_negative_prompt(params) is None:
            return
        from api.error_handlers import ValidationError
        from core.models.zimage_negative_attention import conflicts
        found = conflicts(params, (self.zimage_components or {}).get("transformer"),
                          params.get("attention_type", settings.attention_type))
        if found:
            raise ValidationError("Z-Image negative attention routing cannot be combined with " + ", ".join(found))

    def _zimage_rewiring_metadata(self, params, transformer, height, width):
        from api.error_handlers import ValidationError
        from core.inference.fbcache import fbcache_active
        from core.inference.negative_attention import routed_negative_prompt
        from core.prompts.prompt_parser import prompt_has_negative_weight
        from core.rewiring.spec import digest, preview_plan
        topology = getattr(transformer, "_residual_unet_spec", None)
        if topology is None:
            params.pop("dit_rewiring_actual", None)
            return
        if routed_negative_prompt(params) is not None:
            raise ValidationError("Z-Image negative attention routing cannot be combined with residual U-Net topology")
        if params.get("style_transfer") or params.get("style_transfers"):
            raise ValidationError("Z-Image residual U-Net generation does not support style injection")
        if fbcache_active(params):
            raise ValidationError("Z-Image residual U-Net generation does not support FBCache")
        try:
            nag_scale = float(params.get("nag_scale", 1.0))
        except (TypeError, ValueError):
            nag_scale = 1.0
        if params.get("nag_enable") and abs(nag_scale - 1.0) > 1e-5 and params.get("nag_negative_prompt"):
            raise ValidationError("Z-Image residual U-Net generation does not support NAG")
        for key in ("prompt", "negative_prompt", "nag_negative_prompt"):
            prompt = params.get(key) or ""
            prompts = prompt if isinstance(prompt, list) else [prompt]
            if any(prompt_has_negative_weight(value) for value in prompts):
                raise ValidationError("Z-Image residual U-Net generation does not support NegPip")
        from core.models.zimage_residual_unet import generation_token_stride
        stride = generation_token_stride(self.zimage_components.get("vae"))
        try:
            if 2 not in transformer.all_patch_size or 1 not in transformer.all_f_patch_size:
                raise ValueError("Z-Image generation requires the native 2-1 patch bank")
            if height % stride or width % stride:
                raise ValueError("Z-Image rewiring requires the native token grid")
            preview_plan(topology, height // stride, width // stride)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        params["dit_rewiring_actual"] = {
            "spec": topology, "spec_sha256": digest(topology), "kv_cache": False}

    def _zimage_cleanup(self, gen_succeeded=True, keep_te=False, keep_transformer=False, keep_vae=False):
        """Safety-net CPU offload for Z-Image components.

        On the happy path each generate function already offloads text_encoder,
        transformer and vae to CPU inline via move_zimage_*_to_cpu(). This helper
        is called from a `finally` block in every generate entry point so that an
        exception raised mid-generation (denoise loop, VAE decode, etc.) cannot
        leave the transformer (largest component) or TE resident on GPU.

        Idempotent: re-running after the happy-path cleanup is a cheap no-op
        (.to("cpu") on an already-CPU module). Never raises - a failure here
        must not mask the original exception from the caller's try/except.

        Block Swap: mirrors the existing happy-path behavior, which offloads the
        transformer via move_zimage_transformer_to_cpu() without a separate
        offloader.cleanup() step (the offloader's hooks live on the transformer
        itself via transformer._block_offloader and don't need explicit teardown
        here), so this safety net does not fight the offloader's block residency
        management - it only ensures the transformer as a whole lands on CPU.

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
        """
        try:
            from core.vram_optimization import (
                move_zimage_text_encoder_to_cpu,
                move_zimage_transformer_to_cpu,
                move_zimage_vae_to_cpu,
            )

            components = getattr(self, "zimage_components", None) or {}

            _kh_skip = set()
            if gen_succeeded:
                if keep_te:
                    _kh_skip.add("text_encoder")
                if keep_transformer:
                    _kh_skip.add("transformer")
                if keep_vae:
                    _kh_skip.add("vae")

            text_encoder = components.get("text_encoder")
            if text_encoder is not None and "text_encoder" not in _kh_skip:
                try:
                    move_zimage_text_encoder_to_cpu(text_encoder)
                except Exception as e:
                    print(f"[Z-Image] cleanup: failed to offload text_encoder to CPU: {e}")

            transformer = components.get("transformer")
            if transformer is not None and "transformer" not in _kh_skip:
                try:
                    move_zimage_transformer_to_cpu(transformer)
                except Exception as e:
                    print(f"[Z-Image] cleanup: failed to offload transformer to CPU: {e}")

            vae = components.get("vae")
            if vae is not None and "vae" not in _kh_skip:
                try:
                    move_zimage_vae_to_cpu(vae)
                except Exception as e:
                    print(f"[Z-Image] cleanup: failed to offload vae to CPU: {e}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[Z-Image] cleanup: unexpected error during safety-net cleanup: {e}")

    def _get_zimage_scheduler(self, sampler: str):
        """
        Get appropriate Flow Match scheduler for Z-Image based on sampler selection

        Z-Image uses Flow Matching schedulers (different from SD/SDXL).
        Maps user-selected sampler to compatible Flow Match scheduler.

        Sampler mapping:
        - euler → FlowMatchEulerDiscreteScheduler (stochastic_sampling=False)
        - euler_a → FlowMatchEulerDiscreteScheduler (stochastic_sampling=True)
        - heun → FlowMatchHeunDiscreteScheduler

        Args:
            sampler: User-selected sampler name (e.g., "euler", "heun")

        Returns:
            Configured Flow Match scheduler instance
        """
        from diffusers.schedulers import (
            FlowMatchEulerDiscreteScheduler,
            FlowMatchHeunDiscreteScheduler,
        )

        base_scheduler = self.zimage_components["scheduler"]
        config = base_scheduler.config

        # Map sampler to Flow Match scheduler class
        if sampler == "heun":
            scheduler_class = FlowMatchHeunDiscreteScheduler
            print(f"[Z-Image] Using FlowMatchHeunDiscreteScheduler for sampler '{sampler}'")
            return clone_flow_scheduler(base_scheduler, scheduler_class=scheduler_class,
                                        overrides={"stochastic_sampling": False})
        else:
            # Euler/Euler a: use FlowMatchEulerDiscreteScheduler with stochastic_sampling flag
            is_ancestral = sampler in ["euler_a", "dpm2_a"]
            print(f"[Z-Image] Using FlowMatchEulerDiscreteScheduler for sampler '{sampler}' (stochastic={is_ancestral})")

            scheduler_config = dict(config)
            scheduler_config["stochastic_sampling"] = is_ancestral

            return clone_flow_scheduler(base_scheduler, scheduler_class=FlowMatchEulerDiscreteScheduler,
                                        overrides={"stochastic_sampling": is_ancestral})

    def _generate_txt2img_zimage(self, params: Dict[str, Any], progress_callback=None, step_callback=None) -> tuple[Image.Image, int]:
        """Generate image from text using Z-Image

        Args:
            params: Generation parameters
            progress_callback: Legacy callback (not used for Z-Image)
            step_callback: Step callback (not used for Z-Image)

        Returns:
            tuple: (image, actual_seed)
        """
        if not self.zimage_components:
            raise RuntimeError("Z-Image components not loaded. Please load a Z-Image model first.")
        self._zimage_negative_attention_preflight(params)

        print("[Z-Image] Starting txt2img generation")

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        # Match the ACTUAL offloader-creation guard: the transformer streaming
        # offloader is created whenever enable_block_swap is set (the blocks_to_swap
        # count is clamped, 0 -> a fully-resident no-op offloader), regardless of the
        # count. Keying transformer-hot eligibility on enable_block_swap alone keeps
        # the invariant "transformer kept hot => no offloader attached" exact.
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False))

        def _kh_offload_zimage():
            comps = getattr(self, "zimage_components", None) or {}
            for _kh_key in ("text_encoder", "transformer", "vae"):
                _kh_comp = comps.get(_kh_key)
                if _kh_comp is not None:
                    try:
                        _kh_comp.to("cpu")
                    except Exception:
                        pass

        invalidate_if_model_changed(self, params, offload_fn=_kh_offload_zimage)
        from core.vram_optimization import (
            offload_cached_runtime_quantization,
            restore_runtime_quantization_sources,
        )
        restore_runtime_quantization_sources(self.zimage_components)
        if _kh_is_block_swapped:
            offload_cached_runtime_quantization(self.zimage_components, "transformer")
            discard_resident(self, "transformer")

        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.zimage_components.get("text_encoder")
            if not _kh_has_loras and not _kh_is_block_swapped:
                _kh_components["transformer"] = self.zimage_components.get("transformer")
            _kh_components["vae"] = self.zimage_components.get("vae")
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
        transformer = None

        try:

            transformer = self.zimage_components["transformer"]
            vae = self.zimage_components["vae"]
            text_encoder = self.zimage_components["text_encoder"]
            tokenizer = self.zimage_components["tokenizer"]

            sampler = params.get("sampler", "euler")
            scheduler = self._get_zimage_scheduler(sampler)

            attention_type = params.get("attention_type", settings.attention_type)

            # Only switch if attention type has changed (avoid redundant switching overhead)
            if attention_type != self.current_attention_type:
                print(f"[Z-Image] Switching attention backend: {self.current_attention_type} -> {attention_type}")
                # normalize_backend ("normal"->"native"; "sla" preserved) + set on
                # BOTH module identities (dual-module hazard). See helper docstring.
                from core.models.zimage_transformer import set_zimage_attention_backend
                set_zimage_attention_backend(attention_type)
                self.current_attention_type = attention_type
            else:
                print(f"[Z-Image] Attention backend already set to: {attention_type} (skipping)")
                from core.models.zimage_transformer import set_zimage_attention_backend
                set_zimage_attention_backend(attention_type)  # Ensure it's set (for safety)

            lora_configs = params.get("loras", [])
            print(f"[Z-Image] DEBUG: lora_configs received: {lora_configs}")
            print(f"[Z-Image] DEBUG: lora_configs type: {type(lora_configs)}")
            print(f"[Z-Image] DEBUG: lora_configs length: {len(lora_configs) if lora_configs else 0}")

            self._unload_lora_zimage()
            self._load_lora_zimage(lora_configs)

            seed = params.get("seed", -1)
            if seed == -1:
                seed = random.randint(0, 2**32 - 1)

            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

            # Determine ancestral seed for database storage (stochastic_sampling uses internal RNG)
            ancestral_seed = params.get("ancestral_seed", -1)
            if ancestral_seed == -1:
                actual_ancestral_seed = random.randint(0, 2147483647)
                print(f"[Z-Image] Generated random ancestral seed: {actual_ancestral_seed}")
            else:
                actual_ancestral_seed = ancestral_seed
                print(f"[Z-Image] Using specified ancestral seed: {ancestral_seed}")

            # Z-Image parameters
            prompt = params.get("prompt", "")
            negative_prompt = params.get("negative_prompt", "")
            height = params.get("height", 1024)
            width = params.get("width", 1024)
            self._zimage_rewiring_metadata(params, transformer, height, width)
            num_inference_steps = params.get("steps", 8)  # Turbo default: 8 steps
            max_sequence_length = params.get("max_sequence_length", 512)

            # Z-Image supports CFG (guidance_scale)
            # CFG=1.0: no CFG (positive only)
            # CFG!=1.0: CFG enabled
            guidance_scale = params.get("cfg_scale", 3.5)

            print(f"[Z-Image] Generating {width}x{height} image")
            print(f"[Z-Image] Steps: {num_inference_steps}, CFG: {guidance_scale}, Seed: {seed}")
            print(f"[Z-Image] Prompt: {prompt[:100]}...")

            # Import VRAM optimization functions
            from core.vram_optimization import (
                log_device_status,
                move_zimage_transformer_to_gpu,
                move_zimage_transformer_to_cpu,
                move_zimage_vae_to_gpu,
                move_zimage_vae_to_cpu
            )

            transformer_quantization = params.get("unet_quantization")  # Transformer (U-Net equivalent)
            text_encoder_quantization = params.get("text_encoder_quantization")  # Text Encoder (Z-Image only)

            # Runtime INT8: converts the transformer IN PLACE, once per model
            # load, when this request asks for it. Placed here deliberately --
            # after the LoRA gate above, before the block-swap branch and before
            # any staging. See _zimage_runtime_int8 for the full ordering
            # argument; a request for anything other than "int8" is a no-op.
            transformer = self._zimage_runtime_int8(
                params, progress_callback=progress_callback) or transformer

            solver_steps = num_inference_steps
            conditioning, encoded = self._zimage_encode_schedule(
                1 + (solver_steps - 1) * scheduler.order,
                text_encoder, tokenizer, params, prompt, negative_prompt,
                guidance_scale, max_sequence_length, text_encoder_quantization,
                _kh_model_key, _kh_keep_te,
            )
            (prompt_embeds_list, negative_prompt_embeds_list, do_classifier_free_guidance,
             nag_negative_embeds_list, text_encoder, _kh_keep_te) = encoded
            log_device_status("Z-Image text conditioning ready", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            enable_block_swap = params.get("enable_block_swap", False)
            blocks_to_swap = params.get("blocks_to_swap", 20)
            use_pinned_memory = params.get("use_pinned_memory", False)
            block_swap_h2d_only = params.get("block_swap_h2d_only", False)
            block_swap_ring_size = int(params.get("block_swap_ring_size", 2))

            if not enable_block_swap:
                # Normal mode: move entire Transformer to GPU
                if transformer_quantization not in (None, "", "none") or not is_resident(self, "transformer", _kh_model_key):
                    transformer = move_zimage_transformer_to_gpu(
                        transformer, transformer_quantization,
                        cache_owner=self.zimage_components, cache_identity=_kh_model_key,
                    )

                if lora_configs and params.get("developer_mode", False):
                    for attn_name, attn_module in transformer.named_modules():
                        if "ZImageAttention" in attn_module.__class__.__name__:
                            if hasattr(attn_module, "to_q"):
                                weight_norm = attn_module.to_q.weight.data.norm().item()
                                print(f"[Z-Image LoRA DEBUG] After GPU move, first attention to_q weight norm: {weight_norm:.4f}")
                            break

                log_device_status("Ready for Z-Image denoising loop", None, zimage_components={
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae
                })
            else:
                # Block Swap mode: keep Transformer on CPU for Block Swap initialization
                print("[Z-Image] Block Swap enabled - keeping Transformer on CPU for Block Swap initialization")

                from core.memory_management import create_block_offloader_for_model

                block_offloader = create_block_offloader_for_model(
                    transformer=transformer,
                    blocks_to_swap=blocks_to_swap,
                    device=torch.device(self.device),
                    target_dtype=torch.bfloat16,
                    use_pinned_memory=use_pinned_memory,
                    h2d_only=block_swap_h2d_only,
                    ring_size=block_swap_ring_size,
                )

                # Attach block offloader to transformer
                transformer._block_offloader = block_offloader

                block_offloader.prepare_block_devices_before_forward()
                # Adapters are already installed here, and the sweep above put a
                # LyCORIS branch's bare parameters on the device for good; see
                # ``warn_unoffloaded_branches``.
                self._zimage_lora_session.warn_unoffloaded_branches("transformer")

                log_device_status("Ready for Z-Image denoising loop (Block Swap enabled)", None, zimage_components={
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae
                })

            # Training-free reference-style transfer setup. OFF by default
            # (style_transfer/style_transfers absent -> (None, None, None, None, "stack"), no-op
            # below). ``style_refs`` is populated (and style_cfg/style_ref_x0/style_eps_ref left
            # None) ONLY when ``params["style_transfers"]`` carries 2+ references -- a single
            # reference (via either key) always resolves through the
            # style_cfg/style_ref_x0/style_eps_ref triple, so that code path (both here and inside
            # ``_zimage_denoising_loop``/``_zimage_style_step``) is untouched. txt2img has no other
            # VAE-encode stage (unlike img2img/inpaint), so the VAE is briefly staged to GPU here
            # just to encode the reference(s), then offloaded again.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                if not is_resident(self, "vae", _kh_model_key):
                    move_zimage_vae_to_gpu(vae)
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._zimage_style_configs(
                        params, vae, height, width, torch.device(self.device), generator=generator
                    )
                move_zimage_vae_to_cpu(vae)
                if style_refs is not None:
                    print(f"[Z-Image] Multi-reference style transfer active: {len(style_refs)} refs, "
                          f"combine_mode={style_combine_mode}")
                elif style_cfg is not None:
                    print(f"[Z-Image] Style transfer active: ref_k_strength={style_cfg.ref_k_strength}, "
                          f"adain_strength={style_cfg.adain_strength}, block_range={style_cfg.block_range}")

            latents = self._zimage_denoising_loop(
                transformer, scheduler, prompt_embeds_list, negative_prompt_embeds_list,
                height, width, num_inference_steps, guidance_scale, do_classifier_free_guidance,
                generator, progress_callback, step_callback,
                spectrum_params=params,
                nag_negative_embeds_list=nag_negative_embeds_list,
                nag_params=params, conditioning_schedule=conditioning,
                style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                style_refs=style_refs, style_combine_mode=style_combine_mode,
            )

            # Offload Transformer to CPU to free VRAM for VAE (unless kept hot --
            # only possible when block swap was NOT active, see setup above).
            if not _kh_keep_transformer:
                move_zimage_transformer_to_cpu(transformer)
            log_device_status("Denoising complete, Transformer offloaded to CPU", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            if not is_resident(self, "vae", _kh_model_key):
                move_zimage_vae_to_gpu(vae)
            log_device_status("Ready for Z-Image VAE decode", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            images = self._zimage_decode_latents(vae, latents)

            # Offload VAE to CPU after decoding (unless kept hot)
            if not _kh_keep_vae:
                move_zimage_vae_to_cpu(vae)

            # Clear intermediate tensors from GPU memory
            del prompt_embeds_list, negative_prompt_embeds_list, latents
            torch.cuda.empty_cache()  # Release PyTorch's VRAM cache

            log_device_status("VAE decode complete, all components offloaded to CPU", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            print("[Z-Image] Generation completed")
            _kh_gen_succeeded = True

            return images[0], seed, actual_ancestral_seed

        except Exception as e:
            print(f"[Z-Image] Generation error: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Z-Image generation failed: {str(e)}")
        finally:
            from core.inference.fbcache import clear_model_fbcache
            clear_model_fbcache(transformer)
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
            self._zimage_finish_generation(
                gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te,
                keep_transformer=_kh_keep_transformer,
                keep_vae=_kh_keep_vae,
            )

    def _generate_img2img_zimage(self, params: Dict[str, Any], init_image: Image.Image, progress_callback=None, step_callback=None) -> tuple[Image.Image, int]:
        """Generate image from image using Z-Image

        Args:
            params: Generation parameters
            init_image: Input PIL image
            progress_callback: Legacy callback (not used for Z-Image)
            step_callback: Step callback (not used for Z-Image)

        Returns:
            tuple: (image, actual_seed)
        """
        if not self.zimage_components:
            raise RuntimeError("Z-Image components not loaded. Please load a Z-Image model first.")
        self._zimage_negative_attention_preflight(params)

        print("[Z-Image] Starting img2img generation")

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        # Match the ACTUAL offloader-creation guard (created whenever
        # enable_block_swap is set; blocks_to_swap count is clamped). Keeps the
        # invariant "transformer kept hot => no offloader attached" exact.
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False))

        def _kh_offload_zimage():
            comps = getattr(self, "zimage_components", None) or {}
            for _kh_key in ("text_encoder", "transformer", "vae"):
                _kh_comp = comps.get(_kh_key)
                if _kh_comp is not None:
                    try:
                        _kh_comp.to("cpu")
                    except Exception:
                        pass

        invalidate_if_model_changed(self, params, offload_fn=_kh_offload_zimage)
        from core.vram_optimization import (
            offload_cached_runtime_quantization,
            restore_runtime_quantization_sources,
        )
        restore_runtime_quantization_sources(self.zimage_components)
        if _kh_is_block_swapped:
            offload_cached_runtime_quantization(self.zimage_components, "transformer")
            discard_resident(self, "transformer")

        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.zimage_components.get("text_encoder")
            if not _kh_has_loras and not _kh_is_block_swapped:
                _kh_components["transformer"] = self.zimage_components.get("transformer")
            _kh_components["vae"] = self.zimage_components.get("vae")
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
        transformer = None

        try:
            transformer = self.zimage_components["transformer"]
            vae = self.zimage_components["vae"]
            text_encoder = self.zimage_components["text_encoder"]
            tokenizer = self.zimage_components["tokenizer"]

            sampler = params.get("sampler", "euler")
            scheduler = self._get_zimage_scheduler(sampler)

            attention_type = params.get("attention_type", settings.attention_type)
            if attention_type != self.current_attention_type:
                print(f"[Z-Image] Switching attention backend: {self.current_attention_type} -> {attention_type}")
                # normalize_backend ("normal"->"native"; "sla" preserved) + set on
                # BOTH module identities (dual-module hazard). See helper docstring.
                from core.models.zimage_transformer import set_zimage_attention_backend
                set_zimage_attention_backend(attention_type)
                self.current_attention_type = attention_type
            else:
                print(f"[Z-Image] Attention backend already set to: {attention_type} (skipping)")
                from core.models.zimage_transformer import set_zimage_attention_backend
                set_zimage_attention_backend(attention_type)

            lora_configs = params.get("loras", [])
            self._unload_lora_zimage()
            self._load_lora_zimage(lora_configs)

            seed = params.get("seed", -1)
            if seed == -1:
                seed = random.randint(0, 2**32 - 1)

            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

            # Determine ancestral seed for database storage (stochastic_sampling uses internal RNG)
            ancestral_seed = params.get("ancestral_seed", -1)
            if ancestral_seed == -1:
                actual_ancestral_seed = random.randint(0, 2147483647)
                print(f"[Z-Image] Generated random ancestral seed: {actual_ancestral_seed}")
            else:
                actual_ancestral_seed = ancestral_seed
                print(f"[Z-Image] Using specified ancestral seed: {ancestral_seed}")

            # Z-Image parameters
            prompt = params.get("prompt", "")
            negative_prompt = params.get("negative_prompt", "")
            height = params.get("height", 1024)
            width = params.get("width", 1024)
            self._zimage_rewiring_metadata(params, transformer, height, width)
            num_inference_steps = params.get("steps", 8)
            max_sequence_length = params.get("max_sequence_length", 512)
            guidance_scale = params.get("cfg_scale", 3.5)

            # img2img specific parameters
            denoising_strength = params.get("denoising_strength", 0.75)

            print(f"[Z-Image] Generating {width}x{height} image from input image")
            print(f"[Z-Image] Steps: {num_inference_steps}, CFG: {guidance_scale}, Seed: {seed}, Strength: {denoising_strength}")
            print(f"[Z-Image] Prompt: {prompt[:100]}...")

            # Import VRAM optimization functions
            from core.vram_optimization import (
                log_device_status,
                move_zimage_transformer_to_gpu,
                move_zimage_transformer_to_cpu,
                move_zimage_vae_to_gpu,
                move_zimage_vae_to_cpu
            )

            transformer_quantization = params.get("unet_quantization")
            text_encoder_quantization = params.get("text_encoder_quantization")

            # Runtime INT8: converts the transformer IN PLACE, once per model
            # load, when this request asks for it. Placed here deliberately --
            # after the LoRA gate above, before the block-swap branch and before
            # any staging. See _zimage_runtime_int8 for the full ordering
            # argument; a request for anything other than "int8" is a no-op.
            transformer = self._zimage_runtime_int8(
                params, progress_callback=progress_callback) or transformer

            from core.inference.flow_schedules import flow_edit_steps
            solver_steps = flow_edit_steps(num_inference_steps, denoising_strength)
            conditioning, encoded = self._zimage_encode_schedule(
                1 + (solver_steps - 1) * scheduler.order,
                text_encoder, tokenizer, params, prompt, negative_prompt,
                guidance_scale, max_sequence_length, text_encoder_quantization,
                _kh_model_key, _kh_keep_te,
            )
            (prompt_embeds_list, negative_prompt_embeds_list, do_classifier_free_guidance,
             nag_negative_embeds_list, text_encoder, _kh_keep_te) = encoded
            log_device_status("Z-Image text conditioning ready", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            if not is_resident(self, "vae", _kh_model_key):
                move_zimage_vae_to_gpu(vae)
            log_device_status("Ready for Z-Image VAE encode (img2img)", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            # Resize input image if needed
            if init_image.size != (width, height):
                print(f"[Z-Image] Resizing input image from {init_image.size} to {width}x{height}")
                init_image = init_image.resize((width, height), Image.Resampling.LANCZOS)

            import numpy as np
            image_array = np.array(init_image).astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)  # HWC -> BCHW
            image_tensor = image_tensor * 2.0 - 1.0  # Normalize to [-1, 1]
            image_tensor = image_tensor.to(device=self.device, dtype=vae.dtype)

            # Encode to latent space
            with torch.no_grad():
                from core.models.components.spatial_swap import encode_image
                init_latents = encode_image(vae, image_tensor, generator=generator)

            print(f"[Z-Image] Encoded input image to latents: {init_latents.shape}")

            # Training-free reference-style transfer setup (see the txt2img comment above for the
            # single-ref/multi-ref routing invariant). VAE is already resident on GPU from the
            # init-image encode above, so the reference encode(s) piggyback on it before the
            # offload below.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._zimage_style_configs(
                        params, vae, height, width, torch.device(self.device), generator=generator
                    )
                if style_refs is not None:
                    print(f"[Z-Image] Multi-reference style transfer active: {len(style_refs)} refs, "
                          f"combine_mode={style_combine_mode}")
                elif style_cfg is not None:
                    print(f"[Z-Image] Style transfer active: ref_k_strength={style_cfg.ref_k_strength}, "
                          f"adain_strength={style_cfg.adain_strength}, block_range={style_cfg.block_range}")

            if not _kh_keep_vae:
                move_zimage_vae_to_cpu(vae)

            device = torch.device(self.device)

            if getattr(vae, "spatial_scale_factor", None) is not None:
                vae_scale_factor = vae.spatial_scale_factor
            elif hasattr(vae, "config") and hasattr(vae.config, "block_out_channels"):
                vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
            else:
                vae_scale_factor = 8

            time_scale = float(scheduler.config.num_train_timesteps)
            timesteps = prepare_schedule(scheduler, num_inference_steps,
                                         init_latents.shape[2], init_latents.shape[3], device)
            timesteps_img2img = edit_timesteps(scheduler, num_inference_steps, denoising_strength)
            t_start = scheduler.begin_index


            print(f"[Z-Image] img2img: Using {len(timesteps_img2img)}/{len(timesteps)} timesteps (t_start={t_start}, strength={denoising_strength})")

            noise = torch.randn(init_latents.shape, generator=generator, device=device, dtype=torch.float32)

            # Flow Matching noise addition
            # Check if scheduler has add_noise method
            if hasattr(scheduler, 'add_noise'):
                print(f"[Z-Image] Using scheduler.add_noise() for noise addition")
                noised_latents = scheduler.add_noise(init_latents, noise, timesteps_img2img[0:1])
            else:
                # Manual flow matching noise addition: x_t = (1 - t) * x_0 + t * noise
                # Normalize timestep to [0, 1] range (Z-Image: 1000=start/noisy, 0=end/clean)
                start_t = snapshot_schedule_scalars(timesteps_img2img[:1])[0]
                t_normalized = start_t / time_scale
                print(f"[Z-Image] Manual flow matching noise addition: t={start_t:.1f}, t_norm={t_normalized:.3f}")
                noised_latents = (1.0 - t_normalized) * init_latents + t_normalized * noise

            print(f"[Z-Image] Noised latents shape: {noised_latents.shape}, dtype: {noised_latents.dtype}")

            enable_block_swap = params.get("enable_block_swap", False)
            blocks_to_swap = params.get("blocks_to_swap", 20)
            use_pinned_memory = params.get("use_pinned_memory", False)
            block_swap_h2d_only = params.get("block_swap_h2d_only", False)
            block_swap_ring_size = int(params.get("block_swap_ring_size", 2))

            if not enable_block_swap:
                if transformer_quantization not in (None, "", "none") or not is_resident(self, "transformer", _kh_model_key):
                    transformer = move_zimage_transformer_to_gpu(
                        transformer, transformer_quantization,
                        cache_owner=self.zimage_components, cache_identity=_kh_model_key,
                    )
                log_device_status("Ready for Z-Image denoising loop (img2img)", None, zimage_components={
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae
                })
            else:
                print("[Z-Image] Block Swap enabled - keeping Transformer on CPU for Block Swap initialization")
                from core.memory_management import create_block_offloader_for_model
                block_offloader = create_block_offloader_for_model(
                    transformer=transformer,
                    blocks_to_swap=blocks_to_swap,
                    device=torch.device(self.device),
                    target_dtype=torch.bfloat16,
                    use_pinned_memory=use_pinned_memory,
                    h2d_only=block_swap_h2d_only,
                    ring_size=block_swap_ring_size,
                )
                transformer._block_offloader = block_offloader
                block_offloader.prepare_block_devices_before_forward()
                self._zimage_lora_session.warn_unoffloaded_branches("transformer")
                log_device_status("Ready for Z-Image denoising loop (Block Swap enabled, img2img)", None, zimage_components={
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae
                })

            latents = self._zimage_denoising_loop(
                transformer, scheduler, prompt_embeds_list, negative_prompt_embeds_list,
                height, width, num_inference_steps, guidance_scale, do_classifier_free_guidance,
                generator, progress_callback, step_callback,
                init_latents=noised_latents,
                init_noise=noise,
                timesteps_override=timesteps_img2img,
                spectrum_params=params,
                nag_negative_embeds_list=nag_negative_embeds_list,
                nag_params=params, conditioning_schedule=conditioning,
                style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                style_refs=style_refs, style_combine_mode=style_combine_mode,
            )

            # Offload Transformer to CPU (unless kept hot -- only possible when
            # block swap was NOT active, see keep-hot setup above)
            if not _kh_keep_transformer:
                move_zimage_transformer_to_cpu(transformer)
            log_device_status("Denoising complete, Transformer offloaded to CPU", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            # ============================================================
            # Stage 5: VAE Decode
            # ============================================================
            if not is_resident(self, "vae", _kh_model_key):
                move_zimage_vae_to_gpu(vae)
            log_device_status("Ready for Z-Image VAE decode", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            images = self._zimage_decode_latents(vae, latents)

            # Offload VAE to CPU after decoding (unless kept hot -- this is VAE's
            # true keep-hot exit point for this generation)
            if not _kh_keep_vae:
                move_zimage_vae_to_cpu(vae)

            # Clear intermediate tensors
            del prompt_embeds_list, negative_prompt_embeds_list, init_latents, noised_latents, latents
            torch.cuda.empty_cache()

            log_device_status("VAE decode complete, all components offloaded to CPU", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            print("[Z-Image] img2img generation completed")
            _kh_gen_succeeded = True

            return images[0], seed, actual_ancestral_seed

        except Exception as e:
            print(f"[Z-Image] img2img generation error: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Z-Image img2img generation failed: {str(e)}")
        finally:
            from core.inference.fbcache import clear_model_fbcache
            clear_model_fbcache(transformer)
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
            self._zimage_finish_generation(
                gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te,
                keep_transformer=_kh_keep_transformer,
                keep_vae=_kh_keep_vae,
            )

    def _generate_inpaint_zimage(
        self, params: dict, init_image, mask_image, progress_callback=None, step_callback=None
    ) -> tuple:
        """
        Generate inpainted image using Z-Image model.

        Inpaint = img2img + mask blending
        - Encode init_image to latents
        - Add noise based on denoising_strength
        - Denoise with mask blending at each step
        - Decode back to image

        Args:
            params: Generation parameters (prompt, steps, cfg_scale, etc.)
            init_image: PIL Image (area to inpaint)
            mask_image: PIL Image (white = inpaint, black = keep)
            progress_callback: Progress callback function
            step_callback: Step callback function

        Returns:
            (generated_image, seed)
        """
        self._zimage_negative_attention_preflight(params)
        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        # Match the ACTUAL offloader-creation guard (created whenever
        # enable_block_swap is set; blocks_to_swap count is clamped). Keeps the
        # invariant "transformer kept hot => no offloader attached" exact.
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False))

        def _kh_offload_zimage():
            comps = getattr(self, "zimage_components", None) or {}
            for _kh_key in ("text_encoder", "transformer", "vae"):
                _kh_comp = comps.get(_kh_key)
                if _kh_comp is not None:
                    try:
                        _kh_comp.to("cpu")
                    except Exception:
                        pass

        invalidate_if_model_changed(self, params, offload_fn=_kh_offload_zimage)
        from core.vram_optimization import (
            offload_cached_runtime_quantization,
            restore_runtime_quantization_sources,
        )
        restore_runtime_quantization_sources(self.zimage_components)
        if _kh_is_block_swapped:
            offload_cached_runtime_quantization(self.zimage_components, "transformer")
            discard_resident(self, "transformer")

        _kh_components = {}
        if _kh_requested:
            _comps = getattr(self, "zimage_components", None) or {}
            _kh_components["text_encoder"] = _comps.get("text_encoder")
            if not _kh_has_loras and not _kh_is_block_swapped:
                _kh_components["transformer"] = _comps.get("transformer")
            _kh_components["vae"] = _comps.get("vae")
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
        transformer = None

        try:
            text_encoder = self.zimage_components["text_encoder"]
            tokenizer = self.zimage_components["tokenizer"]
            transformer = self.zimage_components["transformer"]
            vae = self.zimage_components["vae"]
            scheduler = self._get_zimage_scheduler(params.get("sampler", "euler"))

            self._unload_lora_zimage()
            self._load_lora_zimage(params.get("loras", []))

            prompt = params.get("prompt", "")
            negative_prompt = params.get("negative_prompt", "")
            num_inference_steps = params.get("steps", 8)
            guidance_scale = params.get("cfg_scale", 3.5)
            height = params.get("height", 1024)
            width = params.get("width", 1024)
            self._zimage_rewiring_metadata(params, transformer, height, width)
            seed = params.get("seed", -1)
            denoising_strength = params.get("denoising_strength", 0.75)
            mask_blur = params.get("mask_blur", 0)
            max_sequence_length = params.get("max_sequence_length", 256)

            if seed == -1:
                seed = torch.randint(0, 2**32, (1,)).item()
            generator = torch.Generator(device=self.device).manual_seed(seed)

            # Determine ancestral seed for database storage (stochastic_sampling uses internal RNG)
            ancestral_seed = params.get("ancestral_seed", -1)
            if ancestral_seed == -1:
                actual_ancestral_seed = random.randint(0, 2147483647)
                print(f"[Z-Image] Generated random ancestral seed: {actual_ancestral_seed}")
            else:
                actual_ancestral_seed = ancestral_seed
                print(f"[Z-Image] Using specified ancestral seed: {ancestral_seed}")

            print(f"[Z-Image] Starting inpaint generation")
            print(f"[Z-Image] Generating {width}x{height} inpainted image")
            print(f"[Z-Image] Steps: {num_inference_steps}, CFG: {guidance_scale}, Seed: {seed}, Strength: {denoising_strength}")
            print(f"[Z-Image] Mask blur: {mask_blur}")
            print(f"[Z-Image] Prompt: {prompt[:100]}...")

            # Import VRAM optimization functions
            from core.vram_optimization import (
                log_device_status,
                move_zimage_transformer_to_gpu,
                move_zimage_transformer_to_cpu,
                move_zimage_vae_to_gpu,
                move_zimage_vae_to_cpu
            )

            transformer_quantization = params.get("unet_quantization")
            text_encoder_quantization = params.get("text_encoder_quantization")

            # Convert after adapter selection and before block-swap setup.
            transformer = self._zimage_runtime_int8(
                params, progress_callback=progress_callback) or transformer

            from core.inference.flow_schedules import flow_edit_steps
            solver_steps = flow_edit_steps(num_inference_steps, denoising_strength)
            conditioning, encoded = self._zimage_encode_schedule(
                1 + (solver_steps - 1) * scheduler.order,
                text_encoder, tokenizer, params, prompt, negative_prompt,
                guidance_scale, max_sequence_length, text_encoder_quantization,
                _kh_model_key, _kh_keep_te,
            )
            (prompt_embeds_list, negative_prompt_embeds_list, do_classifier_free_guidance,
             nag_negative_embeds_list, text_encoder, _kh_keep_te) = encoded
            log_device_status("Z-Image text conditioning ready", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            if not is_resident(self, "vae", _kh_model_key):
                move_zimage_vae_to_gpu(vae)
            log_device_status("Ready for Z-Image VAE encode (inpaint)", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            # Resize input image and mask if needed
            if init_image.size != (width, height):
                print(f"[Z-Image] Resizing input image from {init_image.size} to {width}x{height}")
                init_image = init_image.resize((width, height), Image.Resampling.LANCZOS)

            if mask_image.size != (width, height):
                print(f"[Z-Image] Resizing mask from {mask_image.size} to {width}x{height}")
                mask_image = mask_image.resize((width, height), Image.Resampling.LANCZOS)

            if mask_blur > 0:
                from PIL import ImageFilter
                mask_image = mask_image.filter(ImageFilter.GaussianBlur(radius=mask_blur))
                print(f"[Z-Image] Applied Gaussian blur to mask (radius={mask_blur})")

            import numpy as np
            image_array = np.array(init_image).astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)  # HWC -> BCHW
            image_tensor = image_tensor * 2.0 - 1.0  # Normalize to [-1, 1]
            image_tensor = image_tensor.to(device=self.device, dtype=vae.dtype)

            mask_array = np.array(mask_image.convert('L')).astype(np.float32) / 255.0  # Grayscale
            mask_tensor = torch.from_numpy(mask_array).unsqueeze(0).unsqueeze(0)  # 1CHW
            mask_tensor = mask_tensor.to(device=self.device, dtype=vae.dtype)

            # Encode input image to latent space
            with torch.no_grad():
                from core.models.components.spatial_swap import encode_image
                init_latents = encode_image(vae, image_tensor, generator=generator)
                original_latents = init_latents.clone()

            # Resize mask to latent dimensions (downsample by VAE scale factor)
            # Z-Image VAE: 8x downsampling -> latent is 1/8 of image size
            latent_height = init_latents.shape[2]
            latent_width = init_latents.shape[3]
            mask_latent = torch.nn.functional.interpolate(
                mask_tensor, size=(latent_height, latent_width), mode='nearest'
            )

            print(f"[Z-Image] Encoded input image to latents: {init_latents.shape}")
            print(f"[Z-Image] Mask latent shape: {mask_latent.shape}")

            # Training-free reference-style transfer setup (see the txt2img comment above for the
            # single-ref/multi-ref routing invariant). VAE is already resident on GPU from the
            # init-image encode above, so the reference encode(s) piggyback on it before the
            # offload below.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._zimage_style_configs(
                        params, vae, height, width, torch.device(self.device), generator=generator
                    )
                if style_refs is not None:
                    print(f"[Z-Image] Multi-reference style transfer active: {len(style_refs)} refs, "
                          f"combine_mode={style_combine_mode}")
                elif style_cfg is not None:
                    print(f"[Z-Image] Style transfer active: ref_k_strength={style_cfg.ref_k_strength}, "
                          f"adain_strength={style_cfg.adain_strength}, block_range={style_cfg.block_range}")

            if not _kh_keep_vae:
                move_zimage_vae_to_cpu(vae)

            device = torch.device(self.device)

            if getattr(vae, "spatial_scale_factor", None) is not None:
                vae_scale_factor = vae.spatial_scale_factor
            elif hasattr(vae, "config") and hasattr(vae.config, "block_out_channels"):
                vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
            else:
                vae_scale_factor = 8

            time_scale = float(scheduler.config.num_train_timesteps)
            timesteps = prepare_schedule(scheduler, num_inference_steps,
                                         init_latents.shape[2], init_latents.shape[3], device)
            timesteps_inpaint = edit_timesteps(scheduler, num_inference_steps, denoising_strength)
            t_start = scheduler.begin_index


            print(f"[Z-Image] inpaint: Using {len(timesteps_inpaint)}/{len(timesteps)} timesteps (t_start={t_start}, strength={denoising_strength})")

            original_latents = init_latents.clone()

            noise = torch.randn(init_latents.shape, generator=generator, device=device, dtype=torch.float32)

            # Flow Matching noise addition (apply to entire image, mask blending happens in loop)
            if hasattr(scheduler, 'add_noise'):
                print(f"[Z-Image] Using scheduler.add_noise() for noise addition")
                noised_latents = scheduler.add_noise(init_latents, noise, timesteps_inpaint[0:1])
            else:
                # Manual flow matching noise addition: x_t = (1 - t) * x_0 + t * noise
                start_t = snapshot_schedule_scalars(timesteps_inpaint[:1])[0]
                t_normalized = start_t / time_scale
                print(f"[Z-Image] Manual flow matching noise addition: t={start_t:.1f}, t_norm={t_normalized:.3f}")
                noised_latents = (1.0 - t_normalized) * init_latents + t_normalized * noise

            print(f"[Z-Image] Noised latents shape: {noised_latents.shape}, dtype: {noised_latents.dtype}")

            enable_block_swap = params.get("enable_block_swap", False)
            blocks_to_swap = params.get("blocks_to_swap", 20)
            use_pinned_memory = params.get("use_pinned_memory", False)
            block_swap_h2d_only = params.get("block_swap_h2d_only", False)
            block_swap_ring_size = int(params.get("block_swap_ring_size", 2))

            if not enable_block_swap:
                if transformer_quantization not in (None, "", "none") or not is_resident(self, "transformer", _kh_model_key):
                    transformer = move_zimage_transformer_to_gpu(
                        transformer, transformer_quantization,
                        cache_owner=self.zimage_components, cache_identity=_kh_model_key,
                    )
                log_device_status("Ready for Z-Image denoising loop (inpaint)", None, zimage_components={
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae
                })
            else:
                print("[Z-Image] Block Swap enabled - keeping Transformer on CPU for Block Swap initialization")
                from core.memory_management import create_block_offloader_for_model
                block_offloader = create_block_offloader_for_model(
                    transformer=transformer,
                    blocks_to_swap=blocks_to_swap,
                    device=torch.device(self.device),
                    target_dtype=torch.bfloat16,
                    use_pinned_memory=use_pinned_memory,
                    h2d_only=block_swap_h2d_only,
                    ring_size=block_swap_ring_size,
                )
                transformer._block_offloader = block_offloader
                block_offloader.prepare_block_devices_before_forward()
                self._zimage_lora_session.warn_unoffloaded_branches("transformer")
                log_device_status("Ready for Z-Image denoising loop (Block Swap enabled, inpaint)", None, zimage_components={
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae
                })

            latents = self._zimage_denoising_loop(
                transformer, scheduler, prompt_embeds_list, negative_prompt_embeds_list,
                height, width, num_inference_steps, guidance_scale, do_classifier_free_guidance,
                generator, progress_callback, step_callback,
                init_latents=noised_latents,
                init_noise=noise,
                timesteps_override=timesteps_inpaint,
                mask_latent=mask_latent,
                original_latents=original_latents,
                spectrum_params=params,
                nag_negative_embeds_list=nag_negative_embeds_list,
                nag_params=params, conditioning_schedule=conditioning,
                style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                style_refs=style_refs, style_combine_mode=style_combine_mode,
            )

            # Offload Transformer to CPU (unless kept hot -- only possible when
            # block swap was NOT active, see keep-hot setup above)
            if not _kh_keep_transformer:
                move_zimage_transformer_to_cpu(transformer)
            log_device_status("Denoising complete, Transformer offloaded to CPU", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            # ============================================================
            # Stage 5: VAE Decode
            # ============================================================
            if not is_resident(self, "vae", _kh_model_key):
                move_zimage_vae_to_gpu(vae)
            log_device_status("Ready for Z-Image VAE decode", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            images = self._zimage_decode_latents(vae, latents)

            # Offload VAE to CPU after decoding (unless kept hot -- this is
            # VAE's true keep-hot exit point for this generation)
            if not _kh_keep_vae:
                move_zimage_vae_to_cpu(vae)

            # Clear intermediate tensors
            del prompt_embeds_list, negative_prompt_embeds_list, init_latents, original_latents, noised_latents, mask_latent, latents
            torch.cuda.empty_cache()

            log_device_status("VAE decode complete, all components offloaded to CPU", None, zimage_components={
                "text_encoder": text_encoder,
                "transformer": transformer,
                "vae": vae
            })

            print("[Z-Image] inpaint generation completed")
            _kh_gen_succeeded = True

            return images[0], seed, actual_ancestral_seed

        except Exception as e:
            print(f"[Z-Image] inpaint generation error: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Z-Image inpaint generation failed: {str(e)}")
        finally:
            from core.inference.fbcache import clear_model_fbcache
            clear_model_fbcache(transformer)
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
            self._zimage_finish_generation(
                gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te,
                keep_transformer=_kh_keep_transformer,
                keep_vae=_kh_keep_vae,
            )

    def _zimage_encode_schedule(
        self, steps, text_encoder, tokenizer, params, prompt, negative_prompt,
        guidance_scale, max_length, quantization, model_key, keep_encoder,
    ):
        from core.inference.cancellation import raise_if_cancelled
        from core.inference.negative_attention import routing_enabled

        nag = (params.get("nag_negative_prompt") or "") if params.get("nag_enable") else ""
        if not isinstance(prompt, str) or (negative_prompt and not isinstance(negative_prompt, str)):
            if routing_enabled(params):
                raise ValueError("Z-Image negative attention routing requires a single prompt and negative prompt")
            result = self._zimage_encode_conditioning(
                text_encoder, tokenizer, params, prompt, negative_prompt,
                guidance_scale, max_length, quantization, model_key, keep_encoder,
            )
            return None, (*result[:4], *result[5:])
        schedule = build_prompt_schedule(steps, prompt, negative_prompt or "", nag)
        kept = keep_encoder

        def encode(texts):
            nonlocal text_encoder, kept
            raise_if_cancelled()
            local_params = {**params, "nag_negative_prompt": texts.nag_negative}
            pos, neg, cfg, nag_embeds, routed, text_encoder, kept = self._zimage_encode_conditioning(
                text_encoder, tokenizer, local_params, texts.positive, texts.negative,
                guidance_scale, max_length, quantization, model_key, keep_encoder,
            )
            if not routing_enabled(params):
                return pos, neg, cfg, nag_embeds, self._zimage_negpip_rows(tokenizer, texts, pos, neg, nag_embeds)
            # The CFG negative group encodes ""; the routed negative carries its own NegPip weights.
            rows = self._zimage_negpip_rows(
                tokenizer, (*texts._replace(negative=""), texts.negative if routed else ""),
                pos, neg, nag_embeds, routed[0] if routed else None)
            if routed is not None:
                routed = (*routed, rows[3] if rows else None)
            return pos, neg, cfg, nag_embeds, rows[:3] if rows else None, routed

        encoded = encode_conditioning_schedule(schedule, encode)
        first = move_conditioning(encoded.values[0], self.device)
        return encoded, (*first[:4], text_encoder, kept)

    @staticmethod
    def _zimage_negpip_rows(tokenizer, texts, *groups):
        from core.inference.negpip_zimage import build_zimage_caption_weights
        from core.prompts.prompt_parser import prompt_has_negative_weight

        if not any(embeds and prompt_has_negative_weight(text) for text, embeds in zip(texts, groups)):
            return None
        return tuple([
            build_zimage_caption_weights(text, tokenizer, row.shape[0], row.device, torch.float32)
            for row in embeds
        ] if embeds else None for text, embeds in zip(texts, groups))

    def _zimage_encode_conditioning(
        self, text_encoder, tokenizer, params, prompt, negative_prompt,
        guidance_scale, max_sequence_length, text_encoder_quantization,
        model_key, keep_text_encoder,
    ):
        """Own Z-Image CFG/NAG encoding and text-encoder residency.

        Returns ``(positive, cfg_negative, do_cfg, nag, routed, text_encoder, kept)``;
        ``routed`` is ``(negative, empty)`` row lists when negative attention routing applies.
        """
        from core.inference.prompt_embedding_cache import (
            conditioning_cache_key, generation_prompt_cache,
        )
        from core.inference.negative_attention import routed_negative_prompt, routing_enabled
        from core.keep_hot import discard_resident, is_resident
        from core.inference.custom_sampling import cfg_schedule_peak
        from core.vram_optimization import (
            move_zimage_text_encoder_to_cpu,
            move_zimage_text_encoder_to_gpu,
        )

        routed_text = None
        if routing_enabled(params):
            if not isinstance(prompt, str) or not isinstance(negative_prompt, (str, type(None))):
                raise ValueError("Z-Image negative attention routing requires a single prompt and negative prompt")
            routed_text = routed_negative_prompt({**params, "negative_prompt": negative_prompt or ""})
            # The Negative Prompt leaves CFG's unconditional branch, which encodes "".
            negative_prompt = None
        prompt_key = (prompt,) if isinstance(prompt, str) else tuple(prompt)
        branch_scale = cfg_schedule_peak(
            guidance_scale,
            params.get("cfg_schedule_type", "constant"),
            params.get("cfg_schedule_min", 1.0),
            params.get("cfg_schedule_max"),
        )
        do_cfg = (
            abs(branch_scale - 1.0) > 1e-5
            and abs(branch_scale) > 1e-5
        )
        if do_cfg:
            if negative_prompt is None:
                negative_key = tuple("" for _ in prompt_key)
            elif isinstance(negative_prompt, str):
                negative_key = (negative_prompt,)
            else:
                negative_key = tuple(negative_prompt)
        else:
            negative_key = None

        try:
            nag_scale = float(params.get("nag_scale", 1.0))
        except (TypeError, ValueError):
            nag_scale = 1.0
        nag_active = bool(params.get("nag_enable", False)) and abs(nag_scale - 1.0) > 1e-5
        nag_prompt = (params.get("nag_negative_prompt", "") or "") if nag_active else None
        from core.prompts.prompt_parser import prompt_has_negative_weight
        use_negpip = any(prompt_has_negative_weight(text) for text in
                         (*prompt_key, *(negative_key or ()), nag_prompt or "", routed_text or ""))
        # Runtime quantization restores the CPU source before every request, so its
        # transient GPU copy cannot truthfully satisfy cross-request residency.
        keep_text_encoder = (
            keep_text_encoder
            and text_encoder_quantization in (None, "", "none")
        )
        cache_key = conditioning_cache_key(
            "zimage", model_key, tokenizer, self.device,
            next(text_encoder.parameters()).dtype,
            prompt_key, negative_key, do_cfg, nag_prompt, use_negpip,
            max_sequence_length, text_encoder_quantization,
            getattr(tokenizer, "chat_template", None), routed_text,
        )
        cached, cache_hit = generation_prompt_cache.get(text_encoder, cache_key, self.device)
        was_resident = is_resident(self, "text_encoder", model_key)
        if cache_hit:
            if not keep_text_encoder:
                move_zimage_text_encoder_to_cpu(text_encoder)
                discard_resident(self, "text_encoder")
            return (*cached, text_encoder, keep_text_encoder and was_resident)

        cache_owner = text_encoder
        if text_encoder_quantization not in (None, "", "none") or not was_resident:
            text_encoder = move_zimage_text_encoder_to_gpu(
                text_encoder, text_encoder_quantization,
                cache_owner=self.zimage_components, cache_identity=model_key,
            )
            self.zimage_components["text_encoder"] = text_encoder

        prompt_embeds, negative_embeds, do_cfg = self._zimage_encode_prompt(
            text_encoder, tokenizer, prompt, negative_prompt,
            branch_scale, max_sequence_length, text_encoder_quantization, skip_emphasis=use_negpip,
        )
        nag_embeds = self._zimage_encode_nag_negative(
            text_encoder, tokenizer, params, prompt, max_sequence_length,
            text_encoder_quantization, skip_emphasis=use_negpip,
        )
        routed = None
        if routed_text is not None:
            def encode_rows(text):
                return self._zimage_encode_single(
                    text_encoder, tokenizer, [text] * len(prompt_embeds), max_sequence_length,
                    self._zimage_has_fp8_weights(text_encoder, text_encoder_quantization),
                    next(text_encoder.parameters()).device, skip_emphasis=use_negpip,
                )
            routed = (encode_rows(routed_text), negative_embeds if do_cfg else encode_rows(""))
        result = (prompt_embeds, negative_embeds, do_cfg, nag_embeds, routed)
        generation_prompt_cache.put(cache_owner, cache_key, result)
        if not keep_text_encoder:
            move_zimage_text_encoder_to_cpu(text_encoder)
            discard_resident(self, "text_encoder")
        return (*result, text_encoder, keep_text_encoder)

    def _zimage_encode_single(self, text_encoder, tokenizer, prompts, max_sequence_length,
                              has_fp8_weights, device, *, skip_emphasis=False):
        """Encode a list of prompt strings with the Qwen text encoder (penultimate layer),
        returning a list of per-prompt embeddings masked by their attention mask. Shared
        helper so the NAG-negative prompt uses the exact same encoder path as pos/neg."""
        from core.inference.negpip_zimage import build_zimage_caption_weights
        from core.prompts.prompt_parser import parse_prompt_attention

        formatted = []
        for prompt in prompts:
            clean = ("".join(text for text, _ in parse_prompt_attention(prompt))
                     if any(char in prompt for char in "()[]\\") else prompt)
            messages = [{"role": "user", "content": clean}]
            formatted.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
            ))
        inputs = tokenizer(
            formatted, padding="max_length", max_length=max_sequence_length,
            truncation=True, return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(device)
        masks = inputs.attention_mask.to(device).bool()
        with torch.no_grad():
            if has_fp8_weights:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    embeds = text_encoder(input_ids=input_ids, attention_mask=masks,
                                          output_hidden_states=True).hidden_states[-2]
            else:
                embeds = text_encoder(input_ids=input_ids, attention_mask=masks,
                                      output_hidden_states=True).hidden_states[-2]
        rows = [row[mask] for row, mask in zip(embeds, masks)]
        if not skip_emphasis:
            for index, (text, row) in enumerate(zip(prompts, rows)):
                if any(char in text for char in "()[]\\"):
                    weights = build_zimage_caption_weights(text, tokenizer, row.shape[0], row.device, row.dtype)
                    rows[index] = row * weights[:, None]
        return rows

    @staticmethod
    def _zimage_has_fp8_weights(text_encoder, text_encoder_quantization):
        if not text_encoder_quantization or not text_encoder_quantization.startswith("fp8_"):
            return False
        return any(
            getattr(module, "weight", None) is not None
            and module.weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            for module in text_encoder.modules()
        )

    def _zimage_encode_nag_negative(self, text_encoder, tokenizer, params, prompt,
                                    max_sequence_length, text_encoder_quantization=None, *, skip_emphasis=False):
        """Encode the NAG-negative prompt (only when NAG is active) using the same encoder
        path as the positive/negative prompts. Returns a list of embeddings (one per prompt)
        or None when NAG is off. Gated by nag_enable AND nag_scale>1.
        """
        nag_enable = params.get("nag_enable", False)
        try:
            nag_scale = float(params.get("nag_scale", 1.0))
        except (TypeError, ValueError):
            nag_scale = 1.0
        if not nag_enable or abs(nag_scale - 1.0) <= 1e-5:
            return None
        nag_negative_prompt = params.get("nag_negative_prompt", "")
        if nag_negative_prompt is None:
            nag_negative_prompt = ""

        device = next(text_encoder.parameters()).device
        has_fp8_weights = self._zimage_has_fp8_weights(
            text_encoder, text_encoder_quantization,
        )

        prompt_list = [prompt] if isinstance(prompt, str) else list(prompt)
        nag_neg_list = [nag_negative_prompt for _ in prompt_list]
        print(f"[Z-Image NAG] Encoding NAG-negative prompt (scale={nag_scale})")
        return self._zimage_encode_single(
            text_encoder, tokenizer, nag_neg_list, max_sequence_length, has_fp8_weights, device,
            skip_emphasis=skip_emphasis
        )

    def _zimage_encode_prompt(
        self, text_encoder, tokenizer, prompt, negative_prompt,
        guidance_scale, max_sequence_length, text_encoder_quantization=None, *, skip_emphasis=False,
    ):
        """Encode the positive and optional CFG-negative prompt groups."""
        _t_phase = _time.perf_counter()
        device = next(text_encoder.parameters()).device
        has_fp8_weights = self._zimage_has_fp8_weights(
            text_encoder, text_encoder_quantization,
        )
        prompt_list = [prompt] if isinstance(prompt, str) else list(prompt)
        do_classifier_free_guidance = (
            abs(guidance_scale - 1.0) > 1e-5 and abs(guidance_scale) > 1e-5
        )

        print(f"[Z-Image] Encoding prompt with Text Encoder on {device}")
        prompt_embeds_list = self._zimage_encode_single(
            text_encoder, tokenizer, prompt_list, max_sequence_length,
            has_fp8_weights, device, skip_emphasis=skip_emphasis,
        )
        negative_prompt_embeds_list = []
        if do_classifier_free_guidance:
            if negative_prompt is None:
                negative_prompt = ["" for _ in prompt_list]
            elif isinstance(negative_prompt, str):
                negative_prompt = [negative_prompt]
            negative_prompt_embeds_list = self._zimage_encode_single(
                text_encoder, tokenizer, list(negative_prompt), max_sequence_length,
                has_fp8_weights, device, skip_emphasis=skip_emphasis,
            )

        print(f"[Z-Image] Text encoding complete: {len(prompt_embeds_list)} prompts encoded")

        generation_timer.add("text_encode", _time.perf_counter() - _t_phase)
        return prompt_embeds_list, negative_prompt_embeds_list, do_classifier_free_guidance

    def _zimage_prepare_style_reference(self, vae, style_image, height: int, width: int,
                                        device, generator=None):
        """VAE-encode a style reference image to the SAME (non-packed) latent shape used by
        the Z-Image denoising loop's own ``latents`` tensor -- ``(1, C, H_lat, W_lat)`` -- using
        the identical encode path as img2img/inpaint's own init-image encoding (encoder ->
        quant_conv -> mean/logvar reparameterize -> normalisation). Returns a float32 tensor
        (the "clean" x0 reference latent, re-noised per-step by ``_zimage_style_step``)."""
        import numpy as np
        from PIL import Image as PILImage

        if style_image.mode != "RGB":
            style_image = style_image.convert("RGB")
        if style_image.size != (width, height):
            style_image = style_image.resize((width, height), PILImage.Resampling.LANCZOS)
        image_array = np.array(style_image).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)  # HWC -> BCHW
        image_tensor = image_tensor * 2.0 - 1.0
        image_tensor = image_tensor.to(device=device, dtype=vae.dtype)

        with torch.no_grad():
            from core.models.components.spatial_swap import encode_image
            ref_x0 = encode_image(vae, image_tensor, generator=generator)
        return ref_x0.float()

    def _zimage_style_triple(self, style_dict: Dict[str, Any], vae, height: int, width: int,
                              device, generator, seed, ref_index: int = 0):
        """Build a single ``(StyleTransferConfig, ref_x0, eps_ref)`` triple from one
        ``style_transfer`` dict.

        ``axes_dims`` is filled in from ``core.models.zimage_transformer.ROPE_AXES_DIMS``,
        Z-Image's RoPE axis split (t, h, w) = (32, 48, 48) -- the SAME axis layout Krea2 uses, so
        the shared ``frequency_scale_vector`` real-valued per-head-dim scale curve applies
        UNCHANGED even though Z-Image's RoPE is implemented via complex ``view_as_complex``
        multiplication rather than Krea2's real cos/sin pairs: ``apply_rotary_emb`` here rotates
        each adjacent-slot ``(2i, 2i+1)`` real pair by one complex frequency, and a uniform real
        scale applied to a real-valued tensor AFTER that rotation is just a per-channel magnitude
        scale -- it doesn't care whether the rotation was expressed as a 2x2 real matrix or a
        complex multiply, only that both slots of a rotary pair get the SAME scale. The
        ``repeat_interleave(2)`` pairing in ``frequency_scale_vector`` exactly matches Z-Image's
        own ``view_as_complex(x.reshape(..., -1, 2))`` pairing (adjacent real slots), so no
        ones-vector fallback is needed here (unlike architectures whose RoPE axis order can't be
        cleanly recovered).

        ``ref_index`` decorrelates the fixed re-noising noise tensor across multiple simultaneous
        references (each ref would otherwise draw the EXACT same ``eps_ref`` from the
        ``seed+991`` offset, since that offset does not depend on which reference is being
        prepared). ``ref_index=0`` (the default, used by the single-ref path) reproduces the
        pre-multi-ref ``seed+991`` offset exactly. The VAE reparameterization noise inside
        ``_zimage_prepare_style_reference`` needs no separate decorrelation: it consumes the
        SAME shared ``generator`` object passed in by the caller, whose state naturally advances
        (and thus decorrelates) across successive per-ref calls."""
        from diffusers.utils.torch_utils import randn_tensor
        from core.inference.reference_style import style_config_from_dict
        from core.models.zimage_transformer import ROPE_AXES_DIMS

        cfg = style_config_from_dict(style_dict)
        cfg.axes_dims = tuple(ROPE_AXES_DIMS)

        ref_x0 = self._zimage_prepare_style_reference(
            vae, style_dict["image"], height, width, device, generator=generator
        )

        ref_seed = None if seed is None or seed < 0 else (int(seed) + 991 + ref_index) % (2 ** 32)
        ref_generator = torch.Generator(device=device).manual_seed(ref_seed) if ref_seed is not None else None
        eps_ref = randn_tensor(ref_x0.shape, generator=ref_generator, device=device, dtype=ref_x0.dtype)
        return cfg, ref_x0, eps_ref

    def _zimage_style_config(self, params: Dict[str, Any], vae, height: int, width: int,
                              device, generator=None):
        """Build a ``(StyleTransferConfig, ref_x0, eps_ref)`` triple from
        ``params["style_transfer"]`` (assembled by
        ``generation_utils.process_controlnet_configs``), or ``(None, None, None)`` when no
        style reference is attached (byte-identical default path -- the caller never installs
        ``transformer._style_ctx`` in that case). Single-reference path, BYTE-IDENTICAL to the
        pre-multi-ref implementation (delegates to ``_zimage_style_triple`` with ``ref_index=0``,
        which reproduces the original ``seed+991`` re-noising offset exactly)."""
        style_dict = params.get("style_transfer")
        if not style_dict or not style_dict.get("image"):
            return None, None, None

        seed = params.get("seed", -1)
        return self._zimage_style_triple(style_dict, vae, height, width, device, generator, seed, ref_index=0)

    def _zimage_style_configs(self, params: Dict[str, Any], vae, height: int, width: int,
                               device, generator=None):
        """Build the full style-transfer configuration for Z-Image generation, covering both
        the single-reference path (legacy ``(style_cfg, style_ref_x0, style_eps_ref)`` triple,
        exactly as ``_zimage_style_config`` would return) and the multi-reference path
        (``style_refs``, a list of per-ref triples, populated ONLY when
        ``params["style_transfers"]`` has more than one entry). A single-entry
        ``style_transfers`` list is intentionally routed through the single-ref triple instead
        (``style_refs`` stays ``None``), so the pre-multi-ref code path executes
        byte-identically end to end.

        Returns ``(style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode)``.
        """
        style_list = params.get("style_transfers")
        if style_list and len(style_list) > 1:
            seed = params.get("seed", -1)
            combine_mode = str(params.get("style_combine_mode", "stack") or "stack")
            refs = []
            for idx, style_dict in enumerate(style_list):
                if not style_dict or not style_dict.get("image"):
                    continue
                refs.append(self._zimage_style_triple(
                    style_dict, vae, height, width, device, generator, seed, ref_index=idx
                ))
            if len(refs) > 1:
                return None, None, None, refs, combine_mode
            if len(refs) == 1:
                cfg, x0, eps = refs[0]
                return cfg, x0, eps, None, combine_mode
            return None, None, None, None, combine_mode

        style_cfg, style_ref_x0, style_eps_ref = self._zimage_style_config(
            params, vae, height, width, device, generator=generator
        )
        return style_cfg, style_ref_x0, style_eps_ref, None, "stack"

    def _zimage_style_step(
        self, transformer, style_cfg, style_ref_x0, style_eps_ref,
        t, sigma_now, latents, prompt_embeds_list, negative_prompt_embeds_list,
        apply_cfg: bool, guidance_scale: float, has_fp8_weights: bool,
        step_idx: int, num_inference_steps: int,
        style_refs=None, style_combine_mode: str = "stack",
        alignment_noise=None,
    ):
        """One style-active denoise step for Z-Image: bypasses the batched
        ``[negative; positive(; nag_negative)]`` CFG fast path entirely for this step (mirrors
        FLUX.2's ``_flux2_style_step``, the closest architectural precedent for a training-free
        style-transfer two-pass loop). A REF capture forward (the style reference re-noised to
        the CURRENT sigma, using the SAME ``x_t = (1-sigma)*x0 + sigma*eps`` convention this
        loop's own img2img/inpaint noising uses, ``sigma = t/1000``) stashes post-RoPE
        image-token (PREFIX) Q/K/V per joint block; the COND forward then reads/injects them.
        The UNCOND forward (when CFG is active) is ALWAYS run with the style context disarmed
        (untouched), matching the Krea2/FLUX.2 wiring. NAG, NegPip and FBCache are bypassed for
        this step -- mutually exclusive with style transfer (same reasoning as FLUX.2: FBCache
        additionally needs full-generation-level exclusion since a cache hit skips layers[1:]
        and would desync the per-block style store across steps -- enforced by the caller,
        ``_zimage_denoising_loop``, disabling FBCache for the whole generation whenever style
        transfer is requested). Block Swap still applies unchanged since the transformer's own
        ``forward()`` layer loop (and its ``_block_offloader`` calls) runs exactly the same way
        for these calls as for the normal batched path.

        ``style_refs`` (optional, multi-reference): a list of ``(StyleTransferConfig, ref_x0,
        ref_eps)`` triples, one per reference image, each keeping its OWN config (block_range,
        strengths, freq curve, step gating). Only consulted when it has 2+ entries -- callers
        route ``len(style_refs) <= 1`` through the ``style_cfg``/``style_ref_x0``/
        ``style_eps_ref`` single-ref path below instead (untouched), so single-ref behavior stays
        byte-identical. ``style_combine_mode`` selects how the N refs combine ("stack" or
        "common_concept", see ``core.inference.reference_style.inject_kv_multi``).

        Returns the final signed noise_pred (``-model_output.squeeze(2)``, same convention the
        non-style branch produces) ready for ``scheduler.step``.
        """
        time_scale = float(self.zimage_components["scheduler"].config.num_train_timesteps)
        from core.inference.reference_style import StyleContext

        batch_size = len(prompt_embeds_list)
        input_dtype = torch.bfloat16 if has_fp8_weights else next(transformer.parameters()).dtype
        timestep = t.expand(latents.shape[0]).to(input_dtype)
        timestep = (time_scale - timestep) / time_scale

        latents_list = list(latents.to(input_dtype).unsqueeze(2).unbind(dim=0))

        def _forward(x_list, cap_list, exposure_noise=None):
            from core.models.zimage_vae_alignment import noise_kwargs
            kwargs = noise_kwargs(transformer, alignment_noise if exposure_noise is None else exposure_noise,
                                  len(x_list))
            with torch.no_grad():
                if has_fp8_weights:
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        return transformer(x_list, timestep, cap_list, **kwargs)[0]
                return transformer(x_list, timestep, cap_list, **kwargs)[0]

        try:
            if style_refs is not None and len(style_refs) > 1:
                # Multi-reference (N>1): one capture forward PER reference (each skipped if not
                # step-active this step, mirroring the single-ref ``is_step_active`` gate applied
                # per-ref instead of globally), then a single StyleContext holding the full
                # ``refs`` list for the conditional forward. len(style_refs) <= 1 is NEVER routed
                # here by the caller (see docstring) so this branch does not affect single-ref
                # behavior at all.
                active_refs = []
                for cfg_i, x0_i, eps_i in style_refs:
                    if not cfg_i.is_step_active(step_idx, num_inference_steps):
                        continue
                    ref_t_i = (1.0 - sigma_now) * x0_i + sigma_now * eps_i
                    progress_i = cfg_i.step_progress(step_idx, num_inference_steps)
                    # Per-item lists: the reference image is IDENTICAL (same ref) for every batch
                    # item, only the caption differs -- exactly how the target's own ``latents``
                    # are shared across the pos/neg/nag groups in the normal batched path.
                    ref_item_i = ref_t_i[0].to(input_dtype).unsqueeze(1)  # (C, 1, H, W)
                    ref_list_i = [ref_item_i for _ in range(batch_size)]

                    capture_ctx_i = StyleContext(mode="capture", config=cfg_i, progress=progress_i)
                    transformer._style_ctx = capture_ctx_i
                    _forward(ref_list_i, prompt_embeds_list, eps_i)
                    active_refs.append((capture_ctx_i.store, cfg_i))

                if active_refs:
                    overall_progress = active_refs[0][1].step_progress(step_idx, num_inference_steps)
                    inject_ctx = StyleContext(
                        mode="inject", config=active_refs[0][1], refs=active_refs,
                        combine_mode=style_combine_mode, progress=overall_progress,
                    )
                    transformer._style_ctx = inject_ctx
                    cond_out = _forward(latents_list, prompt_embeds_list)
                else:
                    cond_out = _forward(latents_list, prompt_embeds_list)
            else:
                ref_t = (1.0 - sigma_now) * style_ref_x0 + sigma_now * style_eps_ref
                progress = style_cfg.step_progress(step_idx, num_inference_steps)

                # Per-item lists: the reference image is IDENTICAL (same style ref) for every
                # batch item, only the caption differs -- exactly how the target's own
                # ``latents`` are shared across the pos/neg/nag groups in the normal batched path
                # (repeat, not distinct content).
                ref_item = ref_t[0].to(input_dtype).unsqueeze(1)  # (C, 1, H, W)
                ref_list = [ref_item for _ in range(batch_size)]

                capture_ctx = StyleContext(mode="capture", config=style_cfg, progress=progress)
                transformer._style_ctx = capture_ctx
                _forward(ref_list, prompt_embeds_list, style_eps_ref)

                inject_ctx = StyleContext(mode="inject", config=style_cfg, store=capture_ctx.store, progress=progress)
                transformer._style_ctx = inject_ctx
                cond_out = _forward(latents_list, prompt_embeds_list)
        finally:
            transformer._style_ctx = None
            # Defense-in-depth: if a style forward raised after stamping but before
            # the transformer's own end-of-forward clear, the per-layer attention
            # _style_ctx/block_idx would be left stale. With transformer._style_ctx
            # now None a subsequent forward skips both stamping AND clearing, so a
            # stale per-layer ctx could otherwise fire on a later (even style-off)
            # generation. Clear the per-layer attention ctx here too.
            for _layer in getattr(transformer, "layers", []):
                _attn = getattr(_layer, "attention", None)
                if _attn is not None:
                    _attn._style_ctx = None
                    _attn.block_idx = None

        # --- CFG-decoupled style guidance (single-ref only) ---
        # Disabled by default (style_guidance_scale None/<=0, or the multi-ref
        # path -- style_refs with 2+ entries is out of scope here): this block is
        # skipped entirely and cond_out stays exactly the styled cond prediction
        # above -- byte-identical to before this feature (zero extra forwards).
        # Enabled (>0), single-ref, AND CFG is actually being applied this step
        # (apply_cfg -- with no uncond pred there is nothing to decouple style
        # from): run one more forward -- the SAME latents_list/prompt_embeds_list
        # as the styled cond_out above -- but with transformer._style_ctx already
        # cleared by the finally block above (and the per-layer ctx/block_idx
        # reset alongside it), so this is a plain no-style cond forward (cond_ns).
        # Z-Image's own combine below is:
        #   noise_pred = neg + guidance_scale * (pos - neg)
        # Rewriting the cond term to pos' = cond_ns + (lambda/guidance_scale) *
        # (cond_s - cond_ns) makes that SAME combine reproduce the
        # style-guidance target:
        #   neg + guidance_scale*(pos' - neg)
        # = neg + guidance_scale*(cond_ns-neg) + guidance_scale*(lambda/guidance_scale)*(cond_s-cond_ns)
        # = neg + guidance_scale*(cond_ns - neg) + lambda*(cond_s - cond_ns)
        # -- prompt guidance stays at guidance_scale (this step's, already resolved
        # by the caller's CFG-truncation schedule before this function was
        # called), style strength is lambda, decoupled from guidance_scale, exactly
        # like the SDXL/Anima prototypes. FBCache is already forced off for the
        # whole generation whenever style transfer is active (see
        # ``_zimage_denoising_loop``), so this extra forward cannot desync a
        # cache. Guarded on guidance_scale > 1e-6 (else this block is skipped and
        # cond_out is used as-is, i.e. the plain styled-cond pass).
        style_guidance_active = (
            style_cfg is not None
            and not (style_refs is not None and len(style_refs) > 1)
            and style_cfg.style_guidance_scale is not None
            and style_cfg.style_guidance_scale > 0
            and apply_cfg
            and guidance_scale > 1e-6
        )
        cond_ns_out = None
        if style_guidance_active:
            cond_ns_out = _forward(latents_list, prompt_embeds_list)

        if apply_cfg:
            uncond_out = _forward(latents_list, negative_prompt_embeds_list)
            combined = []
            for j in range(batch_size):
                neg = uncond_out[j].float()
                pos = cond_out[j].float()
                if style_guidance_active:
                    pos_ns = cond_ns_out[j].float()
                    lam = style_cfg.style_guidance_scale
                    pos = pos_ns + (lam / guidance_scale) * (pos - pos_ns)
                combined.append(neg + guidance_scale * (pos - neg))
            noise_pred = torch.stack(combined, dim=0)
        else:
            noise_pred = torch.stack([o.float() for o in cond_out], dim=0)

        return -noise_pred.squeeze(2)

    @staticmethod
    def _zimage_routing_state(value, params, device):
        """``RoutedCaptions`` for one conditioning segment (its 6th item), or None."""
        routed = value[5] if len(value) > 5 else None
        if routed is None:
            return None
        from core.inference.negative_attention import routing_alpha
        from core.models.zimage_negative_attention import RoutedCaptions
        negative, null, weights = move_conditioning(routed, device)
        return RoutedCaptions(negative, null, routing_alpha(params), weights)

    def _zimage_routed_step(self, transformer, routed, latents, timestep, captions, uncond_captions,
                            apply_cfg, guidance_scale, has_fp8_weights, exposure_noise,
                            negpip_rows, banks, step):
        """One step with negative attention routing: the CFG pair runs as two forwards
        (empty-prompt row plain, positive row routed), each with its own FBCache bank.
        Returns the signed noise_pred, as the batched path does."""
        from contextlib import nullcontext
        from core.models.zimage_transformer import ZImageAttention
        from core.models.zimage_vae_alignment import noise_kwargs

        dtype = torch.bfloat16 if has_fp8_weights else next(transformer.parameters()).dtype
        attached = getattr(transformer, "_fbcache", None)

        def forward(text, weight_rows, bank, armed):
            x_list = list(latents.to(dtype).unsqueeze(2).unbind(dim=0))
            if negpip_rows is not None:
                transformer._negpip_request = {"weight_rows": weight_rows or [None] * len(text)}
            transformer._fbcache = bank
            if bank is not None:
                transformer._fbcache_step = step
            autocast = (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
                        if has_fp8_weights else nullcontext())
            try:
                with torch.no_grad(), autocast, armed:
                    out = transformer(x_list, timestep, text,
                                      **noise_kwargs(transformer, exposure_noise, len(x_list)))[0]
            finally:
                if negpip_rows is not None:
                    transformer._negpip_request = None
                    ZImageAttention._negpip_ctx = None
                transformer._fbcache = attached
            return torch.stack([o.float() for o in out], dim=0)

        rows, uncond_rows = negpip_rows or (None, None)
        cond = forward(captions, rows, banks[1],
                       routed.armed(transformer) if routed is not None else nullcontext())
        if not apply_cfg:
            return -cond.squeeze(2)
        uncond = forward(uncond_captions, uncond_rows, banks[0], nullcontext())
        return -(uncond + guidance_scale * (cond - uncond)).squeeze(2)

    def _zimage_denoising_loop(
        self, transformer, scheduler, prompt_embeds_list, negative_prompt_embeds_list,
        height, width, num_inference_steps, guidance_scale, do_classifier_free_guidance,
        generator, progress_callback, step_callback,
        init_latents: Optional[torch.Tensor] = None,
        timesteps_override: Optional[torch.Tensor] = None,
        mask_latent: Optional[torch.Tensor] = None,
        original_latents: Optional[torch.Tensor] = None,
        init_noise: Optional[torch.Tensor] = None,
        spectrum_params: Optional[Dict[str, Any]] = None,
        nag_negative_embeds_list: Optional[List[torch.Tensor]] = None,
        nag_params: Optional[Dict[str, Any]] = None,
        style_cfg=None,
        style_ref_x0: Optional[torch.Tensor] = None,
        style_eps_ref: Optional[torch.Tensor] = None,
        style_refs=None,
        style_combine_mode: str = "stack",
        conditioning_schedule=None,
    ):
        """
        Stage 2: Denoising Loop for Z-Image
        Runs the transformer denoising loop with flow matching.
        Transformer is on GPU when this is called, and will be moved to CPU after.

        Args:
            init_latents: Optional initial latents for img2img/inpaint (already noised)
            timesteps_override: Optional timesteps for img2img/inpaint (partial timesteps from t_start)
            mask_latent: Optional mask for inpainting (1 = inpaint, 0 = keep original)
            original_latents: Optional original unnoised latents for inpaint blending
            style_refs: Optional multi-reference (N>1) list of ``(StyleTransferConfig, ref_x0,
                ref_eps)`` triples -- see ``_zimage_style_step``'s docstring. Only consulted when
                it has 2+ entries; ``style_cfg``/``style_ref_x0``/``style_eps_ref`` drive the
                (untouched) single-ref path otherwise.
            style_combine_mode: "stack" or "common_concept", see
                ``core.inference.reference_style.inject_kv_multi``.

        Returns:
            latents: Denoised latents (torch.Tensor)
        """
        time_scale = float(scheduler.config.num_train_timesteps)
        _t_phase = _time.perf_counter()
        # Use self.device instead of transformer device (Block Swap may have weights on CPU)
        device = torch.device(self.device)

        print(f"[Z-Image] Starting denoising loop on {device}")

        vae = self.zimage_components["vae"]
        if getattr(vae, "spatial_scale_factor", None) is not None:
            vae_scale_factor = vae.spatial_scale_factor
        elif hasattr(vae, "config") and hasattr(vae.config, "block_out_channels"):
            vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
        else:
            vae_scale_factor = 8
        vae_scale = vae_scale_factor * 2

        height_latent = 2 * (int(height) // vae_scale)
        width_latent = 2 * (int(width) // vae_scale)
        batch_size = len(prompt_embeds_list)
        channels = (vae.config.latent_channels if getattr(transformer, "vae_latent_bridge", None) is not None
                    else transformer.in_channels)
        shape = (batch_size, channels, height_latent, width_latent)

        # Initialize latents (use init_latents if provided for img2img, otherwise random for txt2img)
        if init_latents is not None:
            latents = init_latents.to(device=device, dtype=torch.float32)
            print(f"[Z-Image] Starting from noised input image latents (img2img)")
        else:
            latents = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
            from core.inference.initial_noise import perturb
            latents = perturb(latents)
            print(f"[Z-Image] Starting from random latents (txt2img)")
        exposure_noise = latents.detach().clone() if init_latents is None else init_noise
        from core.models.zimage_vae_alignment import noise_kwargs
        noise_kwargs(transformer, exposure_noise, batch_size)

        if timesteps_override is not None:
            timesteps = timesteps_override
        else:
            timesteps = prepare_schedule(scheduler, num_inference_steps,
                                         latents.shape[2], latents.shape[3], device)

        # Detect a legacy FP8 CAST (check once before loop).
        #
        # ``float8_weight_linear_count`` is the shared spelling of exactly this
        # question -- plain ``nn.Linear`` modules whose ``weight`` already holds
        # float8, which is what ``_quantize_transformer`` / the legacy in-place
        # FP8 path leaves behind. It deliberately does NOT count ``Fp8Linear`` /
        # ``Int8Linear``: those are weight-only quantized MODULES that dequantize
        # (or run W8A8) inside their own forward, so they need no autocast and
        # counting them here would switch it on for a checkpoint that does not
        # want it. Using the helper also keeps this loop off the LoRA-target
        # ``isinstance(x, nn.Linear)`` trap list, which it is not an instance of
        # but is indistinguishable from by a source scan.
        from core.models.common.int8_runtime_quantize import (
            already_weight_only_quantized, float8_weight_linear_count,
        )
        has_fp8_weights = bool(float8_weight_linear_count(transformer))
        if has_fp8_weights:
            print(f"[Z-Image] Detected FP8-cast Transformer weights "
                  f"({float8_weight_linear_count(transformer)} nn.Linear layer(s))")
            print(f"[Z-Image] Will use autocast for mixed precision inference")
        else:
            owned = already_weight_only_quantized(transformer)
            if owned:
                print(f"[Z-Image] Transformer is weight-only quantized "
                      f"({owned} Int8Linear/Fp8Linear layer(s); no autocast needed -- each "
                      f"layer produces the activation dtype itself)")
            else:
                print(f"[Z-Image] Transformer not quantized (BF16 inference)")

        # Spectrum output-mode acceleration: forecast the per-step (post-CFG) velocity
        # on skip steps to avoid the transformer evaluation. Output mode only (block mode
        # is U-Net-specific). Disabled for too-few steps.
        spectrum = None
        if spectrum_params is not None:
            from core.inference.spectrum_forecaster import build_output_forecaster
            spectrum = build_output_forecaster(spectrum_params, len(timesteps), label="Z-Image")

        # Training-free reference-style transfer: active only when a style reference was
        # attached (style_cfg is not None -- built by ``_zimage_style_config``, byte-identical
        # no-op otherwise). ``style_multi_active`` covers the multi-reference (N>1) path built by
        # ``_zimage_style_configs`` -- ``style_cfg``/``style_refs`` are mutually exclusive (never
        # both set), so this OR simply widens the "style transfer is on" gate to cover both.
        style_active_single = style_cfg is not None and style_ref_x0 is not None and style_eps_ref is not None
        style_multi_active = style_refs is not None and len(style_refs) > 1
        style_active = style_active_single or style_multi_active

        # First Block Cache (FBCache): dynamic per-step residual reuse. Mutually exclusive with:
        #   (a) Spectrum -- both target the same trajectory redundancy; combining compounds error.
        #   (b) Block Swap -- a cache hit skips layers[1:], which would desync the block-swap
        #       rotation (the offloader expects every layer to run each step).
        #   (c) Style transfer -- a cache hit skips layers[1:], which would desync the per-block
        #       style store (the style hook needs EVERY joint layer to run its capture+inject pair
        #       every active step, and a cache hit would silently reuse a stale non-style residual).
        # FBCache runs only when ALL THREE are off. CFG is BATCHED here (one transformer forward per
        # step over the whole [neg; pos(; nag)] batch), so a SINGLE FirstBlockCache instance is
        # correct: the first-block residual and cached full residual span the entire batch and the
        # same batch layout recurs every step.
        from core.inference.fbcache import build_fbcache, fbcache_active
        fbcache = None
        if spectrum_params is not None and fbcache_active(spectrum_params):
            _fb_bs = bool(spectrum_params.get("enable_block_swap", False)) and \
                int(spectrum_params.get("blocks_to_swap", 0)) > 0
            if spectrum is not None:
                print("[FBCache] Z-Image disabled: Spectrum is enabled (same redundancy target)")
            elif _fb_bs:
                print("[FBCache] Z-Image disabled: Block Swap is enabled (layer skip desyncs rotation)")
            elif style_active:
                print("[FBCache] Z-Image disabled: Style transfer is enabled (layer skip desyncs the per-block style store)")
            else:
                fbcache = build_fbcache(spectrum_params, label="Z-Image")
        # Ensure no stale cache leaks into this forward stream.
        if hasattr(transformer, "_fbcache"):
            transformer._fbcache = None

        # NAG (Normalized Attention Guidance) setup. Active only when a nag-negative
        # embedding list was provided (nag_enable AND nag_scale>1, resolved at encode time).
        # When inactive, nag_negative_embeds_list is None and the loop is byte-identical.
        from core.inference.nag_dit import nag_active as _nag_active_fn
        _nag_p = nag_params or {}
        try:
            nag_scale = float(_nag_p.get("nag_scale", 1.0))
        except (TypeError, ValueError):
            nag_scale = 1.0
        nag_on = _nag_active_fn(_nag_p.get("nag_enable", False), nag_scale,
                                nag_negative_embeds_list)
        if nag_on:
            nag_tau = float(_nag_p.get("nag_tau", 2.5))
            nag_alpha = float(_nag_p.get("nag_alpha", 0.25))
            print(f"[Z-Image NAG] Active: scale={nag_scale}, tau={nag_tau}, alpha={nag_alpha}")
        # Ensure any stale request is cleared before the loop.
        if hasattr(transformer, "_nag_request"):
            transformer._nag_request = None

        conditioning = conditioning_schedule.cursor() if conditioning_schedule is not None else None
        if conditioning is None:
            raw = nag_params or {}
            texts = tuple(raw.get(key) or "" for key in ("prompt", "negative_prompt", "nag_negative_prompt"))
            texts = tuple(text[0] if isinstance(text, list) and text else text for text in texts)
            rows = self._zimage_negpip_rows(
                self.zimage_components.get("tokenizer"), texts,
                prompt_embeds_list, negative_prompt_embeds_list, nag_negative_embeds_list,
            )
            negpip_on = rows is not None
        else:
            rows = move_conditioning(conditioning.current[4], device)
            negpip_on = any(value[4] is not None for value in conditioning_schedule.values)
        negpip_pos_rows, negpip_neg_rows, negpip_nag_rows = rows or (None, None, None)
        if hasattr(transformer, "_negpip_request"):
            transformer._negpip_request = None

        # Negative attention routing: a routed row carries extra caption tokens, so every
        # step runs the CFG pair as two forwards, each with its own FBCache bank.
        routing_on = conditioning is not None and any(
            len(value) > 5 and value[5] is not None for value in conditioning_schedule.values)
        routed = routed_fbcache = None
        if routing_on:
            if nag_on:
                raise ValueError("Z-Image negative attention routing cannot be combined with NAG")
            if style_active:
                raise ValueError("Z-Image negative attention routing cannot be combined with style transfer")
            routed = self._zimage_routing_state(conditioning.current, nag_params, device)
            if fbcache is not None:
                routed_fbcache = build_fbcache(spectrum_params, label="Z-Image routed")

        # Attach the FBCache to the transformer for the whole loop (None -> forward unchanged).
        if fbcache is not None:
            transformer._fbcache = fbcache

        # Denoising loop with progress callback
        # Note: Heun scheduler generates 2*steps-1 timesteps (39 for 20 steps)
        # We normalize progress to user-requested num_inference_steps for UI consistency
        timestep_scalars = snapshot_schedule_scalars(timesteps)
        normalized_timestep_scalars = snapshot_schedule_scalars(
            (time_scale - timesteps) / time_scale
        )
        for i, t in enumerate(timesteps):
            t_scalar = timestep_scalars[i]
            if self.cancel_requested:
                print("[Z-Image] Generation cancelled by user")
                raise GenerationCancelled("Generation cancelled by user")
            # Skip last step if t=0 (flow matching termination)
            if t_scalar == 0 and i == len(timesteps) - 1:
                print(f"[Z-Image] Step {i+1}/{len(timesteps)} | t={t_scalar:.2f} | Skipping last step (flow matching termination)")
                continue

            if conditioning is not None and conditioning.advance(i, spectrum, fbcache, routed_fbcache):
                current = move_conditioning(conditioning.current, device)
                (prompt_embeds_list, negative_prompt_embeds_list, _,
                 nag_negative_embeds_list, rows) = current[:5]
                negpip_pos_rows, negpip_neg_rows, negpip_nag_rows = rows or (None, None, None)
                if routing_on:
                    routed = self._zimage_routing_state(current, nag_params, device)

            normalized_step = int((i / len(timesteps)) * num_inference_steps)

            # step_callback fires before the model forward so step-range LoRA
            # hooks see the next step index correctly. progress_callback (which
            # carries the preview payload) is deferred until after the forward
            # so we can hand it pred_x0 in addition to the raw latents.
            if step_callback:
                step_callback(normalized_step, num_inference_steps)

            # Normalize timestep to [0, 1]
            timestep = t.expand(latents.shape[0])
            timestep = (time_scale - timestep) / time_scale
            t_norm = normalized_timestep_scalars[i]

            # Dynamic CFG rises from the noisy first step toward the configured
            # clean-end scale. Z-Image's model time t_norm already runs 0 -> 1.
            from core.inference.custom_sampling import calculate_dynamic_cfg
            cfg_params = spectrum_params or {}
            current_guidance_scale = calculate_dynamic_cfg(
                sigma=1.0 - float(t_norm),
                sigma_max=1.0,
                cfg_base=float(guidance_scale),
                cfg_schedule_type=str(cfg_params.get("cfg_schedule_type", "constant")),
                cfg_schedule_min=float(cfg_params.get("cfg_schedule_min", 1.0) or 1.0),
                cfg_schedule_max=cfg_params.get("cfg_schedule_max"),
                cfg_schedule_power=float(cfg_params.get("cfg_schedule_power", 2.0) or 2.0),
                denoise_progress=i / max(len(timesteps) - 1, 1),
            )
            # Legacy truncation remains a final hard gate after the schedule.
            cfg_truncation = 1.0  # Z-Image default
            if do_classifier_free_guidance and cfg_truncation is not None and float(cfg_truncation) <= 1:
                if t_norm > cfg_truncation:
                    current_guidance_scale = 1.0  # Set to 1.0 (no CFG) instead of 0.0

            # Apply CFG when guidance_scale is not 1.0 (consistent with SD/SDXL)
            apply_cfg = do_classifier_free_guidance and abs(current_guidance_scale - 1.0) > 1e-5

            # Training-free reference-style transfer: bypasses the batched
            # [negative;positive(;nag_negative)] CFG fast path (and Spectrum/NAG/NegPip/FBCache)
            # entirely for this step -- see ``_zimage_style_step``'s docstring. Takes priority over
            # Spectrum's skip-step forecast since a forecast has no attention to inject style into.
            # Multi-reference (N>1): active this step when ANY of the N refs is step-active (each
            # ref's own ``is_step_active`` gate, mirroring the single-ref check applied per-ref
            # instead of globally) -- when none are active, this step falls through to the normal
            # batched path below exactly like the single-ref "step outside range" case does.
            if style_multi_active:
                style_active_step = any(
                    cfg_i.is_step_active(normalized_step, num_inference_steps) for _s, cfg_i in style_refs
                )
            elif style_active_single:
                style_active_step = style_cfg.is_step_active(normalized_step, num_inference_steps)
            else:
                style_active_step = False

            # Spectrum: forecast the post-CFG velocity on skip steps (skip transformer + CFG)
            spectrum_skip = not style_active_step and spectrum is not None and not spectrum.is_anchor(i)
            if style_active_step:
                noise_pred = self._zimage_style_step(
                    transformer, style_cfg, style_ref_x0, style_eps_ref,
                    t, t_scalar / time_scale, latents,
                    prompt_embeds_list, negative_prompt_embeds_list,
                    apply_cfg, current_guidance_scale, has_fp8_weights,
                    normalized_step, num_inference_steps,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                    alignment_noise=exposure_noise,
                )
                if spectrum is not None:
                    spectrum.record(i, noise_pred)
            elif spectrum_skip:
                noise_pred = spectrum.forecast(i)
            elif routing_on:
                noise_pred = self._zimage_routed_step(
                    transformer, routed, latents, timestep, prompt_embeds_list, negative_prompt_embeds_list,
                    apply_cfg, current_guidance_scale, has_fp8_weights, exposure_noise,
                    (negpip_pos_rows, negpip_neg_rows) if negpip_on else None, (fbcache, routed_fbcache), i,
                )
                if spectrum is not None:
                    spectrum.record(i, noise_pred)
            else:
                if has_fp8_weights:
                    # FP8 quantized: use BF16 input (autocast will handle conversion)
                    input_dtype = torch.bfloat16
                else:
                    # Normal case: use transformer's dtype
                    transformer_dtype = next(transformer.parameters()).dtype
                    input_dtype = transformer_dtype

                # NAG batch layout: when active, append the nag-negative caption group so
                # its captions evolve through the blocks. Image latents are duplicated for
                # that group (identical image, different caption -> guidance driver).
                #   CFG on  -> groups [neg, pos, nag_neg]   (repeat x3, NAG on cond only)
                #   CFG off -> groups [pos, nag_neg]        (repeat x2, NAG on pos)
                nag_this_step = nag_on
                # NegPip: assemble the signed weight rows in the SAME batch order as
                # prompt_embeds_model_input (one row per caption item). Each context uses its own
                # signed weights: pos subtracts, neg (uncond) re-affirms via double-negative.
                negpip_rows_this_step = None
                if apply_cfg:
                    if nag_this_step:
                        latent_model_input = latents.to(input_dtype).repeat(3, 1, 1, 1)
                        prompt_embeds_model_input = (
                            negative_prompt_embeds_list + prompt_embeds_list
                            + nag_negative_embeds_list
                        )
                        timestep_model_input = timestep.repeat(3)
                        if negpip_on:
                            negpip_rows_this_step = (
                                (negpip_neg_rows or [None] * len(negative_prompt_embeds_list))
                                + (negpip_pos_rows or [None] * len(prompt_embeds_list))
                                + (negpip_nag_rows or [None] * len(nag_negative_embeds_list))
                            )
                    else:
                        latent_model_input = latents.to(input_dtype).repeat(2, 1, 1, 1)
                        # CFG input order: [negative, positive] (consistent with SD/SDXL)
                        prompt_embeds_model_input = negative_prompt_embeds_list + prompt_embeds_list
                        timestep_model_input = timestep.repeat(2)
                        if negpip_on:
                            negpip_rows_this_step = (
                                (negpip_neg_rows or [None] * len(negative_prompt_embeds_list))
                                + (negpip_pos_rows or [None] * len(prompt_embeds_list))
                            )
                else:
                    if nag_this_step:
                        latent_model_input = latents.to(input_dtype).repeat(2, 1, 1, 1)
                        prompt_embeds_model_input = prompt_embeds_list + nag_negative_embeds_list
                        timestep_model_input = timestep.repeat(2)
                        if negpip_on:
                            negpip_rows_this_step = (
                                (negpip_pos_rows or [None] * len(prompt_embeds_list))
                                + (negpip_nag_rows or [None] * len(nag_negative_embeds_list))
                            )
                    else:
                        latent_model_input = latents.to(input_dtype)
                        prompt_embeds_model_input = prompt_embeds_list
                        timestep_model_input = timestep
                        if negpip_on:
                            negpip_rows_this_step = (
                                negpip_pos_rows or [None] * len(prompt_embeds_list)
                            )

                latent_model_input = latent_model_input.unsqueeze(2)
                latent_model_input_list = list(latent_model_input.unbind(dim=0))

                # Install the NAG request so ZImageAttention applies guidance in the joint
                # layers only; the transformer forward converts it into the live context and
                # clears it. We also clear it here in a finally as a safety net.
                if nag_this_step:
                    transformer._nag_request = {
                        "group_size": batch_size,
                        "has_cfg": bool(apply_cfg),
                        "scale": nag_scale,
                        "tau": nag_tau,
                        "alpha": nag_alpha,
                    }

                # NegPip: install the signed weight rows (batch order matches the caption list
                # built above). Converted into the live NegPipContext by the transformer forward,
                # which also clears it; we clear again in finally as a safety net.
                if negpip_on and negpip_rows_this_step is not None:
                    transformer._negpip_request = {"weight_rows": negpip_rows_this_step}

                # FBCache: hand the transformer the current step index so its forward can gate
                # warmup and index the per-step decision (mirrors how _block_offloader is attached).
                if fbcache is not None:
                    transformer._fbcache_step = i

                # Transformer forward pass
                # For FP8 quantized models, use autocast to handle mixed precision
                try:
                    with torch.no_grad():
                        if has_fp8_weights:
                            # FP8: use autocast for automatic mixed precision
                            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                model_out_list = transformer(
                                    latent_model_input_list,
                                    timestep_model_input,
                                    prompt_embeds_model_input,
                                    **noise_kwargs(transformer, exposure_noise, len(latent_model_input_list)),
                                )[0]
                        else:
                            # Normal: no autocast needed
                            model_out_list = transformer(
                                latent_model_input_list,
                                timestep_model_input,
                                prompt_embeds_model_input,
                                **noise_kwargs(transformer, exposure_noise, len(latent_model_input_list)),
                            )[0]
                finally:
                    if nag_this_step:
                        transformer._nag_request = None
                        from core.models.zimage_transformer import ZImageAttention
                        ZImageAttention._nag_ctx = None
                    if negpip_on:
                        transformer._negpip_request = None
                        from core.models.zimage_transformer import ZImageAttention
                        ZImageAttention._negpip_ctx = None

                if apply_cfg:
                    # CFG output order matches input: [negative, positive]
                    neg_out = model_out_list[:batch_size]  # negative (uncond)
                    pos_out = model_out_list[batch_size:]  # positive (cond)
                    noise_pred = []
                    for j in range(batch_size):
                        neg = neg_out[j].float()
                        pos = pos_out[j].float()
                        # Standard CFG formula (consistent with SD/SDXL)
                        # pred = uncond + guidance_scale * (cond - uncond)
                        pred = neg + current_guidance_scale * (pos - neg)
                        noise_pred.append(pred)
                    noise_pred = torch.stack(noise_pred, dim=0)
                else:
                    # No CFG. When NAG is on the batch is [pos_nag, nag_neg]; the pos group
                    # is already NAG-guided, so keep only the first batch_size outputs.
                    out_slice = model_out_list[:batch_size] if nag_this_step else model_out_list
                    noise_pred = torch.stack([out.float() for out in out_slice], dim=0)

                # Scheduler step (flow matching with stochastic_sampling if enabled)
                noise_pred = -noise_pred.squeeze(2)
                if spectrum is not None:
                    spectrum.record(i, noise_pred)

            # Predicted clean latent for preview: x_t = (1-σ)·x_0 + σ·noise,
            # v = noise - x_0, so x_0 = x_t - σ·v. σ is t_norm (the timestep
            # already normalised to [0, 1] above). Note that the sign flip on
            # noise_pred above gives us the standard-direction velocity, so the
            # straight subtraction is the right formula here.
            preview_pred_x0 = None
            if callback_requests(
                progress_callback,
                "wants_predicted_x0",
                normalized_step,
                num_inference_steps,
            ):
                try:
                    preview_pred_x0 = (
                        latents.float() - t_norm * noise_pred.float()
                    ).to(latents.dtype)
                except Exception:
                    pass

            if progress_callback:
                try:
                    progress_callback(normalized_step, num_inference_steps, latents,
                                       None, preview_pred_x0)
                except Exception as e:
                    print(f"[Z-Image] Progress callback error: {e}")

            latents = scheduler.step(
                noise_pred.to(torch.float32), t, latents,
                return_dict=False
            )[0]

            # Inpaint mask blending: blend denoised latents with noised original latents
            if mask_latent is not None and original_latents is not None:
                # For inpaint, non-masked area should also be noised at current timestep
                # then blended with denoised latents
                original_latents_device = original_latents.to(device=latents.device, dtype=latents.dtype)
                mask_latent_device = mask_latent.to(device=latents.device, dtype=latents.dtype)

                # Add noise to original latents at current timestep
                # This ensures non-masked area follows the same noise schedule
                if i < len(timesteps) - 1:  # Not the last step
                    noise_for_original = torch.randn_like(original_latents_device)

                    # Flow Matching: add noise at next timestep level
                    t_next_normalized = timestep_scalars[i + 1] / time_scale
                    noised_original = (1.0 - t_next_normalized) * original_latents_device + t_next_normalized * noise_for_original
                else:
                    # Last step: use clean original latents
                    noised_original = original_latents_device

                # Blend: mask * denoised + (1 - mask) * noised_original
                latents = mask_latent_device * latents + (1.0 - mask_latent_device) * noised_original
                if exposure_noise is not None and i < len(timesteps) - 1:
                    exposure_noise = mask_latent_device * exposure_noise + (1.0 - mask_latent_device) * noise_for_original

            if normalized_step % 5 == 0 or normalized_step == num_inference_steps - 1:
                print(f"[Z-Image] Step {normalized_step+1}/{num_inference_steps} | t={t_norm:.3f} | CFG={current_guidance_scale:.1f}")

        print(f"[Z-Image] Denoising loop complete")

        # FBCache cleanup: detach the cache + step so it never leaks into a later forward
        # (e.g. VAE-adjacent or a subsequent generation reusing this transformer instance).
        if fbcache is not None:
            print(f"[FBCache] Z-Image summary: {fbcache.n_hits} hit(s), {fbcache.n_miss} miss(es)")
        if hasattr(transformer, "_fbcache"):
            transformer._fbcache = None
        if hasattr(transformer, "_fbcache_step"):
            transformer._fbcache_step = None

        generation_timer.add("denoise", _time.perf_counter() - _t_phase)
        return latents

    def _zimage_decode_latents(self, vae, latents):
        """
        Stage 3: VAE Decode for Z-Image
        Decodes latents to images using VAE.
        VAE is on GPU when this is called, and will be moved to CPU after.

        Returns:
            images: List of PIL images
        """
        _t_phase = _time.perf_counter()
        device = next(vae.parameters()).device

        print(f"[Z-Image] Decoding latents with VAE on {device}")
        self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))

        latents = denormalize(latents.to(vae.dtype), vae)

        # Decode latents
        with torch.no_grad():
            image = vae.decode(latents, return_dict=False)[0]

        from PIL import Image
        image = (image / 2 + 0.5).clamp(0, 1)
        _cf = getattr(self, "_color_flatten_strength", 0)
        if _cf and _cf > 0:
            from core.inference.color_flatten import flatten_chroma
            image = flatten_chroma(image, _cf)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()
        image = (image * 255).round().astype("uint8")
        images = [Image.fromarray(img) for img in image]

        print(f"[Z-Image] VAE decode complete: {len(images)} images generated")

        generation_timer.add("vae_decode", _time.perf_counter() - _t_phase)
        return images
