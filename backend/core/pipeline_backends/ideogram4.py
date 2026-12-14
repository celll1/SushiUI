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
from core.prompts.prompt_schedule import PromptTexts, build_prompt_schedule
from core.inference.schedulers import get_scheduler
from core.inference.custom_sampling import custom_sampling_loop, custom_img2img_sampling_loop, custom_inpaint_sampling_loop


def set_ideogram4_attention_backend(transformer, uncond_transformer, backend: str) -> str:
    """Stamp the inference attention backend on every Ideogram4Attention processor.

    ``backend`` is the canonical inference selector (``normal|flash|sage``, or the
    app-wide default). It is normalized and mapped to the diffusers
    AttentionBackendName via ``to_diffusers_backend`` and set as
    ``_attention_backend`` on:

      1. each ``Ideogram4Attention`` module's currently-installed base processor
         (scanning BOTH the conditional and unconditional transformers), and
      2. the ``Ideogram4NAGAttnProcessor`` / ``Ideogram4NegPipAttnProcessor``
         CLASSES, so NAG / NegPip instances created later (by the NAG wrapper and
         the NegPip installer) -- and the dynamic NegPip+NAG subclass, which
         inherits from the NAG processor -- pick up the same backend.

    The vendored ``ideogram4_dispatch_attention`` reads this attribute: ``flash``
    engages ``flash_attn_varlen_func`` over the block-diagonal segment mask (D2),
    ``sage`` falls back to native for Ideogram 4's head_dim=256, and ``native``
    is byte-identical to the legacy diffusers default path.
    """
    from core.attention import normalize_backend, to_diffusers_backend
    from core.inference.nag_ideogram4 import Ideogram4NAGAttnProcessor
    from core.inference.negpip_ideogram4 import Ideogram4NegPipAttnProcessor

    canonical = normalize_backend(backend)
    diff_backend = to_diffusers_backend(canonical)

    n = 0
    for t in (transformer, uncond_transformer):
        if t is None:
            continue
        for m in t.modules():
            if type(m).__name__ == "Ideogram4Attention":
                proc = getattr(m, "processor", None)
                if proc is not None:
                    proc._attention_backend = diff_backend
                n += 1

    Ideogram4NAGAttnProcessor._attention_backend = diff_backend
    Ideogram4NegPipAttnProcessor._attention_backend = diff_backend

    print(f"[Ideogram4] Attention backend '{canonical}' -> diffusers '{diff_backend}' set on {n} module(s)")
    return diff_backend


class Ideogram4Mixin:
    """Ideogram4Mixin: ideogram4 backend methods extracted verbatim from pipeline.py."""

    # -- LoRA lifetime -------------------------------------------------------
    #
    # Owned by ``core.adapters.AdapterSession``: it resolves, parses and plans
    # every selected file against BOTH live transformers before mutating a slot,
    # then installs the whole request or none of it, and holds the weakref-keyed
    # bookkeeping -- one state per transformer, which is what makes a
    # cross-branch splice impossible once the restore order can vary (one shared
    # map only survives because the conditional restore pops every key before
    # the unconditional restore reads it). What stays here is only what is
    # Ideogram 4's: the key codec, how one branch is built, and the two refusal
    # texts whose wording is this architecture's.

    @staticmethod
    def _ideogram4_lora_warn(message: str, code: str) -> None:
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

    @staticmethod
    def _ideogram4_resolve_lora_path(raw_path):
        from core.extensions.lora_manager import lora_manager

        return lora_manager._resolve_lora_path(raw_path)

    @staticmethod
    def _ideogram4_missing_lora(name, _raw_path):
        """Ideogram 4's own wording for an unresolvable path; the session logs,
        warns and raises it."""
        from core.adapters import AdapterFileMissing

        return AdapterFileMissing(
            f"Ideogram 4 LoRA '{name}' not found in any configured LoRA directory")

    @staticmethod
    def _ideogram4_declared_branches(tensors, _components) -> int:
        from core.models.ideogram4.ideogram4_lora import count_declared_pairs

        return count_declared_pairs(tensors)

    @property
    def _ideogram4_lora_session(self):
        """The per-backend session, created on first use.

        The mixin has no ``__init__`` of its own, so this cannot be a constructor
        assignment.
        """
        session = getattr(self, "_ideogram4_lora_session_instance", None)
        if session is None:
            from core.adapters import AdapterSession

            session = AdapterSession(
                resolve_path=self._ideogram4_resolve_lora_path,
                warn=self._ideogram4_lora_warn,
                architecture="ideogram4",
                # Bound on the composed PipelineManager, not on this
                # mixin; `getattr` keeps a bare-mixin unit test
                # constructible (adapter_key_normalization_gate).
                base_latent=getattr(self, "base_latent_identity", None),
                label="Ideogram 4 LoRA",
                count_declared_branches=self._ideogram4_declared_branches,
                missing_file=self._ideogram4_missing_lora,
                prepare_file=self._ideogram4_prepare_lora_file,
                describe_zero_targets=self._ideogram4_zero_target_message,
            )
            self._ideogram4_lora_session_instance = session
        return session

    def _ideogram4_lora_components(self):
        """The two transformers Ideogram 4 LoRAs touch, as separate components.

        Rebuilt from ``ideogram4_components`` on every call, so a model swap of
        either half reaches the session's weakref reset instead of being
        remembered here.
        """
        from core.adapters import AdapterComponent
        from core.models.ideogram4.ideogram4_lora import iter_ideogram4_lora_slots

        components = self.ideogram4_components or {}
        cond = components.get("transformer")
        uncond = components.get("unconditional_transformer")
        if uncond is not None and uncond is cond:
            # Two components over one object would enumerate the same slots twice
            # and install one file's branch under one name twice. The loader always
            # builds two, so this is an impossible state rather than a mode.
            raise RuntimeError(
                "Ideogram 4's conditional and unconditional transformers are the "
                "same object; the asymmetric-CFG branches must be distinct models.")
        return [
            AdapterComponent(name="transformer", module=cond,
                             iter_targets=iter_ideogram4_lora_slots,
                             build_branch=self._ideogram4_build_lora_branch,
                             block_swap_active=self._ideogram4_block_swap_live),
            AdapterComponent(name="unconditional_transformer", module=uncond,
                             iter_targets=iter_ideogram4_lora_slots,
                             build_branch=self._ideogram4_build_lora_branch,
                             block_swap_active=self._ideogram4_block_swap_live),
        ]

    def _ideogram4_block_swap_live(self) -> bool:
        """Is an offloader already splitting either transformer's blocks?

        Accurate here: ``_ideogram4_stage_transformers`` sets
        ``_ideogram4_offloaders`` (to [] or to one entry per half) and runs
        before ``_load_lora_ideogram4``. Not per-component: block swap is
        enabled for both halves or neither.
        """
        return any(bool(getattr(off, "blocks_to_swap", 0))
                   for _name, off in getattr(self, "_ideogram4_offloaders", []) or [])

    @property
    def _ideogram4_lora_orig(self):
        """Module path -> the pre-LoRA Linear of the CONDITIONAL transformer.

        Deliberately read WITHOUT the reload check: the model-reload gate has to
        be able to observe a stale map rather than one that resets itself on
        being looked at. ``AdapterSession.bind`` performs the reset on the load
        and unload paths instead.
        """
        return self._ideogram4_lora_session.state("transformer").originals

    @property
    def _ideogram4_lora_keys(self):
        return self._ideogram4_lora_session.state("transformer").wrapped

    @property
    def _ideogram4_lora_orig_uncond(self):
        return self._ideogram4_lora_session.state(
            "unconditional_transformer").originals

    @property
    def _ideogram4_lora_keys_uncond(self):
        return self._ideogram4_lora_session.state(
            "unconditional_transformer").wrapped

    @staticmethod
    def _ideogram4_prepare_lora_file(file):
        """One file's per-branch key groups, format label and metadata alpha.

        Computed once per file by the session: without it the codec would
        re-group every tensor once per target, twice over.
        """
        from core.models.ideogram4.ideogram4_lora import (
            alpha_from_metadata, detect_lora_format, normalise_lora_state_dict,
        )

        return {
            "transformer": normalise_lora_state_dict(file.tensors, branch="cond"),
            "unconditional_transformer": normalise_lora_state_dict(
                file.tensors, branch="uncond"),
            "format": detect_lora_format(file.tensors),
            "alpha": alpha_from_metadata(file.metadata),
        }

    def _ideogram4_build_lora_branch(self, request):
        """Build the branch for one target of one transformer, or say there is none.

        Which half of the checkpoint is read is decided by the COMPONENT, not by
        the module path: both transformers carry identical paths, and only the key
        namespace (``lora_unet_`` / ``lora_uncond_``) tells them apart.
        """
        from core.adapters import SHAPE_MISMATCH, PreparedBranch
        from core.models.ideogram4.ideogram4_lora import build_lora_branch

        groups = request.prepared
        group = groups[request.component].get(request.module_path)
        if group is None:
            return None
        branch = build_lora_branch(request.base, group, request.module_path,
                                   default_alpha=groups["alpha"])
        if branch is SHAPE_MISMATCH:
            return branch
        # Strength is folded into the branch's own scale by ``add_branch``, never
        # multiplied onto its delta -- a post-multiply is different arithmetic and
        # loses bit-identity with the single-LoRA numerics this replaces.
        return PreparedBranch(branch, request.file.strength)

    def _ideogram4_zero_target_message(self, file, counts):
        """The zero-target refusal text, or Ideogram 4's one dedicated code.

        The uncond-only case returns the REFUSAL rather than text: the session
        would otherwise tag it ``lora_incompatible``, and the whole point of the
        separate code is that the keys WERE recognized.
        """
        from core.adapters import AdapterIncompatible

        groups = file.prepared
        cond = groups["transformer"]
        uncond = groups["unconditional_transformer"]
        if uncond and not cond and (self.ideogram4_components or {}).get(
                "unconditional_transformer") is None:
            return AdapterIncompatible(
                f"LoRA '{file.name}': all {len(uncond)} of its down/up pairs target "
                f"the unconditional branch, and no unconditional Ideogram 4 transformer "
                f"is loaded, so none of them could be applied.",
                code="lora_uncond_unavailable")
        return (
            f"LoRA '{file.name}': 0 of {file.declared_branches} down/up pairs applied to "
            f"the loaded Ideogram 4 transformer (format={groups['format']}) -- "
            f"unrecognized key format or a different model. Sample keys in file: "
            f"{list(file.tensors.keys())[:5]}"
        )

    def _load_lora_ideogram4(self, lora_configs: List[Dict], *, parsed_files=None) -> int:
        """Cover Ideogram 4 transformer Linear/Fp8Linear modules with LoRA adapters.

        Applies the conditional-branch keys to `transformer` and the
        unconditional-branch ones to `unconditional_transformer` when it is
        loaded, as ONE atomic request: nothing is installed until every file has
        been resolved, parsed and validated against both halves, so a refusal on
        the unconditional half leaves the conditional one unwrapped too.

        Each target Linear is covered ONCE by a ``CompositeAdapterLayer`` and each
        selected LoRA adds a NAMED branch to it, so two Ideogram 4 LoRAs over the
        same module SUM. The two transformers hold SEPARATE composites and
        separate bookkeeping, so a stack on one branch cannot reach the other.

        Raises:
            AdapterFileMissing (a FileNotFoundError) / AdapterLoadFailed /
            AdapterIncompatible (both RuntimeErrors), each carrying its warning
            ``code``. A requested-but-ineffective LoRA must not produce a
            successful generation.
        """
        components = self._ideogram4_lora_components()
        self._unload_lora_ideogram4()

        if components[0].module is None:
            if lora_configs:
                print("[Ideogram 4 LoRA] WARNING: no Ideogram 4 transformer is loaded")
            return 0
        from copy import deepcopy
        import weakref
        from core.models.ideogram4.residual_unet import restore_topology
        files = self._ideogram4_lora_session.parse(lora_configs) if parsed_files is None else parsed_files
        required = self._ideogram4_adapter_topology(files)
        saved = [(weakref.ref(component.module),deepcopy(getattr(component.module,"_residual_unet_spec",None)))
                 for component in components if component.module is not None]
        result = self._ideogram4_lora_session.load(files, components)
        if required is not None:
            for reference,_ in saved:restore_topology(reference(),required)
            self._ideogram4_topology_restore = saved
        self._ideogram4_report_lora_files(result, components)
        return result.applied

    def _ideogram4_report_lora_files(self, result, components) -> None:
        """Ideogram 4's own console breadcrumbs: the format label and the split
        between the two branches, neither of which the session can know."""
        for index, (file, counts) in enumerate(result.files):
            groups = file.prepared
            cond_applied = counts.per_component.get("transformer", (0, 0))[0]
            uncond_applied = counts.per_component.get(
                "unconditional_transformer", (0, 0))[0]
            print(f"[Ideogram 4 LoRA] {index + 1}/{len(result.files)}: {file.name} "
                  f"format={groups['format']} cond_modules={len(groups['transformer'])} "
                  f"wrapped={cond_applied} uncond_wrapped={uncond_applied} "
                  f"strength={file.strength}")
            if groups["unconditional_transformer"] and components[1].module is None:
                print(f"[Ideogram 4 LoRA]   WARNING: {file.name} carries "
                      f"{len(groups['unconditional_transformer'])} unconditional-branch "
                      f"module(s) but no unconditional Ideogram 4 transformer is "
                      f"loaded; those are skipped")

    def _unload_lora_ideogram4(self) -> int:
        """Restore every Ideogram 4 transformer Linear to its pre-LoRA original.

        PER BRANCH: each transformer is restored through its own component state,
        so a reload of one branch (whose state the session has just reset) leaves
        the other branch's wrappers installed and restorable.
        """
        try:
            return self._ideogram4_lora_session.unload(self._ideogram4_lora_components())
        finally:
            saved = self.__dict__.pop("_ideogram4_topology_restore", [])
            from core.models.ideogram4.residual_unet import restore_topology
            for reference,topology in saved:
                model = reference()
                if model is not None:restore_topology(model,topology)

    def _ideogram4_adapter_topology(self, files):
        from core.adapters import AdapterIncompatible
        from core.rewiring.adapters import resolve_adapter_topology
        from core.models.ideogram4.residual_unet import pair_topology_metadata, validate_topology_identity
        components = self.ideogram4_components or {}
        model = components.get("transformer")
        uncond = components.get("unconditional_transformer")
        try:
            if model is None:
                if files:raise ValueError("Ideogram 4 residual adapters require a loaded transformer")
                return None
            pair_topology_metadata(model,uncond)
            required = resolve_adapter_topology(model,files,validate_topology_identity)
            if required is not None and uncond is None:
                raise ValueError("Ideogram 4 residual inference requires both transformers")
            if uncond is not None and resolve_adapter_topology(uncond,files,validate_topology_identity) != required:
                raise ValueError("Ideogram 4 conditional and unconditional adapter topologies disagree")
            return required
        except ValueError as exc:
            raise AdapterIncompatible(str(exc),code="lora_rewiring_incompatible") from exc

    def _ideogram4_rewiring_preflight(self, params, cfg):
        from api.error_handlers import ValidationError
        from core.rewiring.spec import digest, preview_plan
        from core.inference.fbcache import fbcache_active
        from core.prompts.prompt_parser import prompt_has_negative_weight
        self._unload_lora_ideogram4()
        files = self._ideogram4_lora_session.parse(params.get("loras") or [])
        topology = self._ideogram4_adapter_topology(files)
        if topology is None:
            params.pop("dit_rewiring_actual",None)
            return files
        if params.get("ref_images"):
            raise ValidationError("Ideogram 4 residual U-Net does not support reference image grids")
        if params.get("style_transfer") or params.get("style_transfers"):
            raise ValidationError("Ideogram 4 residual U-Net does not support style injection")
        if fbcache_active(params):
            raise ValidationError("Ideogram 4 residual U-Net does not support FBCache")
        if params.get("nag_enable"):
            raise ValidationError("Ideogram 4 residual U-Net does not support NAG")
        for key in ("prompt","negative_prompt","nag_negative_prompt"):
            value = params.get(key) or ""
            prompts = value if isinstance(value,list) else [value]
            if any(prompt_has_negative_weight(prompt) for prompt in prompts):
                raise ValidationError("Ideogram 4 residual U-Net does not support NegPip")
        try:
            preview_plan(topology,cfg["grid_h"],cfg["grid_w"])
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        params["dit_rewiring_actual"] = {"spec":topology,"spec_sha256":digest(topology),"kv_cache":False}
        return files

    def _ideogram4_runtime_int8(self, params: Dict[str, Any], progress_callback=None) -> None:
        """Apply the one-time in-place INT8 conversion, if this request asks for it.

        BOTH TRANSFORMERS, in one call. Ideogram 4 runs asymmetric CFG: the
        conditional and the unconditional branch are separate 9.28 G-parameter
        transformers and both run every step, so converting one of them would put
        the two halves of a single denoise step at different precisions --
        invisibly, since both would still produce finite images. That is why the
        conversion goes through ``apply_runtime_int8_quantization_multi``: the
        manager-level ``_runtime_int8_converted`` latch is set once, for the set,
        and calling the single-module function twice would convert the
        conditional branch, latch, and silently skip the unconditional one.

        ORDERING. Called from ``_ideogram4_stage_transformers``, which is the one
        choke point every generation path goes through, and BEFORE:

        * the per-transformer block-swap offloaders are built. They capture each
          block's Linear modules and build CPU masters from their weights;
          converting afterwards would replace the modules they hold and leave
          them streaming the pre-conversion bf16 weights into modules nothing
          reads. Checked below rather than assumed.
        * the ``.to(device)`` staging, so the conversion runs on CPU (the
          converter is device-aware) and a block-swapped generation -- which
          never stages the transformers at all -- is converted just the same.

        LoRAs are loaded AFTER staging on this architecture and unloaded in the
        generation's ``finally``, so the modules here are unwrapped; the
        converter refuses a wrapped one anyway, for the whole set at once.

        No-op for every value other than ``"int8"``, and for a model that is
        already weight-only quantized -- which the published Ideogram 4
        checkpoints are (FP8 or nf4), so on those the request is reported as
        superseded rather than applied.
        """
        from core.vram_optimization import (
            apply_runtime_int8_quantization_multi, runtime_int8_requested,
        )

        components = self.ideogram4_components or {}
        # Scoped to a request that would actually convert something: a stale
        # offloader is a problem for THIS conversion, and refusing a generation
        # that never asked for INT8 would turn a leftover attribute into a
        # crash.
        for name in ("transformer", "unconditional_transformer"):
            t = components.get(name)
            if (runtime_int8_requested(params.get("unet_quantization"))
                    and t is not None
                    and getattr(t, "_block_offloader", None) is not None):
                raise RuntimeError(
                    f"Ideogram 4 INT8 conversion was reached while a block offloader is "
                    f"still attached to '{name}'. It must run BEFORE the offloaders are "
                    f"created: they hold references to each block's Linear modules, and the "
                    f"conversion replaces those modules, so afterwards they would stream the "
                    f"original bf16 weights into modules nothing reads.")

        targets = [
            ("transformer", "Ideogram 4 Transformer (conditional)",
             components.get("transformer")),
            ("unconditional_transformer", "Ideogram 4 Transformer (unconditional)",
             components.get("unconditional_transformer")),
        ]
        if not any(mod is not None for _n, _l, mod in targets):
            return

        present = [t for t in targets if t[2] is not None]
        models, _converted = apply_runtime_int8_quantization_multi(
            self, present, "ideogram4", params.get("unet_quantization"),
            progress_callback=progress_callback)
        # The converter replaces child modules in place and returns the same
        # objects, so this is bookkeeping rather than a swap; written back
        # anyway so the components dict is authoritative either way.
        for (name, _label, _module), model in zip(present, models):
            components[name] = model

    def _ideogram4_move(self, component_name: str, target_device: str):
        """Move a named Ideogram 4 component to the target device.

        Weights are already weight-only FP8 (Fp8Linear buffers move with .to());
        plain .to() is sufficient — no extra quantization step is applied.
        """
        comp = self.ideogram4_components.get(component_name)
        if comp is None or not hasattr(comp, "to"):
            return comp
        try:
            comp.to(target_device)
        except Exception as e:
            print(f"[Ideogram4] Warning: could not move {component_name} to {target_device}: {e}")
        return comp

    @staticmethod
    def _ideogram4_advanced_cfg(params: Dict[str, Any]) -> Dict[str, Any]:
        """Collect Advanced-CFG knobs for Ideogram 4 generation.

        Consumed by ideogram4_pipeline_ops._blend_guidance (standard CFG blend
        plus optional schedule / SNR-rescale / dynamic thresholding).
        """
        return {
            "cfg_schedule_type": params.get("cfg_schedule_type", "constant"),
            "cfg_schedule_min": params.get("cfg_schedule_min", 1.0),
            "cfg_schedule_max": params.get("cfg_schedule_max"),
            "cfg_schedule_power": params.get("cfg_schedule_power", 2.0),
            "cfg_rescale_snr_alpha": params.get("cfg_rescale_snr_alpha", 0.0),
            "dynamic_threshold_percentile": params.get("dynamic_threshold_percentile", 0.0),
            "dynamic_threshold_mimic_scale": params.get("dynamic_threshold_mimic_scale", 1.0),
            "developer_mode": params.get("developer_mode", False),
        }

    def _ideogram4_common_params(self, params: Dict[str, Any], default_w: int, default_h: int):
        """Resolve shared Ideogram 4 generation parameters."""
        from core.models.ideogram4.ideogram4_resolution import normalize_resolution, latent_grid

        seed = params.get("seed", -1)
        if seed == -1:
            seed = random.randint(0, 2**32 - 1)

        req_width = int(params.get("width", default_w))
        req_height = int(params.get("height", default_h))
        from core.models.ideogram4.vae_alignment import codec_geometry
        stride,packed_channels = codec_geometry(self.ideogram4_components["vae"])
        width, height = normalize_resolution(req_width, req_height,align=stride)
        if (width, height) != (req_width, req_height):
            print(f"[Ideogram4] Resolution aligned: {req_width}x{req_height} -> {width}x{height}")
        grid_h, grid_w = latent_grid(width, height,align=stride)
        from api.param_defaults import IDEOGRAM4_INFERENCE_DEFAULTS

        return {
            "seed": seed,
            "prompt": params.get("prompt", ""),
            "num_inference_steps": int(params.get("steps", 28)),
            "guidance_scale": float(params.get("cfg_scale", 7.0)),
            "mu": float(params.get("ideogram4_mu", IDEOGRAM4_INFERENCE_DEFAULTS["mu"])),
            "std": float(params.get("ideogram4_std", IDEOGRAM4_INFERENCE_DEFAULTS["std"])),
            "max_sequence_length": int(params.get("ideogram4_max_seq_len", IDEOGRAM4_INFERENCE_DEFAULTS["max_sequence_length"])),
            "width": width,
            "height": height,
            "grid_h": grid_h,
            "grid_w": grid_w,
            "packed_channels": packed_channels,
        }

    def _ideogram4_encode_schedule(self, params, cfg, steps, device, dtype, model_key, keep_encoder, style_active):
        from core.inference.cancellation import raise_if_cancelled
        from core.inference.negpip_ideogram4 import build_ideogram4_negpip_weights
        from core.inference.negative_attention import routed_negative_prompt

        use_nag = not style_active and bool(params.get("nag_enable")) and float(params.get("nag_scale", 5.0)) > 1.0
        nag = (params.get("nag_negative_prompt") or params.get("negative_prompt") or "") if use_nag else ""
        routed = routed_negative_prompt(params)
        schedule = build_prompt_schedule(steps, cfg["prompt"], negative=routed or "", nag_negative=nag)
        tokenizer = self.ideogram4_components["tokenizer"]
        kept = keep_encoder

        def encode(texts):
            nonlocal kept
            raise_if_cancelled()
            # Routed texts first: the positive's call decides whether the text encoder stays resident.
            contexts, moved = (self._ideogram4_routed_contexts(params, cfg, texts.negative, device, dtype, model_key)
                               if texts.negative.strip() else (None, False))
            enc_cfg = {**cfg, "prompt": texts.positive}
            enc_params = {**params, "_resolved_nag_prompt": texts.nag_negative}
            cond, nag_cfg, kept = self._ideogram4_encode_conditioning(
                enc_params, enc_cfg, device, dtype, model_key, keep_encoder, include_guidance=not style_active,
            )
            if moved and not kept:
                self._ideogram4_move("text_encoder", "cpu")
            rows = None
            # The routed negative carries its own NegPip weights; it must not switch the positive's on.
            if not style_active and texts._replace(negative="").has_negative_weight:
                weights = build_ideogram4_negpip_weights(
                    texts.positive, tokenizer, cfg["max_sequence_length"], cfg["grid_h"], cfg["grid_w"],
                    device, dtype, nag_negative_prompt=texts.nag_negative if use_nag else None,
                )
                rows = torch.stack([weights["pos"], weights["nag_neg"]]) if use_nag else weights["pos"][None]
            if contexts is not None:
                from core.inference.negative_attention import routing_alpha
                from core.models.ideogram4.negative_attention import build_request
                cond["negative_attention"] = build_request(
                    cond, *contexts, routing_alpha(params),
                    None if rows is None else rows[0, :cfg["max_sequence_length"]])
            return cond, nag_cfg, rows

        encoded = encode_conditioning_schedule(schedule, encode)
        return encoded, kept

    @torch.no_grad()
    def _ideogram4_encode_conditioning(
        self, params, cfg, device, dtype, model_key, keep_text_encoder,
        include_guidance=True,
    ):
        """Own Ideogram 4 main/NAG encoding and text-encoder residency."""
        from core.inference.prompt_embedding_cache import (
            conditioning_cache_key, generation_prompt_cache,
        )
        from core.keep_hot import discard_resident, is_resident

        nag_enable = bool(params.get("nag_enable", False))
        nag_scale = float(params.get("nag_scale", 5.0))
        nag_active = include_guidance and nag_enable and nag_scale > 1.0
        nag_neg_prompt = params.get("_resolved_nag_prompt", params.get("nag_negative_prompt")
                                    or params.get("negative_prompt") or "") if nag_active else None
        use_negpip = include_guidance and PromptTexts(cfg["prompt"], "", nag_neg_prompt or "").has_negative_weight

        text_encoder = self.ideogram4_components["text_encoder"]
        tokenizer = self.ideogram4_components["tokenizer"]
        cache_key = conditioning_cache_key(
            "ideogram4", model_key, tokenizer, device, dtype,
            cfg["prompt"], cfg["grid_h"], cfg["grid_w"],
            cfg["max_sequence_length"], nag_neg_prompt, use_negpip,
            nag_scale if nag_active else None,
            float(params.get("nag_tau", 2.5)) if nag_active else None,
            float(params.get("nag_alpha", 0.25)) if nag_active else None,
        )
        cached, cache_hit = generation_prompt_cache.get(text_encoder, cache_key, device)
        was_resident = is_resident(self, "text_encoder", model_key)
        if cache_hit:
            if not keep_text_encoder:
                self._ideogram4_move("text_encoder", "cpu")
                discard_resident(self, "text_encoder")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cond, nag_cfg = cached
            return cond, nag_cfg, (keep_text_encoder and was_resident)

        if not was_resident:
            self._ideogram4_move("text_encoder", device)

        def encode(text):
            return self._ideogram4_encode_text(text, cfg, device, dtype, use_negpip)

        cond = encode(cfg["prompt"])
        cond["neg_llm_features"] = cond["neg_llm_features"].to(dtype)
        nag_cfg = None
        if nag_active:
            nag_cond = encode(nag_neg_prompt)
            cond["nag_conditioning"] = {key: nag_cond[key] for key in
                                        ("llm_features", "position_ids", "segment_ids", "indicator")}
            nag_cfg = {
                "nag_scale": nag_scale,
                "nag_tau": float(params.get("nag_tau", 2.5)),
                "nag_alpha": float(params.get("nag_alpha", 0.25)),
            }
        generation_prompt_cache.put(text_encoder, cache_key, (cond, nag_cfg))
        if not keep_text_encoder:
            self._ideogram4_move("text_encoder", "cpu")
            discard_resident(self, "text_encoder")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cond, nag_cfg, keep_text_encoder

    def _ideogram4_encode_text(self, text, cfg, device, dtype, use_negpip, grid=None):
        """One ``encode_prompt`` result; emphasis scales the features unless NegPip scales V instead."""
        from core.inference.negpip_ideogram4 import build_ideogram4_text_weights
        from core.models.ideogram4.ideogram4_pipeline_ops import encode_prompt
        from core.prompts.prompt_parser import parse_prompt_attention

        tokenizer = self.ideogram4_components["tokenizer"]
        grid_h, grid_w = grid or (cfg["grid_h"], cfg["grid_w"])
        has_syntax = any(char in text for char in "()[]\\")
        clean = "".join(part for part, _ in parse_prompt_attention(text)) if has_syntax else text
        value = encode_prompt(
            self.ideogram4_components["text_encoder"], tokenizer, clean, grid_h=grid_h, grid_w=grid_w,
            max_sequence_length=cfg["max_sequence_length"], device=device,
        )
        value["llm_features"] = value["llm_features"].to(dtype)
        if has_syntax and not use_negpip:
            weights = build_ideogram4_text_weights(text, tokenizer, cfg["max_sequence_length"], device, dtype)
            feature_length = value["llm_features"].shape[1]
            weights = torch.nn.functional.pad(weights, (0, feature_length - weights.shape[0]), value=1)
            value["llm_features"] = value["llm_features"] * weights[None, :, None]
        return value

    @torch.no_grad()
    def _ideogram4_routed_contexts(self, params, cfg, negative, device, dtype, model_key):
        """``((negative, empty), moved)``: text segments for routing, each encoded as its own positive
        forward would be, and whether the text encoder was moved to ``device`` (the caller offloads it)."""
        from core.inference.negpip_ideogram4 import build_ideogram4_text_weights
        from core.inference.prompt_embedding_cache import conditioning_cache_key, generation_prompt_cache
        from core.models.ideogram4.negative_attention import text_segment
        from core.prompts.prompt_parser import prompt_has_negative_weight

        text_encoder = self.ideogram4_components["text_encoder"]
        tokenizer = self.ideogram4_components["tokenizer"]
        segments, moved = [], False
        for text in (negative, ""):
            use_negpip = prompt_has_negative_weight(text)
            key = conditioning_cache_key("ideogram4_routed_text", model_key, tokenizer, device, dtype,
                                         text, cfg["max_sequence_length"], use_negpip)
            segment, hit = generation_prompt_cache.get(text_encoder, key, device)
            if not hit:
                self._ideogram4_move("text_encoder", device)
                moved = True
                # Text features do not depend on the image grid; a 1x1 grid skips the image-sized padding.
                encoded = self._ideogram4_encode_text(text, cfg, device, dtype, use_negpip, grid=(1, 1))
                weights = (build_ideogram4_text_weights(text, tokenizer, cfg["max_sequence_length"], device, dtype)
                           if use_negpip else None)
                segment = text_segment(encoded, weights)
                generation_prompt_cache.put(text_encoder, key, segment)
            segments.append(segment)
        return tuple(segments), moved

    def _ideogram4_negative_attention_preflight(self, params):
        """Run after ``_ideogram4_rewiring_preflight``, which records a residual topology."""
        from core.inference.negative_attention import routed_negative_prompt
        if routed_negative_prompt(params) is None:
            return
        from api.error_handlers import ValidationError
        from api.param_defaults import GENERATION_DEFAULTS
        nag = bool(params.get("nag_enable")) and float(params.get("nag_scale", GENERATION_DEFAULTS["nag_scale"])) > 1.0
        style = bool(params.get("style_transfers") or (params.get("style_transfer") or {}).get("image"))
        conflicts = [name for name, active in (("NAG", nag), ("style transfer", style),
                     ("residual U-Net topology", params.get("dit_rewiring_actual") is not None)) if active]
        if conflicts:
            raise ValidationError("Ideogram 4 negative attention routing cannot be combined with " + ", ".join(conflicts))

    def _ideogram4_wrap_nag(self, transformer, nag_cfg):
        """Wrap the conditional transformer with the NAG wrapper (in place of the raw
        transformer for the denoise loop). Returns the wrapper, or the transformer unchanged
        when NAG is inactive."""
        if nag_cfg is None:
            return transformer
        from core.inference.nag_ideogram4 import Ideogram4NAGWrapper
        print(f"[Ideogram4] NAG enabled: scale={nag_cfg['nag_scale']}, "
              f"tau={nag_cfg['nag_tau']}, alpha={nag_cfg['nag_alpha']}")
        return Ideogram4NAGWrapper(
            transformer,
            nag_scale=nag_cfg["nag_scale"], nag_tau=nag_cfg["nag_tau"], nag_alpha=nag_cfg["nag_alpha"],
        )

    @staticmethod
    def _ideogram4_unwrap_nag(transformer):
        """Restore the original attention processors if ``transformer`` is a NAG wrapper.
        Returns the underlying transformer."""
        if transformer.__class__.__name__ == "Ideogram4NAGWrapper":
            transformer.restore()
            return transformer.transformer
        return transformer

    def _ideogram4_style_triple(self, params: Dict[str, Any], style_dict: Dict[str, Any],
                                height: int, width: int, device, dtype,
                                model_key: Optional[str] = None, ref_index: int = 0,
                                keep_vae: bool = False):
        """Build a single (StyleTransferConfig, ref_x0, eps_ref) triple from one
        style_transfer dict.

        ``axes_dims`` is deliberately left unset (``None``): Ideogram 4's MRoPE is
        INTERLEAVED (``Ideogram4MRoPE`` splices H/W frequencies into every-3rd
        channel), which ``frequency_scale_vector``'s concatenated-per-axis-block
        layout does not match -- ``core.models.ideogram4.style_ideogram4``'s hook
        passes an all-ones frequency vector straight to ``inject_kv``/
        ``inject_kv_multi`` instead of calling ``StyleTransferConfig.get_freq_scale_vector``
        (which requires ``axes_dims``; it is never read here).

        Reuses ``ideogram4_pipeline_ops.vae_encode`` (already produces the exact
        packed, patchified, BN-normalized token layout the transformer's image
        region expects) rather than duplicating that encode path.

        ``ref_index`` decorrelates the fixed re-noising noise tensor across
        multiple simultaneous references (each ref would otherwise draw the
        EXACT same noise from the ``seed+991`` offset, since that offset does
        not depend on which reference is being prepared). ``ref_index=0`` (the
        default, used by the single-ref path) reproduces the pre-multi-ref
        ``seed+991`` offset exactly.

        Moves the VAE to ``device`` (if not already resident) for THIS ref's
        encode, then back to CPU afterwards -- the same round-trip the
        original single-ref implementation performed. For N>1 references this
        means N independent VAE round-trips rather than one shared residency
        window across all refs; functionally correct, just not the most
        efficient sequencing (a known perf follow-up, mirrors the "default
        per-ref strength tuning pending" disclosure on the Anima N-ref
        commit).
        """
        from diffusers.utils.torch_utils import randn_tensor
        from core.inference.reference_style import style_config_from_dict
        from core.models.ideogram4.ideogram4_pipeline_ops import vae_encode
        from core.keep_hot import is_resident, discard_resident

        cfg = style_config_from_dict(style_dict)

        if not is_resident(self, "vae", model_key):
            self._ideogram4_move("vae", device)
        vae_gpu = self.ideogram4_components["vae"]
        ref_x0 = vae_encode(vae_gpu, style_dict["image"], height, width, device=device, dtype=dtype)
        if not keep_vae:
            self._ideogram4_move("vae", "cpu")
            discard_resident(self, "vae")
        if torch.cuda.is_available() and not keep_vae:
            torch.cuda.empty_cache()

        seed = params.get("seed", -1)
        ref_seed = None if seed is None or seed < 0 else (int(seed) + 991 + ref_index) % (2**32)
        generator = torch.Generator(device=device).manual_seed(ref_seed) if ref_seed is not None else None
        eps_ref = randn_tensor(ref_x0.shape, generator=generator, device=device, dtype=ref_x0.dtype)
        return cfg, ref_x0, eps_ref

    def _ideogram4_style_config(self, params: Dict[str, Any], height: int, width: int,
                                device, dtype, model_key: Optional[str] = None,
                                keep_vae: bool = False):
        """Build a (StyleTransferConfig, ref_x0, eps_ref) triple from
        ``params["style_transfer"]`` (assembled by
        ``generation_utils.process_controlnet_configs``), or ``(None, None, None)``
        when no style reference is attached. Single-reference path,
        BYTE-IDENTICAL to the pre-multi-ref implementation (delegates to
        ``_ideogram4_style_triple`` with ``ref_index=0``, which reproduces the
        original ``seed+991`` re-noising offset exactly)."""
        style_dict = params.get("style_transfer")
        if not style_dict or not style_dict.get("image"):
            return None, None, None

        return self._ideogram4_style_triple(
            params, style_dict, height, width, device, dtype, model_key=model_key, ref_index=0,
            keep_vae=keep_vae,
        )

    def _ideogram4_style_configs(self, params: Dict[str, Any], height: int, width: int,
                                 device, dtype, model_key: Optional[str] = None,
                                 keep_vae: bool = False):
        """Build the full style-transfer configuration for Ideogram 4 generation,
        covering both the single-reference path (legacy ``(style_cfg,
        style_ref_x0, style_eps_ref)`` triple, exactly as ``_ideogram4_style_config``
        would return) and the multi-reference path (``style_refs``, a list of
        per-ref triples, populated ONLY when ``params["style_transfers"]`` has
        more than one entry). A single-entry ``style_transfers`` list is
        intentionally routed through the single-ref triple instead (``style_refs``
        stays ``None``), so the pre-multi-ref code path executes
        byte-identically end to end.

        Returns ``(style_cfg, style_ref_x0, style_eps_ref, style_refs,
        style_combine_mode)``.
        """
        style_list = params.get("style_transfers")
        if style_list and len(style_list) > 1:
            combine_mode = str(params.get("style_combine_mode", "stack") or "stack")
            refs = []
            for idx, style_dict in enumerate(style_list):
                if not style_dict or not style_dict.get("image"):
                    continue
                refs.append(self._ideogram4_style_triple(
                    params, style_dict, height, width, device, dtype,
                    model_key=model_key, ref_index=idx, keep_vae=keep_vae,
                ))
            if len(refs) > 1:
                return None, None, None, refs, combine_mode
            if len(refs) == 1:
                cfg, x0, eps = refs[0]
                return cfg, x0, eps, None, combine_mode
            return None, None, None, None, combine_mode

        style_cfg, style_ref_x0, style_eps_ref = self._ideogram4_style_config(
            params, height, width, device, dtype, model_key=model_key,
            keep_vae=keep_vae,
        )
        return style_cfg, style_ref_x0, style_eps_ref, None, "stack"

    def _ideogram4_setup_block_swap(self, transformer, blocks_to_swap: int,
                                    use_pinned_memory: bool, device: str,
                                    h2d_only: bool = False, ring_size: int = 2):
        """Attach a block-swap offloader to one Ideogram 4 transformer.

        The transformer starts on CPU; the offloader keeps the first
        (num_layers - blocks_to_swap) blocks resident on GPU and streams the rest
        per forward. Non-block (auxiliary) modules are moved to GPU here since the
        shared offloader only auto-moves Z-Image-named aux modules.
        """
        from core.memory_management import create_block_offloader_for_model

        # Auxiliary modules (everything except the swappable block list) stay on GPU.
        for name, child in transformer.named_children():
            if name != "layers":
                child.to(device)
        for p in transformer.parameters(recurse=False):
            if p.device.type != "cuda":
                p.data = p.data.to(device)
        for b in transformer.buffers(recurse=False):
            if b.device.type != "cuda":
                b.data = b.data.to(device)

        offloader = create_block_offloader_for_model(
            transformer=transformer,
            blocks_to_swap=blocks_to_swap,
            device=torch.device(device),
            target_dtype=torch.bfloat16,
            use_pinned_memory=use_pinned_memory,
            h2d_only=h2d_only,
            ring_size=ring_size,
        )
        transformer._block_offloader = offloader
        offloader.prepare_block_devices_before_forward()
        return offloader

    def _ideogram4_stage_transformers(self, device: str, params: Optional[Dict[str, Any]] = None,
                                      progress_callback=None):
        """Place both transformers on GPU for the denoise loop.

        With block swap enabled, each transformer streams its blocks (per-model
        offloader) instead of being fully resident, roughly halving the resident
        footprint of the two 9.3B FP8 transformers at the cost of CPU<->GPU traffic.
        """
        params = params or {}
        # One-time in-place INT8 conversion (unet_quantization="int8"), for BOTH
        # transformers. MUST be here: before the block offloaders are built (they
        # capture the Linear modules this replaces) and before the ->GPU move,
        # which the block-swap branch below never performs at all. No-op for every
        # other value and for an already-quantized checkpoint.
        self._ideogram4_runtime_int8(params, progress_callback=progress_callback)
        enable_block_swap = bool(params.get("enable_block_swap", False))
        num_layers = len(self.ideogram4_components["transformer"].layers)
        blocks_to_swap = int(params.get("blocks_to_swap", 20))
        blocks_to_swap = max(0, min(blocks_to_swap, num_layers - 1))
        use_pinned_memory = bool(params.get("use_pinned_memory", False))
        h2d_only = bool(params.get("block_swap_h2d_only", False))
        ring_size = int(params.get("block_swap_ring_size", 2))

        self._ideogram4_offloaders = []
        if enable_block_swap and blocks_to_swap > 0:
            print(f"[Ideogram4] Block swap enabled: {blocks_to_swap}/{num_layers} blocks per transformer "
                  f"(pinned_memory={use_pinned_memory}, h2d_only={h2d_only}, ring_size={ring_size})")
            for comp_name in ("transformer", "unconditional_transformer"):
                t = self.ideogram4_components[comp_name]
                off = self._ideogram4_setup_block_swap(t, blocks_to_swap, use_pinned_memory, device,
                                                       h2d_only=h2d_only, ring_size=ring_size)
                self._ideogram4_offloaders.append((comp_name, off))
        else:
            self._ideogram4_move("transformer", device)
            self._ideogram4_move("unconditional_transformer", device)
        return (
            self.ideogram4_components["transformer"],
            self.ideogram4_components["unconditional_transformer"],
        )

    def _ideogram4_unstage_transformers(self):
        # Tear down any block-swap offloaders, then return both transformers to CPU.
        offloaders = getattr(self, "_ideogram4_offloaders", [])
        for comp_name, off in offloaders:
            t = self.ideogram4_components.get(comp_name)
            if t is not None and hasattr(t, "_block_offloader"):
                try:
                    delattr(t, "_block_offloader")
                except Exception:
                    pass
            cleanup = getattr(off, "cleanup", None)
            if callable(cleanup):
                try:
                    cleanup()
                except Exception:
                    pass
        self._ideogram4_offloaders = []
        self._ideogram4_move("transformer", "cpu")
        self._ideogram4_move("unconditional_transformer", "cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ideogram4_cleanup(self, model_key: Optional[str] = None, gen_succeeded: bool = False,
                           keep_te: bool = False, keep_transformer: bool = False,
                           keep_vae: bool = False):
        """Final cross-generation boundary: strip any leftover block-swap offloaders,
        then ensure components are back on CPU -- EXCEPT components kept hot on a
        SUCCESSFUL generation (see core/keep_hot.py). On an exception (``gen_succeeded``
        False) or when keep-hot bookkeeping was never engaged (``model_key`` None),
        this forces a full offload of every component, matching the pre-keep-hot
        behaviour byte-for-byte.

        Ideogram 4 stages BOTH transformers (cond + uncond) as one logical residency
        unit named ``"transformer"`` (they are always staged/unstaged together by
        ``_ideogram4_stage_transformers``/``_ideogram4_unstage_transformers``), so
        ``keep_transformer`` gates offloading BOTH.
        """
        from core.keep_hot import mark_resident, discard_resident, clear_resident
        from core.inference.fbcache import clear_model_fbcache

        # LoRA unwrap belongs HERE, not only in the denoise finally: the wrappers
        # are installed before NAG/NegPip/style setup, so an exception in any of
        # those would otherwise carry them into the NEXT generation.
        try:
            self._unload_lora_ideogram4()
        except Exception:
            pass

        # Strip any leftover block-swap offloaders (e.g. if setup raised mid-way).
        for _comp in ("transformer", "unconditional_transformer"):
            t = (self.ideogram4_components or {}).get(_comp)
            clear_model_fbcache(t)
            if t is not None and hasattr(t, "_block_offloader"):
                try:
                    delattr(t, "_block_offloader")
                except Exception:
                    pass
        self._ideogram4_offloaders = []

        if not gen_succeeded or model_key is None:
            clear_resident(self)
            for _comp in ("text_encoder", "transformer", "unconditional_transformer", "vae"):
                try:
                    self._ideogram4_move(_comp, "cpu")
                except Exception:
                    pass
        else:
            if keep_te:
                mark_resident(self, "text_encoder", model_key)
            else:
                try:
                    self._ideogram4_move("text_encoder", "cpu")
                except Exception:
                    pass
                discard_resident(self, "text_encoder")
            if keep_transformer:
                mark_resident(self, "transformer", model_key)
            else:
                try:
                    self._ideogram4_move("transformer", "cpu")
                    self._ideogram4_move("unconditional_transformer", "cpu")
                except Exception:
                    pass
                discard_resident(self, "transformer")
            if keep_vae:
                mark_resident(self, "vae", model_key)
            else:
                try:
                    self._ideogram4_move("vae", "cpu")
                except Exception:
                    pass
                discard_resident(self, "vae")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _generate_txt2img_ideogram4(self, params: Dict[str, Any],
                                    progress_callback=None, step_callback=None) -> tuple:
        if not self.ideogram4_components:
            raise RuntimeError("Ideogram 4 components not loaded. Please load an Ideogram 4 model first.")

        from core.models.ideogram4.ideogram4_pipeline_ops import (
            prepare_latents, denoise_loop, vae_decode,
        )

        print("[Ideogram4] Starting txt2img generation")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._ideogram4_common_params(params, 1024, 1024)
        prepared_loras = self._ideogram4_rewiring_preflight(params, cfg)
        self._ideogram4_negative_attention_preflight(params)
        scheduler = self.ideogram4_components["scheduler"]
        advanced_cfg = self._ideogram4_advanced_cfg(params)

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident,
            should_keep_resident, compute_model_key, additional_residency_nbytes,
            keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 20)) > 0
        invalidate_if_model_changed(
            self, params,
            offload_fn=lambda: (
                self._ideogram4_move("text_encoder", "cpu"),
                self._ideogram4_move("transformer", "cpu"),
                self._ideogram4_move("unconditional_transformer", "cpu"),
                self._ideogram4_move("vae", "cpu"),
            ),
        )
        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.ideogram4_components.get("text_encoder")
            if not (_kh_is_block_swapped or _kh_has_loras):
                _kh_components["transformer"] = (
                    self.ideogram4_components.get("transformer"),
                    self.ideogram4_components.get("unconditional_transformer"),
                )
            _kh_components["vae"] = self.ideogram4_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        # Ideogram 4 has no CPU-text-encoding mode, so TE eligibility is guard-only.
        _kh_keep_te = _kh_requested and _kh_guard_ok
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_is_block_swapped and not _kh_has_loras
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False

        try:
            style_active = bool(params.get("style_transfers") or (params.get("style_transfer") or {}).get("image"))
            if style_active:
                print("[Ideogram4] Style transfer active: disabling NAG/NegPip for this generation")
            print("[Ideogram4] Stage 1: Text encoding...")
            steps = cfg["num_inference_steps"]
            conditioning, _kh_keep_te = self._ideogram4_encode_schedule(
                params, cfg, steps, device, dtype, _kh_model_key, _kh_keep_te, style_active,
            )
            cond, nag_cfg, initial_weights = move_conditioning(conditioning.values[0], device)


            print("[Ideogram4] Stage 2: Prepare latents...")
            latents = prepare_latents(
                cfg["grid_h"], cfg["grid_w"], dtype=torch.float32, device=device, seed=cfg["seed"],
                packed_channels=cfg["packed_channels"],
            )
            from core.inference.initial_noise import perturb_tokens
            latents = perturb_tokens(latents, cfg["grid_h"], cfg["grid_w"], subpixels=4, channel_major=False)

            print("[Ideogram4] Stage 3: Denoising (dual-branch)...")
            if is_resident(self, "transformer", _kh_model_key):
                transformer = self.ideogram4_components["transformer"]
                uncond_transformer = self.ideogram4_components["unconditional_transformer"]
                self._ideogram4_offloaders = []
            else:
                transformer, uncond_transformer = self._ideogram4_stage_transformers(
                    device, params, progress_callback=progress_callback)
            set_ideogram4_attention_backend(
                transformer, uncond_transformer,
                params.get("attention_type", settings.attention_type),
            )
            if style_active:
                # Mask-extension correctness (see core.models.ideogram4.style_ideogram4) is only
                # implemented for the dense (B,1,L,L) boolean-mask "native" path -- the "flash"
                # backend bypasses attention_mask entirely via cu_seqlens, which would silently
                # miss the appended reference-K columns. Force native for the whole generation.
                set_ideogram4_attention_backend(transformer, uncond_transformer, "normal")
                print("[Ideogram4] Style transfer active: forcing native attention backend "
                      "(flash's cu_seqlens path cannot see the appended reference-K columns)")
            applied_lora = self._load_lora_ideogram4(params.get("loras") or [], parsed_files=prepared_loras)
            transformer = self._ideogram4_wrap_nag(transformer, nag_cfg)
            negpip_handle = None
            if any(weights is not None for _, _, weights in conditioning.values):
                from core.inference.negpip_ideogram4 import install_negpip
                negpip_handle = install_negpip(transformer, initial_weights)

            style_processors: List[Any] = []
            style_saved: List[Any] = []
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if style_active:
                # ``style_refs`` is populated (and style_cfg/style_ref_x0/style_eps_ref
                # left None) ONLY when ``params["style_transfers"]`` carries 2+
                # references -- a single reference always resolves through the
                # style_cfg/style_ref_x0/style_eps_ref triple, so that code path
                # (both here and inside denoise_loop/_run_loop) is untouched.
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._ideogram4_style_configs(
                        params, cfg["height"], cfg["width"], device, dtype,
                        model_key=_kh_model_key, keep_vae=_kh_keep_vae,
                    )
                if style_cfg is not None or style_refs is not None:
                    from core.models.ideogram4.style_ideogram4 import install_ideogram4_style_processors
                    style_processors, style_saved = install_ideogram4_style_processors(transformer)

            try:
                latents = denoise_loop(
                    transformer=transformer, unconditional_transformer=uncond_transformer,
                    scheduler=scheduler, latents=latents, cond=cond,
                    guidance_scale=cfg["guidance_scale"], num_inference_steps=cfg["num_inference_steps"],
                    grid_h=cfg["grid_h"], grid_w=cfg["grid_w"], height=cfg["height"], width=cfg["width"],
                    mu=cfg["mu"], std=cfg["std"],
                    progress_callback=progress_callback, advanced_cfg=advanced_cfg,
                    spectrum_params=params,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    negpip_processors=negpip_handle["procs"] if negpip_handle else (),
                    style_processors=style_processors, style_cfg=style_cfg,
                    style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                )
            finally:
                if style_saved:
                    from core.models.ideogram4.style_ideogram4 import restore_ideogram4_style_processors
                    restore_ideogram4_style_processors(style_saved)
                if negpip_handle is not None:
                    negpip_handle["restore"]()
                transformer = self._ideogram4_unwrap_nag(transformer)
                if applied_lora:
                    self._unload_lora_ideogram4()
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    self._ideogram4_unstage_transformers()
            # Transformer marked optimistically; _kh_gen_succeeded is set only AFTER
            # decode below, so a decode failure routes to the finally exception
            # branch (clear_resident + full offload), undoing this mark.
            del cond

            print("[Ideogram4] Stage 4: VAE decode...")
            if not is_resident(self, "vae", _kh_model_key):
                self._ideogram4_move("vae", device)
            self._apply_vae_tiling(self.ideogram4_components["vae"], getattr(self, "_vae_tiling", False))
            image = vae_decode(self.ideogram4_components["vae"], latents, cfg["grid_h"], cfg["grid_w"], color_flatten_strength=getattr(self, "_color_flatten_strength", 0))
            del latents
            if _kh_keep_vae:
                mark_resident(self, "vae", _kh_model_key)
            else:
                self._ideogram4_move("vae", "cpu")

            # All GPU work (incl. decode) succeeded.
            _kh_gen_succeeded = True

            print("[Ideogram4] txt2img completed")
            return image, cfg["seed"], 0
        except Exception as e:
            print(f"[Ideogram4] Generation error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            self._ideogram4_cleanup(
                model_key=_kh_model_key, gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te, keep_transformer=_kh_keep_transformer, keep_vae=_kh_keep_vae,
            )

    def _generate_img2img_ideogram4(self, params: Dict[str, Any], init_image: Image.Image,
                                    progress_callback=None, step_callback=None) -> tuple:
        if not self.ideogram4_components:
            raise RuntimeError("Ideogram 4 components not loaded.")

        from core.models.ideogram4.ideogram4_pipeline_ops import (
            vae_encode, denoise_loop_img2img, vae_decode,
        )

        print("[Ideogram4] Starting img2img generation")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._ideogram4_common_params(params, init_image.width, init_image.height)
        prepared_loras = self._ideogram4_rewiring_preflight(params, cfg)
        self._ideogram4_negative_attention_preflight(params)
        denoising_strength = float(params.get("denoising_strength", 0.7))
        scheduler = self.ideogram4_components["scheduler"]
        advanced_cfg = self._ideogram4_advanced_cfg(params)

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident,
            should_keep_resident, compute_model_key, additional_residency_nbytes,
            keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 20)) > 0
        invalidate_if_model_changed(
            self, params,
            offload_fn=lambda: (
                self._ideogram4_move("text_encoder", "cpu"),
                self._ideogram4_move("transformer", "cpu"),
                self._ideogram4_move("unconditional_transformer", "cpu"),
                self._ideogram4_move("vae", "cpu"),
            ),
        )
        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.ideogram4_components.get("text_encoder")
            if not (_kh_is_block_swapped or _kh_has_loras):
                _kh_components["transformer"] = (
                    self.ideogram4_components.get("transformer"),
                    self.ideogram4_components.get("unconditional_transformer"),
                )
            _kh_components["vae"] = self.ideogram4_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_is_block_swapped and not _kh_has_loras
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False

        try:
            style_active = bool(params.get("style_transfers") or (params.get("style_transfer") or {}).get("image"))
            if style_active:
                print("[Ideogram4] Style transfer active: disabling NAG/NegPip for this generation")
            print("[Ideogram4] Stage 1: Text encoding...")
            steps = cfg["num_inference_steps"]
            from core.models.ideogram4.ideogram4_pipeline_ops import edit_start_step
            steps -= edit_start_step(steps, denoising_strength)
            conditioning, _kh_keep_te = self._ideogram4_encode_schedule(
                params, cfg, steps, device, dtype, _kh_model_key, _kh_keep_te, style_active,
            )
            cond, nag_cfg, initial_weights = move_conditioning(conditioning.values[0], device)


            print("[Ideogram4] Stage 2: Encoding init image...")
            # First use of the VAE this generation: the cross-generation entry point.
            if not is_resident(self, "vae", _kh_model_key):
                self._ideogram4_move("vae", device)
            init_latents = vae_encode(
                self.ideogram4_components["vae"], init_image, cfg["height"], cfg["width"],
                device=device, dtype=torch.float32,
            )
            if not _kh_keep_vae:
                self._ideogram4_move("vae", "cpu")
            if torch.cuda.is_available() and not _kh_keep_vae:
                torch.cuda.empty_cache()

            print("[Ideogram4] Stage 3: Denoising (SDEdit)...")
            if is_resident(self, "transformer", _kh_model_key):
                transformer = self.ideogram4_components["transformer"]
                uncond_transformer = self.ideogram4_components["unconditional_transformer"]
                self._ideogram4_offloaders = []
            else:
                transformer, uncond_transformer = self._ideogram4_stage_transformers(
                    device, params, progress_callback=progress_callback)
            set_ideogram4_attention_backend(
                transformer, uncond_transformer,
                params.get("attention_type", settings.attention_type),
            )
            if style_active:
                set_ideogram4_attention_backend(transformer, uncond_transformer, "normal")
                print("[Ideogram4] Style transfer active: forcing native attention backend "
                      "(flash's cu_seqlens path cannot see the appended reference-K columns)")
            applied_lora = self._load_lora_ideogram4(params.get("loras") or [], parsed_files=prepared_loras)
            transformer = self._ideogram4_wrap_nag(transformer, nag_cfg)
            negpip_handle = None
            if any(weights is not None for _, _, weights in conditioning.values):
                from core.inference.negpip_ideogram4 import install_negpip
                negpip_handle = install_negpip(transformer, initial_weights)

            style_processors: List[Any] = []
            style_saved: List[Any] = []
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if style_active:
                # See the txt2img comment above for the single-ref/multi-ref
                # routing invariant.
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._ideogram4_style_configs(
                        params, cfg["height"], cfg["width"], device, dtype,
                        model_key=_kh_model_key, keep_vae=_kh_keep_vae,
                    )
                if style_cfg is not None or style_refs is not None:
                    from core.models.ideogram4.style_ideogram4 import install_ideogram4_style_processors
                    style_processors, style_saved = install_ideogram4_style_processors(transformer)

            try:
                latents = denoise_loop_img2img(
                    transformer=transformer, unconditional_transformer=uncond_transformer,
                    scheduler=scheduler, init_latents=init_latents, denoising_strength=denoising_strength,
                    cond=cond, guidance_scale=cfg["guidance_scale"],
                    num_inference_steps=cfg["num_inference_steps"],
                    grid_h=cfg["grid_h"], grid_w=cfg["grid_w"], height=cfg["height"], width=cfg["width"],
                    mu=cfg["mu"], std=cfg["std"], seed=cfg["seed"],
                    progress_callback=progress_callback, advanced_cfg=advanced_cfg,
                    spectrum_params=params,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    negpip_processors=negpip_handle["procs"] if negpip_handle else (),
                    style_processors=style_processors, style_cfg=style_cfg,
                    style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                )
            finally:
                if style_saved:
                    from core.models.ideogram4.style_ideogram4 import restore_ideogram4_style_processors
                    restore_ideogram4_style_processors(style_saved)
                if negpip_handle is not None:
                    negpip_handle["restore"]()
                transformer = self._ideogram4_unwrap_nag(transformer)
                if applied_lora:
                    self._unload_lora_ideogram4()
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    self._ideogram4_unstage_transformers()
            # Transformer marked optimistically; _kh_gen_succeeded is set only AFTER
            # decode below, so a decode failure routes to the finally exception
            # branch (clear_resident + full offload), undoing this mark.
            del cond, init_latents

            print("[Ideogram4] Stage 4: VAE decode...")
            if not is_resident(self, "vae", _kh_model_key):
                self._ideogram4_move("vae", device)
            self._apply_vae_tiling(self.ideogram4_components["vae"], getattr(self, "_vae_tiling", False))
            image = vae_decode(self.ideogram4_components["vae"], latents, cfg["grid_h"], cfg["grid_w"], color_flatten_strength=getattr(self, "_color_flatten_strength", 0))
            del latents
            if _kh_keep_vae:
                mark_resident(self, "vae", _kh_model_key)
            else:
                self._ideogram4_move("vae", "cpu")

            # All GPU work (incl. decode) succeeded.
            _kh_gen_succeeded = True

            print("[Ideogram4] img2img completed")
            return image, cfg["seed"], 0
        except Exception as e:
            print(f"[Ideogram4] img2img error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            self._ideogram4_cleanup(
                model_key=_kh_model_key, gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te, keep_transformer=_kh_keep_transformer, keep_vae=_kh_keep_vae,
            )

    def _generate_inpaint_ideogram4(self, params: Dict[str, Any],
                                    init_image: Image.Image, mask_image: Image.Image,
                                    progress_callback=None, step_callback=None) -> tuple:
        if not self.ideogram4_components:
            raise RuntimeError("Ideogram 4 components not loaded.")

        from core.models.ideogram4.ideogram4_pipeline_ops import (
            vae_encode, denoise_loop_inpaint, vae_decode, prepare_mask_latent,
        )

        print("[Ideogram4] Starting inpaint generation (repaint)")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._ideogram4_common_params(params, init_image.width, init_image.height)
        prepared_loras = self._ideogram4_rewiring_preflight(params, cfg)
        self._ideogram4_negative_attention_preflight(params)
        denoising_strength = float(params.get("denoising_strength", 0.8))
        mask_blur = int(params.get("mask_blur", 4))
        scheduler = self.ideogram4_components["scheduler"]
        advanced_cfg = self._ideogram4_advanced_cfg(params)

        width, height = cfg["width"], cfg["height"]
        if (init_image.width, init_image.height) != (width, height):
            init_image = init_image.resize((width, height), Image.LANCZOS)
        if (mask_image.width, mask_image.height) != (width, height):
            mask_image = mask_image.resize((width, height), Image.NEAREST)
        if mask_blur > 0:
            from PIL import ImageFilter
            mask_image = mask_image.filter(ImageFilter.GaussianBlur(mask_blur))

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident,
            should_keep_resident, compute_model_key, additional_residency_nbytes,
            keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 20)) > 0
        invalidate_if_model_changed(
            self, params,
            offload_fn=lambda: (
                self._ideogram4_move("text_encoder", "cpu"),
                self._ideogram4_move("transformer", "cpu"),
                self._ideogram4_move("unconditional_transformer", "cpu"),
                self._ideogram4_move("vae", "cpu"),
            ),
        )
        _kh_components = {}
        if _kh_requested:
            _kh_components["text_encoder"] = self.ideogram4_components.get("text_encoder")
            if not (_kh_is_block_swapped or _kh_has_loras):
                _kh_components["transformer"] = (
                    self.ideogram4_components.get("transformer"),
                    self.ideogram4_components.get("unconditional_transformer"),
                )
            _kh_components["vae"] = self.ideogram4_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_is_block_swapped and not _kh_has_loras
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False

        try:
            style_active = bool(params.get("style_transfers") or (params.get("style_transfer") or {}).get("image"))
            if style_active:
                print("[Ideogram4] Style transfer active: disabling NAG/NegPip for this generation")
            print("[Ideogram4] Stage 1: Text encoding...")
            steps = cfg["num_inference_steps"]
            from core.models.ideogram4.ideogram4_pipeline_ops import edit_start_step
            steps -= edit_start_step(steps, denoising_strength)
            conditioning, _kh_keep_te = self._ideogram4_encode_schedule(
                params, cfg, steps, device, dtype, _kh_model_key, _kh_keep_te, style_active,
            )
            cond, nag_cfg, initial_weights = move_conditioning(conditioning.values[0], device)


            print("[Ideogram4] Stage 2: Encoding init image + mask...")
            # First use of the VAE this generation: the cross-generation entry point.
            if not is_resident(self, "vae", _kh_model_key):
                self._ideogram4_move("vae", device)
            init_latents = vae_encode(
                self.ideogram4_components["vae"], init_image, height, width,
                device=device, dtype=torch.float32,
            )
            if not _kh_keep_vae:
                self._ideogram4_move("vae", "cpu")
            if torch.cuda.is_available() and not _kh_keep_vae:
                torch.cuda.empty_cache()
            mask_latent = prepare_mask_latent(
                mask_image, cfg["grid_h"], cfg["grid_w"], device=device, dtype=torch.float32,
            )

            print("[Ideogram4] Stage 3: Denoising (repaint)...")
            if is_resident(self, "transformer", _kh_model_key):
                transformer = self.ideogram4_components["transformer"]
                uncond_transformer = self.ideogram4_components["unconditional_transformer"]
                self._ideogram4_offloaders = []
            else:
                transformer, uncond_transformer = self._ideogram4_stage_transformers(
                    device, params, progress_callback=progress_callback)
            set_ideogram4_attention_backend(
                transformer, uncond_transformer,
                params.get("attention_type", settings.attention_type),
            )
            if style_active:
                set_ideogram4_attention_backend(transformer, uncond_transformer, "normal")
                print("[Ideogram4] Style transfer active: forcing native attention backend "
                      "(flash's cu_seqlens path cannot see the appended reference-K columns)")
            applied_lora = self._load_lora_ideogram4(params.get("loras") or [], parsed_files=prepared_loras)
            transformer = self._ideogram4_wrap_nag(transformer, nag_cfg)
            negpip_handle = None
            if any(weights is not None for _, _, weights in conditioning.values):
                from core.inference.negpip_ideogram4 import install_negpip
                negpip_handle = install_negpip(transformer, initial_weights)

            style_processors: List[Any] = []
            style_saved: List[Any] = []
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if style_active:
                # See the txt2img comment above for the single-ref/multi-ref
                # routing invariant.
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._ideogram4_style_configs(
                        params, height, width, device, dtype,
                        model_key=_kh_model_key, keep_vae=_kh_keep_vae,
                    )
                if style_cfg is not None or style_refs is not None:
                    from core.models.ideogram4.style_ideogram4 import install_ideogram4_style_processors
                    style_processors, style_saved = install_ideogram4_style_processors(transformer)

            try:
                latents = denoise_loop_inpaint(
                    transformer=transformer, unconditional_transformer=uncond_transformer,
                    scheduler=scheduler, init_latents=init_latents, mask_latent=mask_latent,
                    denoising_strength=denoising_strength, cond=cond,
                    guidance_scale=cfg["guidance_scale"], num_inference_steps=cfg["num_inference_steps"],
                    grid_h=cfg["grid_h"], grid_w=cfg["grid_w"], height=height, width=width,
                    mu=cfg["mu"], std=cfg["std"], seed=cfg["seed"],
                    progress_callback=progress_callback, advanced_cfg=advanced_cfg,
                    spectrum_params=params,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    negpip_processors=negpip_handle["procs"] if negpip_handle else (),
                    style_processors=style_processors, style_cfg=style_cfg,
                    style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                )
            finally:
                if style_saved:
                    from core.models.ideogram4.style_ideogram4 import restore_ideogram4_style_processors
                    restore_ideogram4_style_processors(style_saved)
                if negpip_handle is not None:
                    negpip_handle["restore"]()
                transformer = self._ideogram4_unwrap_nag(transformer)
                if applied_lora:
                    self._unload_lora_ideogram4()
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    self._ideogram4_unstage_transformers()
            # Transformer marked optimistically; _kh_gen_succeeded is set only AFTER
            # decode below, so a decode failure routes to the finally exception
            # branch (clear_resident + full offload), undoing this mark.
            del cond, init_latents, mask_latent

            print("[Ideogram4] Stage 4: VAE decode...")
            if not is_resident(self, "vae", _kh_model_key):
                self._ideogram4_move("vae", device)
            self._apply_vae_tiling(self.ideogram4_components["vae"], getattr(self, "_vae_tiling", False))
            image = vae_decode(self.ideogram4_components["vae"], latents, cfg["grid_h"], cfg["grid_w"], color_flatten_strength=getattr(self, "_color_flatten_strength", 0))
            del latents
            if _kh_keep_vae:
                mark_resident(self, "vae", _kh_model_key)
            else:
                self._ideogram4_move("vae", "cpu")

            # All GPU work (incl. decode) succeeded.
            _kh_gen_succeeded = True

            print("[Ideogram4] inpaint completed")
            return image, cfg["seed"], 0
        except Exception as e:
            print(f"[Ideogram4] inpaint error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            self._ideogram4_cleanup(
                model_key=_kh_model_key, gen_succeeded=_kh_gen_succeeded,
                keep_te=_kh_keep_te, keep_transformer=_kh_keep_transformer, keep_vae=_kh_keep_vae,
            )
