from api.param_defaults import GENERATION_DEFAULTS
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

class AnimaMixin:
    """AnimaMixin: anima backend methods extracted verbatim from pipeline.py."""

    def _anima_resolve_dtype(self, dtype_str: Optional[str] = None) -> torch.dtype:
        if dtype_str == "fp16":
            return torch.float16
        if dtype_str == "fp32":
            return torch.float32
        return torch.bfloat16

    @staticmethod
    def _anima_lora_warn(message: str, code: str) -> None:
        """Record a user-visible generation warning. ``message`` rides into the
        output PNG's text chunk and the API's ``warnings[]``, so it must never
        carry an absolute path."""
        print(f"[Anima LoRA] WARNING: {message}")
        try:
            from api.generation_status import add_warning
            add_warning(message, code=code)
        except Exception:
            pass

    # -- LoRA lifetime -------------------------------------------------------
    #
    # Owned by ``core.adapters.AdapterSession``: it resolves, parses and plans
    # every selected file against the live DiT BEFORE mutating a slot, then
    # installs the whole request or none of it, and holds the weakref-keyed
    # bookkeeping and its reset. What stays here is Anima's -- the target
    # enumeration, the two key codecs, this backend's own per-file warnings and
    # one branch.

    @staticmethod
    def _anima_resolve_lora_path(raw_path):
        from core.extensions.lora_manager import lora_manager

        return lora_manager._resolve_lora_path(raw_path)

    def _anima_missing_lora(self, lora_file, _raw_path):
        """Warn and SKIP rather than refuse here.

        Anima's contract is that ``warnings[]`` carries every failure's code
        while the response names one (refusal_error_code_cheap_test), so a miss
        must not stop the request at the first bad file. ``_load_lora_anima``
        takes the joined verdict once every file has been resolved.
        """
        message = f"LoRA '{lora_file}': file not found"
        self._anima_lora_warn(message, "lora_not_found")
        self._anima_lora_missing.append(message)
        return None

    @property
    def _anima_lora_session(self):
        """The per-backend session, created on first use.

        The mixin has no ``__init__`` of its own, so this cannot be a
        constructor assignment.
        """
        session = getattr(self, "_anima_lora_session_instance", None)
        if session is None:
            from core.adapters import AdapterSession

            session = AdapterSession(
                resolve_path=self._anima_resolve_lora_path,
                warn=self._anima_lora_warn,
                architecture="anima",
                # Bound on the composed PipelineManager, not on this
                # mixin; `getattr` keeps a bare-mixin unit test
                # constructible (adapter_key_normalization_gate).
                base_latent=getattr(self, "base_latent_identity", None),
                label="Anima LoRA",
                count_declared_branches=self._anima_declared_branches,
                missing_file=self._anima_missing_lora,
                prepare_file=self._anima_prepare_lora_file,
                describe_zero_targets=self._anima_zero_target_message,
            )
            self._anima_lora_session_instance = session
        return session

    def _anima_lora_components(self):
        """The one component Anima LoRAs touch.

        Rebuilt from ``anima_components`` on every call, so a DiT swap reaches
        the session's weakref reset instead of being remembered here.
        """
        from core.adapters import AdapterComponent
        from core.models.anima.anima_lora import iter_anima_lora_slots

        components = getattr(self, "anima_components", None) or {}
        return [AdapterComponent(
            name="transformer",
            module=components.get("transformer"),
            iter_targets=iter_anima_lora_slots,
            build_branch=self._anima_build_lora_branch,
            block_swap_active=self._anima_block_swap_live,
        )]

    def _anima_block_swap_live(self) -> bool:
        """Is an offloader already splitting the DiT's blocks?

        Accurate here: every generate path sets ``_anima_offloader`` -- through
        ``_anima_stage_transformer``, or to None on the keep-hot resident branch
        -- immediately before ``_load_lora_anima``.
        """
        offloader = getattr(self, "_anima_offloader", None)
        return offloader is not None and bool(getattr(offloader, "blocks_to_swap", 0))

    @property
    def _anima_lora_original_modules(self):
        """Module path -> the pre-LoRA Linear of the DiT in hand.

        Read WITHOUT the reload check on purpose: the reload gate has to observe
        a stale map, not one that resets itself on being looked at.
        ``AdapterSession.bind`` does the reset, on the load and unload paths.
        """
        return self._anima_lora_session.state("transformer").originals

    @property
    def _anima_lora_wrapped_keys(self):
        return self._anima_lora_session.state("transformer").wrapped

    @staticmethod
    def _anima_declared_branches(tensors, _components) -> int:
        """Complete factor GROUPS, not ``.lora_down.weight`` keys: the
        interchange codec spells its halves ``lora_A``/``lora_B`` and a LyCORIS
        file has neither, so a key tally would be zero for both and never
        report a partial one.
        """
        from core.models.anima.anima_lora import declared_branch_count

        return declared_branch_count(tensors)

    def _anima_prepare_lora_file(self, file):
        """This file's grouped tensors, parsed and reported once.

        The session runs this before the file is planned, so a file that matches
        nothing still reports its dropped and unresolvable keys before its
        refusal.
        """
        from core.models.anima.anima_lora import (FULL_SCOPE, detect_lora_format,
                                                  iter_anima_lora_targets,
                                                  normalise_lora_state_dict,
                                                  unmatched_source_keys)

        grouped = normalise_lora_state_dict(file.tensors)
        print(f"[Anima LoRA] {file.name} format={detect_lora_format(file.tensors)} "
              f"keys={len(file.tensors)} matched_modules={len(grouped)} "
              f"strength={file.strength}")

        dropped = unmatched_source_keys(file.tensors, grouped)
        if dropped:
            self._anima_lora_warn(
                f"LoRA '{file.name}' has {len(dropped)} tensor key(s) in no "
                f"recognised Anima LoRA format, or not part of a complete "
                f"factor group (first few: {dropped[:5]}) -- not applied.",
                "anima_lora_keys_unrecognised")

        transformer = (getattr(self, "anima_components", None) or {}).get("transformer")
        exposed = set() if transformer is None else {
            path for path, _parent, _attr, _current
            in iter_anima_lora_targets(transformer, FULL_SCOPE)}
        unmatched = sorted(set(grouped) - exposed)
        if unmatched:
            self._anima_lora_warn(
                f"LoRA '{file.name}' targets {len(unmatched)} module(s) that the "
                f"loaded Anima DiT does not expose (first few: {unmatched[:5]}) "
                f"-- skipped.",
                "anima_lora_targets_unresolved")
        return grouped

    def _anima_build_lora_branch(self, request):
        """The branch for one target, ``None`` when this file names no key for it,
        or ``SHAPE_MISMATCH`` when its factors do not fit. Nothing is installed
        here."""
        from core.adapters import SHAPE_MISMATCH, PreparedBranch
        from core.models.anima.anima_lora import build_lora_branch

        group = request.prepared.get(request.module_path)
        if group is None:
            return None
        branch = build_lora_branch(request.base, group, request.module_path)
        if branch is SHAPE_MISMATCH:
            return branch
        # Strength is folded into the branch's own scale by ``add_branch``, never
        # multiplied onto its delta.
        return PreparedBranch(branch, request.file.strength)

    def _anima_zero_target_message(self, file, counts) -> str:
        """The zero-target refusal text. The session owns the DECISION to refuse;
        the sentence is Anima's."""
        return (f"LoRA '{file.name}': matched 0 target(s) out of {len(file.tensors)} "
                f"key(s) against the loaded Anima DiT (wrong architecture or key "
                f"format?)")

    def _load_lora_anima(self, lora_configs: List[Dict]) -> int:
        """Wrap target Linear modules of the Anima DiT with LoRA adapters.

        The wrapped set is derived per file from its own keys, so an
        attention-only LoRA and a full attention+mlp+llm_adapter one both apply
        in full. Each target Linear is covered ONCE by a
        ``CompositeAdapterLayer`` and each selected LoRA adds a NAMED branch to
        it, so two Anima LoRAs over the same module SUM instead of being
        refused. Nothing is installed until every file has been resolved, parsed
        and validated.

        Raises RuntimeError when a requested LoRA cannot be applied: a
        generation that silently ignores a selected LoRA is not a success.
        """
        from api.error_handlers import with_error_code

        # Unconditional, and BEFORE the empty-config exit: a DiT reload or a
        # restore that failed in an earlier request must not leak the previous
        # DiT's modules into this generation.
        self._unload_lora_anima()

        if not lora_configs:
            return 0

        if not self.anima_components:
            raise RuntimeError(
                "[Anima LoRA] cannot apply the selected LoRA(s): Anima components are not loaded"
            )

        # Every file is resolved before any is planned, and a miss is warned
        # and skipped rather than refused: the response names one failure while
        # ``warnings[]`` carries every code (refusal_error_code_cheap_test).
        self._anima_lora_missing: List[str] = []
        files = self._anima_lora_session.parse(lora_configs)
        from core.adapters import AdapterIncompatible
        from core.models.anima.te_source import validate_adapter_references
        validate_adapter_references(files, self.anima_components.get("text_encoder_reference"),
                                    explicit=bool(self.anima_components.get("text_encoder_explicit")))
        from core.rewiring.adapters import resolve_adapter_topology, HybridPayloadTransaction
        from core.models.anima.residual_unet import restore_topology, validate_topology_identity
        model = self.anima_components["transformer"]
        try:
            required = resolve_adapter_topology(model, files, validate_topology_identity)
        except ValueError as exc:
            raise AdapterIncompatible(str(exc), code="lora_rewiring_incompatible") from exc
        transaction = HybridPayloadTransaction(model, files, required, restore_topology)
        components = self._anima_lora_components()
        try:
            applied = self._anima_lora_session.load(files, components).applied
            transaction.install()
            self._anima_lora_session.own_cleanup(components[0], transaction.restore)
        except Exception:
            try:
                self._anima_lora_session.unload(components)
            finally:
                transaction.restore()
            raise
        if self._anima_lora_missing:
            # Restore first, so the failure leaves a clean DiT.
            self._unload_lora_anima()
            raise with_error_code(
                RuntimeError("[Anima LoRA] " + "; ".join(self._anima_lora_missing)),
                "lora_not_found")
        return applied

    def _unload_lora_anima(self) -> int:
        """Restore every Anima DiT Linear to its pre-LoRA original.

        The wrapped set is snapshotted after the session's reload check, so a
        wrapped path the DiT no longer exposes is still reported: its composite
        is still installed and the DiT still carries LoRA weights.
        """
        from core.models.anima.anima_lora import FULL_SCOPE, iter_anima_lora_targets

        components = self._anima_lora_components()
        wrapped = set(self._anima_lora_session.bind(components[0]).wrapped)
        try:
            restored = self._anima_lora_session.unload(components)
        finally:
            saved = self.__dict__.pop("_anima_topology_restore", None)
            if saved is not None and saved[0]() is not None:
                from core.models.anima.residual_unet import restore_topology
                restore_topology(saved[0](), saved[1])

        transformer = components[0].module
        if wrapped and transformer is not None:
            exposed = {path for path, _parent, _attr, _current
                       in iter_anima_lora_targets(transformer, FULL_SCOPE)}
            unresolved = sorted(wrapped - exposed)
            if unresolved:
                self._anima_lora_warn(
                    f"{len(unresolved)} Anima LoRA wrapper(s) could not be removed (first few: "
                    f"{unresolved[:5]}); the DiT may still carry LoRA weights.",
                    "lora_unload_failed")
        return restored

    def _anima_partition_preflight(self, params, schedule=None):
        from api.param_defaults import GENERATION_DEFAULTS
        from api.error_handlers import ValidationError
        from core.models.anima.partition_generation import generation_model, normalize_partition_config, resolve_model_partition_plan
        from core.inference.partition_conditioning import normalize_reference_guides
        conditions = params.get("controlnet_images") or []
        try:
            from core.models.anima.control_lllite import validate_entries
            validate_entries(self.anima_components["transformer"], conditions)
            normalize_reference_guides([entry for entry in conditions if entry.get("is_reference_guide")])
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        if conditions and any(params.get(key) for key in ("spectrum_enable", "fbcache_enable")):
            raise ValidationError("Anima image conditions require uncached prediction so each scheduled condition is applied")
        if normalize_partition_config(params.get("anima_partition"))["mode"] == "off":
            return
        if schedule is None:
            schedule = self._anima_prompt_schedule(params, int(params.get("steps", GENERATION_DEFAULTS["steps"])))
        # NegPip and negative-attention routing are armed per tile (_ArmedPartitionDriver); NAG remains refused.
        wrapped = any(texts.nag_negative for texts in schedule.values)
        try:
            generation_model(self.anima_components["transformer"], params, wrapped=bool(wrapped),
                reference=bool(params.get("style_transfer") or params.get("style_transfers")))
            if 'width' in params and 'height' in params:
                from core.models.anima.vae_alignment import generation_canvas_stride, generation_token_stride
                model = self.anima_components['transformer']
                stride, snap = generation_token_stride(model), generation_canvas_stride(model)
                height, width = (max(snap, int(params[key])//snap*snap)//stride for key in ('height', 'width'))
                resolve_model_partition_plan(model, params.get('anima_partition'), height, width)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def _anima_prepare_reference_guides(self, params, width, height, device, seed, keep_vae):
        entries = [entry for entry in params.get("controlnet_images") or [] if entry.get("is_reference_guide")]
        if not entries:
            return []
        from core.models.anima.reference_guide import prepare_guides
        from core.inference.cancellation import raise_if_cancelled
        from core.keep_hot import discard_resident
        self._anima_move("vae", device)
        try:
            return prepare_guides(self.anima_components["vae"], entries, width=width, height=height,
                device=device, dtype=torch.bfloat16, seed=seed, cancelled=raise_if_cancelled)
        finally:
            if not keep_vae:
                self._anima_move("vae", "cpu")
                discard_resident(self, "vae")

    def _anima_rewiring_metadata(self, params, transformer, height, width):
        from api.error_handlers import ValidationError
        from core.inference.fbcache import fbcache_active
        from core.rewiring.spec import digest, preview_plan
        topology = getattr(transformer, "_residual_unet_spec", None)
        if topology is None:
            params.pop("dit_rewiring_actual", None)
            return
        if fbcache_active(params):
            raise ValidationError("Anima residual U-Net generation does not support FBCache")
        from core.models.anima.vae_alignment import generation_token_stride
        stride = generation_token_stride(transformer)
        try:
            if height % stride or width % stride:
                raise ValueError("Anima rewiring requires the native token grid")
            from core.models.anima.token_lift import hidden_stride
            stride = hidden_stride(transformer)
            preview_plan(topology, height // stride, width // stride)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        params["dit_rewiring_actual"] = {
            "spec": topology, "spec_sha256": digest(topology), "kv_cache": False}

    @staticmethod
    def _anima_advanced_cfg(params: Dict[str, Any]) -> Dict[str, Any]:
        """Collect Advanced-CFG knobs from a generation params dict.

        Returns a dict consumed by anima_pipeline_ops._apply_advanced_cfg.
        Missing keys fall back to no-op defaults (constant CFG, no rescale,
        no threshold).
        """
        from core.inference.initial_cfg import validate_initial_cfg
        validate_initial_cfg(params)
        from api.param_defaults import GENERATION_DEFAULTS
        return {
            "cfg_initial_update_enabled": params.get("cfg_initial_update_enabled", GENERATION_DEFAULTS["cfg_initial_update_enabled"]),
            "cfg_initial_update_max_rms": params.get("cfg_initial_update_max_rms", GENERATION_DEFAULTS["cfg_initial_update_max_rms"]),
            "cfg_initial_update_sigma_min": params.get("cfg_initial_update_sigma_min", GENERATION_DEFAULTS["cfg_initial_update_sigma_min"]),
            "cfg_guidance_interval_enabled": params.get("cfg_guidance_interval_enabled", GENERATION_DEFAULTS["cfg_guidance_interval_enabled"]),
            "cfg_guidance_interval_sigma_max": params.get("cfg_guidance_interval_sigma_max", GENERATION_DEFAULTS["cfg_guidance_interval_sigma_max"]),
            "cfg_schedule_type": params.get("cfg_schedule_type", "constant"),
            "cfg_schedule_min": params.get("cfg_schedule_min", 1.0),
            "cfg_schedule_max": params.get("cfg_schedule_max"),
            "cfg_schedule_power": params.get("cfg_schedule_power", 2.0),
            "cfg_rescale_snr_alpha": params.get("cfg_rescale_snr_alpha", 0.0),
            "dynamic_threshold_percentile": params.get("dynamic_threshold_percentile", 0.0),
            "dynamic_threshold_mimic_scale": params.get("dynamic_threshold_mimic_scale", 1.0),
            "developer_mode": params.get("developer_mode", False),
        }

    @staticmethod
    def _anima_prompt_schedule(params, steps):
        negative = params.get("negative_prompt") or ""
        nag_text = params.get("nag_negative_prompt") or negative
        if not (params.get("nag_enable")
                and abs(float(params.get("nag_scale", 1.0) or 1.0) - 1.0) > 1e-5):
            nag_text = ""
        return build_prompt_schedule(steps, params.get("prompt") or "", negative, nag_text)

    def _anima_encode_schedule(
        self, schedule, text_encoder, qwen3_tokenizer, t5_tokenizer, guidance_scale, params,
        enc_device, device, dtype, model_key, keep_encoder, cpu_encoding, encoder_quantization,
    ):
        from core.inference.cancellation import raise_if_cancelled
        from core.inference.negative_attention import routing_alpha, routing_enabled
        from core.inference.negpip_anima import build_anima_negpip_weights
        from core.prompts.prompt_parser import prompt_has_negative_weight

        nag_enabled = any(texts.nag_negative for texts in schedule.values)
        routing = routing_enabled(params)
        alpha = routing_alpha(params) if routing else 0.0
        kept = keep_encoder

        def negpip_weights(text, embed):
            if embed is None:
                return None
            return build_anima_negpip_weights(text, embed["t5_input_ids"], t5_tokenizer, device, dtype)

        def encode(texts):
            nonlocal kept
            raise_if_cancelled()
            cfg_negative = "" if routing else texts.negative
            routed_text = texts.negative if routing and alpha > 0 and texts.negative.strip() else None
            (cond, uncond, nag, routed), kept = self._anima_encode_conditioning(
                text_encoder, qwen3_tokenizer, t5_tokenizer,
                texts.positive, cfg_negative, guidance_scale, params,
                enc_device, device, dtype, model_key, keep_encoder, cpu_encoding, encoder_quantization,
                nag_text=texts.nag_negative if nag_enabled else "",
                schedule_nag=nag_enabled,
                routed_negative=routed_text,
            )
            # Must match _anima_encode_conditioning's skip_emphasis, or emphasis applies twice.
            signed = PromptTexts(texts.positive, cfg_negative, texts.nag_negative).has_negative_weight \
                or prompt_has_negative_weight(routed_text or "")
            weights = (None, None, None)
            if signed:
                weights = tuple(negpip_weights(text, embed) for text, embed in
                                zip((texts.positive, cfg_negative, texts.nag_negative), (cond, uncond, nag)))
            if routed is not None:
                routed = {"embeds": routed, "weights": negpip_weights(routed_text, routed) if signed else None}
            return cond, uncond, nag, weights, routed

        encoded = encode_conditioning_schedule(schedule, encode)
        return encoded, kept

    def _anima_encode_conditioning(
        self,
        text_encoder,
        qwen3_tokenizer,
        t5_tokenizer,
        prompt,
        negative_prompt,
        guidance_scale,
        params,
        enc_device,
        output_device,
        compute_dtype,
        model_key,
        keep_text_encoder,
        cpu_text_encoding,
        text_encoder_quantization,
        *, nag_text=None, schedule_nag=False, routed_negative=None,
    ):
        """Own Anima's positive, CFG, NAG and routed-negative text-encoder phase.

        ``routed_negative`` (negative_attention_routing) is encoded on its own and
        forces the empty-prompt branch, which is also the routing's null context."""
        from core.inference.prompt_embedding_cache import (
            conditioning_cache_key, generation_prompt_cache, tokenizer_cache_key,
        )
        from core.keep_hot import discard_resident, is_resident, mark_resident
        from core.models.anima.anima_pipeline_ops import encode_prompt
        from core.inference.initial_cfg import needs_cfg_branch
        from core.prompts.prompt_parser import prompt_has_negative_weight

        needs_branch = needs_cfg_branch(guidance_scale, params) or routed_negative is not None
        if nag_text is None:
            nag_text = params.get("nag_negative_prompt") or negative_prompt or ""
        nag_enabled = bool(params.get("nag_enable", False)) \
            and abs(float(params.get("nag_scale", 1.0) or 1.0) - 1.0) > 1e-5 \
            and (schedule_nag or bool(nag_text))
        use_negpip = PromptTexts(prompt, negative_prompt, nag_text if nag_enabled else "").has_negative_weight \
            or prompt_has_negative_weight(routed_negative or "")
        encoder_dtype = getattr(text_encoder, "dtype", None)
        if encoder_dtype is None:
            encoder_dtype = next(text_encoder.parameters()).dtype
        cache_key = conditioning_cache_key(
            "anima", model_key, qwen3_tokenizer, enc_device, encoder_dtype,
            prompt,
            negative_prompt if needs_branch else None,
            nag_text if nag_enabled else None,
            needs_branch,
            nag_enabled,
            use_negpip,
            tokenizer_cache_key(t5_tokenizer),
            str(compute_dtype),
            routed_negative,
        )
        cached, cache_hit = generation_prompt_cache.get(
            text_encoder, cache_key, output_device,
        )
        was_resident = is_resident(self, "text_encoder", model_key)
        if cache_hit:
            if not keep_text_encoder and not cpu_text_encoding:
                self._anima_move("text_encoder", "cpu")
                discard_resident(self, "text_encoder")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return cached, (keep_text_encoder and was_resident)

        if not cpu_text_encoding and not was_resident:
            text_encoder = self._anima_move(
                "text_encoder", output_device, text_encoder_quantization,
            )
        cond = encode_prompt(
            text_encoder, qwen3_tokenizer, t5_tokenizer, prompt,
            device=enc_device, dtype=compute_dtype,
            qwen3_max_length=None, t5_max_length=None,
            skip_emphasis=use_negpip,
        )
        uncond = None
        if needs_branch:
            uncond = encode_prompt(
                text_encoder, qwen3_tokenizer, t5_tokenizer, negative_prompt,
                device=enc_device, dtype=compute_dtype,
                qwen3_max_length=None, t5_max_length=None,
                skip_emphasis=use_negpip,
            )
        nag_neg = None
        if nag_enabled:
            nag_neg = encode_prompt(
                text_encoder, qwen3_tokenizer, t5_tokenizer, nag_text,
                device=enc_device, dtype=compute_dtype,
                qwen3_max_length=None, t5_max_length=None,
                skip_emphasis=use_negpip,
            )
        routed = None
        if routed_negative is not None:
            routed = encode_prompt(
                text_encoder, qwen3_tokenizer, t5_tokenizer, routed_negative,
                device=enc_device, dtype=compute_dtype,
                qwen3_max_length=None, t5_max_length=None,
                skip_emphasis=use_negpip,
            )
        result = (cond, uncond, nag_neg, routed)
        generation_prompt_cache.put(text_encoder, cache_key, result)

        if keep_text_encoder:
            mark_resident(self, "text_encoder", model_key)
        elif not cpu_text_encoding:
            self._anima_move("text_encoder", "cpu")
            discard_resident(self, "text_encoder")
        if cpu_text_encoding:
            def embeds_to_gpu(value):
                if value is None:
                    return None
                return {
                    key: item.to(output_device) if isinstance(item, torch.Tensor) else item
                    for key, item in value.items()
                }
            result = tuple(embeds_to_gpu(value) for value in result)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result, keep_text_encoder

    @staticmethod
    def _anima_build_nag_wrapper(params, transformer, nag_neg_embeds):
        """Build an AnimaNAGWrapper for the conditional pass, or None when NAG
        is inactive (nag_neg_embeds is None). OFF by default."""
        if nag_neg_embeds is None:
            return None
        from core.inference.nag_anima import AnimaNAGWrapper
        nag_scale = float(params.get("nag_scale", 5.0) or 5.0)
        nag_tau = float(params.get("nag_tau", 2.5) or 2.5)
        nag_alpha = float(params.get("nag_alpha", 0.25) or 0.25)
        return AnimaNAGWrapper(
            transformer, nag_neg_embeds,
            nag_scale=nag_scale, nag_tau=nag_tau, nag_alpha=nag_alpha,
        )

    def _anima_conditioning_drivers(self, params, transformer, conditioning, first):
        """Return ``(cond_driver, negpip_cond, negpip_uncond, nag_wrapper, routed_wrapper)``;
        ``cond_driver`` is the outermost cond-pass wrapper or None."""
        from core.inference.negative_attention import routing_alpha
        from core.inference.negative_attention_anima import AnimaNegativeAttentionWrapper
        from core.inference.negpip_anima import AnimaNegPipWrapper

        _, uncond, nag, (positive, negative, nag_weights), routed = first
        nag_wrapper = self._anima_build_nag_wrapper(params, transformer, nag)
        if nag_wrapper is not None:
            nag_wrapper.neg_weights = nag_weights
        cond_driver = nag_wrapper
        negpip_cond = negpip_uncond = routed_wrapper = None
        if any(value[3][0] is not None for value in conditioning.values):
            cond_driver = negpip_cond = AnimaNegPipWrapper(cond_driver or transformer, positive)
        if any(value[3][1] is not None for value in conditioning.values):
            negpip_uncond = AnimaNegPipWrapper(transformer, negative)
        if any(value[4] is not None for value in conditioning.values):
            cond_driver = routed_wrapper = AnimaNegativeAttentionWrapper(
                cond_driver or transformer, routing_alpha(params), routed, uncond)
        return cond_driver, negpip_cond, negpip_uncond, nag_wrapper, routed_wrapper

    def _anima_move(self, component_name: str, target_device: str,
                     quantization: Optional[str] = None):
        """Move a named Anima component to the given device.

        For GPU moves the specialized helpers in core.vram_optimization apply
        optional FP8 quantization to text_encoder / transformer; CPU moves use
        the plain .to('cpu') path. The (possibly quantized) component is
        written back into self.anima_components so subsequent calls see the
        quantized copy.
        """
        from core.vram_optimization import (
            move_anima_text_encoder_to_gpu, move_anima_text_encoder_to_cpu,
            move_anima_transformer_to_gpu, move_anima_transformer_to_cpu,
            move_anima_vae_to_gpu, move_anima_vae_to_cpu,
        )

        comp = self.anima_components.get(component_name)
        if comp is None:
            return comp

        try:
            if component_name == "text_encoder":
                if target_device == "cpu":
                    move_anima_text_encoder_to_cpu(comp)
                else:
                    comp = move_anima_text_encoder_to_gpu(comp, quantization)
                    self.anima_components["text_encoder"] = comp
            elif component_name == "transformer":
                if target_device == "cpu":
                    move_anima_transformer_to_cpu(comp)
                else:
                    comp = move_anima_transformer_to_gpu(comp, quantization)
                    self.anima_components["transformer"] = comp
            elif component_name == "vae":
                if target_device == "cpu":
                    move_anima_vae_to_cpu(comp)
                else:
                    move_anima_vae_to_gpu(comp)
            else:
                # Fallback for unknown components
                if hasattr(comp, "to"):
                    comp.to(target_device)
        except Exception as e:
            print(f"[Anima] Warning: could not move {component_name} to {target_device}: {e}")
        return comp

    def _anima_setup_block_swap(self, transformer, blocks_to_swap: int,
                                use_pinned_memory: bool, device: str,
                                h2d_only: bool = False, ring_size: int = 2):
        """Attach a block-swap offloader to the Anima DiT transformer.

        The transformer starts on CPU; the offloader keeps the first
        (num_blocks - blocks_to_swap) blocks resident on GPU and streams the
        rest per forward. Non-block (auxiliary) modules are moved to GPU here
        since the shared offloader only auto-moves Z-Image-named aux modules.
        """
        from core.memory_management import create_block_offloader_for_model

        # Auxiliary modules (everything except the swappable 'blocks' list) stay
        # on GPU. Anima's heavy list is 'blocks' (the LLMAdapter's own 'blocks'
        # lives under the 'llm_adapter' child, which is moved wholesale here).
        for name, child in transformer.named_children():
            if name != "blocks":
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
            block_list=transformer.blocks,
        )
        transformer._block_offloader = offloader
        offloader.prepare_block_devices_before_forward()
        return offloader

    def _anima_runtime_int8(self, transformer_quantization, progress_callback=None):
        """Apply the one-time in-place INT8 conversion, if this request asks for it.

        Runs BEFORE the transformer is staged (so the module is still on CPU and
        no second module copy is built; host RSS still ends at ~1.6x the source,
        see quantize_linears_in_place) and BEFORE LoRA wrapping (the converter
        refuses a LoRA-wrapped module, because wrappers would hide Linears and
        silently change the selection). Returns the quantization string the rest
        of staging should see: ``None`` once a conversion has happened, since
        ``_anima_quantize_fp8`` has nothing left to do on quantized Linears.
        """
        from core.vram_optimization import (
            apply_runtime_int8_quantization, runtime_int8_requested,
        )
        transformer = self.anima_components.get("transformer")
        if transformer is None:
            return transformer_quantization
        model, converted = apply_runtime_int8_quantization(
            self, transformer, "anima", transformer_quantization,
            label="Anima Transformer", progress_callback=progress_callback)
        self.anima_components["transformer"] = model
        if converted or runtime_int8_requested(transformer_quantization) \
                or getattr(self, "_runtime_int8_converted", False) \
                or getattr(self, "_runtime_int8_from_checkpoint", False) \
                or getattr(self, "_runtime_int8_partial", False):
            # ``_runtime_int8_partial`` too: a half-converted transformer already
            # carries Int8Linear modules, which would make _anima_quantize_fp8
            # refuse with its CHECKPOINT-provenance message (false here) and
            # leave the still-bf16 remainder unquantized anyway.
            # apply_runtime_int8_quantization has already warned accurately.
            # ``_runtime_int8_from_checkpoint`` is listed for the same reason it
            # used to be covered by ``_runtime_int8_converted`` (which the
            # already-quantized-checkpoint branch no longer sets): the Linears
            # are Int8Linear/Fp8Linear, so _anima_quantize_fp8 has nothing to do.
            return None
        return transformer_quantization

    def _anima_stage_transformer(self, device: str, transformer_quantization,
                                 params: Dict[str, Any], progress_callback=None):
        """Place the Anima transformer on GPU for the denoise loop.

        Default (block swap disabled): full GPU move via _anima_move, byte-identical
        to the pre-block-swap behaviour. With block swap enabled, the transformer's
        blocks are streamed per forward by a per-model offloader instead of being
        fully resident. Returns the (possibly reassigned) transformer.

        ``unet_quantization="int8"`` is handled first, in place and once per model
        load; every other quantization value falls through to the pre-existing
        FP8 paths unchanged.
        """
        transformer_quantization = self._anima_runtime_int8(
            transformer_quantization, progress_callback=progress_callback)
        enable_block_swap = bool(params.get("enable_block_swap", False))
        blocks_to_swap = int(params.get("blocks_to_swap", 20))
        use_pinned_memory = bool(params.get("use_pinned_memory", False))
        h2d_only = bool(params.get("block_swap_h2d_only", False))
        ring_size = int(params.get("block_swap_ring_size", 2))

        self._anima_offloader = None
        if not (enable_block_swap and blocks_to_swap > 0):
            # Default full-GPU placement (with optional FP8 quantization).
            return self._anima_move("transformer", device, transformer_quantization)

        # Block-swap mode: apply optional FP8 quantization on CPU first (produces
        # plain tensors the offloader can stream), then attach the offloader. The
        # offloader — not a full .to(device) — handles placing the swappable blocks.
        transformer = self.anima_components["transformer"]
        if transformer_quantization not in (None, "", "none"):
            from core.vram_optimization import _anima_quantize_fp8
            try:
                if next(transformer.parameters()).device.type != "cpu":
                    transformer.to("cpu")
                transformer = _anima_quantize_fp8(transformer, transformer_quantization, "Transformer")
                self.anima_components["transformer"] = transformer
            except Exception as e:
                print(f"[Anima] Warning: block-swap FP8 quantization failed: {e}")
                transformer = self.anima_components["transformer"]

        num_blocks = len(transformer.blocks)
        clamped = max(0, min(blocks_to_swap, num_blocks - 1))
        print(f"[Anima] Block swap enabled: {clamped}/{num_blocks} blocks "
              f"(pinned_memory={use_pinned_memory}, h2d_only={h2d_only}, ring_size={ring_size})")
        self._anima_offloader = self._anima_setup_block_swap(
            transformer, clamped, use_pinned_memory, device,
            h2d_only=h2d_only, ring_size=ring_size,
        )
        return transformer

    def _anima_unstage_transformer(self):
        """Tear down any block-swap offloader, then return the transformer to CPU."""
        from core.inference.fbcache import clear_model_fbcache

        offloader = getattr(self, "_anima_offloader", None)
        transformer = (self.anima_components or {}).get("transformer")
        clear_model_fbcache(transformer)
        if transformer is not None and hasattr(transformer, "_block_offloader"):
            try:
                delattr(transformer, "_block_offloader")
            except Exception:
                pass
        if offloader is not None:
            cleanup = getattr(offloader, "cleanup", None)
            if callable(cleanup):
                try:
                    cleanup()
                except Exception:
                    pass
        self._anima_offloader = None
        self._anima_move("transformer", "cpu")

    def _anima_set_attention_backend(self, params: Dict[str, Any]) -> None:
        """Route Anima's attention kernel through the unified conduit.

        The selected backend is stamped on the loaded model, including its LLM
        adapter, so concurrent model instances cannot change each other's path.

        Anima has no dedicated sage kernel; a ``sage`` request is handled by the
        conduit (sage->native guard) without crashing.
        """
        from core.attention import normalize_backend
        from core.models.anima import anima_attention

        attention_type = params.get("attention_type", settings.attention_type)
        backend = normalize_backend(attention_type)
        if backend != getattr(self, "current_attention_type", None):
            print(f"[Anima] Switching attention backend: "
                  f"{getattr(self, 'current_attention_type', None)} -> {backend}")
            self.current_attention_type = backend
        transformer = self.anima_components["transformer"]
        anima_attention.set_attention_backend(
            transformer, backend, anima_attention.AttentionMode.INFERENCE
        )

    def _anima_style_triple(self, style_dict: Dict[str, Any], width: int, height: int, device,
                             seed, ref_index: int = 0):
        """Build a single (StyleTransferConfig, ref_x0, eps_ref) triple from one
        style_transfer dict.

        ``axes_dims`` is intentionally left UNSET (``None``): Anima's 3D video
        RoPE (``apply_rotary_pos_emb(..., interleaved=False)``) uses the
        "rotate-half" convention, not the per-axis interleave-real layout that
        ``reference_style.frequency_scale_vector`` assumes (Krea2/FLUX-style).
        Deriving a correct per-axis frequency-suppression curve for Anima's
        RoPE layout is a separate adaptation; until then the attention hook
        (``anima_models.Attention.forward`` / ``StyleContext.collect_block_refs``)
        uses an all-ones frequency vector instead of calling
        ``cfg.get_freq_scale_vector`` -- this only disables the
        RoPE-frequency-content suppression (a quality knob), NOT the
        ``ref_k_strength`` scale or AdaIN alignment, which still apply in full.

        ``width``/``height`` must be the TARGET generation's already-snapped
        resolution (not the style image's own size) so the encoded reference
        latent aligns token-for-token with the target latent grid at every
        denoise step.

        ``ref_index`` decorrelates the fixed re-noising noise tensor across
        multiple simultaneous references (each ref would otherwise draw the
        EXACT same noise from ``prepare_style_reference``'s ``seed+991``
        offset, since that offset does not depend on which reference is being
        prepared). ``ref_index=0`` (the default, used by the single-ref path)
        reproduces the pre-multi-ref ``seed+991`` offset exactly.
        """
        from core.inference.reference_style import style_config_from_dict
        from core.models.anima.anima_pipeline_ops import prepare_style_reference

        cfg = style_config_from_dict(style_dict)

        ref_seed = seed if seed is None or seed < 0 else int(seed) + ref_index
        ref_x0, eps_ref = prepare_style_reference(
            self.anima_components["vae"], style_dict["image"], height, width,
            device=device, dtype=torch.bfloat16, seed=ref_seed,
        )
        return cfg, ref_x0, eps_ref

    def _anima_style_config(self, params: Dict[str, Any], width: int, height: int, device):
        """Build a (StyleTransferConfig, ref_x0, eps_ref) triple from
        ``params["style_transfer"]`` (assembled by
        ``generation_utils.process_controlnet_configs``), or ``(None, None,
        None)`` when no style reference is attached. Single-reference path,
        BYTE-IDENTICAL to the pre-multi-ref implementation (delegates to
        ``_anima_style_triple`` with ``ref_index=0``, which reproduces the
        original ``seed+991`` re-noising offset exactly)."""
        style_dict = params.get("style_transfer")
        if not style_dict or not style_dict.get("image"):
            return None, None, None

        seed = params.get("seed", -1)
        return self._anima_style_triple(style_dict, width, height, device, seed, ref_index=0)

    def _anima_style_configs(self, params: Dict[str, Any], width: int, height: int, device):
        """Build the full style-transfer configuration for Anima generation,
        covering both the single-reference path (legacy ``(style_cfg,
        style_ref_x0, style_eps_ref)`` triple, exactly as ``_anima_style_config``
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
        if style_list or params.get("style_transfer"):
            from core.models.anima.partition_generation import bounded_style_shape
            from core.models.anima.vae_alignment import latent_geometry
            model = self.anima_components["transformer"]
            scale, _ = latent_geometry(model)
            h, w = bounded_style_shape(model, params, (height//scale, width//scale), len(style_list) if style_list else 1)
            height, width = h*scale, w*scale
        if style_list and len(style_list) > 1:
            seed = params.get("seed", -1)
            combine_mode = str(params.get("style_combine_mode", "stack") or "stack")
            refs = []
            for idx, style_dict in enumerate(style_list):
                if not style_dict or not style_dict.get("image"):
                    continue
                refs.append(self._anima_style_triple(style_dict, width, height, device, seed, ref_index=idx))
            if len(refs) > 1:
                return None, None, None, refs, combine_mode
            if len(refs) == 1:
                cfg, x0, eps = refs[0]
                return cfg, x0, eps, None, combine_mode
            return None, None, None, None, combine_mode

        style_cfg, style_ref_x0, style_eps_ref = self._anima_style_config(params, width, height, device)
        return style_cfg, style_ref_x0, style_eps_ref, None, "stack"

    def _generate_txt2img_anima(self, params: Dict[str, Any],
                                 progress_callback=None, step_callback=None
                                 ) -> tuple[Image.Image, int, int]:
        if not self.anima_components:
            raise RuntimeError("Anima components not loaded. Please load an Anima model first.")

        print("[Anima] Starting txt2img generation")
        # The partition preflight refuses before any attention, GPU or text work.
        num_inference_steps = int(params.get("steps", 28))
        prompt_schedule = self._anima_prompt_schedule(params, num_inference_steps)
        self._anima_partition_preflight(params, prompt_schedule)
        self._anima_set_attention_backend(params)
        from core.models.anima.anima_pipeline_ops import (
            sample_txt2img, vae_decode_latents,
        )

        device = self.device
        compute_dtype = torch.bfloat16

        transformer = self.anima_components["transformer"]
        text_encoder = self.anima_components["text_encoder"]
        qwen3_tokenizer = self.anima_components["tokenizer"]
        t5_tokenizer = self.anima_components["t5_tokenizer"]
        vae = self.anima_components["vae"]
        scheduler = self.anima_components["scheduler"]

        # Seed
        seed = params.get("seed", -1)
        if seed == -1:
            seed = random.randint(0, 2**32 - 1)
        ancestral_seed = params.get("ancestral_seed", -1)
        if ancestral_seed == -1:
            ancestral_seed = random.randint(0, 2147483647)

        height = int(params.get("height", 512))
        width = int(params.get("width", 512))
        guidance_scale = float(params.get("cfg_scale", 4.0))

        # Optional FP8 quantization (matches FLUX.2 / Z-Image pattern)
        transformer_quantization = params.get("unet_quantization")
        text_encoder_quantization = params.get("text_encoder_quantization")

        # Snap to patch_spatial * vae_scale_factor
        from core.models.anima.vae_alignment import generation_canvas_stride
        snap = generation_canvas_stride(transformer)
        height = max(snap,(height // snap) * snap)
        width = max(snap,(width // snap) * snap)

        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

        cpu_text_encoding = params.get("cpu_text_encoding", False)
        enc_device = "cpu" if cpu_text_encoding else device

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 20)) > 0
        # If a resident set exists from a previous generation but is no longer valid
        # for THIS request's model_key (checkpoint/LoRA/quantization/dtype changed),
        # force a full offload before staging anything.
        invalidate_if_model_changed(
            self, params,
            offload_fn=lambda: (
                self._anima_move("text_encoder", "cpu"),
                self._anima_move("transformer", "cpu"),
                self._anima_move("vae", "cpu"),
            ),
        )
        _kh_components = {}
        if _kh_requested:
            if not cpu_text_encoding:
                _kh_components["text_encoder"] = self.anima_components.get("text_encoder")
            if not (_kh_is_block_swapped or _kh_has_loras):
                _kh_components["transformer"] = self.anima_components.get("transformer")
            _kh_components["vae"] = self.anima_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok and not cpu_text_encoding
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_is_block_swapped and not _kh_has_loras
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False

        try:
            # Stage 1: text encoding
            conditioning, _kh_keep_te = self._anima_encode_schedule(
                prompt_schedule, text_encoder, qwen3_tokenizer, t5_tokenizer, guidance_scale, params,
                enc_device, device, compute_dtype, _kh_model_key, _kh_keep_te,
                cpu_text_encoding, text_encoder_quantization,
            )
            first_conditioning = move_conditioning(conditioning.values[0], device)
            cond, uncond = first_conditioning[:2]

            # Stage 2: denoising
            reference_guides = self._anima_prepare_reference_guides(params, width, height, device, seed, _kh_keep_vae)
            if is_resident(self, "transformer", _kh_model_key):
                transformer = self.anima_components["transformer"]
                self._anima_offloader = None
            else:
                transformer = self._anima_stage_transformer(device, transformer_quantization, params,
                                                            progress_callback=progress_callback)

            # Apply user-supplied LoRAs after the transformer is on GPU (and
            # after any optional quantization). LoRA wrappers point at the
            # current Linear modules; they survive .to() but not deepcopy,
            # so the order must be: quantize -> wrap LoRA -> sample -> unwrap.
            lora_configs = params.get("loras") or []
            applied_lora_count = self._load_lora_anima(lora_configs)
            transformer = self.anima_components["transformer"]
            self._anima_rewiring_metadata(params, transformer, height, width)

            # Training-free reference-style transfer. OFF by default
            # (style_transfer/style_transfers absent -> (None, None, None,
            # None, "stack"), no-op below). ``style_refs`` is populated (and
            # style_cfg/style_ref_x0/style_eps_ref left None) ONLY when
            # ``params["style_transfers"]`` carries 2+ references -- a single
            # reference (via either key) always resolves through the
            # style_cfg/style_ref_x0/style_eps_ref triple, so that code path
            # (both here and inside sample_*) is untouched.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                if not is_resident(self, "vae", _kh_model_key):
                    self._anima_move("vae", device)
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._anima_style_configs(params, width, height, device)
                if not _kh_keep_vae:
                    self._anima_move("vae", "cpu")
                    discard_resident(self, "vae")
                if torch.cuda.is_available() and not _kh_keep_vae:
                    torch.cuda.empty_cache()

            cond_driver, negpip_cond, negpip_uncond, nag_wrapper, routed_wrapper = self._anima_conditioning_drivers(
                params, transformer, conditioning, first_conditioning,
            )
            try:
                from core.inference.callback_utils import compose_sampler_callbacks
                latents = sample_txt2img(
                    timestep_shift=params.get("timestep_shift", GENERATION_DEFAULTS["timestep_shift"]),
                    schedule_type=params.get("schedule_type", GENERATION_DEFAULTS["schedule_type"]),
                    transformer=transformer, scheduler=scheduler,
                    cond_embeds=cond, uncond_embeds=uncond,
                    height=height, width=width,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator, device=device, dtype=compute_dtype,
                    step_callback=compose_sampler_callbacks(progress_callback, step_callback),
                    style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                    advanced_cfg=self._anima_advanced_cfg(params),
                    spectrum_params=params,
                    reference_guides=reference_guides,
                    control_conditions=params.get("controlnet_images"),
                    nag_transformer=cond_driver,
                    negpip_uncond_transformer=negpip_uncond,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    nag_wrapper=nag_wrapper, negpip_cond_wrapper=negpip_cond,
                    negative_attention_wrapper=routed_wrapper,
                )
            finally:
                for w in (routed_wrapper, negpip_uncond, negpip_cond, nag_wrapper):
                    if w is not None and hasattr(w, "restore"):
                        w.restore()
            # Optimistically mark/offload the transformer here; the success flag is
            # NOT set until AFTER the VAE decode below, so a decode failure routes to
            # the finally's exception branch (clear_resident + full offload), undoing
            # this mark. (Decode is a separate GPU op here, unlike the SDXL reference
            # where decode is inside the sampling call.)
            if applied_lora_count:
                self._unload_lora_anima()
            if _kh_keep_transformer:
                mark_resident(self, "transformer", _kh_model_key)
            else:
                self._anima_unstage_transformer()
            del cond, uncond
            from core.keep_hot import trim_allocator
            trim_allocator(self, params, _kh_model_key,
                reuse_allowed=_kh_keep_transformer and _kh_keep_vae)

            # Stage 3: VAE decode
            if not is_resident(self, "vae", _kh_model_key):
                self._anima_move("vae", device)
            self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))
            images = vae_decode_latents(vae, latents, color_flatten_strength=getattr(self, "_color_flatten_strength", 0))
            del latents
            if _kh_keep_vae:
                mark_resident(self, "vae", _kh_model_key)
            else:
                self._anima_move("vae", "cpu")
            from core.keep_hot import trim_allocator
            trim_allocator(self, params, _kh_model_key,
                reuse_allowed=_kh_keep_transformer and _kh_keep_vae)

            # All GPU work (incl. decode) succeeded: only now is the generation a
            # success for keep-hot purposes.
            _kh_gen_succeeded = True

            print("[Anima] txt2img completed")
            return images[0], seed, ancestral_seed
        except Exception as e:
            print(f"[Anima] Generation error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            # Strip any leftover block-swap offloader (e.g. if setup raised mid-way),
            # then ensure all components are back on CPU -- EXCEPT components kept
            # hot on a SUCCESSFUL generation. On an exception, ALWAYS force a full
            # offload + clear residency (never trust the pipeline state after an
            # error going into the next generation).
            _t = (self.anima_components or {}).get("transformer")
            if _t is not None and hasattr(_t, "_block_offloader"):
                try:
                    delattr(_t, "_block_offloader")
                except Exception:
                    pass
            self._anima_offloader = None
            # A sampling/decode failure must not leave LoRA wrappers on the DiT;
            # no-op when the success path already unwrapped.
            try:
                self._unload_lora_anima()
            except Exception:
                pass
            if not _kh_gen_succeeded:
                clear_resident(self)
                for _comp in ("text_encoder", "transformer", "vae"):
                    try:
                        self._anima_move(_comp, "cpu")
                    except Exception:
                        pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                if _kh_keep_te:
                    mark_resident(self, "text_encoder", _kh_model_key)
                else:
                    try:
                        self._anima_move("text_encoder", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "text_encoder")
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    try:
                        self._anima_move("transformer", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "transformer")
                if _kh_keep_vae:
                    mark_resident(self, "vae", _kh_model_key)
                else:
                    try:
                        self._anima_move("vae", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "vae")

    def _generate_img2img_anima(self, params: Dict[str, Any], init_image: Image.Image,
                                 progress_callback=None, step_callback=None
                                 ) -> tuple[Image.Image, int]:
        if not self.anima_components:
            raise RuntimeError("Anima components not loaded.")

        print("[Anima] Starting img2img generation")
        from core.models.anima.anima_pipeline_ops import img2img_start_step
        # The partition preflight refuses before any attention, GPU or text work.
        num_inference_steps = int(params.get("steps", 28))
        denoising_strength = float(params.get("denoising_strength", 0.7))
        active_steps = num_inference_steps - img2img_start_step(num_inference_steps, denoising_strength)
        prompt_schedule = self._anima_prompt_schedule(params, active_steps)
        self._anima_partition_preflight(params, prompt_schedule)
        self._anima_set_attention_backend(params)
        from core.models.anima.anima_pipeline_ops import (
            sample_img2img, vae_encode_image, vae_decode_latents,
        )

        device = self.device
        compute_dtype = torch.bfloat16

        transformer = self.anima_components["transformer"]
        text_encoder = self.anima_components["text_encoder"]
        qwen3_tokenizer = self.anima_components["tokenizer"]
        t5_tokenizer = self.anima_components["t5_tokenizer"]
        vae = self.anima_components["vae"]
        scheduler = self.anima_components["scheduler"]

        seed = params.get("seed", -1)
        if seed == -1:
            seed = random.randint(0, 2**32 - 1)

        guidance_scale = float(params.get("cfg_scale", 4.0))
        transformer_quantization = params.get("unet_quantization")
        text_encoder_quantization = params.get("text_encoder_quantization")

        # Resize init image to match desired width/height (snapped)
        width = int(params.get("width", init_image.width))
        height = int(params.get("height", init_image.height))
        from core.models.anima.vae_alignment import generation_canvas_stride
        snap = generation_canvas_stride(transformer)
        width = max(snap,(width // snap) * snap)
        height = max(snap,(height // snap) * snap)
        if (init_image.width, init_image.height) != (width, height):
            init_image = init_image.resize((width, height), Image.LANCZOS)

        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

        cpu_text_encoding = params.get("cpu_text_encoding", False)
        enc_device = "cpu" if cpu_text_encoding else device

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 20)) > 0
        invalidate_if_model_changed(
            self, params,
            offload_fn=lambda: (
                self._anima_move("text_encoder", "cpu"),
                self._anima_move("transformer", "cpu"),
                self._anima_move("vae", "cpu"),
            ),
        )
        _kh_components = {}
        if _kh_requested:
            if not cpu_text_encoding:
                _kh_components["text_encoder"] = self.anima_components.get("text_encoder")
            if not (_kh_is_block_swapped or _kh_has_loras):
                _kh_components["transformer"] = self.anima_components.get("transformer")
            _kh_components["vae"] = self.anima_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok and not cpu_text_encoding
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_is_block_swapped and not _kh_has_loras
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False

        try:
            # Keep-hot budgets the VAE beside the denoiser, avoiding a second transfer.
            if not is_resident(self, "vae", _kh_model_key):
                self._anima_move("vae", device)
            init_latents = vae_encode_image(vae, init_image, device, compute_dtype)
            if not _kh_keep_vae:
                self._anima_move("vae", "cpu")
            if torch.cuda.is_available() and not _kh_keep_vae:
                torch.cuda.empty_cache()

            # Text encoding
            conditioning, _kh_keep_te = self._anima_encode_schedule(
                prompt_schedule, text_encoder, qwen3_tokenizer, t5_tokenizer, guidance_scale, params,
                enc_device, device, compute_dtype, _kh_model_key, _kh_keep_te,
                cpu_text_encoding, text_encoder_quantization,
            )
            first_conditioning = move_conditioning(conditioning.values[0], device)
            cond, uncond = first_conditioning[:2]

            # Denoise
            reference_guides = self._anima_prepare_reference_guides(params, width, height, device, seed, _kh_keep_vae)
            if is_resident(self, "transformer", _kh_model_key):
                transformer = self.anima_components["transformer"]
                self._anima_offloader = None
            else:
                transformer = self._anima_stage_transformer(device, transformer_quantization, params,
                                                            progress_callback=progress_callback)

            # Apply user-supplied LoRAs after the transformer is on GPU (and
            # after any optional quantization). LoRA wrappers point at the
            # current Linear modules; they survive .to() but not deepcopy,
            # so the order must be: quantize -> wrap LoRA -> sample -> unwrap.
            lora_configs = params.get("loras") or []
            applied_lora_count = self._load_lora_anima(lora_configs)
            transformer = self.anima_components["transformer"]
            self._anima_rewiring_metadata(params, transformer, height, width)

            # Training-free reference-style transfer. OFF by default
            # (style_transfer/style_transfers absent -> (None, None, None,
            # None, "stack"), no-op below). ``style_refs`` is populated (and
            # style_cfg/style_ref_x0/style_eps_ref left None) ONLY when
            # ``params["style_transfers"]`` carries 2+ references -- a single
            # reference (via either key) always resolves through the
            # style_cfg/style_ref_x0/style_eps_ref triple, so that code path
            # (both here and inside sample_*) is untouched.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                if not is_resident(self, "vae", _kh_model_key):
                    self._anima_move("vae", device)
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._anima_style_configs(params, width, height, device)
                if not _kh_keep_vae:
                    self._anima_move("vae", "cpu")
                    discard_resident(self, "vae")
                if torch.cuda.is_available() and not _kh_keep_vae:
                    torch.cuda.empty_cache()

            cond_driver, negpip_cond, negpip_uncond, nag_wrapper, routed_wrapper = self._anima_conditioning_drivers(
                params, transformer, conditioning, first_conditioning,
            )
            try:
                from core.inference.callback_utils import compose_sampler_callbacks
                latents = sample_img2img(
                    timestep_shift=params.get("timestep_shift", GENERATION_DEFAULTS["timestep_shift"]),
                    schedule_type=params.get("schedule_type", GENERATION_DEFAULTS["schedule_type"]),
                    transformer=transformer, scheduler=scheduler,
                    init_latents=init_latents,
                    cond_embeds=cond, uncond_embeds=uncond,
                    num_inference_steps=num_inference_steps,
                    denoising_strength=denoising_strength,
                    guidance_scale=guidance_scale,
                    generator=generator, device=device, dtype=compute_dtype,
                    step_callback=compose_sampler_callbacks(progress_callback, step_callback),
                    style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                    advanced_cfg=self._anima_advanced_cfg(params),
                    spectrum_params=params,
                    reference_guides=reference_guides,
                    control_conditions=params.get("controlnet_images"),
                    nag_transformer=cond_driver,
                    negpip_uncond_transformer=negpip_uncond,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    nag_wrapper=nag_wrapper, negpip_cond_wrapper=negpip_cond,
                    negative_attention_wrapper=routed_wrapper,
                )
            finally:
                for w in (routed_wrapper, negpip_uncond, negpip_cond, nag_wrapper):
                    if w is not None and hasattr(w, "restore"):
                        w.restore()
            # Optimistically mark/offload the transformer; _kh_gen_succeeded is set
            # only AFTER decode below, so a decode failure routes to the finally
            # exception branch (clear_resident + full offload), undoing this mark.
            if applied_lora_count:
                self._unload_lora_anima()
            if _kh_keep_transformer:
                mark_resident(self, "transformer", _kh_model_key)
            else:
                self._anima_unstage_transformer()
            del cond, uncond, init_latents
            from core.keep_hot import trim_allocator
            trim_allocator(self, params, _kh_model_key,
                reuse_allowed=_kh_keep_transformer and _kh_keep_vae)

            # Decode
            if not is_resident(self, "vae", _kh_model_key):
                self._anima_move("vae", device)
            self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))
            images = vae_decode_latents(vae, latents, color_flatten_strength=getattr(self, "_color_flatten_strength", 0))
            del latents
            if _kh_keep_vae:
                mark_resident(self, "vae", _kh_model_key)
            else:
                self._anima_move("vae", "cpu")
            from core.keep_hot import trim_allocator
            trim_allocator(self, params, _kh_model_key,
                reuse_allowed=_kh_keep_transformer and _kh_keep_vae)

            # All GPU work (incl. decode) succeeded.
            _kh_gen_succeeded = True

            print("[Anima] img2img completed")
            return images[0], seed, params.get("ancestral_seed", GENERATION_DEFAULTS["ancestral_seed"])
        except Exception as e:
            print(f"[Anima] Generation error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            # Strip any leftover block-swap offloader (e.g. if setup raised mid-way),
            # then ensure all components are back on CPU -- EXCEPT components kept
            # hot on a SUCCESSFUL generation. On an exception, ALWAYS force a full
            # offload + clear residency.
            _t = (self.anima_components or {}).get("transformer")
            if _t is not None and hasattr(_t, "_block_offloader"):
                try:
                    delattr(_t, "_block_offloader")
                except Exception:
                    pass
            self._anima_offloader = None
            # A sampling/decode failure must not leave LoRA wrappers on the DiT;
            # no-op when the success path already unwrapped.
            try:
                self._unload_lora_anima()
            except Exception:
                pass
            if not _kh_gen_succeeded:
                clear_resident(self)
                for _comp in ("text_encoder", "transformer", "vae"):
                    try:
                        self._anima_move(_comp, "cpu")
                    except Exception:
                        pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                if _kh_keep_te:
                    mark_resident(self, "text_encoder", _kh_model_key)
                else:
                    try:
                        self._anima_move("text_encoder", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "text_encoder")
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    try:
                        self._anima_move("transformer", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "transformer")
                if _kh_keep_vae:
                    mark_resident(self, "vae", _kh_model_key)
                else:
                    try:
                        self._anima_move("vae", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "vae")

    def _generate_inpaint_anima(self, params: Dict[str, Any],
                                 init_image: Image.Image, mask_image: Image.Image,
                                 progress_callback=None, step_callback=None
                                 ) -> tuple[Image.Image, int]:
        if not self.anima_components:
            raise RuntimeError("Anima components not loaded.")

        print("[Anima] Starting inpaint generation")
        from core.models.anima.anima_pipeline_ops import img2img_start_step
        # The partition preflight refuses before any attention, GPU or text work.
        num_inference_steps = int(params.get("steps", 28))
        denoising_strength = float(params.get("denoising_strength", 0.8))
        active_steps = num_inference_steps - img2img_start_step(num_inference_steps, denoising_strength)
        prompt_schedule = self._anima_prompt_schedule(params, active_steps)
        self._anima_partition_preflight(params, prompt_schedule)
        self._anima_set_attention_backend(params)
        from core.models.anima.anima_pipeline_ops import (
            sample_inpaint, vae_encode_image, vae_decode_latents,
            make_mask_latents,
        )

        device = self.device
        compute_dtype = torch.bfloat16

        transformer = self.anima_components["transformer"]
        text_encoder = self.anima_components["text_encoder"]
        qwen3_tokenizer = self.anima_components["tokenizer"]
        t5_tokenizer = self.anima_components["t5_tokenizer"]
        vae = self.anima_components["vae"]
        scheduler = self.anima_components["scheduler"]

        seed = params.get("seed", -1)
        if seed == -1:
            seed = random.randint(0, 2**32 - 1)

        guidance_scale = float(params.get("cfg_scale", 4.0))
        mask_blur = int(params.get("mask_blur", 4))
        transformer_quantization = params.get("unet_quantization")
        text_encoder_quantization = params.get("text_encoder_quantization")

        width = int(params.get("width", init_image.width))
        height = int(params.get("height", init_image.height))
        from core.models.anima.vae_alignment import generation_canvas_stride
        snap = generation_canvas_stride(transformer)
        width = max(snap,(width // snap) * snap)
        height = max(snap,(height // snap) * snap)
        if (init_image.width, init_image.height) != (width, height):
            init_image = init_image.resize((width, height), Image.LANCZOS)
        if (mask_image.width, mask_image.height) != (width, height):
            mask_image = mask_image.resize((width, height), Image.NEAREST)

        soft_mask_image = mask_image
        if mask_blur > 0:
            from PIL import ImageFilter
            mask_image = mask_image.filter(ImageFilter.GaussianBlur(mask_blur))

        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

        cpu_text_encoding = params.get("cpu_text_encoding", False)
        enc_device = "cpu" if cpu_text_encoding else device

        from core.keep_hot import (
            invalidate_if_model_changed, is_resident, mark_resident, clear_resident,
            discard_resident, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        _kh_requested = keep_hot_requested(params)
        _kh_model_key = compute_model_key(self, params)
        _kh_has_loras = bool(params.get("loras") or [])
        _kh_is_block_swapped = bool(params.get("enable_block_swap", False)) and int(params.get("blocks_to_swap", 20)) > 0
        invalidate_if_model_changed(
            self, params,
            offload_fn=lambda: (
                self._anima_move("text_encoder", "cpu"),
                self._anima_move("transformer", "cpu"),
                self._anima_move("vae", "cpu"),
            ),
        )
        _kh_components = {}
        if _kh_requested:
            if not cpu_text_encoding:
                _kh_components["text_encoder"] = self.anima_components.get("text_encoder")
            if not (_kh_is_block_swapped or _kh_has_loras):
                _kh_components["transformer"] = self.anima_components.get("transformer")
            _kh_components["vae"] = self.anima_components.get("vae")
        _kh_guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(
                self, _kh_model_key, _kh_components),
        ) if _kh_requested else False
        _kh_keep_te = _kh_requested and _kh_guard_ok and not cpu_text_encoding
        _kh_keep_transformer = _kh_requested and _kh_guard_ok and not _kh_is_block_swapped and not _kh_has_loras
        _kh_keep_vae = _kh_requested and _kh_guard_ok
        _kh_gen_succeeded = False

        try:
            # Keep-hot budgets the VAE beside the denoiser, avoiding a second transfer.
            if not is_resident(self, "vae", _kh_model_key):
                self._anima_move("vae", device)
            init_latents = vae_encode_image(vae, init_image, device, compute_dtype)
            if not _kh_keep_vae:
                self._anima_move("vae", "cpu")
            if torch.cuda.is_available() and not _kh_keep_vae:
                torch.cuda.empty_cache()

            mask_latents = make_mask_latents(
                mask_image, init_latents.shape[-2], init_latents.shape[-1],
                device, compute_dtype,
            )
            soft_edge = None
            soft_width = int(params.get("inpaint_soft_edge", GENERATION_DEFAULTS["inpaint_soft_edge"]) or 0)
            if soft_width > 0:
                from core.models.anima.anima_pipeline_ops import soft_edge_map
                soft_edge = {"map": soft_edge_map(soft_mask_image, soft_width, init_latents.shape[-2],
                                                  init_latents.shape[-1], device),
                             "max_sigma": float(params.get("inpaint_soft_edge_max_sigma",
                                                           GENERATION_DEFAULTS["inpaint_soft_edge_max_sigma"]))}

            # Text encoding
            conditioning, _kh_keep_te = self._anima_encode_schedule(
                prompt_schedule, text_encoder, qwen3_tokenizer, t5_tokenizer, guidance_scale, params,
                enc_device, device, compute_dtype, _kh_model_key, _kh_keep_te,
                cpu_text_encoding, text_encoder_quantization,
            )
            first_conditioning = move_conditioning(conditioning.values[0], device)
            cond, uncond = first_conditioning[:2]

            # Denoise
            reference_guides = self._anima_prepare_reference_guides(params, width, height, device, seed, _kh_keep_vae)
            if is_resident(self, "transformer", _kh_model_key):
                transformer = self.anima_components["transformer"]
                self._anima_offloader = None
            else:
                transformer = self._anima_stage_transformer(device, transformer_quantization, params,
                                                            progress_callback=progress_callback)

            # Apply user-supplied LoRAs after the transformer is on GPU (and
            # after any optional quantization). LoRA wrappers point at the
            # current Linear modules; they survive .to() but not deepcopy,
            # so the order must be: quantize -> wrap LoRA -> sample -> unwrap.
            lora_configs = params.get("loras") or []
            applied_lora_count = self._load_lora_anima(lora_configs)
            transformer = self.anima_components["transformer"]
            self._anima_rewiring_metadata(params, transformer, height, width)

            # Training-free reference-style transfer. OFF by default
            # (style_transfer/style_transfers absent -> (None, None, None,
            # None, "stack"), no-op below). ``style_refs`` is populated (and
            # style_cfg/style_ref_x0/style_eps_ref left None) ONLY when
            # ``params["style_transfers"]`` carries 2+ references -- a single
            # reference (via either key) always resolves through the
            # style_cfg/style_ref_x0/style_eps_ref triple, so that code path
            # (both here and inside sample_*) is untouched.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                if not is_resident(self, "vae", _kh_model_key):
                    self._anima_move("vae", device)
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._anima_style_configs(params, width, height, device)
                if not _kh_keep_vae:
                    self._anima_move("vae", "cpu")
                    discard_resident(self, "vae")
                if torch.cuda.is_available() and not _kh_keep_vae:
                    torch.cuda.empty_cache()

            cond_driver, negpip_cond, negpip_uncond, nag_wrapper, routed_wrapper = self._anima_conditioning_drivers(
                params, transformer, conditioning, first_conditioning,
            )
            try:
                from core.inference.callback_utils import compose_sampler_callbacks
                latents = sample_inpaint(
                    timestep_shift=params.get("timestep_shift", GENERATION_DEFAULTS["timestep_shift"]),
                    schedule_type=params.get("schedule_type", GENERATION_DEFAULTS["schedule_type"]),
                    transformer=transformer, scheduler=scheduler,
                    init_latents=init_latents, mask_latents=mask_latents,
                    cond_embeds=cond, uncond_embeds=uncond,
                    boundary_relax={key: params.get("boundary_relax_" + key, GENERATION_DEFAULTS["boundary_relax_" + key])
                                    for key in ("strength", "width", "full_until", "end")},
                    seam_structure={key: params.get("seam_structure_" + key, GENERATION_DEFAULTS["seam_structure_" + key])
                                    for key in ("strength", "depth", "end", "saliency", "max_area")},
                    soft_edge=soft_edge,
                    num_inference_steps=num_inference_steps,
                    denoising_strength=denoising_strength,
                    guidance_scale=guidance_scale,
                    generator=generator, device=device, dtype=compute_dtype,
                    step_callback=compose_sampler_callbacks(progress_callback, step_callback),
                    style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                    advanced_cfg=self._anima_advanced_cfg(params),
                    spectrum_params=params,
                    reference_guides=reference_guides,
                    control_conditions=params.get("controlnet_images"),
                    nag_transformer=cond_driver,
                    negpip_uncond_transformer=negpip_uncond,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    nag_wrapper=nag_wrapper, negpip_cond_wrapper=negpip_cond,
                    negative_attention_wrapper=routed_wrapper,
                )
            finally:
                for w in (routed_wrapper, negpip_uncond, negpip_cond, nag_wrapper):
                    if w is not None and hasattr(w, "restore"):
                        w.restore()
            # Optimistically mark/offload the transformer; _kh_gen_succeeded is set
            # only AFTER decode below, so a decode failure routes to the finally
            # exception branch (clear_resident + full offload), undoing this mark.
            if applied_lora_count:
                self._unload_lora_anima()
            if _kh_keep_transformer:
                mark_resident(self, "transformer", _kh_model_key)
            else:
                self._anima_unstage_transformer()
            del cond, uncond, init_latents, mask_latents
            from core.keep_hot import trim_allocator
            trim_allocator(self, params, _kh_model_key,
                reuse_allowed=_kh_keep_transformer and _kh_keep_vae)

            # Decode
            if not is_resident(self, "vae", _kh_model_key):
                self._anima_move("vae", device)
            self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))
            images = vae_decode_latents(vae, latents, color_flatten_strength=getattr(self, "_color_flatten_strength", 0))
            del latents
            if _kh_keep_vae:
                mark_resident(self, "vae", _kh_model_key)
            else:
                self._anima_move("vae", "cpu")
            from core.keep_hot import trim_allocator
            trim_allocator(self, params, _kh_model_key,
                reuse_allowed=_kh_keep_transformer and _kh_keep_vae)

            # All GPU work (incl. decode) succeeded.
            _kh_gen_succeeded = True

            print("[Anima] inpaint completed")
            return images[0], seed, params.get("ancestral_seed", GENERATION_DEFAULTS["ancestral_seed"])
        except Exception as e:
            print(f"[Anima] Generation error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            # Strip any leftover block-swap offloader (e.g. if setup raised mid-way),
            # then ensure all components are back on CPU -- EXCEPT components kept
            # hot on a SUCCESSFUL generation. On an exception, ALWAYS force a full
            # offload + clear residency.
            _t = (self.anima_components or {}).get("transformer")
            if _t is not None and hasattr(_t, "_block_offloader"):
                try:
                    delattr(_t, "_block_offloader")
                except Exception:
                    pass
            self._anima_offloader = None
            # A sampling/decode failure must not leave LoRA wrappers on the DiT;
            # no-op when the success path already unwrapped.
            try:
                self._unload_lora_anima()
            except Exception:
                pass
            if not _kh_gen_succeeded:
                clear_resident(self)
                for _comp in ("text_encoder", "transformer", "vae"):
                    try:
                        self._anima_move(_comp, "cpu")
                    except Exception:
                        pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                if _kh_keep_te:
                    mark_resident(self, "text_encoder", _kh_model_key)
                else:
                    try:
                        self._anima_move("text_encoder", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "text_encoder")
                if _kh_keep_transformer:
                    mark_resident(self, "transformer", _kh_model_key)
                else:
                    try:
                        self._anima_move("transformer", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "transformer")
                if _kh_keep_vae:
                    mark_resident(self, "vae", _kh_model_key)
                else:
                    try:
                        self._anima_move("vae", "cpu")
                    except Exception:
                        pass
                    discard_resident(self, "vae")
