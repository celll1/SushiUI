
from core.inference.cancellation import GenerationCancelled
from typing import Any, Dict, List, Optional
import os
import random
import time
import weakref

import torch


# Upstream's largest demonstrated reference count for `it2i_generate`
# (reference-image editing). Bounds the request, not a hard architectural
# limit; enforced at the route (routes.py's ref_images cap check).
SENSENOVA_MAX_REFERENCE_IMAGES = 5


class _SensenovaLoraOrigView(dict):
    """Combined view over generation and understanding pre-LoRA Linear modules.

    Supports .clear() to clear both component original maps without resetting
    the reload guard, used by tests probing restore idempotency.
    """

    def __init__(self, session):
        self._session = session
        super().__init__({
            **session.state("generation").originals,
            **session.state("understanding").originals,
        })

    def clear(self):
        super().clear()
        self._session.state("generation").originals.clear()
        self._session.state("understanding").originals.clear()


class SenseNovaMixin:
    """SenseNovaMixin: SenseNova-U1.5-8B-MoT generation methods.

    txt2img, img2img (SDEdit) and inpaint (RePaint) -- all three share the
    same encode_prompt() prefix + Euler denoise loop; img2img/inpaint call
    core/models/sensenova/sensenova_pipeline_ops.py's denoise_loop_img2img/
    denoise_loop_inpaint instead of denoise_loop. Reference-image editing
    (`ref_images`/`img_cfg_scale`, passed through to encode_prompt()) is a
    PREFIX-phase concern, orthogonal to and combinable with all three denoise
    loops. Spatial outpaint remains unimplemented (refused at the route, see
    routes.py's `_reject_if_sensenova_unsupported`). Pixel-space (no VAE): the
    transformer is the ONLY component (self.sensenova_components["transformer"]),
    all-or-nothing residency, the same shape MiniT2I uses.
    """


    @staticmethod
    def _sensenova_lora_warn(message: str, code: str) -> None:
        """Record a user-visible generation warning (best effort)."""
        try:
            from api.generation_status import add_warning
            add_warning(message, code=code)
        except Exception:
            pass

    @staticmethod
    def _sensenova_resolve_lora_path(raw_path):
        from core.extensions.lora_manager import lora_manager
        return lora_manager._resolve_lora_path(raw_path)

    @staticmethod
    def _sensenova_missing_lora(name: str, _raw_path):
        from core.adapters import AdapterFileMissing
        return AdapterFileMissing(
            f"LoRA '{name}' was requested but no such file exists in the "
            f"registered LoRA directories -- refusing to generate without it."
        )

    @staticmethod
    def _sensenova_declared_branches(tensors, components) -> int:
        from core.models.sensenova.sensenova_lora import normalise_lora_state_dict

        grouped = normalise_lora_state_dict(tensors)
        enabled = set(components)
        if enabled == {"generation", "understanding"}:
            return len(grouped)
        return sum(
            1 for module_path in grouped
            if ("mot_gen" in module_path and "generation" in enabled)
            or ("mot_gen" not in module_path and "understanding" in enabled)
        )

    @staticmethod
    def _sensenova_prepare_lora_file(file):
        """Parse tensors and detect file format once per file."""
        from core.models.sensenova.sensenova_lora import (
            EXPECTED_MODULE_COUNTS, _looks_like_sensenova_key,
            metadata_alpha, normalise_lora_state_dict,
        )
        grouped = normalise_lora_state_dict(file.tensors)
        metadata = file.metadata or {}
        recognised = (
            metadata.get("tensor_kind") == "neo_hf_lora"
            or metadata.get("lora_targets") in EXPECTED_MODULE_COUNTS
            or any(_looks_like_sensenova_key(k) for k in file.tensors)
        )
        fmt = "neo_hf_lora" if recognised else "unknown"
        return {
            "grouped": grouped,
            "format": fmt,
            "alpha": metadata_alpha(metadata),
        }

    @staticmethod
    def _sensenova_zero_target_message(file, counts):
        from core.models.sensenova.sensenova_lora import LAYER_PREFIX
        fmt = (file.prepared.get("format", "unknown")
               if isinstance(file.prepared, dict) else "unknown")
        return (
            f"LoRA '{file.name}': 0 of {file.declared_branches} module(s) applied to the loaded "
            f"SenseNova transformer (key format '{fmt}') -- unrecognized key format or "
            f"a different model. Expected verbatim module paths such as "
            f"'{LAYER_PREFIX}0.self_attn.q_proj_mot_gen.lora_down.weight'. "
            f"Sample keys in file: {list(file.tensors.keys())[:5]}"
        )

    @property
    def _sensenova_lora_session(self):
        """The per-backend session, created on first use."""
        session = getattr(self, "_sensenova_lora_session_instance", None)
        if session is None:
            from core.adapters import AdapterSession
            session = AdapterSession(
                resolve_path=self._sensenova_resolve_lora_path,
                warn=self._sensenova_lora_warn,
                architecture="sensenova",
                # Bound on the composed PipelineManager, not on this
                # mixin; `getattr` keeps a bare-mixin unit test
                # constructible (adapter_key_normalization_gate).
                base_latent=getattr(self, "base_latent_identity", None),
                label="SenseNova LoRA",
                count_declared_branches=self._sensenova_declared_branches,
                missing_file=self._sensenova_missing_lora,
                prepare_file=self._sensenova_prepare_lora_file,
                describe_zero_targets=self._sensenova_zero_target_message,
                # `_parse_key` matches the suffix on a VERBATIM module path, so a
                # PEFT export only differs by `base_model.model.` + `lora_A/B`;
                # canonicalising those is the whole of its foreign-format support.
                canonicalize_foreign_keys=True,
            )
            self._sensenova_lora_session_instance = session
        return session

    @staticmethod
    def _sensenova_iter_gen_slots(transformer: torch.nn.Module):
        from core.models.sensenova.sensenova_lora import iter_sensenova_lora_targets
        for module_path, parent, attr, _current in iter_sensenova_lora_targets(transformer, branch="gen"):
            yield parent, attr, module_path

    @staticmethod
    def _sensenova_iter_und_slots(transformer: torch.nn.Module):
        from core.models.sensenova.sensenova_lora import iter_sensenova_lora_targets
        for module_path, parent, attr, _current in iter_sensenova_lora_targets(transformer, branch="und"):
            yield parent, attr, module_path

    def _sensenova_lora_components(self):
        """The two MoT halves: generation and understanding, as separate components.

        Rebuilt from ``sensenova_components`` on every call so model swaps reach
        weakref reset on both halves.
        """
        from core.adapters import AdapterComponent
        components = getattr(self, "sensenova_components", None) or {}
        transformer = components.get("transformer")
        return [
            AdapterComponent(
                name="generation",
                module=transformer,
                iter_targets=self._sensenova_iter_gen_slots,
                build_branch=self._sensenova_build_lora_branch,
            ),
            AdapterComponent(
                name="understanding",
                module=transformer,
                iter_targets=self._sensenova_iter_und_slots,
                build_branch=self._sensenova_build_lora_branch,
            ),
        ]

    @staticmethod
    def _sensenova_build_lora_branch(request):
        """The branch for one target, ``None`` when this file names no key for
        it, or ``SHAPE_MISMATCH`` when its factors do not fit."""
        from core.adapters import PreparedBranch, SHAPE_MISMATCH
        from core.models.sensenova.sensenova_lora import build_lora_branch

        prepared = request.prepared
        grouped = prepared.get("grouped", {}) if isinstance(prepared, dict) else {}
        group = grouped.get(request.module_path)
        if group is None:
            return None
        file_alpha = prepared.get("alpha") if isinstance(prepared, dict) else None

        branch_layer = build_lora_branch(request.base, group,
                                         request.module_path, file_alpha)
        if branch_layer is SHAPE_MISMATCH:
            return branch_layer
        # Strength is folded into the branch's own scale by ``add_branch``.
        return PreparedBranch(branch_layer, request.file.strength)

    @property
    def _sensenova_lora_keys(self):
        session = self._sensenova_lora_session
        return (session.state("generation").wrapped
                | session.state("understanding").wrapped)

    @_sensenova_lora_keys.setter
    def _sensenova_lora_keys(self, value):
        if not value:
            self._sensenova_lora_session.state("generation").wrapped.clear()
            self._sensenova_lora_session.state("understanding").wrapped.clear()

    @property
    def _sensenova_lora_orig(self):
        return _SensenovaLoraOrigView(self._sensenova_lora_session)

    @_sensenova_lora_orig.setter
    def _sensenova_lora_orig(self, value):
        if not value:
            self._sensenova_lora_session.state("generation").originals.clear()
            self._sensenova_lora_session.state("understanding").originals.clear()

    def _load_lora_sensenova(
        self,
        lora_configs: List[Dict],
        component_names: Optional[List[str]] = None,
        *, parsed_files=None,
    ) -> int:
        components = self._sensenova_lora_components()
        self._unload_lora_sensenova()
        if components[0].module is None:
            return 0
        if component_names is not None:
            requested = set(component_names)
            unknown = requested - {component.name for component in components}
            if unknown:
                raise ValueError(f"Unknown SenseNova LoRA component(s): {sorted(unknown)}")
            components = [component for component in components if component.name in requested]
        from copy import deepcopy
        from core.models.sensenova.residual_unet import restore_topology
        files = self._sensenova_lora_session.parse(lora_configs) if parsed_files is None else parsed_files
        required = self._sensenova_adapter_topology(files)
        model = (self.sensenova_components or {})["transformer"]
        saved = None if required is None else (
            weakref.ref(model), deepcopy(getattr(model, "_residual_unet_spec", None)))
        result = self._sensenova_lora_session.load(files, components)
        if required is not None:
            self._sensenova_topology_restore = saved
            try:
                restore_topology(model, required)
            except Exception:
                self._unload_lora_sensenova()
                raise
        self._sensenova_report_lora_files(result)
        return result.applied

    def _sensenova_report_lora_files(self, result) -> None:
        for file, counts in result.files:
            fmt = file.prepared.get("format", "unknown") if isinstance(file.prepared, dict) else "unknown"
            grouped = file.prepared.get("grouped", {}) if isinstance(file.prepared, dict) else {}
            print(f"[SenseNova LoRA] {file.index + 1}/{len(result.files)}: {file.name} "
                  f"format={fmt} modules={len(grouped)} wrapped={counts.applied} strength={file.strength}")

    def _unload_lora_sensenova(self) -> int:
        try:
            return self._sensenova_lora_session.unload(self._sensenova_lora_components())
        finally:
            saved = self.__dict__.pop("_sensenova_topology_restore", None)
            if saved is not None:
                from core.models.sensenova.residual_unet import restore_topology
                reference, topology = saved
                model = reference()
                if model is not None:
                    restore_topology(model, topology)

    def _sensenova_adapter_topology(self, files):
        from types import SimpleNamespace
        from core.adapters import AdapterIncompatible
        from core.rewiring.adapters import resolve_adapter_topology
        from core.rewiring.spec import read_checkpoint_metadata
        from core.models.sensenova.residual_unet import (
            model_topology_metadata, validate_topology_identity, validate_owner_topology)
        try:
            model = (self.sensenova_components or {}).get("transformer")
            if model is None:
                if files:
                    raise ValueError("SenseNova residual adapters require a loaded transformer")
                return None
            model_topology_metadata(model)
            base = getattr(model, "_residual_unet_spec", None)
            declarations = [read_checkpoint_metadata(file.metadata) for file in files]
            native = {}
            if base is not None or any(spec is not None for spec in declarations):
                from core.models.sensenova.loader import _serializable_sensenova_config
                if not hasattr(model, "config"):
                    raise ValueError("SenseNova residual adapters require a native config")
                native = _serializable_sensenova_config(model.config)
            view = SimpleNamespace(config=native, _residual_unet_spec=base)
            required = resolve_adapter_topology(view, files, validate_topology_identity)
            if required is not None:
                validate_owner_topology(required, model)
            return required
        except ValueError as exc:
            raise AdapterIncompatible(str(exc), code="lora_rewiring_incompatible") from exc

    def _sensenova_rewiring_preflight(self, params, cfg):
        from api.error_handlers import ValidationError
        from core.rewiring.spec import digest, preview_plan
        from core.inference.fbcache import fbcache_active
        from core.prompts.prompt_parser import prompt_has_negative_weight
        from core.models.sensenova.latent_space import token_pixel_width
        if cfg.get("negative_attention") is not None:
            from core.models.sensenova.negative_attention import require_default_rope
            layers = self.sensenova_components["transformer"].language_model.model.layers
            try:
                require_default_rope(layers[0].self_attn)
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc
        self._unload_lora_sensenova()
        files = self._sensenova_lora_session.parse(params.get("loras") or [])
        topology = self._sensenova_adapter_topology(files)
        if topology is None:
            params.pop("dit_rewiring_actual", None)
            return files
        if cfg.get("negative_attention") is not None:
            raise ValidationError(
                "Negative attention routing on SenseNova U1.5 requires the plain decoder (no residual U-Net topology)")
        if params.get("style_transfer") or params.get("style_transfers"):
            raise ValidationError("SenseNova residual U-Net does not support style injection")
        if fbcache_active(params):
            raise ValidationError("SenseNova residual U-Net does not support FBCache")
        if params.get("nag_enable"):
            raise ValidationError("SenseNova residual U-Net does not support NAG")
        for key in ("prompt", "negative_prompt", "nag_negative_prompt"):
            value = params.get(key) or ""
            prompts = value if isinstance(value, list) else [value]
            if any(prompt_has_negative_weight(prompt) for prompt in prompts):
                raise ValidationError("SenseNova residual U-Net does not support NegPip")
        stride = token_pixel_width(self.sensenova_components["transformer"])
        try:
            preview_plan(topology, cfg["height"] // stride, cfg["width"] // stride)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        params["dit_rewiring_actual"] = {"spec": topology, "spec_sha256": digest(topology), "kv_cache": False}
        return files

    def _sensenova_move(self, component_name: str, target_device: str):
        # Takes the component KEY, not the component. Passing the module itself
        # made `.get()` return None and silently skipped the move, leaving the
        # transformer on CPU -- invisible to the smoke script, which moves the
        # model itself and never calls this.
        if not isinstance(component_name, str):
            raise TypeError(
                f"_sensenova_move expects a component key, got {type(component_name).__name__}")
        comp = (self.sensenova_components or {}).get(component_name)
        if comp is None or not hasattr(comp, "to"):
            return comp
        try:
            comp.to(target_device)
        except Exception as e:
            print(f"[SenseNova] Warning: could not move {component_name} to {target_device}: {e}")
        return comp

    def _sensenova_latent(self):
        """``(vae, wiring)`` for a checkpoint that declares a swapped VAE, else
        ``(None, None)``. The pixel model has no VAE and every latent-space step
        below is skipped by that pair alone."""
        components = self.sensenova_components or {}
        return components.get("vae"), components.get("wiring")

    def _sensenova_to_image(self, x):
        """The denoise loop's output as a PIL image.

        Pixel space is a clamp and a cast. A swapped checkpoint decodes, with
        the VAE staged in and back out on its own -- the callers run this AFTER
        their finally has returned the transformer to the CPU, so the decode
        does not sit beside 16 GiB of resident weights.
        """
        from core.models.sensenova import sensenova_pipeline_ops as ops

        vae, spec = self._sensenova_latent()
        if vae is None:
            return ops.tensor_to_image(x)
        try:
            self._sensenova_move("vae", self.device)
            return ops.from_gen_space(x.to(self.device), vae=vae, spec=spec)
        finally:
            self._sensenova_move("vae", "cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _sensenova_apply_attention_backend(self, transformer, params: Dict[str, Any]):
        """Stamp the conduit attention backend (native/flash/sage/tq) onto every
        Qwen3Attention module, mirroring the other DiT mixins' attention_type
        wiring."""
        from core.attention import normalize_backend
        from core.models.sensenova import sensenova_pipeline_ops as ops

        attn_backend = normalize_backend(params.get("attention_type"))
        count = ops.set_attention_backend(transformer, attn_backend)
        print(f"[SenseNova] Attention backend: {attn_backend} "
              f"(from attention_type={params.get('attention_type')!r}, {count} module(s) stamped)")

    @staticmethod
    def _sensenova_block_offload_branch(path, module):
        if not path or "rotary_emb" in path:
            return None
        owns_tensor = any(value is not None for value in module._parameters.values()) or any(
            value is not None and name not in module._non_persistent_buffers_set
            for name, value in module._buffers.items()
        )
        if not owns_tensor:
            return None
        return "generation" if "_mot_gen" in path else "understanding"

    @staticmethod
    def _sensenova_block_offload_call_branches(args, kwargs):
        del args
        branches = []
        if bool(kwargs.get("exist_non_image_gen_tokens")):
            branches.append("understanding")
        if bool(kwargs.get("exist_image_gen_tokens")):
            branches.append("generation")
        if not branches:
            raise RuntimeError("SenseNova could not resolve a generation MoT branch")
        return tuple(branches)

    def _sensenova_maybe_install_block_offload(self, params, transformer, device):
        if not bool(params.get("enable_block_swap", False)):
            return None
        requested = int(params.get("blocks_to_swap", 0) or 0)
        if requested <= 0:
            return None
        if bool(params.get("sensenova_mot_phase_eviction", False)):
            raise ValueError(
                "SenseNova generation block offload and MoT phase eviction cannot "
                "own the same branch weights; disable one of them"
            )
        layers = transformer.language_model.model.layers
        from core.memory_management import FrozenBranchedLayerOffloadConductor

        conductor = FrozenBranchedLayerOffloadConductor(
            root=transformer,
            layers=layers,
            branches=("understanding", "generation"),
            classify_module=self._sensenova_block_offload_branch,
            resolve_call_branches=self._sensenova_block_offload_call_branches,
            blocks_to_swap=requested,
            device=device,
            use_pinned_memory=bool(params.get("use_pinned_memory", False)),
        )
        conductor.register_hooks()
        print(f"[SenseNova] Common branch block offload enabled "
              f"({conductor.blocks_to_swap}/{len(layers)} layers, ring=2)")
        return conductor

    def _sensenova_maybe_install_mot_eviction(self, params: Dict[str, Any], transformer, device):
        """Install the MoT phase-exclusive half-weight evictor when requested.

        See mot_phase_eviction.py for the mechanism. Generation block offload
        is a separate mutually-exclusive weight owner, not an alias for it.
        """
        from api.param_defaults import SENSENOVA_GENERATION_DEFAULTS

        enabled = bool(params.get(
            "sensenova_mot_phase_eviction",
            SENSENOVA_GENERATION_DEFAULTS["sensenova_mot_phase_eviction"],
        ))
        if not enabled:
            return None
        from core.models.sensenova import mot_phase_eviction
        return mot_phase_eviction.install(transformer, device)

    def _sensenova_teardown_mot_eviction(self, transformer, evictor) -> None:
        """Always call from the generation's ``finally``, AFTER the whole-model
        `_sensenova_move("transformer", "cpu")` restore -- robust to a mid-run
        exception/cancellation (the full-model move already normalizes device
        placement regardless of which phase the evictor last saw). Does NOT
        un-pin (see mot_phase_eviction.py); this only clears the callback so a
        later, eviction-off generation on the same loaded transformer never
        sees a stale hook."""
        from core.models.sensenova import mot_phase_eviction
        mot_phase_eviction.uninstall(transformer, evictor)

    def _sensenova_maybe_install_kv_streaming(self, params: Dict[str, Any], transformer, device):
        """Install the 2-slot flash-KV prefix streamer when requested.

        See kv_cache_streaming.py for the mechanism. Independent of MoT phase
        eviction (disjoint tensors, disjoint hook points, no shared
        coordinator) -- installing both together is expected to compose.
        """
        from api.param_defaults import SENSENOVA_GENERATION_DEFAULTS

        enabled = bool(params.get(
            "sensenova_kv_cache_streaming",
            SENSENOVA_GENERATION_DEFAULTS["sensenova_kv_cache_streaming"],
        ))
        if not enabled:
            return None
        from core.models.sensenova import kv_cache_streaming
        return kv_cache_streaming.install(transformer, device)

    def _sensenova_teardown_kv_streaming(self, transformer, streamer) -> None:
        """Always call from the generation's ``finally``, AFTER the whole-model
        restore -- idempotent with ``clear_prefix_caches``'s own defence-in-
        depth teardown call (``sensenova_pipeline_ops.py``), so a normal run
        that already tore the streamer down here is a no-op."""
        from core.models.sensenova import kv_cache_streaming
        kv_cache_streaming.uninstall(transformer, streamer)

    def _sensenova_style_triple(self, style_dict: Dict[str, Any], transformer, device, prefix,
                                seed: Optional[int], ref_index: int = 0):
        """Build a single (StyleTransferConfig, ref_x0, eps_ref) triple from one
        style_transfer dict, mirroring Krea2/Lens's own ``_style_triple``.

        ``axes_dims`` is the t/h/w RoPE split from ``Qwen3Attention.__init__``
        (t gets ``head_dim//2``, h and w ``head_dim//4`` each), and SenseNova
        rotates halves rather than interleaved pairs, hence ``rope_layout``.

        Pixel-space, no VAE, so the reference is resized outright to the exact
        target size (capture and inject must yield the same token count) and a
        non-matching aspect ratio is warned about. ``ref_index`` decorrelates
        the fixed noise across simultaneous references (``seed+991+ref_index``,
        as Krea2/Lens)."""
        from api.param_defaults import SENSENOVA_GENERATION_DEFAULTS
        from core.inference.reference_style import style_config_from_dict
        from core.models.sensenova import sensenova_pipeline_ops as ops

        image = style_dict["image"]
        width, height = prefix.image_size
        if image.width > 0 and image.height > 0:
            target_ratio = width / height
            ref_ratio = image.width / image.height
            if abs(target_ratio - ref_ratio) > 0.01 * target_ratio:
                msg = (f"[SenseNova] style reference {image.width}x{image.height} does not match this "
                       f"generation's {width}x{height} aspect ratio; it will be resized (not cropped) to "
                       f"fit -- the capture and inject forwards must produce the same image-token count.")
                print(msg)
                try:
                    from api.generation_status import add_warning
                    add_warning(msg, code="sensenova_style_reference_resized")
                except Exception:
                    pass

        cfg = style_config_from_dict(style_dict)
        cfg.resolve_default_block_range(len(transformer.language_model.model.layers))
        head_dim = transformer.language_model.model.layers[0].self_attn.head_dim
        cfg.axes_dims = (head_dim // 2, head_dim // 4, head_dim // 4)
        cfg.rope_layout = "rotate_half"
        # SenseNova-only default; see StyleTransferConfig.inject_all_cfg_branches.
        _inject_all = style_dict.get("inject_all_cfg_branches")
        cfg.inject_all_cfg_branches = bool(
            SENSENOVA_GENERATION_DEFAULTS["style_inject_all_cfg_branches"]
            if _inject_all is None else _inject_all)

        noise_scale = ops.compute_noise_scale(transformer, prefix.grid_h, prefix.grid_w, prefix.merge_size)
        ref_seed = None if seed is None or seed < 0 else (int(seed) + 991 + ref_index) % (2**32)
        style_vae, style_spec = self._sensenova_latent()
        ref_x0, eps_ref = ops.prepare_style_reference(
            transformer, image, height, width, device, prefix.dtype, ref_seed,
            noise_scale, vae=style_vae, spec=style_spec)
        return cfg, ref_x0, eps_ref

    def _sensenova_style_config(self, params: Dict[str, Any], transformer, device, prefix, seed: Optional[int]):
        """Build a (StyleTransferConfig, ref_x0, eps_ref) triple from
        ``params["style_transfer"]``, or ``(None, None, None)`` when no style
        reference is attached. Single-reference path, delegates to
        ``_sensenova_style_triple`` with ``ref_index=0``."""
        style_dict = params.get("style_transfer")
        if not style_dict or not style_dict.get("image"):
            return None, None, None
        return self._sensenova_style_triple(style_dict, transformer, device, prefix, seed, ref_index=0)

    def _sensenova_style_configs(self, params: Dict[str, Any], transformer, device, prefix, seed: Optional[int]):
        """Build the full style-transfer configuration for SenseNova generation,
        covering both the single-reference path (legacy ``(style_cfg,
        style_ref_x0, style_eps_ref)`` triple) and the multi-reference path
        (``style_refs``, populated ONLY when ``params["style_transfers"]`` has
        more than one entry), mirroring Krea2/Lens exactly.

        Returns ``(style_cfg, style_ref_x0, style_eps_ref, style_refs,
        style_combine_mode)``."""
        style_list = params.get("style_transfers")
        if style_list and len(style_list) > 1:
            combine_mode = str(params.get("style_combine_mode", "stack") or "stack")
            refs = []
            for idx, style_dict in enumerate(style_list):
                if not style_dict or not style_dict.get("image"):
                    continue
                refs.append(self._sensenova_style_triple(style_dict, transformer, device, prefix, seed, ref_index=idx))
            if len(refs) > 1:
                return None, None, None, refs, combine_mode
            if len(refs) == 1:
                cfg, x0, eps = refs[0]
                return cfg, x0, eps, None, combine_mode
            return None, None, None, None, combine_mode

        style_cfg, style_ref_x0, style_eps_ref = self._sensenova_style_config(params, transformer, device, prefix, seed)
        return style_cfg, style_ref_x0, style_eps_ref, None, "stack"

    def _sensenova_common_params(self, params: Dict[str, Any], default_w: int, default_h: int) -> Dict[str, Any]:
        from api.param_defaults import GENERATION_DEFAULTS, SENSENOVA_GENERATION_DEFAULTS
        from core.models.sensenova import sensenova_pipeline_ops as ops

        seed = params.get("seed", -1)
        if seed is None or seed == -1:
            seed = random.randint(0, 2**32 - 1)
        req_w = int(params.get("width") or default_w)
        req_h = int(params.get("height") or default_h)
        transformer = (self.sensenova_components or {})["transformer"]
        # One token's pixel width: 32 in pixel space, gen_patch_size *
        # vae_scale_factor after a swap. Everything below scales with it.
        align = ops.token_pixel_width(transformer)
        width, height = ops.normalize_resolution(req_w, req_h, align)
        if (width, height) != (req_w, req_h):
            print(f"[SenseNova] Resolution aligned to the /{align} token grid: {req_w}x{req_h} -> {width}x{height}")
            # Write the snapped size back: `params` is what the route later hands
            # to prepare_params_for_db() and the PNG metadata writer, so leaving
            # the request size here would record a resolution that was never
            # generated -- and "reuse parameters" from the gallery would replay it.
            params["width"] = width
            params["height"] = height

        # Structural /32 alignment is enforced above (snap, never refuse). The
        # ~4MP bucket range is a documented-preference range, not a bound --
        # informational only (upstream's own examples/t2i/inference.py only
        # warns on an off-bucket size too; see SENSENOVA_FACTS scratchpad note).
        area_mp = (width * height) / 1_000_000.0
        # The band is a TOKEN-COUNT band, quoted in pixels. A swapped VAE moves
        # the same token count to (align/32)^2 times the pixels, so the band
        # moves with it -- otherwise every in-range 16x generation would warn.
        low, high = ops.resolution_band_mp(align)
        if area_mp < low or area_mp > high:
            try:
                from api.generation_status import add_warning
                add_warning(
                    f"{width}x{height} ({area_mp:.2f} MP, {(width // align) * (height // align)} "
                    f"tokens at {align}px per token) is outside SenseNova U1.5's documented "
                    f"~4 MP resolution buckets, scaled to this checkpoint's token width "
                    f"({low:.1f}-{high:.1f} MP). The request is not refused (the model's own "
                    f"structural range is ~256x256 to ~16.7 MP), but this size is untested.",
                    code="sensenova_resolution",
                )
            except Exception:
                pass

        ref_images = params.get("ref_images") or []
        img_cfg_scale = float(params.get("img_cfg_scale", SENSENOVA_GENERATION_DEFAULTS["img_cfg_scale"]))

        # The <image>-placeholder/reference count check lives at the route
        # (routes.py's _reject_if_sensenova_ref_placeholders_exceed_refs):
        # raising ValidationError here would be re-wrapped as a 500 by the
        # route's generic except, since it is GenerationError's sibling.
        if not ref_images and img_cfg_scale != SENSENOVA_GENERATION_DEFAULTS["img_cfg_scale"]:
            msg = (f"[SenseNova] img_cfg_scale={img_cfg_scale} has no effect without ref_images "
                   f"(it only applies to reference-image editing).")
            print(msg)
            try:
                from api.generation_status import add_warning
                add_warning(msg, code="sensenova_img_cfg_scale_no_refs")
            except Exception:
                pass

        cfg_scale = float(params.get("cfg_scale", SENSENOVA_GENERATION_DEFAULTS["cfg_scale"]))
        cfg_schedule_type = params.get("cfg_schedule_type", GENERATION_DEFAULTS["cfg_schedule_type"])
        cfg_schedule_min = float(params.get("cfg_schedule_min", GENERATION_DEFAULTS["cfg_schedule_min"]))
        cfg_schedule_max = params.get("cfg_schedule_max")
        cfg_branch_scale = cfg_scale
        if cfg_schedule_type != "constant":
            cfg_branch_scale = max(
                cfg_scale,
                cfg_schedule_min,
                float(cfg_schedule_max) if cfg_schedule_max is not None else cfg_scale,
            )

        from core.inference.negative_attention import routed_negative_prompt, routing_alpha, routing_enabled
        routed = routed_negative_prompt(params)

        return {
            "seed": seed,
            "prompt": params.get("prompt", ""),
            # Feeds the CFG uncond branch in encode_prompt(); None/empty falls
            # back to the original empty-string uncond (see MODEL_FACTS.md).
            # With negative_attention_routing the uncond branch keeps "".
            "negative_prompt": None if routing_enabled(params) else (params.get("negative_prompt") or None),
            "negative_attention": None if routed is None else {"prompt": routed, "alpha": routing_alpha(params)},
            "num_inference_steps": int(params.get("steps") or SENSENOVA_GENERATION_DEFAULTS["steps"]),
            "cfg_scale": cfg_scale,
            "cfg_branch_scale": cfg_branch_scale,
            "timestep_shift": float(params.get("timestep_shift", SENSENOVA_GENERATION_DEFAULTS["timestep_shift"])),
            "img_cfg_scale": img_cfg_scale,
            "cfg_norm": params.get("cfg_norm", SENSENOVA_GENERATION_DEFAULTS["cfg_norm"]),
            "cfg_schedule_type": cfg_schedule_type,
            "cfg_schedule_min": cfg_schedule_min,
            "cfg_schedule_max": cfg_schedule_max,
            "cfg_schedule_power": float(params.get("cfg_schedule_power", GENERATION_DEFAULTS["cfg_schedule_power"])),
            # routes.py already decodes uploads into PIL Image objects before
            # putting them in params["ref_images"]; nothing to decode here.
            "ref_images": ref_images,
            "width": width,
            "height": height,
        }

    def _generate_img2txt_sensenova(self, params, image, progress_callback=None) -> tuple:
        """Run the checkpoint's visual-understanding path, never its VAE."""
        if not self.sensenova_components:
            raise RuntimeError("SenseNova components not loaded.")

        from transformers import StoppingCriteria, StoppingCriteriaList
        from core.models.sensenova.vendor.utils import load_image_native

        transformer = self.sensenova_components["transformer"]
        tokenizer = self.sensenova_components["tokenizer"]
        max_new_tokens = int(params["max_new_tokens"])
        actual_seed = int(params.get("seed", -1))
        if actual_seed < 0:
            actual_seed = random.SystemRandom().randint(0, 2**31 - 1)

        class _CancelAndProgress(StoppingCriteria):
            def __init__(inner_self):
                inner_self.generated = 0

            def __call__(inner_self, _input_ids, _scores, **_kwargs):
                inner_self.generated += 1
                if progress_callback is not None:
                    try:
                        progress_callback(
                            min(inner_self.generated, max_new_tokens),
                            max_new_tokens,
                            "Generating text",
                        )
                    except Exception as exc:
                        print(f"[SenseNova] img2txt progress callback raised: {exc}")
                return bool(self.cancel_requested)

        do_sample = bool(params.get("do_sample", False))
        generation_config = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            generation_config["temperature"] = float(params.get("temperature", 0.7))
            generation_config["top_p"] = float(params.get("top_p", 0.9))
        if do_sample and params.get("top_k") is not None:
            generation_config["top_k"] = int(params["top_k"])
        if params.get("repetition_penalty") is not None:
            generation_config["repetition_penalty"] = float(params["repetition_penalty"])
        generation_config["stopping_criteria"] = StoppingCriteriaList([_CancelAndProgress()])

        pixel_values = grid_hw = None
        preprocess_seconds = generation_seconds = 0.0
        self._unload_lora_sensenova()
        try:
            self._load_lora_sensenova(
                params.get("loras") or [], component_names=["understanding"]
            )
            # Img2txt is an understanding task. A swapped generation VAE is
            # intentionally neither moved nor called here.
            self._sensenova_move("transformer", self.device)
            if progress_callback is not None:
                progress_callback(0, max_new_tokens, "Encoding image")

            started = time.perf_counter()
            pixel_values, grid_hw = load_image_native(
                image,
                transformer.patch_size,
                transformer.downsample_ratio,
                min_pixels=512 * 512,
                max_pixels=2048 * 2048,
                upscale=False,
            )
            pixel_values = pixel_values.to(device=self.device, dtype=torch.bfloat16)
            grid_hw = grid_hw.to(self.device)
            preprocess_seconds = time.perf_counter() - started

            torch.manual_seed(actual_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(actual_seed)

            started = time.perf_counter()
            with torch.inference_mode():
                response = transformer.chat(
                    tokenizer,
                    pixel_values,
                    params["instruction"],
                    generation_config,
                    history=None,
                    return_history=False,
                    grid_hw=grid_hw,
                    verbose=False,
                )
            generation_seconds = time.perf_counter() - started
            if self.cancel_requested:
                raise GenerationCancelled("Generation cancelled by user")
            return response, actual_seed, {
                "preprocess_seconds": preprocess_seconds,
                "generation_seconds": generation_seconds,
            }
        finally:
            del pixel_values, grid_hw
            self._unload_lora_sensenova()
            self._sensenova_move("transformer", "cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _generate_txt2img_sensenova(self, params, progress_callback=None, step_callback=None) -> tuple:
        if not self.sensenova_components:
            raise RuntimeError("SenseNova components not loaded.")
        from core.models.sensenova import sensenova_pipeline_ops as ops

        print("[SenseNova] Starting txt2img generation")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._sensenova_common_params(params, 1024, 1024)
        prepared_loras = self._sensenova_rewiring_preflight(params, cfg)
        transformer = self.sensenova_components["transformer"]
        tokenizer = self.sensenova_components["tokenizer"]

        self._sensenova_apply_attention_backend(transformer, params)
        prefix = None
        applied_lora = 0
        evictor = None
        kv_streamer = None
        block_offloader = None
        try:
            applied_lora = self._load_lora_sensenova(params.get("loras") or [], parsed_files=prepared_loras)
            # Installed AFTER LoRA (if any) has wrapped the gen-branch Linears
            # in place -- see mot_phase_eviction.py's MotPhaseEvictor docstring.
            block_offloader = self._sensenova_maybe_install_block_offload(
                params, transformer, device)
            evictor = None if block_offloader is not None else \
                self._sensenova_maybe_install_mot_eviction(params, transformer, device)
            # Split-aware placement, not a blanket move -- see
            # move_non_gen_to_device's docstring. Unlike _sensenova_move it
            # raises rather than warning, so a placement failure aborts the
            # generation; the finally below still restores device state.
            if evictor is not None:
                evictor.move_non_gen_to_device()
            elif block_offloader is None:
                self._sensenova_move("transformer", device)
            # Independent of MoT eviction (disjoint tensors/hooks); must be
            # installed before encode_prompt() so _finalize_prefix_caches sees it.
            kv_streamer = self._sensenova_maybe_install_kv_streaming(params, transformer, device)
            # A no-op unless this checkpoint declares a swapped VAE.
            self._sensenova_move("vae", device)

            def _prefill_note():
                # A real, multi-second stall (the prefix KV-cache forward pass)
                # that must not read as a hang before step 0 -- see
                # sensenova_pipeline_ops.encode_prompt's docstring.
                if progress_callback is not None:
                    try:
                        progress_callback(
                            0, 1, None,
                            phase_label="Encoding prompt (SenseNova prefix pass -- this can take several seconds)")
                    except Exception as exc:
                        print(f"[SenseNova] prefill progress callback raised: {exc}")

            prefix = ops.encode_prompt(
                transformer, tokenizer, cfg["prompt"], cfg["height"], cfg["width"], cfg["cfg_branch_scale"],
                prefill_callback=_prefill_note, negative_prompt=cfg["negative_prompt"],
                ref_images=cfg["ref_images"], img_cfg_scale=cfg["img_cfg_scale"],
                negative_attention=cfg["negative_attention"],
            )

            # Training-free reference-style transfer. OFF by default
            # (style_transfer/style_transfers absent -> (None, None, None, None,
            # "stack"), no-op below). Mechanically independent of it2i reference
            # images above (prefix tokens vs runtime K/V concat), so both can be
            # active simultaneously. Built AFTER `prefix` exists -- needs
            # prefix.grid_h/grid_w/merge_size (noise_scale) and prefix.dtype.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._sensenova_style_configs(params, transformer, device, prefix, cfg["seed"])

            def _step_bridge(j, total, image_prediction, _mask, _extra):
                # sensenova_pipeline_ops's step_callback carries the tensor,
                # unlike its progress_callback(step, total); bridge it into
                # SushiUI's unified progress_callback(step, total, latents,
                # cfg_metrics, pred_original_sample). image_prediction IS the
                # model's current x0-parameterized estimate, so it stands in
                # for both positions.
                if progress_callback is None:
                    return
                try:
                    progress_callback(j, total, image_prediction, None, image_prediction)
                except Exception as exc:
                    print(f"[SenseNova] progress_callback raised: {exc}")

            x = ops.denoise_loop(
                transformer, prefix,
                seed=cfg["seed"], cfg_scale=cfg["cfg_scale"], timestep_shift=cfg["timestep_shift"],
                cfg_norm=cfg["cfg_norm"],
                num_inference_steps=cfg["num_inference_steps"],
                step_callback=_step_bridge,
                style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                style_refs=style_refs, style_combine_mode=style_combine_mode,
                cfg_schedule=cfg,
            )
        finally:
            # Defence in depth: _euler_run already clears both prefix KV caches
            # in its own finally, but that path is only entered once
            # denoise_loop reaches it. Idempotent (clear_flash_kv_cache guards
            # with hasattr), so a second call here after a clean run is a no-op.
            if prefix is not None:
                try:
                    ops.clear_prefix_caches(prefix)
                except Exception:
                    pass
            # Defence in depth (L3): _style_ctx is a CLASS attribute on
            # Qwen3Attention that outlives this generation (the module lives in
            # sys.modules) -- _euler_run already clears it in its own finally on
            # every exit path, but a raise before _euler_run is ever reached
            # (e.g. during _sensenova_style_configs) could not have armed it in
            # the first place, so this is a pure safety net, not a required path.
            try:
                from core.models.sensenova.vendor.modeling_qwen3 import Qwen3Attention
                Qwen3Attention._style_ctx = None
            except Exception:
                pass
            # Unconditional: a partial application that then raised wraps modules
            # without returning a count, and a second unload is a no-op once
            # `_sensenova_lora_keys` is empty.
            if block_offloader is not None:
                block_offloader.cleanup()
            self._unload_lora_sensenova()
            self._sensenova_move("transformer", "cpu")
            self._sensenova_move("vae", "cpu")
            self._sensenova_teardown_mot_eviction(transformer, evictor)
            self._sensenova_teardown_kv_streaming(transformer, kv_streamer)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        image = self._sensenova_to_image(x)
        print("[SenseNova] txt2img completed")
        return image, cfg["seed"], 0

    def _generate_img2img_sensenova(self, params, init_image, progress_callback=None, step_callback=None) -> tuple:
        if not self.sensenova_components:
            raise RuntimeError("SenseNova components not loaded.")
        from api.param_defaults import GENERATION_DEFAULTS
        from core.models.sensenova import sensenova_pipeline_ops as ops

        print("[SenseNova] Starting img2img generation")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._sensenova_common_params(params, init_image.width, init_image.height)
        prepared_loras = self._sensenova_rewiring_preflight(params, cfg)
        denoising_strength = float(params.get("denoising_strength", GENERATION_DEFAULTS["denoising_strength"]))
        transformer = self.sensenova_components["transformer"]
        tokenizer = self.sensenova_components["tokenizer"]
        # None on the pixel model; the init image is encoded through it otherwise.
        vae, vae_spec = self._sensenova_latent()

        self._sensenova_apply_attention_backend(transformer, params)
        prefix = None
        applied_lora = 0
        evictor = None
        kv_streamer = None
        block_offloader = None
        try:
            applied_lora = self._load_lora_sensenova(params.get("loras") or [], parsed_files=prepared_loras)
            # Installed AFTER LoRA -- see mot_phase_eviction.py's MotPhaseEvictor
            # docstring. Split-aware placement, not a blanket move -- see
            # txt2img's move_non_gen_to_device comment.
            block_offloader = self._sensenova_maybe_install_block_offload(
                params, transformer, device)
            evictor = None if block_offloader is not None else \
                self._sensenova_maybe_install_mot_eviction(params, transformer, device)
            if evictor is not None:
                evictor.move_non_gen_to_device()
            elif block_offloader is None:
                self._sensenova_move("transformer", device)
            kv_streamer = self._sensenova_maybe_install_kv_streaming(params, transformer, device)
            # A no-op unless this checkpoint declares a swapped VAE.
            self._sensenova_move("vae", device)

            def _prefill_note():
                if progress_callback is not None:
                    try:
                        progress_callback(
                            0, 1, None,
                            phase_label="Encoding prompt (SenseNova prefix pass -- this can take several seconds)")
                    except Exception as exc:
                        print(f"[SenseNova] prefill progress callback raised: {exc}")

            prefix = ops.encode_prompt(
                transformer, tokenizer, cfg["prompt"], cfg["height"], cfg["width"], cfg["cfg_branch_scale"],
                prefill_callback=_prefill_note, negative_prompt=cfg["negative_prompt"],
                ref_images=cfg["ref_images"], img_cfg_scale=cfg["img_cfg_scale"],
                negative_attention=cfg["negative_attention"],
            )

            # Training-free reference-style transfer -- same wiring as txt2img.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._sensenova_style_configs(params, transformer, device, prefix, cfg["seed"])

            def _step_bridge(j, total, image_prediction, _mask, _extra):
                if progress_callback is None:
                    return
                try:
                    progress_callback(j, total, image_prediction, None, image_prediction)
                except Exception as exc:
                    print(f"[SenseNova] progress_callback raised: {exc}")

            x = ops.denoise_loop_img2img(
                transformer, prefix, init_image, denoising_strength,
                vae=vae, spec=vae_spec,
                seed=cfg["seed"], cfg_scale=cfg["cfg_scale"], timestep_shift=cfg["timestep_shift"],
                cfg_norm=cfg["cfg_norm"],
                num_inference_steps=cfg["num_inference_steps"],
                step_callback=_step_bridge,
                style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                style_refs=style_refs, style_combine_mode=style_combine_mode,
                cfg_schedule=cfg,
            )
        finally:
            # Same defence-in-depth as txt2img: _euler_run already clears both
            # prefix KV caches in its own finally.
            if prefix is not None:
                try:
                    ops.clear_prefix_caches(prefix)
                except Exception:
                    pass
            try:
                from core.models.sensenova.vendor.modeling_qwen3 import Qwen3Attention
                Qwen3Attention._style_ctx = None
            except Exception:
                pass
            # Unconditional: a partial application that then raised wraps modules
            # without returning a count, and a second unload is a no-op once
            # `_sensenova_lora_keys` is empty.
            if block_offloader is not None:
                block_offloader.cleanup()
            self._unload_lora_sensenova()
            self._sensenova_move("transformer", "cpu")
            self._sensenova_move("vae", "cpu")
            self._sensenova_teardown_mot_eviction(transformer, evictor)
            self._sensenova_teardown_kv_streaming(transformer, kv_streamer)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        image = self._sensenova_to_image(x)
        print("[SenseNova] img2img completed")
        return image, cfg["seed"], 0

    def _generate_inpaint_sensenova(self, params, init_image, mask_image, progress_callback=None,
                                    step_callback=None) -> tuple:
        if not self.sensenova_components:
            raise RuntimeError("SenseNova components not loaded.")
        from api.param_defaults import GENERATION_DEFAULTS
        from core.models.sensenova import sensenova_pipeline_ops as ops

        print("[SenseNova] Starting inpaint generation (repaint)")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._sensenova_common_params(params, init_image.width, init_image.height)
        prepared_loras = self._sensenova_rewiring_preflight(params, cfg)
        denoising_strength = float(params.get("denoising_strength", GENERATION_DEFAULTS["denoising_strength"]))
        mask_blur = int(params.get("mask_blur", GENERATION_DEFAULTS["mask_blur"]) or 0)
        transformer = self.sensenova_components["transformer"]
        tokenizer = self.sensenova_components["tokenizer"]
        vae, vae_spec = self._sensenova_latent()

        self._sensenova_apply_attention_backend(transformer, params)
        prefix = None
        applied_lora = 0
        evictor = None
        kv_streamer = None
        block_offloader = None
        try:
            applied_lora = self._load_lora_sensenova(params.get("loras") or [], parsed_files=prepared_loras)
            # Installed AFTER LoRA -- see mot_phase_eviction.py's MotPhaseEvictor
            # docstring. Split-aware placement, not a blanket move -- see
            # txt2img's move_non_gen_to_device comment.
            block_offloader = self._sensenova_maybe_install_block_offload(
                params, transformer, device)
            evictor = None if block_offloader is not None else \
                self._sensenova_maybe_install_mot_eviction(params, transformer, device)
            if evictor is not None:
                evictor.move_non_gen_to_device()
            elif block_offloader is None:
                self._sensenova_move("transformer", device)
            kv_streamer = self._sensenova_maybe_install_kv_streaming(params, transformer, device)
            # A no-op unless this checkpoint declares a swapped VAE.
            self._sensenova_move("vae", device)

            def _prefill_note():
                if progress_callback is not None:
                    try:
                        progress_callback(
                            0, 1, None,
                            phase_label="Encoding prompt (SenseNova prefix pass -- this can take several seconds)")
                    except Exception as exc:
                        print(f"[SenseNova] prefill progress callback raised: {exc}")

            prefix = ops.encode_prompt(
                transformer, tokenizer, cfg["prompt"], cfg["height"], cfg["width"], cfg["cfg_branch_scale"],
                prefill_callback=_prefill_note, negative_prompt=cfg["negative_prompt"],
                ref_images=cfg["ref_images"], img_cfg_scale=cfg["img_cfg_scale"],
                negative_attention=cfg["negative_attention"],
            )

            # Training-free reference-style transfer -- same wiring as txt2img.
            # Mechanically independent of RePaint's mask blend (see
            # denoise_loop_inpaint's docstring), so style + inpaint compose.
            style_cfg = style_ref_x0 = style_eps_ref = None
            style_refs = None
            style_combine_mode = "stack"
            if params.get("style_transfer") or params.get("style_transfers"):
                style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                    self._sensenova_style_configs(params, transformer, device, prefix, cfg["seed"])

            def _step_bridge(j, total, image_prediction, _mask, _extra):
                if progress_callback is None:
                    return
                try:
                    progress_callback(j, total, image_prediction, None, image_prediction)
                except Exception as exc:
                    print(f"[SenseNova] progress_callback raised: {exc}")

            x = ops.denoise_loop_inpaint(
                transformer, prefix, init_image, mask_image, denoising_strength,
                vae=vae, spec=vae_spec,
                seed=cfg["seed"], cfg_scale=cfg["cfg_scale"], timestep_shift=cfg["timestep_shift"],
                cfg_norm=cfg["cfg_norm"],
                num_inference_steps=cfg["num_inference_steps"], mask_blur=mask_blur,
                step_callback=_step_bridge,
                style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                style_refs=style_refs, style_combine_mode=style_combine_mode,
                cfg_schedule=cfg,
            )
        finally:
            if prefix is not None:
                try:
                    ops.clear_prefix_caches(prefix)
                except Exception:
                    pass
            try:
                from core.models.sensenova.vendor.modeling_qwen3 import Qwen3Attention
                Qwen3Attention._style_ctx = None
            except Exception:
                pass
            # Unconditional: a partial application that then raised wraps modules
            # without returning a count, and a second unload is a no-op once
            # `_sensenova_lora_keys` is empty.
            if block_offloader is not None:
                block_offloader.cleanup()
            self._unload_lora_sensenova()
            self._sensenova_move("transformer", "cpu")
            self._sensenova_move("vae", "cpu")
            self._sensenova_teardown_mot_eviction(transformer, evictor)
            self._sensenova_teardown_kv_streaming(transformer, kv_streamer)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        image = self._sensenova_to_image(x)
        print("[SenseNova] inpaint completed")
        return image, cfg["seed"], 0
