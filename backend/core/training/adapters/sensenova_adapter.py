"""SenseNova MoT training adapters (LoRA and scoped full-parameter training)."""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from torch import nn

from core.models.sensenova.sensenova_lora import (
    LORA_TARGET_LABELS,
    iter_sensenova_lora_targets,
)

from core.adapters import (
    CompositeAdapterLayer, LoRALinearLayer, is_lora_wrappable_linear,
)
from .base_adapter import (
    BaseFullParameterAdapter,
    BaseLoRAAdapter,
    LORA_COMPONENT_TEXT_ENCODER_1,
    LORA_COMPONENT_UNET,
    LORA_COMPONENT_VISION_ENCODER,
    resolve_component_lr,
)

_TARGETS_PER_BRANCH = 294
_LAYERS = 42


def _explicit_scopes(trainer: Any) -> tuple[str, ...]:
    settings = getattr(trainer, "config", None) or {}
    if not settings.get("_sensenova_explicit_tasks"):
        return ()
    return tuple(settings.get("sensenova_train_scopes") or ())


def _refiner_mode(trainer: Any) -> str:
    return str(getattr(
        trainer, "sensenova_refiner_training_mode", "none"
    ) or "none").strip().lower()


def _unique_parameters(parameters: Iterable[nn.Parameter]) -> List[nn.Parameter]:
    seen = set()
    result = []
    for parameter in parameters:
        if id(parameter) not in seen:
            seen.add(id(parameter))
            result.append(parameter)
    return result


def _decoder_norm_parameters(
    transformer: nn.Module, *, branch: str,
) -> List[nn.Parameter]:
    """Branch-specific RMSNorm parameters from the MoT decoder."""
    if branch not in ("gen", "und"):
        raise ValueError(f"Unknown SenseNova norm branch: {branch!r}")
    suffix = "_mot_gen" if branch == "gen" else ""
    core = transformer.language_model.model
    layers = list(core.layers)
    layer_names = tuple(
        f"{name}{suffix}"
        for name in ("input_layernorm", "post_attention_layernorm")
    )
    attention_names = tuple(
        f"{name}{suffix}"
        for name in ("q_norm", "q_norm_hw", "k_norm", "k_norm_hw")
    )
    final_name = f"norm{suffix}"
    has_any = any(
        hasattr(layer, name) or hasattr(layer.self_attn, name)
        for layer in layers
        for name in (*layer_names, *attention_names)
    ) or hasattr(core, final_name)
    # Small structural test doubles predate the norms. The real tree is strict:
    # once any branch norm is present, a partial layout is refused.
    if not has_any:
        return []

    modules: List[nn.Module] = []
    missing = []
    for index, layer in enumerate(layers):
        for name in layer_names:
            module = getattr(layer, name, None)
            if module is None:
                missing.append(f"layers.{index}.{name}")
            else:
                modules.append(module)
        for name in attention_names:
            module = getattr(layer.self_attn, name, None)
            if module is None:
                missing.append(f"layers.{index}.self_attn.{name}")
            else:
                modules.append(module)
    final_norm = getattr(core, final_name, None)
    if final_norm is None:
        missing.append(final_name)
    else:
        modules.append(final_norm)
    if missing:
        raise RuntimeError(
            f"SenseNova {branch} norm scope found a partial MoT norm layout "
            f"(first missing: {missing[0]})"
        )
    parameters = _unique_parameters(
        parameter for module in modules for parameter in module.parameters()
    )
    bad = [parameter.dtype for parameter in parameters
           if not parameter.dtype.is_floating_point]
    if bad:
        raise RuntimeError(
            f"SenseNova {branch} norm scope contains a non-floating-point "
            f"parameter ({bad[0]})"
        )
    return parameters


def _generation_norm_parameters(transformer: nn.Module) -> List[nn.Parameter]:
    return _decoder_norm_parameters(transformer, branch="gen")


def _understanding_norm_parameters(transformer: nn.Module) -> List[nn.Parameter]:
    return _decoder_norm_parameters(transformer, branch="und")


class SenseNovaLoRAAdapter(BaseLoRAAdapter):
    """Wrap the 294 generation-branch Linears, plus 294 understanding ones.

    The understanding half is injected only when ``train_text_encoder`` is set
    (the parameter is REUSED, not duplicated: SenseNova's prompt encoder IS the
    understanding branch of the same LLM that denoises). Five of those 294 are
    structurally unreachable from an image loss and stay at their zero init --
    see ``sensenova_lora.und_gradient_unreachable_paths``.
    """

    @staticmethod
    def _expected_target_paths(branch: str = "gen") -> set[str]:
        paths = set()
        attn_names = (
            ("q_proj_mot_gen", "k_proj_mot_gen", "v_proj_mot_gen", "o_proj_mot_gen")
            if branch == "gen"
            else ("q_proj", "k_proj", "v_proj", "o_proj")
        )
        mlp_parent = "mlp_mot_gen" if branch == "gen" else "mlp"
        for layer_index in range(_LAYERS):
            prefix = f"language_model.model.layers.{layer_index}"
            paths.update(f"{prefix}.self_attn.{name}" for name in attn_names)
            paths.update(
                f"{prefix}.{mlp_parent}.{name}"
                for name in ("gate_proj", "up_proj", "down_proj")
            )
        return paths

    def _inject_branch(
        self, lora_layers: Dict[str, nn.Module], branch: str, component: str
    ) -> int:
        """Wrap one MoT half; identical shape for both, only the names differ."""
        label = "generation" if branch == "gen" else "understanding"
        transformer = getattr(self.trainer, "transformer", None)
        if transformer is None:
            raise RuntimeError("SenseNova LoRA requires a loaded transformer")

        targets = list(iter_sensenova_lora_targets(transformer, branch=branch))
        actual_paths = {module_path for module_path, *_ in targets}
        expected_paths = self._expected_target_paths(branch)
        if len(targets) != _TARGETS_PER_BRANCH or actual_paths != expected_paths:
            missing = sorted(expected_paths - actual_paths)
            extra = sorted(actual_paths - expected_paths)
            raise RuntimeError(
                f"SenseNova {label} LoRA requires exactly {_TARGETS_PER_BRANCH} targets "
                f"(missing={missing[:3]}, extra={extra[:3]})"
            )

        unwrapped = [target for target in targets if is_lora_wrappable_linear(target[3])]
        wrapped = [target for target in targets if isinstance(target[3], LoRALinearLayer)]
        # A composite is neither: it holds branches this adapter did not build,
        # so it can be neither wrapped (that would nest) nor registered as this
        # run's trainable layer. Refused by name rather than falling into the
        # "mixed or unsupported" count below, which would not say why.
        composites = [path for path, _, _, layer in targets
                      if isinstance(layer, CompositeAdapterLayer)]
        if composites:
            raise RuntimeError(
                f"SenseNova {label} LoRA cannot inject into {len(composites)} target(s) "
                f"already covered by a generation-side composite adapter "
                f"(first: {composites[0]}); unload those LoRAs first"
            )
        if len(wrapped) == _TARGETS_PER_BRANCH:
            mismatched_names = [
                path for path, _, _, layer in wrapped if layer.lora_name != path
            ]
            if mismatched_names:
                raise RuntimeError(
                    f"SenseNova {label} LoRA wrappers use the wrong namespace: "
                    f"{mismatched_names[:3]}"
                )
            for path, _, _, layer in wrapped:
                existing = lora_layers.get(path)
                if existing is not None and existing is not layer:
                    raise RuntimeError(
                        f"SenseNova LoRA registry conflicts with wrapper {path}"
                    )
                self.register_lora_layer(lora_layers, path, layer, component)
            return 0
        if len(unwrapped) != _TARGETS_PER_BRANCH:
            raise RuntimeError(
                f"SenseNova {label} LoRA target state is mixed or unsupported "
                f"(unwrapped={len(unwrapped)}, wrapped={len(wrapped)}, "
                f"total={_TARGETS_PER_BRANCH})"
            )

        count = 0
        for module_path, parent, attr, current in unwrapped:
            wrapper = self.build_branch(current, module_path)
            setattr(parent, attr, wrapper)
            self.register_lora_layer(lora_layers, module_path, wrapper, component)
            count += 1

        print(f"[SenseNovaLoRAAdapter] Injected {count} {label} LoRA layer(s)")
        return count

    def apply_lora_to_unet(self, lora_layers: Dict[str, nn.Module]) -> int:
        return self._inject_branch(lora_layers, "gen", LORA_COMPONENT_UNET)

    def apply_lora_to_text_encoders(self, lora_layers: Dict[str, nn.Module]) -> int:
        """Inject understanding-branch LoRA when ``train_text_encoder`` is set.

        Registered as ``text_encoder_1`` rather than ``unet`` so grad-norm
        reporting can tell the two halves apart, even though both live inside
        the same ``transformer`` module tree.
        """
        if not getattr(self.trainer, "train_text_encoder", False):
            print("[SenseNovaLoRAAdapter] Understanding branch is frozen - no text LoRA")
            return 0
        from core.training.ops.sensenova_ops import assert_understanding_training_supported

        assert_understanding_training_supported(self.trainer.transformer)
        return self._inject_branch(
            lora_layers, "und", LORA_COMPONENT_TEXT_ENCODER_1
        )

    def arch_param_groups(
        self, lora_layers: Dict[str, nn.Module]
    ) -> List[Dict[str, Any]]:
        groups = self.component_param_groups(lora_layers, {
            LORA_COMPONENT_UNET: lambda: resolve_component_lr(
                self.trainer, "unet_lr", label="SenseNova generation branch"),
            # Same fallback chain SDXL's LoRA adapter uses for TE1.
            LORA_COMPONENT_TEXT_ENCODER_1: lambda: resolve_component_lr(
                self.trainer,
                "text_encoder_1_lr",
                "text_encoder_lr",
                "unet_lr",
                label="SenseNova understanding branch",
            ),
        })
        self.trainer._sensenova_scope_parameter_ids = {
            "generation_decoder": {
                id(parameter) for group in groups
                if group.get("component") == LORA_COMPONENT_UNET
                for parameter in group["params"]
            },
            "understanding_decoder": {
                id(parameter) for group in groups
                if group.get("component") == LORA_COMPONENT_TEXT_ENCODER_1
                for parameter in group["params"]
            },
        }
        return groups

    CHECKPOINT_LOG_FORMAT = (
        "[{adapter}] Saved LoRA checkpoint ({layers} layers, {lora_targets}) -> {path}"
    )

    def checkpoint_metadata(
        self, lora_layers: Dict[str, nn.Module], step: int, epoch: int
    ) -> Dict[str, str]:
        import json

        components = self.lora_components
        gen_count = sum(
            1
            for name in lora_layers
            if components.get(name, LORA_COMPONENT_UNET) == LORA_COMPONENT_UNET
        )
        explicit = bool(_explicit_scopes(self.trainer))
        if gen_count == 0 and not explicit:
            # An understanding-only LoRA has no consumer: inference applies both
            # branches from one file, and a generation-free one would be a
            # format nothing in this repo can produce a sample from.
            raise RuntimeError(
                "SenseNova LoRA checkpoints must carry the generation branch; "
                "an understanding-only LoRA is not a supported artefact"
            )
        branch = (
            "und" if gen_count == 0 else
            "both" if gen_count != len(lora_layers) else "gen"
        )

        metadata = {
            "model_type": "sensenova",
            "modelspec.architecture": "sensenova",
            "tensor_kind": "neo_hf_lora",
            "lora_rank": str(self.lora_rank),
            "lora_alpha": str(self.lora_alpha),
            "lora_targets": LORA_TARGET_LABELS[branch],
            "step": str(step),
            "epoch": str(epoch),
        }
        scopes = _explicit_scopes(self.trainer)
        if scopes:
            metadata["sensenova_train_scopes"] = json.dumps(list(scopes))
            metadata["sensenova_prompt_template_versions"] = json.dumps(
                list((getattr(self.trainer, "config", None) or {}).get(
                    "_sensenova_prompt_template_versions", ()
                ))
            )
        from core.models.sensenova.residual_unet import model_topology_metadata
        metadata.update(model_topology_metadata(self.trainer.transformer))
        return metadata


class SenseNovaFullParameterAdapter(BaseFullParameterAdapter):
    """Train the selected MoT branch and generation path components.

    Everything comes from ``trainer.transformer``; ``trainer.text_encoder`` is
    never read, because ``load_components`` sets it to None and the generic
    full-FT collector gates every group it builds on that module (and on
    ``trainer.unet``, also None) being present -- falling through to it collects
    zero parameters while the loss falls normally.

    Scope is the loader's scope by construction: this adapter and
    ``load_components`` share ``resolve_full_finetune_branch`` and
    ``iter_sensenova_lora_targets``, so the dequantized set and the optimized set
    are one set rather than two that agree. ``train_unet`` is the generation
    half, ``train_text_encoder`` the understanding one.

    The default generation scope is gen-all: the 294 materialized decoder
    Linears, all generation-side decoder RMSNorms, and ``fm_modules``. The last
    two are collected outside ``_resolve_scope`` so its exact Linear count stays
    the guard against a silently unmaterialized INT8 module. Explicit task
    scopes retain separate ``generation_decoder``, ``generation_norms`` and
    ``generation_flow`` controls. Training the understanding half likewise
    includes all of its decoder RMSNorms, separate from shared embeddings and
    the LM head.
    """

    def _fm_parameters(self, branch: str) -> List[nn.Parameter]:
        """``transformer.fm_modules`` parameters when the option is on, else [].

        16 tensors / 63,117,504 parameters on the real checkpoint: the
        generation ViT's patch and dense embeddings, the timestep and
        noise-scale embedders and the two ``fm_head`` convolutions. All
        generation-side, so they join the generation group and are collected
        only when that half is trained.
        """
        trainer = self.trainer
        if not bool(getattr(trainer, "sensenova_train_fm_modules", False)):
            return []
        if not _explicit_scopes(trainer) and branch not in ("gen", "both"):
            if not getattr(self, "_fm_branch_warned", False):
                from core.training.training_events import emit_training_warning

                self._fm_branch_warned = True
                emit_training_warning(
                    "SenseNova sensenova_train_fm_modules is set, but this run "
                    f"trains the {branch!r} branch only. fm_modules (the "
                    "generation ViT embeddings, the timestep/noise-scale "
                    "embedders and fm_head) is generation-side, so it stays "
                    "frozen and the run proceeds with the decoder Linears alone.",
                    code="sensenova_train_fm_modules_branch_mismatch",
                    prefix=getattr(trainer, "log_prefix", "[SenseNova]"),
                )
            return []

        fm_modules = getattr(trainer.transformer, "fm_modules", None)
        if fm_modules is None:
            raise RuntimeError(
                "SenseNova sensenova_train_fm_modules is set but the transformer "
                "has no fm_modules container; this tree is not the NEOChatModel "
                "this route was built for."
            )
        parameters = _unique_parameters(
            parameter
            for name, module in fm_modules.items()
            if name != "fm_refiner"
            for parameter in module.parameters()
        )
        pair = getattr(trainer.transformer, "vae_latent_bridge", None)
        if pair is not None:
            parameters = _unique_parameters([*parameters, *pair.parameters()])
        decoder = getattr(getattr(trainer.transformer, 'language_model', None), 'model', None)
        parent = getattr(decoder, 'parent_token_io', None)
        if parent is not None:
            parameters = _unique_parameters([*parameters, *parent.parameters()])
        if not parameters:
            raise RuntimeError(
                "SenseNova sensenova_train_fm_modules collected no parameter from "
                "fm_modules. Enabling an option that trains nothing is refused "
                "rather than run as a silent no-op."
            )
        # Same failure mode the decoder guard covers, asked of the real tensors
        # rather than assumed from "these are not quantized": a non-float or
        # buffer-held weight takes no gradient and would train nothing.
        bad = [
            f"{name} ({parameter.dtype})"
            for name, parameter in fm_modules.named_parameters()
            if not name.startswith("fm_refiner.")
            if not parameter.dtype.is_floating_point
        ]
        if bad:
            raise RuntimeError(
                f"SenseNova fm_modules holds {len(bad)} non-floating-point "
                f"parameter(s) (first: {bad[0]}); they cannot take a gradient."
            )
        return parameters

    def _scope_parameters(
        self, branch: str, targets: List[Tuple[str, Any, str, nn.Module]],
    ) -> Dict[str, List[nn.Parameter]]:
        """Resolve explicit task scopes, or the default branch scope."""
        trainer = self.trainer
        transformer = trainer.transformer
        by_scope: Dict[str, List[nn.Parameter]] = {}
        mode = _refiner_mode(trainer)
        fm_modules = getattr(transformer, "fm_modules", {})
        refiner = (
            fm_modules["fm_refiner"]
            if "fm_refiner" in fm_modules else None
        )
        if mode == "refiner_only":
            if refiner is None:
                raise RuntimeError("refiner_only resolved without fm_refiner")
            return {"generation_refiner": _unique_parameters(refiner.parameters())}
        scopes = _explicit_scopes(trainer)
        if not scopes:
            for half, scope in (("gen", "generation_decoder"),
                                ("und", "understanding_decoder")):
                if branch in (half, "both"):
                    by_scope[scope] = _unique_parameters(
                        parameter
                        for _, _, _, module in iter_sensenova_lora_targets(
                            transformer, branch=half
                        )
                        for parameter in module.parameters()
                    )
            fm = self._fm_parameters(branch)
            if fm:
                by_scope["generation_decoder"] = _unique_parameters([
                    *by_scope.get("generation_decoder", ()), *fm,
                ])
            if branch in ("gen", "both") and bool(getattr(
                    trainer, "sensenova_train_generation_norms", True)):
                by_scope["generation_norms"] = _generation_norm_parameters(transformer)
            if branch in ("und", "both"):
                by_scope["understanding_norms"] = _understanding_norm_parameters(
                    transformer
                )
            if mode == "joint" and refiner is not None:
                by_scope["generation_refiner"] = _unique_parameters(
                    refiner.parameters()
                )
            parent = getattr(transformer.language_model.model, 'parent_token_io', None)
            if parent is not None and branch in ('gen', 'both'):
                by_scope['generation_decoder'] = _unique_parameters([
                    *by_scope.get('generation_decoder', ()), *parent.parameters()])
            return by_scope

        if "understanding_vision" in scopes:
            by_scope["understanding_vision"] = _unique_parameters(
                transformer.vision_model.parameters()
            )
        if "understanding_decoder" in scopes:
            by_scope["understanding_decoder"] = _unique_parameters(
                parameter
                for _, _, _, module in iter_sensenova_lora_targets(
                    transformer, branch="und"
                )
                for parameter in module.parameters()
            )
        if "understanding_norms" in scopes:
            by_scope["understanding_norms"] = _understanding_norm_parameters(
                transformer
            )
        if "shared" in scopes:
            by_scope["shared"] = _unique_parameters([
                *transformer.language_model.get_input_embeddings().parameters(),
                *transformer.language_model.get_output_embeddings().parameters(),
            ])
        if "generation_decoder" in scopes:
            by_scope["generation_decoder"] = _unique_parameters(
                parameter
                for _, _, _, module in iter_sensenova_lora_targets(
                    transformer, branch="gen"
                )
                for parameter in module.parameters()
            )
        if "generation_norms" in scopes:
            by_scope["generation_norms"] = _generation_norm_parameters(transformer)
        if "generation_flow" in scopes:
            by_scope["generation_flow"] = _unique_parameters(
                parameter
                for name, module in transformer.fm_modules.items()
                if name != "fm_refiner"
                for parameter in module.parameters()
            )
            pair = getattr(transformer, 'vae_latent_bridge', None)
            if pair is not None:
                by_scope['generation_flow'] = _unique_parameters([*by_scope['generation_flow'], *pair.parameters()])
        parent = getattr(transformer.language_model.model, 'parent_token_io', None)
        if parent is not None:
            scope = 'generation_decoder' if 'generation_decoder' in scopes else 'generation_flow'
            if scope not in scopes:
                raise ValueError('Parent-token training requires a generation decoder or flow scope')
            by_scope[scope] = _unique_parameters([*by_scope.get(scope, ()), *parent.parameters()])
        if mode == "joint" and refiner is not None:
            by_scope["generation_refiner"] = _unique_parameters(
                refiner.parameters()
            )
        empty = [scope for scope in scopes if not by_scope.get(scope)]
        if empty:
            raise RuntimeError(
                f"SenseNova explicit scope(s) collected no parameters: {empty}"
            )
        return by_scope

    def _resolve_scope(self) -> Tuple[str, List[Tuple[str, Any, str, nn.Module]]]:
        """(branch, targets) -- the same enumeration the loader materialized."""
        from core.models.sensenova.loader import SENSENOVA_BRANCH_LINEAR_COUNTS
        from core.training.ops.sensenova_ops import resolve_full_finetune_branch

        trainer = self.trainer
        transformer = getattr(trainer, "transformer", None)
        if transformer is None:
            raise RuntimeError(
                "SenseNova full fine-tuning requires a loaded transformer"
            )
        if _refiner_mode(trainer) == "refiner_only":
            return "none", []
        branch = resolve_full_finetune_branch(trainer)
        targets = (
            [] if branch == "none" else
            list(iter_sensenova_lora_targets(transformer, branch=branch))
        )
        expected = 0 if branch == "none" else SENSENOVA_BRANCH_LINEAR_COUNTS[branch]
        if len(targets) != expected:
            raise RuntimeError(
                f"SenseNova full fine-tuning expects {expected} decoder Linear(s) "
                f"on the {branch} branch, found {len(targets)}"
            )

        # A composite delegates .weight to its base, so it would pass the
        # materialization check below and then hand requires_grad_(True) and
        # module.parameters() the generation LoRA's branches as well.
        covered = [path for path, _, _, module in targets
                   if isinstance(module, CompositeAdapterLayer)]
        if covered:
            raise RuntimeError(
                f"SenseNova full fine-tuning cannot train {len(covered)} decoder "
                f"Linear(s) covered by a generation-side composite adapter "
                f"(first: {covered[0]}); unload those LoRAs first"
            )

        unmaterialized = [
            path
            for path, _, _, module in targets
            if not isinstance(getattr(module, "weight", None), nn.Parameter)
        ]
        if unmaterialized:
            # The int8 modules hold weight and scale as buffers, so this is the
            # silent-no-op case: requires_grad_(True) below would do nothing and
            # the optimizer would see an empty parameter list.
            raise RuntimeError(
                f"SenseNova full fine-tuning found {len(unmaterialized)} of "
                f"{len(targets)} {branch}-branch decoder Linear(s) still holding "
                f"their weight as a buffer rather than a Parameter (first: "
                f"{unmaterialized[0]}). Those are the quantized modules the load "
                f"path is supposed to have dequantized "
                f"(loader.materialize_int8_decoder_linears); requires_grad_(True) "
                f"is a no-op on them, so training would collect nothing while the "
                f"loss fell normally."
            )
        return branch, targets

    def prepare_models_for_training(self):
        from core.training.ops.sensenova_ops import (
            assert_full_finetune_contract,
            assert_full_finetune_dropout_free,
            assert_understanding_training_supported,
        )

        trainer = self.trainer
        # Config channel only; setup_optimizer re-checks with the real name.
        assert_full_finetune_contract(trainer)
        # Resolved now rather than at the first save: save_every defaults to 100
        # steps, so an unknown format would take the run down after it had
        # already trained. train_runner refuses it earlier still; this covers a
        # trainer built directly.
        save_format = self._resolve_save_format()
        if (getattr(trainer, "sensenova_portable_refiner_base", False)
                and save_format != "bf16"):
            raise ValueError(
                "SenseNova base_only/joint training from a self-contained "
                "refiner distribution requires "
                "sensenova_full_finetune_save_format='bf16': its frozen MoT "
                "half is intentionally kept floating point because the "
                "original int8 base is not required or assumed available"
            )
        if _refiner_mode(trainer) == "refiner_only" and save_format != "mixed":
            raise ValueError(
                "SenseNova refiner_only requires "
                "sensenova_full_finetune_save_format='mixed' so frozen base "
                "tensors are preserved rather than converted"
            )
        branch, targets = self._resolve_scope()
        # Every branch, not just the understanding ones: load_components stamps
        # train() on the whole decoder, and the prefix the loss is conditioned on
        # is built by the understanding half on every step regardless of what is
        # trained.
        assert_full_finetune_dropout_free(trainer.transformer)
        if branch in ("und", "both") or "understanding_norms" in _explicit_scopes(
            trainer
        ):
            assert_understanding_training_supported(trainer.transformer)

        trainer.transformer.requires_grad_(False)
        scope_parameters = self._scope_parameters(branch, targets)
        for parameters in scope_parameters.values():
            for parameter in parameters:
                parameter.requires_grad_(True)
        trainer.transformer.train()
        trainer._sensenova_scope_parameter_ids = {
            scope: {id(parameter) for parameter in parameters}
            for scope, parameters in scope_parameters.items()
        }
        final_understanding_norm = getattr(
            trainer.transformer.language_model.model, "norm", None
        )
        trainer._sensenova_understanding_final_norm_parameter_ids = {
            id(parameter)
            for parameter in (
                final_understanding_norm.parameters()
                if final_understanding_norm is not None else ()
            )
            if id(parameter) in trainer._sensenova_scope_parameter_ids.get(
                "understanding_norms", set()
            )
        }
        get_input_embeddings = getattr(
            trainer.transformer.language_model, "get_input_embeddings", None
        )
        input_ids = {
            id(parameter)
            for parameter in (
                get_input_embeddings().parameters()
                if callable(get_input_embeddings) else ()
            )
        }
        trainer._sensenova_shared_input_parameter_ids = input_ids

        trainable = sum(
            p.numel() for p in trainer.transformer.parameters() if p.requires_grad
        )
        scope_note = ", ".join(
            f"{scope}={sum(p.numel() for p in parameters):,}"
            for scope, parameters in scope_parameters.items()
        )
        print(
            f"[SenseNovaFullParameterAdapter] {branch} materialized branch; "
            f"scopes [{scope_note}], {trainable:,} trainable parameter element(s); "
            f"everything else in the transformer is frozen"
        )

    def arch_param_groups(self) -> List[Dict[str, Any]]:
        """Generation group then understanding group, the order
        ``BaseTrainer._build_component_lr_list`` reports for this architecture
        (a resume remaps learning rates by index).

        Second gate, not a duplicate: a caller that builds the optimizer without
        going through ``prepare_models_for_training`` would otherwise get
        whatever ``requires_grad`` happened to be set, including nothing.
        """
        branch, targets = self._resolve_scope()
        trainer = self.trainer
        unet_lr = resolve_component_lr(
            trainer, "unet_lr", label="SenseNova generation branch"
        )
        # The chain SenseNova's LoRA adapter and SDXL's TE1 group both use: the
        # understanding half is this architecture's prompt encoder.
        und_lr = resolve_component_lr(
            trainer,
            "text_encoder_1_lr",
            "text_encoder_lr",
            "unet_lr",
            label="SenseNova understanding branch",
        )
        image_lr = resolve_component_lr(
            trainer, "image_encoder_lr", "text_encoder_lr", "unet_lr",
            label="SenseNova understanding vision",
        )
        scope_parameters = self._scope_parameters(branch, targets)
        group_specs = (
            (
                ("understanding_vision", image_lr, "vision_encoder"),
                ("understanding_decoder", und_lr, "text_encoder_1"),
                ("shared", float(trainer.learning_rate), "shared"),
                ("generation_decoder", unet_lr, "unet"),
                ("generation_norms", unet_lr, "generation_norms"),
                ("generation_flow", unet_lr, "generation_flow"),
                ("understanding_norms", und_lr, "understanding_norms"),
                ("generation_refiner", unet_lr * float(getattr(
                    trainer, "sensenova_refiner_lr_factor", 1.0
                )), "generation_refiner"),
            ) if _explicit_scopes(trainer) else (
                ("generation_decoder", unet_lr, "unet"),
                ("understanding_decoder", und_lr, "text_encoder_1"),
                # Trailing preserves every legacy group's positional optimizer
                # state; this newly added group alone is fresh on resume.
                ("generation_norms", unet_lr, "generation_norms"),
                # Keep every previously shipped group at the same index. A
                # resume therefore restores them and rewarms only this group.
                ("understanding_norms", und_lr, "understanding_norms"),
                ("generation_refiner", unet_lr * float(getattr(
                    trainer, "sensenova_refiner_lr_factor", 1.0
                )), "generation_refiner"),
            )
        )
        groups: List[Dict[str, Any]] = []
        for scope, lr, component in group_specs:
            params = [p for p in scope_parameters.get(scope, ()) if p.requires_grad]
            if params:
                groups.append({"params": params, "lr": lr,
                               "name": scope, "component": component})
        if not groups:
            raise RuntimeError(
                f"SenseNova full fine-tuning collected no trainable parameter from "
                f"the selected scopes ({list(scope_parameters)}). "
                f"prepare_models_for_training must run first."
            )
        return groups

    def grad_norm_components(self) -> Dict[int, str]:
        """Both MoT halves live in ``transformer_original``; split them by half.

        Without this every trained parameter is reported as U-Net, because the
        full-FT grad-norm loop buckets by the module it walked -- so a ``und`` or
        ``both`` run showed one merged number and no separate understanding
        norm. The mapping is the one Phase 1 LoRA already registers
        (``SenseNovaLoRAAdapter`` puts the understanding half under
        ``LORA_COMPONENT_TEXT_ENCODER_1``), so the two methods report the same
        two components under the same two names, and
        ``_build_component_lr_list``'s ``MoT-Generation`` / ``MoT-Understanding``
        groups line up with them.

        Driven by the enumerator that built the optimizer groups, not by a name
        test on the parameter path (dd0b10c7).
        """
        branch, targets = self._resolve_scope()
        explicit = _explicit_scopes(self.trainer)
        if explicit:
            components = {}
            component_by_scope = {
                "understanding_vision": LORA_COMPONENT_VISION_ENCODER,
                "understanding_decoder": LORA_COMPONENT_TEXT_ENCODER_1,
                "understanding_norms": LORA_COMPONENT_TEXT_ENCODER_1,
                "shared": LORA_COMPONENT_TEXT_ENCODER_1,
                "generation_decoder": LORA_COMPONENT_UNET,
                "generation_norms": LORA_COMPONENT_UNET,
                "generation_flow": LORA_COMPONENT_UNET,
                "generation_refiner": LORA_COMPONENT_UNET,
            }
            for scope, parameters in self._scope_parameters(branch, targets).items():
                for parameter in parameters:
                    components[id(parameter)] = component_by_scope[scope]
            return components
        components: Dict[int, str] = {}
        for half, component in (
            ("gen", LORA_COMPONENT_UNET),
            ("und", LORA_COMPONENT_TEXT_ENCODER_1),
        ):
            if branch not in (half, "both"):
                continue
            for _, _, _, module in iter_sensenova_lora_targets(
                self.trainer.transformer, branch=half
            ):
                for parameter in module.parameters():
                    components[id(parameter)] = component
        # Generation-side, and stated rather than left to the module walk: on a
        # `both` run every override is explicit or the bucket is arbitrary.
        for parameter in self._fm_parameters(branch):
            components[id(parameter)] = LORA_COMPONENT_UNET
        refiner = getattr(self.trainer.transformer, "fm_modules", {})
        if "fm_refiner" in refiner:
            for parameter in refiner["fm_refiner"].parameters():
                if parameter.requires_grad:
                    components[id(parameter)] = LORA_COMPONENT_UNET
        if branch in ("und", "both"):
            for parameter in _understanding_norm_parameters(
                self.trainer.transformer
            ):
                components[id(parameter)] = LORA_COMPONENT_TEXT_ENCODER_1
        return components

    def _resolve_save_format(self) -> str:
        """The requested on-disk format, refused rather than defaulted if unknown."""
        from api.param_defaults import (
            SENSENOVA_FULL_FINETUNE_SAVE_FORMATS, TRAINING_DEFAULTS,
        )

        trainer = self.trainer
        settings = getattr(trainer, "config", None) or {}
        value = getattr(trainer, "sensenova_full_finetune_save_format", None)
        if value is None:
            value = settings.get(
                "sensenova_full_finetune_save_format",
                TRAINING_DEFAULTS["sensenova_full_finetune_save_format"],
            )
        value = str(value).strip().lower()
        if value not in SENSENOVA_FULL_FINETUNE_SAVE_FORMATS:
            raise ValueError(
                f"Unknown sensenova_full_finetune_save_format {value!r}. "
                f"Supported: {', '.join(SENSENOVA_FULL_FINETUNE_SAVE_FORMATS)} "
                f"(docs/guides/SENSENOVA_TRAINING_DESIGN.md 6.4). Refusing rather "
                f"than falling back to the default: a save is the only artefact "
                f"this run produces."
            )
        return value

    def write_checkpoint(self, step: int, epoch: int, output_path: Path):
        """Write the trained MoT half in the selected format (6.4).

        Every format is meaningful on every branch, with one degeneracy: with
        both halves trained there is no int8 half for ``mixed`` to keep, so it
        writes the ``bf16`` file. That is announced rather than relabelled --
        the effective format is in the checkpoint's metadata and in a warning on
        the run.

        Only ``int8`` produces a file this repo can train on again:
        ``_assert_supported_quantized_training_base`` requires all 588 decoder
        Linears to be one quantized flavour, which a mixed or bf16 file is not.
        """
        import os

        from core.models.sensenova.loader import (
            SENSENOVA_REFINER_DELTA_KIND,
            save_sensenova_full_finetune_checkpoint,
            save_sensenova_refiner_delta_checkpoint,
            sensenova_checkpoint_metadata,
        )
        from core.training.training_events import emit_training_warning

        trainer = self.trainer
        save_format = self._resolve_save_format()
        branch, targets = self._resolve_scope()
        refiner_only = _refiner_mode(trainer) == "refiner_only"
        save_branch = branch
        source_branch = ""
        source_format = ""
        if refiner_only:
            source_branch = str(getattr(
                trainer, "sensenova_source_trained_branch", ""
            ) or "").strip()
            source_format = str(getattr(
                trainer, "sensenova_source_save_format", ""
            ) or "").strip()
            if source_format == "bf16":
                save_branch = "both"
            elif source_format == "mixed" and source_branch in {"gen", "und"}:
                save_branch = source_branch
            else:
                save_branch = "none"
        model_path = getattr(trainer, "model_path", None)
        source_dir = os.path.dirname(str(model_path)) if model_path else None
        configured_base = str(
            getattr(trainer, "configured_model_path", "") or ""
        ).strip()

        extra_metadata = {"step": str(step), "epoch": str(epoch)}
        if refiner_only:
            # ``branch`` passed to the writer describes the tensor layout it must
            # preserve. The compatibility stamp describes which base branch a
            # later base_only/joint continuation may resume; conflating the two
            # made a refiner-only save claim that both MoT halves were trained.
            lineage_branch = source_branch
            if configured_base:
                try:
                    from core.models.sensenova.loader import (
                        sensenova_checkpoint_metadata,
                    )

                    base_metadata = sensenova_checkpoint_metadata(configured_base)
                    base_branch = str(
                        base_metadata.get("sensenova_trained_branch") or ""
                    ).strip()
                    if base_branch in {"gen", "und", "both"}:
                        lineage_branch = base_branch
                except (OSError, ValueError, KeyError):
                    pass
            extra_metadata.update({
                "sensenova_trained_branch": (
                    lineage_branch if lineage_branch in {"gen", "und", "both"}
                    else "none"
                ),
                "sensenova_save_layout_branch": save_branch,
                "sensenova_refiner_training_mode": "refiner_only",
                "sensenova_base_save_format": source_format,
            })
        scopes = _explicit_scopes(trainer)
        if scopes:
            import json

            extra_metadata["sensenova_train_scopes"] = json.dumps(list(scopes))
            extra_metadata["sensenova_prompt_template_versions"] = json.dumps(
                list((getattr(trainer, "config", None) or {}).get(
                    "_sensenova_prompt_template_versions", ()
                ))
            )

        save_kind = str(getattr(trainer, "_checkpoint_save_kind", "manual"))
        if refiner_only and save_kind == "periodic":
            base_path = configured_base or str(model_path or "").strip()
            if not base_path:
                raise RuntimeError(
                    "SenseNova periodic refiner delta has no complete base checkpoint"
                )
            written = save_sensenova_refiner_delta_checkpoint(
                trainer.transformer,
                str(output_path),
                base_model_path=base_path,
                config=getattr(trainer, "sensenova_model_config", None),
                raw_config=getattr(trainer, "sensenova_config_dict", None),
                source_dir=source_dir,
                extra_metadata=extra_metadata,
            )
            print(
                f"[SenseNovaFullParameterAdapter] step {step}: saved periodic "
                f"refiner delta -> {written}"
            )
            return written

        if save_format == "mixed" and save_branch == "both":
            message = (
                "SenseNova refiner_only is preserving a source checkpoint whose "
                "two MoT halves are already floating point, so 'mixed' has no "
                "int8 half to retain and is written as 'bf16'. The decoder "
                "weights remain frozen; only the latent refiner was trained."
                if refiner_only else
                "SenseNova full fine-tuning is training both MoT halves, so the "
                "'mixed' checkpoint format has no int8 half left to keep and the "
                "'bf16' file is written instead (both halves floating point). "
                "The checkpoint's metadata records the effective format."
            )
            emit_training_warning(
                message,
                code="sensenova_save_format_degenerate",
                prefix=getattr(trainer, "log_prefix", "[SenseNova]"),
            )
        # A run in another VAE's latent space declares it, and bundles the VAE
        # unless it named a resolvable locator (design §8.7). The pixel run's
        # metadata and file are unchanged: swap_metadata returns nothing.
        from core.training.vae_swap import swap_metadata

        swapped, swap_bundled, swap_md = swap_metadata(trainer)
        extra_metadata.update(swap_md)
        vae_to_bundle = (getattr(trainer, "vae", None)
                         if (swapped is not None and swap_bundled) else None)
        if swapped is not None and not swap_bundled:
            print(f"[SenseNovaFullParameterAdapter] Swapped VAE ({swapped.provenance}) "
                  f"not bundled; resolved on load via {swapped.locator}")
        # Self-describing: a later bf16 resume can name its base without this
        # run's config. Identity is a cheap size check; the resume path is
        # what actually proves the content matches.
        if configured_base:
            extra_metadata["sensenova_base_model_path"] = configured_base
            try:
                from core.models.sensenova.loader import sensenova_base_model_identity

                extra_metadata["sensenova_base_model_identity"] = (
                    sensenova_base_model_identity(configured_base)
                )
            except OSError:
                pass  # Base unreadable right now; the path alone is still useful.

        written, census = save_sensenova_full_finetune_checkpoint(
            trainer.transformer,
            str(output_path),
            branch=save_branch,
            save_format=save_format,
            config=getattr(trainer, "sensenova_model_config", None),
            raw_config=getattr(trainer, "sensenova_config_dict", None),
            source_dir=source_dir,
            extra_metadata=extra_metadata,
            vae=vae_to_bundle,
        )
        delta_path = str(output_path)
        if not delta_path.endswith(".safetensors"):
            delta_path += ".safetensors"
        if os.path.isfile(delta_path) and os.path.abspath(delta_path) != os.path.abspath(written):
            try:
                if sensenova_checkpoint_metadata(delta_path).get(
                    "sensenova_checkpoint_kind"
                ) == SENSENOVA_REFINER_DELTA_KIND:
                    os.unlink(delta_path)
            except (OSError, ValueError, KeyError):
                pass
        action = "preserved" if refiner_only else f"saved {len(targets)}"
        print(
            f"[SenseNovaFullParameterAdapter] step {step}: {action} "
            f"{save_branch} decoder layout as '{census['effective_format']}' -> {written}"
        )
        # The resolved path, not the argument: the save appends the suffix and,
        # past one shard, returns the index file. BaseFullParameterAdapter pairs
        # the REPA projector sidecar with what was actually written.
        return written
