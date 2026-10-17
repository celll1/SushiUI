"""Qwen image-tail residual rewiring; native block execution remains authoritative."""
import torch

from core.rewiring.training import NO_RESUME_SPEC as _NO_RESUME_SPEC

from core.rewiring.runtime import run_rewired_stream
from core.rewiring.spec import validate_spec


def run_rewired_qwen(model, hidden, modulation, rotary, mask, target_mask,
                     segments, key_valid, image_shape, spec, *, spatial_positions=None):
    from .vendor.transformer import build_qwenimage21_block_causal_mask

    spec = validate_spec(spec)
    if not model.config.causal_condition:
        raise ValueError("Qwen rewiring currently requires native causal modulation")
    frame, height, width = image_shape
    if frame != 1:
        raise ValueError("Qwen rewiring requires one 2D target grid")
    prefix = hidden.shape[1] - height * width
    if (prefix < 0 or target_mask is None or target_mask.ndim != 1
            or target_mask.shape[0] != hidden.shape[1]
            or not target_mask[prefix:].all() or target_mask[:prefix].any()):
        raise ValueError("Qwen rewiring requires a contiguous target-token tail")
    if spec["architecture"] != "qwen_image_21" or spec["streams"] != [
            {"name": "main", "block_count": len(model.transformer_blocks)}]:
        raise ValueError("Qwen rewiring architecture or block layout mismatch")

    def coarse_context(context, value, h, w, text_count):
        old_rotary, old_mask, old_target, old_valid = context
        image_mask = torch.zeros(value.shape[1], dtype=torch.bool, device=value.device)
        image_mask[text_count:] = True
        positions = None
        if spatial_positions is not None:
            fh, fw = height // h, width // w
            positions = spatial_positions.reshape(height, width, 2)[::fh, ::fw].clone()
            positions[..., 0] = torch.div(positions[..., 0], fh, rounding_mode="floor")
            positions[..., 1] = torch.div(positions[..., 1], fw, rounding_mode="floor")
            positions = positions.reshape(h * w, 2)
        new_rotary = model.pos_embed([(1, h, w)], image_mask, value.device,
                                    target_spatial_position_ids=positions)
        new_valid = None if old_valid is None else torch.cat((
            old_valid[:, :text_count], old_valid.new_ones(value.shape[0], h*w)), dim=1)
        new_mask = None
        if old_mask is not None:
            image_ids = torch.full_like(image_mask, -1, dtype=torch.long)
            for group, (start, end, is_text) in enumerate(segments or []):
                if not is_text:
                    image_ids[start:end] = group
            image_ids[text_count:] = len(segments or [])
            new_mask = build_qwenimage21_block_causal_mask(
                image_ids, new_valid, value.shape[0], value.device)
        return new_rotary, new_mask, image_mask, new_valid

    parent_masks = {}

    def execute(index, value, context):
        block = model.transformer_blocks[index]
        current_rotary, current_mask, current_target, current_valid = context
        current_segments = segments
        current_prefix = int((~current_target).sum())
        copies = current_prefix//prefix if prefix else 1
        if spec.get('parent_grid') and copies > 1 and segments is not None:
            current_segments = []
            for start, end, is_text in segments:
                if is_text:
                    current_segments.extend((position*copies, (position+1)*copies, False) for position in range(start, end))
                else:
                    current_segments.append((start*copies, end*copies, False))
        if spec.get('parent_grid') and current_mask is not None:
            key = (value.shape[1], current_prefix)
            if key not in parent_masks:
                image_ids = torch.full((value.shape[1],), len(current_segments or []), device=value.device, dtype=torch.long)
                for group, (start, end, is_text) in enumerate(current_segments or []):
                    image_ids[start:end] = -1 if is_text else group
                parent_masks[key] = build_qwenimage21_block_causal_mask(image_ids, current_valid,
                    value.shape[0], value.device)
            current_mask = parent_masks[key]
        checkpoint_blocks = int(getattr(model, "_training_gradient_checkpointing_blocks",
                                        len(model.transformer_blocks)))
        if torch.is_grad_enabled() and model.gradient_checkpointing and index < checkpoint_blocks:
            return model._gradient_checkpointing_func(
                block, value, modulation, current_rotary, current_mask,
                current_target, None, None, None, current_segments, current_valid)
        return block(hidden_states=value, modulation=modulation, rotary_emb=current_rotary,
                     attention_mask=current_mask, target_token_mask=current_target,
                     segments=current_segments, key_valid=current_valid)

    if spec["method"] == "hybrid_unet_ssdit":
        modules = getattr(model, "rewiring_modules", None)
        if modules is None or modules.declaration != spec:
            raise ValueError("Qwen hybrid modules do not match the installed declaration")
        return modules.forward_stream(hidden, "main", height, width, prefix,
            (rotary, mask, target_mask, key_valid), execute, coarse_context,
            checkpoint_modules=model.gradient_checkpointing and getattr(model, "_training_gradient_checkpointing_blocks", len(model.transformer_blocks)) > 0,
            owner=model,
            preservation=getattr(model, 'rewiring_preservation', None))
    return run_rewired_stream(hidden, spec, "main", height, width, prefix,
                             (rotary, mask, target_mask, key_valid), execute, coarse_context,
                             owner=model,
                             preservation=getattr(model, 'rewiring_preservation', None))


def native_config(config):
    from .artifact import DEFAULT_TRANSFORMER_CONFIG
    return {key: config.get(key, value) for key, value in DEFAULT_TRANSFORMER_CONFIG.items()}


def validate_topology_identity(spec, config):
    from core.rewiring.spec import validate_model_identity
    resolved = native_config(config)
    if resolved["causal_condition"] is not True:
        raise ValueError("Qwen rewiring currently requires native causal modulation")
    spec = validate_model_identity(spec, "qwen_image_21",
        [{"name": "main", "block_count": resolved["num_layers"]}], resolved)
    width = resolved["num_attention_heads"] * resolved["attention_head_dim"]
    if spec["method"] == "hybrid_unet_ssdit" and spec["stream_widths"] != {"main": width}:
        raise ValueError("Hybrid Qwen stream width differs from native blocks")
    return spec


def restore_topology(model, spec):
    from core.rewiring.preservation import install
    install(model, spec)
    if spec is not None:
        spec = validate_topology_identity(spec, dict(model.config))
        if spec["method"] == "hybrid_unet_ssdit":
            from core.rewiring.hybrid_modules import HybridModules
            existing = getattr(model, "rewiring_modules", None)
            if existing is None:
                reference = next(model.parameters())
                with torch.device(reference.device):
                    model.add_module("rewiring_modules", HybridModules(spec).to(dtype=reference.dtype))
            elif existing.declaration["module_layout_sha256"] != spec["module_layout_sha256"]:
                raise ValueError("Changing hybrid modules requires an explicit fresh model")
            else:
                existing.declaration = spec
        elif hasattr(model, "rewiring_modules"):
            del model.rewiring_modules
            model.__dict__.pop("_hybrid_initialization", None)
        model._residual_unet_spec = spec
    else:
        model.__dict__.pop("_residual_unet_spec", None)
        if hasattr(model, "rewiring_modules"):
            del model.rewiring_modules
        model.__dict__.pop("_hybrid_initialization", None)


def model_topology_metadata(model):
    from core.rewiring.spec import checkpoint_metadata
    from core.rewiring.provenance import model_metadata
    spec = getattr(model, "_residual_unet_spec", None)
    metadata = {} if spec is None else checkpoint_metadata(
        validate_topology_identity(spec, dict(model.config)))
    return dict(metadata, **model_metadata(model))




def configure_training_topology(model, config, *, resuming=False, pending_adapter_resume=False,
                                resume_spec=_NO_RESUME_SPEC, install=True):
    from core.rewiring.training import resolve_training_topology
    return resolve_training_topology(
        model, config, "qwen_image_21", validate_topology_identity, restore_topology,
        default_topology, resuming=resuming, pending_adapter_resume=pending_adapter_resume,
        resume_spec=resume_spec, install=install)


def default_topology(config):
    from copy import deepcopy
    from api.param_defaults import DIT_REWIRING_PRESETS
    from core.rewiring.spec import OPERATORS, build_preset_spec as build_spec
    preset = deepcopy(DIT_REWIRING_PRESETS["qwen_image_21"])
    if native_config(config)["num_layers"] != preset["block_count"]:
        return None
    spec = build_spec("qwen_image_21", [{"name":"main","block_count":preset["block_count"]}],
                      [dict(region, **OPERATORS) for region in preset["regions"]], native_config(config))
    return validate_topology_identity(spec, config)
