"""Lifecycle and resume guards for architecture-owned local-refiner ports."""
import math
from pathlib import Path

import torch

from api.param_defaults import TRAINING_DEFAULTS as DEFAULTS


def preflight_config(config, model_path, *, method):
    from core.model_loader import ModelLoader
    from core.models.common.single_file_format import read_metadata
    from core.models.components.local_refiner import read_manifest
    path = Path(model_path)
    metadata = (read_metadata(str(path)) if path.suffix == ".safetensors" or str(path).endswith(".safetensors.index.json")
                or Path(str(path)+".index.json").is_file() else {})
    if path.is_dir() and ModelLoader.detect_model_type(model_path) == "moss_image":
        from core.models.moss_image.model import _package_files
        metadata = read_metadata(str(_package_files(path)[2]))
    manifest = read_manifest(metadata)
    request = config.get("latent_refiner", DEFAULTS["latent_refiner"])
    profile = config.get("latent_refiner_profile", DEFAULTS["latent_refiner_profile"])
    mode = config.get("latent_refiner_training_mode", DEFAULTS["latent_refiner_training_mode"])
    factor = config.get("latent_refiner_lr_factor", DEFAULTS["latent_refiner_lr_factor"])
    width = config.get("latent_refiner_width", DEFAULTS["latent_refiner_width"])
    policy = config.get("latent_refiner_resize_policy", DEFAULTS["latent_refiner_resize_policy"])
    if (request not in ("off", "inherit", "attach", "detach") or mode not in ("joint", "refiner_only", "base_only")
            or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor <= 0
            or type(width) is not int or width < 0 or policy not in ("preserve", "truncate")):
        raise ValueError("Invalid local refiner request/mode/LR factor")
    if request in ("off", "detach"):
        if manifest is not None and method != 'full_finetune':
            raise ValueError('Removing an equipped local refiner requires full_finetune export')
        return
    active = request == "attach" or manifest is not None
    if not active:
        if (profile or width or mode != DEFAULTS["latent_refiner_training_mode"]) and not config.get("resume_from_checkpoint"):
            raise ValueError("Local refiner options require an attached branch")
        return
    if ModelLoader.detect_model_type(model_path) == "moss_image":
        from core.models.moss_image.local_refiner import preflight_training_config
        return preflight_training_config(config, model_path, method=method, metadata=metadata, manifest=manifest)
    if ModelLoader.detect_model_type(model_path) != "anima" or method != "full_finetune":
        raise ValueError("The local refiner prediction port supports Anima or native MOSS full_finetune only")
    from core.models.anima.local_refiner import validate_options, resolve_profile
    from core.models.components.local_refiner import RefinerSpec
    validate_options(dict(config, training_method=method))
    from core.models.anima.residual_unet import preflight_artifact
    from core.models.anima.local_refiner import make_spec, supports_outer_grid
    topology, native, alignment = preflight_artifact(str(path), include_alignment=True)
    if not supports_outer_grid(topology):
        raise ValueError("Local refiner requires native execution")
    saved_spec = RefinerSpec.from_dict(manifest["entries"][0]["spec"]) if manifest else None
    selected_profile, selected_width = resolve_profile(profile, width, saved=saved_spec)
    if alignment is not None:
        make_spec(native, alignment, selected_profile, width=selected_width)
    if saved_spec is not None and selected_width < saved_spec.width and policy != "truncate":
        raise ValueError("Local refiner width reduction requires resize policy 'truncate'")
    if manifest is None and mode == "base_only":
        raise ValueError("A new zero local refiner must be trained")
    config["_local_refiner_source_mode"] = metadata.get("sushi.latent_refiner.training_mode")
    if not config.get("_local_refiner_mode_explicit", "latent_refiner_training_mode" in config):
        config["latent_refiner_training_mode"] = config["_local_refiner_source_mode"] or mode


def active_model(trainer):
    model = getattr(trainer, "transformer", None)
    model = getattr(model, "module", model)
    return model if getattr(model, "latent_detail_refiner", None) is not None else None


PARKED_KEY = "_sushi_local_refiner_parked"


def detach(trainer, model):
    """Remove the optional prediction branch before parameter groups are built."""
    from core.models.components.local_refiner import MODULE_NAME
    if getattr(model, MODULE_NAME, None) is None:
        return
    trainer.local_refiner_detached = dict(manifest=model.local_refiner_manifest)
    source = Path(getattr(trainer, "model_path", ""))
    state_file = source.with_name(source.name.split(".safetensors", 1)[0]+"_state.json") if source.name else None
    if state_file is not None and state_file.is_file():
        import json
        guard_resume_state(trainer, json.loads(state_file.read_text(encoding="utf-8")))
    delattr(model, MODULE_NAME)
    for name in ("local_refiner_manifest", "local_refiner_saved_mode", "local_refiner_training_mode"):
        model.__dict__.pop(name, None)
    trainer.__dict__.pop("_local_refiner_parked", None)


def _branch_name(name):
    return "latent_detail_refiner" in name.split(".")


def _without_branch(states):
    result = []
    for state in states:
        names = state.get("_sushi_param_names")
        groups = state.get("param_groups", [])
        if names is None or len(names) != len(groups):
            raise ValueError("Local refiner removal requires named optimizer state")
        filtered, filtered_names, kept = [], [], set()
        for group, group_names in zip(groups, names):
            if len(group_names) != len(group["params"]):
                raise ValueError("Malformed named optimizer state")
            pairs = [(name, key) for name, key in zip(group_names, group["params"]) if not _branch_name(name)]
            if pairs:
                filtered.append(dict(group, params=[key for _, key in pairs]))
                filtered_names.append([name for name, _ in pairs])
                kept.update(key for _, key in pairs)
        if filtered:
            result.append(dict(state, param_groups=filtered, _sushi_param_names=filtered_names,
                state={key: value for key, value in state.get("state", {}).items() if key in kept}))
    return result


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu")
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    return value


def _resize_names(trainer, names):
    migration = getattr(trainer, "local_refiner_resize", None)
    if migration is None:
        return {}
    return {names[id(parameter)]: migration["source_shapes"][name]
            for name, parameter in active_model(trainer).latent_detail_refiner.named_parameters()}


def prepare_optimizer_states(trainer, optimizers, states, parked=None):
    """Separate inactive moments before any optimizer-state GPU relocation."""
    if parked is not None and (not isinstance(parked, dict) or parked.get('version') != 1
                              or not isinstance(parked.get('entries'), dict)):
        raise ValueError('Unsupported parked local-refiner optimizer state')
    detached = bool(getattr(trainer, "local_refiner_detached", None))
    if detached:
        states = _without_branch(states)
        if parked is not None:
            parked = dict(parked, entries={name:record for name,record in parked.get('entries', {}).items()
                                          if not _branch_name(name)})
    if active_model(trainer) is None and not detached:
        if parked and any(_branch_name(name) for name in parked.get('entries', {})):
            raise ValueError("Parked local-refiner optimizer state requires its model component")
        if not parked:
            return states
    names = trainer._build_ema_param_name_map()
    resize_names = _resize_names(trainer, names)
    all_parameters = {}
    for module in vars(trainer).values():
        if isinstance(module, torch.nn.Module):
            for parameter in module.parameters():
                if id(parameter) in names:
                    all_parameters[names[id(parameter)]] = parameter
    from core.rewiring.transition import model_receipt,branch_name
    transition=model_receipt(trainer)
    source_shapes=(transition or {}).get("source_structural_shapes",{})
    active = {names[id(p)] for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]}
    records = dict((parked or {}).get("entries", {}))
    for saved in states:
        saved_names = saved.get("_sushi_param_names")
        groups = saved.get("param_groups", [])
        if saved_names is None or len(saved_names) != len(groups):
            raise ValueError("Local refiner continuation requires named optimizer state")
        for group_names, group in zip(saved_names, groups):
            if len(group_names) != len(group["params"]):
                raise ValueError("Malformed named optimizer state")
            for name, parameter_id in zip(group_names, group["params"]):
                if name in records:
                    raise ValueError("Duplicate active/parked optimizer parameter")
                parameter = all_parameters.get(name)
                if parameter is None:
                    raise ValueError(f"Saved local-refiner optimizer parameter disappeared: {name}")
                source_shape=resize_names.get(name,parameter.shape)
                if name not in active and branch_name(name):
                    source_shape=source_shapes.get(name.removeprefix('transformer.'),source_shape)
                records[name] = dict(shape=list(source_shape), optimizer_class=saved.get("_sushi_opt_class"),
                    group={k: v for k, v in group.items() if k != "params"},
                    state=saved.get("state", {}).get(parameter_id))
    optimizer_classes = {type(optimizer).__name__ for optimizer in optimizers}
    unowned = {name for name, record in records.items()
               if record.get("state") is None and set(record.get("group", {})) <= {"component"}}
    for name, record in list(records.items()):
        if record.get("optimizer_class") not in optimizer_classes:
            raise ValueError("Local refiner continuation cannot change optimizer algorithm")
        parameter = all_parameters.get(name)
        fresh=bool(transition) and any(name==key or name.endswith('.'+key) for key in transition.get('fresh_parameters',()))
        rebuilt=(fresh and name in active and record.get('state') is None and parameter is not None
            and record.get('shape')==list(parameter.shape))
        if source_shapes and branch_name(name) and not rebuilt:
            original=source_shapes.get(name.removeprefix('transformer.'))
            if original is None or record.get('shape')!=original:
                raise ValueError(f'Parked MOSS structural source shape differs: {name}')
            state=record.get('state')
            if state is not None and not trainer._optimizer_state_entry_fits_param(state,torch.empty(original,device='meta')):
                raise ValueError(f'Parked MOSS structural source moments differ: {name}')
            if parameter is None or list(parameter.shape)!=original or fresh:
                records.pop(name)
                transition.setdefault('retired_parked_structural_owners',[]).append(name)
                continue
        shape = resize_names.get(name, parameter.shape if parameter is not None else ())
        if parameter is None or list(shape) != record.get("shape"):
            raise ValueError(f"Parked optimizer parameter shape changed: {name}")
        state = record.get("state")
        reference = torch.empty(shape, device="meta") if name in resize_names else parameter
        if state is not None and not trainer._optimizer_state_entry_fits_param(state, reference):
            raise ValueError(f"Saved optimizer moments do not fit parameter: {name}")
    for name in resize_names:
        if name not in records:
            migration = trainer.local_refiner_resize
            if migration.get("source_mode") != "base_only" or len(optimizer_classes) != 1:
                raise ValueError(f"Resized optimizer parameter is missing its source record: {name}")
            records[name] = dict(optimizer_class=next(iter(optimizer_classes)), group={}, state=None)
            unowned.add(name)
        records[name] = dict(records[name], shape=list(all_parameters[name].shape), state=None)
    pending_parked = dict(version=1,
        entries={name: _cpu(record) for name, record in records.items() if name not in active})
    restored = []
    for optimizer in optimizers:
        state = optimizer.state_dict()
        source = next((item for item in states if item.get("_sushi_opt_class") == type(optimizer).__name__), {})
        state.update({key: value for key, value in source.items()
                      if key not in {"state", "param_groups", "_sushi_param_names"}})
        state["state"] = {}
        state["_sushi_opt_class"] = type(optimizer).__name__
        state["_sushi_param_names"] = []
        for live_group, group in zip(optimizer.param_groups, state["param_groups"]):
            group_names = [names[id(p)] for p in live_group["params"]]
            state["_sushi_param_names"].append(group_names)
            for name, parameter_id in zip(group_names, group["params"]):
                record = records.get(name)
                if record is None:
                    from core.rewiring.transition import model_receipt, branch_name
                    if model_receipt(trainer) is not None and branch_name(name):
                        continue
                    if "latent_detail_refiner." not in name or not getattr(trainer, "local_refiner_newly_attached", False):
                        raise ValueError(f"Existing optimizer parameter is missing its named record: {name}")
                    continue
                if record["optimizer_class"] != type(optimizer).__name__:
                    raise ValueError("Local refiner mode transitions cannot change optimizer algorithm")
                group_keys = ("component", "betas", "eps", "weight_decay")
                if type(optimizer).__name__ == "Adafactor" and name not in unowned:
                    factored_keys = ("beta1", "clip_threshold", "decay_rate", "scale_parameter",
                                     "relative_step", "warmup_init", "beta2_decay", "d")
                    if any((key in record["group"]) != (key in live_group) for key in factored_keys):
                        raise ValueError("Local refiner continuation changed optimizer group setting keys")
                    group_keys += factored_keys
                for key in group_keys:
                    if key in record["group"] and key in live_group and record["group"][key] != live_group[key]:
                        raise ValueError(f"Local refiner continuation changed optimizer group setting: {key}")
                if record["state"] is not None:
                    state["state"][parameter_id] = record["state"]
        restored.append(state)
    trainer._local_refiner_parked = pending_parked
    return restored


def training_state(trainer):
    model = active_model(trainer)
    if model is None:
        return None
    return dict(version=1, mode=model.local_refiner_training_mode,
                manifest=model.local_refiner_manifest, parent=str(getattr(trainer, "model_path", "")))


def guard_resume_state(trainer, state):
    detached = getattr(trainer, "local_refiner_detached", None)
    if detached:
        old = state.get("local_refiner_state")
        if old and old.get("manifest") != detached["manifest"]:
            raise ValueError("Detached local refiner differs from the saved training state")
        gas = max(1, state.get("gradient_accumulation_steps", 1))
        if state.get("occurrence_gradients") or state.get("global_step", 0) % gas:
            raise ValueError("Local refiner removal requires an optimizer boundary without pending gradients")
        return
    model = active_model(trainer)
    if model is None:
        if state.get("local_refiner_state"):
            raise ValueError("Training state requires a local refiner")
        return
    old = state.get("local_refiner_state")
    migration = getattr(trainer, "local_refiner_resize", None)
    from core.rewiring.transition import model_receipt
    transition=(model_receipt(trainer) or {}).get("moss_refiner")
    if transition and model.local_refiner_manifest!=transition["target_manifest"]:
        raise ValueError("MOSS retained refiner target changed before restoration")
    expected_manifest = transition["source_manifest"] if transition else migration["source_manifest"] if migration else model.local_refiner_manifest
    if transition and old is None:
        raise ValueError("Retained MOSS refiner transition requires its saved training state")
    if old is not None and old.get("manifest") != expected_manifest:
        raise ValueError("Local refiner structure changed on resume")
    if migration and old is None:
        raise ValueError("Local refiner width change requires its saved training state")
    changing = (getattr(trainer, "local_refiner_newly_attached", False) or migration is not None
                or transition is not None or old is None or old.get("mode") != model.local_refiner_training_mode)
    if changing:
        gas = state.get("gradient_accumulation_steps", 1)
        if state.get("occurrence_gradients") or state.get("global_step", 0) % max(1, gas):
            raise ValueError("Local refiner attach/width/mode change requires an optimizer boundary without pending gradients")
    elif old.get("manifest") != model.local_refiner_manifest:
        raise ValueError("Local refiner structure changed on resume")


def restore_ema(trainer, shadow):
    if getattr(trainer, "local_refiner_detached", None):
        for name in list(shadow):
            if _branch_name(name):
                del shadow[name]
        return
    if active_model(trainer) is None:
        return
    live_names = trainer._build_ema_param_name_map()
    migration = getattr(trainer, "local_refiner_resize", None)
    resize_names = _resize_names(trainer, live_names)
    module = active_model(trainer).latent_detail_refiner
    already_resized = migration and all(name in shadow and tuple(shadow[name].shape) == tuple(parameter.shape)
        for name, parameter in ((live_names[id(p)], p) for p in module.parameters()))
    if migration and not already_resized and any(name in shadow for name in resize_names):
        from core.models.components.local_refiner import create_refiner
        from core.models.components.local_refiner_resize import resize_refiner
        source = create_refiner(migration["source_spec"], seed=0)
        source_state = {}
        for name, parameter in module.named_parameters():
            full_name = live_names[id(parameter)]
            if full_name not in shadow:
                raise ValueError("Local refiner resize requires a complete EMA branch")
            source_state[name] = shadow[full_name]
        source.load_state_dict(source_state, strict=True)
        resized = resize_refiner(source, module.spec.width, seed=migration["seed"],
                                 profile=module.spec.profile, allow_shrink=True)
        resized_state = resized.state_dict()
        for name, parameter in module.named_parameters():
            shadow[live_names[id(parameter)]] = resized_state[name].detach().cpu()
    parameters = {live_names[id(p)]: p for module in vars(trainer).values() if isinstance(module, torch.nn.Module)
                  for p in module.parameters() if id(p) in live_names}
    for name, value in shadow.items():
        if name not in parameters or tuple(value.shape) != tuple(parameters[name].shape):
            raise ValueError("Local refiner EMA parameter shape/name mismatch")
        if name not in trainer.ema_shadow:
            trainer.ema_shadow[name] = value.to(device="cpu", dtype=torch.float32)
            trainer._ema_param_order.append((name, parameters[name]))


def seed_inactive_state(trainer, optimizers):
    """Retain declared inactive ownership even before its first optimizer update."""
    model = active_model(trainer)
    recipe = getattr(trainer, 'local_refiner_parameter_recipe', ())
    if model is None or not recipe or not optimizers:
        return
    classes = {type(optimizer).__name__ for optimizer in optimizers}
    if len(classes) != 1:
        raise ValueError('Local refiner inactive ownership requires one optimizer algorithm')
    names = trainer._build_ema_param_name_map()
    active = {id(p) for optimizer in optimizers for group in optimizer.param_groups for p in group['params']}
    records = dict(getattr(trainer, '_local_refiner_parked', {}).get('entries', {}))
    for group in recipe:
        for path in group['names']:
            parameter = model.get_parameter(path)
            if id(parameter) in active:
                continue
            name = names[id(parameter)]
            records.setdefault(name, dict(shape=list(parameter.shape), optimizer_class=next(iter(classes)),
                group=dict(component=group['component']), state=None))
            if getattr(trainer, 'use_ema', False) and name not in trainer.ema_shadow:
                device = parameter.device if trainer.ema_device == 'cuda' else torch.device('cpu')
                trainer.ema_shadow[name] = parameter.detach().to(device=device, dtype=torch.float32, copy=True)
                trainer._ema_param_order.append((name, parameter))
    trainer._local_refiner_parked = dict(version=1, entries=records)
