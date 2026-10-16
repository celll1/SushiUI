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
    manifest = read_manifest(metadata)
    request = config.get("latent_refiner", DEFAULTS["latent_refiner"])
    profile = config.get("latent_refiner_profile", DEFAULTS["latent_refiner_profile"])
    mode = config.get("latent_refiner_training_mode", DEFAULTS["latent_refiner_training_mode"])
    factor = config.get("latent_refiner_lr_factor", DEFAULTS["latent_refiner_lr_factor"])
    if (request not in ("inherit", "attach") or mode not in ("joint", "refiner_only", "base_only")
            or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor <= 0):
        raise ValueError("Invalid local refiner request/mode/LR factor")
    active = request == "attach" or manifest is not None
    if not active:
        if (profile or mode != DEFAULTS["latent_refiner_training_mode"]) and not config.get("resume_from_checkpoint"):
            raise ValueError("Local refiner options require an attached branch")
        return
    if ModelLoader.detect_model_type(model_path) != "anima" or method != "full_finetune":
        raise ValueError("The local refiner prediction port currently supports Anima full_finetune only")
    from core.models.anima.local_refiner import validate_options, PROFILES
    validate_options(dict(config, training_method=method))
    from core.models.anima.residual_unet import preflight_artifact
    from core.models.anima.local_refiner import make_spec
    topology, native, alignment = preflight_artifact(str(path), include_alignment=True)
    if topology is not None:
        raise ValueError("Local refiner requires native execution")
    selected_profile = profile or (manifest["entries"][0]["spec"]["profile"] if manifest else None)
    if alignment is not None:
        make_spec(native, alignment, selected_profile)
    if manifest is None and profile not in PROFILES:
        raise ValueError("First local-refiner attach requires an explicit supported profile")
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


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu")
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    return value


def prepare_optimizer_states(trainer, optimizers, states, parked=None):
    """Separate inactive moments before any optimizer-state GPU relocation."""
    if active_model(trainer) is None:
        if parked:
            raise ValueError("Parked local-refiner optimizer state requires its model component")
        return states
    if parked is not None and (parked.get("version") != 1 or not isinstance(parked.get("entries"), dict)):
        raise ValueError("Unsupported parked local-refiner optimizer state")
    names = trainer._build_ema_param_name_map()
    all_parameters = {}
    for module in vars(trainer).values():
        if isinstance(module, torch.nn.Module):
            for parameter in module.parameters():
                if id(parameter) in names:
                    all_parameters[names[id(parameter)]] = parameter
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
                records[name] = dict(shape=list(parameter.shape), optimizer_class=saved.get("_sushi_opt_class"),
                    group={k: v for k, v in group.items() if k != "params"},
                    state=saved.get("state", {}).get(parameter_id))
    active = {names[id(p)] for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]}
    optimizer_classes = {type(optimizer).__name__ for optimizer in optimizers}
    for name, record in records.items():
        if record.get("optimizer_class") not in optimizer_classes:
            raise ValueError("Local refiner continuation cannot change optimizer algorithm")
        parameter = all_parameters.get(name)
        if parameter is None or list(parameter.shape) != record.get("shape"):
            raise ValueError(f"Parked optimizer parameter shape changed: {name}")
        state = record.get("state")
        if state is not None and not trainer._optimizer_state_entry_fits_param(state, parameter):
            raise ValueError(f"Saved optimizer moments do not fit parameter: {name}")
    trainer._local_refiner_parked = dict(version=1,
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
                    if "latent_detail_refiner." not in name or not getattr(trainer, "local_refiner_newly_attached", False):
                        raise ValueError(f"Existing optimizer parameter is missing its named record: {name}")
                    continue
                if record["optimizer_class"] != type(optimizer).__name__:
                    raise ValueError("Local refiner mode transitions cannot change optimizer algorithm")
                for key in ("component", "betas", "eps", "weight_decay"):
                    if key in record["group"] and key in live_group and record["group"][key] != live_group[key]:
                        raise ValueError(f"Local refiner continuation changed optimizer group setting: {key}")
                if record["state"] is not None:
                    state["state"][parameter_id] = record["state"]
        restored.append(state)
    return restored


def training_state(trainer):
    model = active_model(trainer)
    if model is None:
        return None
    return dict(version=1, mode=model.local_refiner_training_mode,
                manifest=model.local_refiner_manifest, parent=str(getattr(trainer, "model_path", "")))


def guard_resume_state(trainer, state):
    model = active_model(trainer)
    if model is None:
        if state.get("local_refiner_state"):
            raise ValueError("Training state requires a local refiner")
        return
    old = state.get("local_refiner_state")
    changing = getattr(trainer, "local_refiner_newly_attached", False) or old is None or old.get("mode") != model.local_refiner_training_mode
    if changing:
        gas = state.get("gradient_accumulation_steps", 1)
        if state.get("occurrence_gradients") or state.get("global_step", 0) % max(1, gas):
            raise ValueError("Local refiner attach/mode change requires an optimizer boundary without pending gradients")
    elif old.get("manifest") != model.local_refiner_manifest:
        raise ValueError("Local refiner structure changed on resume")


def restore_ema(trainer, shadow):
    if active_model(trainer) is None:
        return
    live_names = trainer._build_ema_param_name_map()
    parameters = {live_names[id(p)]: p for module in vars(trainer).values() if isinstance(module, torch.nn.Module)
                  for p in module.parameters() if id(p) in live_names}
    for name, value in shadow.items():
        if name not in parameters or tuple(value.shape) != tuple(parameters[name].shape):
            raise ValueError("Local refiner EMA parameter shape/name mismatch")
        if name not in trainer.ema_shadow:
            trainer.ema_shadow[name] = value.to(device="cpu", dtype=torch.float32)
            trainer._ema_param_order.append((name, parameters[name]))
