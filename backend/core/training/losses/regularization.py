"""Initialize the shared auxiliary-loss selection from central training defaults."""
import math

from api.param_defaults import TRAINING_DEFAULTS


def setup_regularization_losses(trainer, config):
    mode = config.get("regularization_type", TRAINING_DEFAULTS["regularization_type"])
    mode = "none" if mode is None else str(mode).strip().lower()
    if mode not in {"none", "snr", "energy", "both"}:
        raise ValueError(f"Unknown regularization_type: {mode}")
    resolved = dict(config)
    for name in ("snr_regularization_weight", "snr_timestep_adaptive", "snr_penalty_mode",
                 "energy_regularization_weight", "energy_timestep_adaptive",
                 "energy_penalty_mode", "energy_normalize_by_pixels"):
        resolved.setdefault(name, TRAINING_DEFAULTS[name])
    for name in ("snr_regularization_weight", "energy_regularization_weight"):
        value = resolved[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    if resolved["snr_penalty_mode"] not in {"relu", "abs"}:
        raise ValueError("snr_penalty_mode must be relu or abs")
    if resolved["energy_penalty_mode"] not in {"under", "abs"}:
        raise ValueError("energy_penalty_mode must be under or abs")
    for name in ("snr_timestep_adaptive", "energy_timestep_adaptive", "energy_normalize_by_pixels"):
        if type(resolved[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    snr = energy = None
    if mode in {"snr", "both"}:
        from .snr_regularization import create_snr_regularization_loss
        snr = create_snr_regularization_loss(resolved)
    if mode in {"energy", "both"}:
        from .energy_regularization import create_energy_regularization_loss
        energy = create_energy_regularization_loss(resolved)
    trainer.snr_regularization_loss = snr
    trainer.energy_regularization_loss = energy
    print(f"{trainer.log_prefix} Regularization: {mode}")
