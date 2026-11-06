"""Durable state-sidecar snapshots and explicit clean-epoch recovery."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

RESTART_KEY = "data_epoch_restart"


def state_digest(state):
    return sha256(json.dumps(state, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def snapshot_state(path, raw):
    path = Path(path)
    root = path.parent / ".resume_state_history"
    root.mkdir(exist_ok=True)
    if root.is_symlink() or getattr(root.stat(), "st_file_attributes", 0) & 1024:
        raise ValueError("Resume state history must not be a filesystem link")
    target = root / f"{path.stem}-{sha256(raw).hexdigest()}.json"
    if target.exists():
        if target.is_symlink() or target.read_bytes() != raw:
            raise ValueError("Resume state snapshot checksum mismatch")
        return target
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".state-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        if target.read_bytes() != raw:
            raise OSError("Resume state snapshot verification failed")
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_restart(state):
    request = state.get(RESTART_KEY)
    if request is None:
        return None
    fields = {"version", "mode", "from_step", "stop_step", "seed", "source_digest"}
    if (not isinstance(request, dict) or set(request) != fields
            or type(request["version"]) is not int or request["version"] != 1
            or request["mode"] != "new_data_epoch"
            or any(type(request[key]) is not int for key in ("from_step", "stop_step", "seed"))
            or request["from_step"] <= 0 or request["stop_step"] <= request["from_step"]
            or request["seed"] < 0 or type(state.get("global_step")) is not int
            or request["from_step"] != state.get("global_step")
            or request["source_digest"] != state_digest({k:v for k,v in state.items() if k != RESTART_KEY})):
        raise ValueError("Invalid explicit data-epoch recovery request")
    return dict(request)


def consume_restart(trainer, state, *, policy, gas, multi_noise_timesteps, concept, stop_step=None):
    request = getattr(trainer, "_pending_data_epoch_restart", None)
    if request is None:
        return None
    if (state is None or policy != "existing" or gas != 1
            or stop_step is not None and request["stop_step"] != stop_step
            or state.get("gradient_accumulation_steps") != 1
            or multi_noise_timesteps != 1 or state.get("multi_noise_timesteps") != 1
            or state.get("occurrence_gradients") or state.get("resume_batch_plan")
            or state.get("moss_online_plan") or state.get("sensenova_task_state")
            or getattr(trainer, "crop_planner", None) is not None
            or getattr(trainer, "_rc_active", False)
            or getattr(trainer, "_pending_training_runtime", None) is not None
            or getattr(trainer, "_ming_pending_runtime", None) is not None
            or getattr(trainer, "_moss_crop_curriculum", None) is not None
            or getattr(trainer, "_moss_concept_resolution", None) is not None
            or concept is not None and concept.packed):
        raise ValueError("Data-epoch recovery requires a static clean update boundary")
    import random
    random.setstate(state["random_state"])
    trainer.run_seed = trainer._concept_order_seed = request["seed"]
    trainer._data_epoch_restart_receipt = dict(request)
    trainer._pending_data_epoch_restart = None
    trainer._resume_structure_changed = True
    print(f"{trainer.log_prefix} [DataEpochRecovery] Restarting dataset epoch at batch 0; "
          f"keeping step {request['from_step']}, optimizer, exposure history and stop target {request['stop_step']}")
    return request
