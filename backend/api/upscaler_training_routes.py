"""One coordinated Edge SR trainer, publishing immutable weights to the model picker."""
from pathlib import Path
import threading
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sqlalchemy.orm import Session

from api.param_defaults import UPSCALER_TRAINING_DEFAULTS as D
from config.settings import settings
from core.captioner.storage import read_json, write_json
from core.edge_sr import SUFFIX, release_filenames
from database import datasets_db_path, get_datasets_db, get_gallery_db
from database.models import DatasetItem, UserSettings


router = APIRouter()
_lock = threading.RLock()
_thread = None
_stop = threading.Event()
_state = {}


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_ids: list[PositiveInt] = Field(min_length=1)
    steps: int = Field(D["steps"], ge=1, le=100000)
    learning_rate: float = Field(D["learning_rate"], gt=0, le=0.01, allow_inf_nan=False)
    seed: int = Field(D["seed"], ge=0, le=2147483647)
    initial_model: str | None = D["initial_model"]


def resolve_model(name, db):
    if not name or Path(name).name != name or "/" in name or "\\" in name:
        return None
    record = db.query(UserSettings.model_dirs).first()
    directories = [settings.models_dir, *((record[0] or []) if record else [])]
    for filename in release_filenames(name):
        for base in directories:
            path = Path(base) / "upscalers" / filename
            if path.is_file():
                return str(path)
    return None


def _latest():
    return Path(settings.outputs_dir) / "upscaler-training" / "latest.json"


def _publish(**update):
    with _lock:
        _state.update(update)
        write_json(_latest(), _state)
        return dict(_state)


@router.get("/schema/upscaler-training-defaults")
def defaults():
    return dict(D)


@router.get("/upscaler-training/run")
def status():
    with _lock:
        if not _state and _latest().is_file():
            _state.update(read_json(_latest()))
            if _state.get("status") in ("starting", "running", "stopping"):
                _publish(status="failed", error="Backend restarted during training")
        return dict(_state) or {"status": "idle"}


@router.post("/upscaler-training/run", status_code=202)
def start(request: TrainRequest, db: Session = Depends(get_datasets_db), gallery: Session = Depends(get_gallery_db)):
    global _thread
    from core.training.edge_sr import train
    if len(set(request.dataset_ids)) != len(request.dataset_ids):
        raise HTTPException(422, "Choose distinct datasets")
    for dataset_id in request.dataset_ids:
        if not db.query(DatasetItem.id).filter(DatasetItem.dataset_id == dataset_id,
                                              DatasetItem.item_type.notin_(("video", "audio"))).first():
            raise HTTPException(422, f"Dataset {dataset_id} has no indexed still images")
    initial = resolve_model(request.initial_model, gallery) if request.initial_model else None
    if request.initial_model and (not initial or not initial.endswith(SUFFIX)):
        raise HTTPException(422, "Select an existing Edge SR checkpoint")
    with _lock:
        if _thread and _thread.is_alive():
            raise HTTPException(409, "An Edge SR run is active")
        run_id = str(uuid4())
        output = Path(settings.models_dir) / "upscalers" / f"EdgeSR-{run_id}{SUFFIX}"
        write_json(_latest().parent / f"{run_id}.json", request.model_dump())
        _stop.clear()
        _state.clear()
        initial_state = _publish(run_id=run_id, status="starting", steps=request.steps, step=0)

        def worker():
            try:
                with _lock:
                    if not _stop.is_set():
                        _publish(status="running")
                step = train(datasets_db_path, request.dataset_ids, request.steps,
                             request.learning_rate, request.seed, initial, output, _stop,
                             lambda metrics: _publish(**metrics))
                _publish(status="completed" if step == request.steps else "stopped", step=step,
                         **({"model": output.name} if step else {}))
            except Exception as exc:
                _publish(status="failed", error=str(exc))

        _thread = threading.Thread(target=worker, name=f"EdgeSR-{run_id}", daemon=True)
        _thread.start()
        return initial_state


@router.post("/upscaler-training/run/{run_id}/stop")
def stop(run_id: UUID):
    with _lock:
        state = status()
        if state.get("run_id") != str(run_id):
            raise HTTPException(404, "Unknown Edge SR run")
        if state["status"] in ("starting", "running"):
            _stop.set()
            return _publish(status="stopping")
        return state
