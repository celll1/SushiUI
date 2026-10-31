"""Checkpoint entry names and disk scans shared by training and read-only inspection."""
import json
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

_SHARD_MEMBER_RE = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")
_INDEX_SUFFIX = ".safetensors.index.json"
_SAFETENSORS_SUFFIX = ".safetensors"
EMA_RUN_NAME_SUFFIX = "_ema"
EMA_ENTRY_MARKER = "_ema_step_"
QUARANTINE_RUN_NAME_SUFFIX = "_quarantined_partial_step"
QUARANTINE_ENTRY_MARKER = "_quarantined_partial_step_step_"


def _is_shard_member(name: str) -> bool:
    """True for a sharded weight member file (not a standalone checkpoint)."""
    return bool(_SHARD_MEMBER_RE.search(name))


def _is_provisional_shard(name: str) -> bool:
    """Exclude unfinished shards left before the writer's final rename."""
    return name.endswith(".tmp.safetensors")


def _checkpoint_step_from_name(name: str) -> Optional[int]:
    """Parse the training step from a checkpoint entry filename.

    Tolerates both the single-file form (``..._step_500.safetensors``), the
    shard-index form (``..._step_500.safetensors.index.json``) and the training
    state form (``..._step_500_state.json``). Returns ``None`` when no valid
    step is present (never raises, never ``int()``s a shard-member suffix).
    """
    base = name
    if base.endswith(_INDEX_SUFFIX):
        base = base[: -len(_INDEX_SUFFIX)]
    elif base.endswith(_SAFETENSORS_SUFFIX):
        base = base[: -len(_SAFETENSORS_SUFFIX)]
    elif base.endswith("_state.json"):
        base = base[: -len("_state.json")]
    elif base.endswith(".json"):
        base = base[: -len(".json")]
    m = re.search(r"_step_(\d+)", base)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _list_checkpoint_entries(
    output_dir: Path,
    exclude_substr: Optional[Union[str, Sequence[str]]] = None,
) -> List[Path]:
    """Return the checkpoint *entry* files under ``output_dir``.

    An entry is a single-file ``*.safetensors`` save, a sharded index, or a
    production-loadable Chimera or Ming artifact directory.
    Shard MEMBER files
    (``-NNNNN-of-NNNNN.safetensors``) are excluded — they belong to their index.
    ``exclude_substr`` drops entries whose name contains it (e.g.
    ``vision_encoder``); a string or a sequence of strings may be passed.
    """
    if exclude_substr is None:
        excludes: Tuple[str, ...] = ()
    elif isinstance(exclude_substr, str):
        excludes = (exclude_substr,)
    else:
        excludes = tuple(exclude_substr)

    def _is_excluded(name: str) -> bool:
        return any(sub in name for sub in excludes)

    entries: List[Path] = []
    for p in output_dir.glob("*_step_*"):
        if not p.is_dir():
            continue
        if not (p / "chimera.json").is_file():
            try:
                manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict) or manifest.get("model_type") != "ming_image_01":
                continue
        if _is_excluded(p.name):
            continue
        entries.append(p)
    for p in output_dir.glob("*_step_*.safetensors.index.json"):
        if _is_excluded(p.name):
            continue
        entries.append(p)
    for p in output_dir.glob("*_step_*.safetensors"):
        if (_is_shard_member(p.name) or _is_provisional_shard(p.name)
                or p.name.endswith((".repa.safetensors", "_relora_base.safetensors"))):
            continue
        if _is_excluded(p.name):
            continue
        entries.append(p)
    return entries
