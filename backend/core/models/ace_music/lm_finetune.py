"""Language-model overlay files of the plan-stage full finetune and their stage scope at generation.

Design: docs/plans/ACE_MUSIC_V1_FLASH_INTEGRATION.md §13.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
from torch import nn

SCOPE = "plan_full"
LM_PREFIX = "lm."
LOOP_PREFIX = "lm_loop."
EMBEDDING = "embed_tokens.weight"
SCOPE_KEY = "ace_music_training_scope"
BASE_KEY = "ace_music_base_release"
DIGEST_KEY = "ace_music_base_release_digest"
STAGES_KEY = "ace_music_apply_stages"


def read_metadata(path) -> dict | None:
    """The safetensors metadata of ``path``, or None when it is not a readable safetensors file."""
    if not str(path).lower().endswith(".safetensors") or not Path(path).is_file():
        return None
    try:
        with open(path, "rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < size <= 64 * 1024 * 1024:
                return None
            header = json.loads(stream.read(size))
    except (OSError, ValueError, struct.error):
        return None
    metadata = header.get("__metadata__") if isinstance(header, dict) else None
    return metadata if isinstance(metadata, dict) else None


def declares_ace_music(metadata) -> bool:
    return bool(metadata) and "ace_music" in (str(metadata.get("model_type") or "").lower(),
                                              str(metadata.get("modelspec.architecture") or "").lower())


def is_ace_music_file(path) -> bool:
    """A safetensors file whose metadata declares ACE Music (an overlay or an adapter)."""
    return declares_ace_music(read_metadata(path))


def overlay_layout(root: Path) -> tuple[dict, dict]:
    """``(module name -> overlay key, overlay key -> (shape, dtype))`` from the release headers.

    LM tensors keep the release key behind ``lm.`` (the loader's ``checkpoint_key`` maps it onto the module).
    Loop buffers copied unchanged keep their release key behind ``lm_loop.``; ``scale`` and ``decay`` are
    computed from ``dt_bias``/``log_a`` by a transform that is not invertible in BF16, so an overlay stores
    them as the module holds them.
    """
    from .loader import read_header
    from .vendor.lm import LoopInjection, checkpoint_key
    names, specs = {}, {}
    for name, info in read_header(root / "lm/model.safetensors").items():
        module = checkpoint_key(name)
        if module is not None:
            names[module] = LM_PREFIX + name
            specs[LM_PREFIX + name] = (list(info["shape"]), info["dtype"])
    loop = read_header(root / "lm/loop/weights.safetensors")
    for attr, stored in LoopInjection.STORED.items():
        names[f"loop.{attr}"] = LOOP_PREFIX + stored
        specs[LOOP_PREFIX + stored] = (list(loop[stored]["shape"]), loop[stored]["dtype"])
    for attr, source in LoopInjection.DERIVED.items():
        names[f"loop.{attr}"] = LOOP_PREFIX + attr
        specs[LOOP_PREFIX + attr] = (list(loop[source]["shape"]), loop[source]["dtype"])
    return names, specs


def preflight_finetune(path) -> dict:
    """Header-only checks of an overlay file against the release its metadata names."""
    from .ace_music_lora import normalize_stages
    from .loader import REQUIRED_FILES, read_header, release_digest, release_root
    metadata = read_metadata(path)
    if not declares_ace_music(metadata):
        raise ValueError(f"{path} does not declare model_type='ace_music'")
    if metadata.get(SCOPE_KEY) != SCOPE:
        raise ValueError(f"{path} is not an ACE Music plan-stage full finetune ({SCOPE_KEY}="
                         f"{metadata.get(SCOPE_KEY)!r}); ACE Music LoRA files are applied as LoRA")
    base = str(metadata.get(BASE_KEY) or "")
    root = release_root(base) if base else None
    if root is None:
        raise ValueError(f"ACE Music finetune {path}: the base release {base!r} named by {BASE_KEY} is missing "
                         f"or is not an ACE Music V1 Flash release directory")
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise ValueError(f"ACE Music finetune {path}: the base release {root} named by {BASE_KEY} is missing "
                         f"{missing}")
    if release_digest(root) != metadata.get(DIGEST_KEY):
        raise ValueError(f"ACE Music finetune {path}: the release at {root} named by {BASE_KEY} does not match "
                         f"{DIGEST_KEY}={metadata.get(DIGEST_KEY)!r}")
    try:
        stages = normalize_stages(str(metadata.get(STAGES_KEY) or ""))
    except ValueError as exc:
        raise ValueError(f"ACE Music finetune {path}: {STAGES_KEY}: {exc}") from exc
    names, specs = overlay_layout(root)
    header = read_header(path)
    unknown = sorted(key for key in header if key not in specs)
    if unknown:
        raise ValueError(f"ACE Music finetune {path} has tensors the release does not: {unknown[:4]}")
    mismatched = sorted(key for key, info in header.items()
                        if (list(info["shape"]), info["dtype"]) != specs[key])
    if mismatched:
        key = mismatched[0]
        raise ValueError(f"ACE Music finetune {path}: {len(mismatched)} tensor(s) differ from the release in "
                         f"shape or dtype, e.g. {key} {header[key]['shape']} {header[key]['dtype']} vs "
                         f"{specs[key][0]} {specs[key][1]}")
    if not header:
        raise ValueError(f"ACE Music finetune {path} holds no tensors")
    by_key = {key: module for module, key in names.items()}
    return {"path": Path(path), "root": root, "metadata": metadata, "stages": stages,
            "modules": {key: by_key[key] for key in sorted(header)}}


def _owner(lm, module_name: str):
    parent, _, attr = module_name.rpartition(".")
    return lm.get_submodule(parent), attr


def tensor_of(lm, module_name: str) -> torch.Tensor:
    owner, attr = _owner(lm, module_name)
    return getattr(owner, attr)


def finetune_identity(finetune: dict) -> dict:
    metadata = finetune["metadata"]
    return {"finetune": finetune["path"].name, "finetune_step": str(metadata.get("step", "")),
            "finetune_scope": SCOPE, "finetune_apply_stages": ",".join(finetune["stages"])}


def apply_finetune(lm, finetune: dict, torch_dtype, *, staged: bool) -> "StageOverlay":
    """Overlay the file onto a loaded base LM; ``staged`` keeps the trained values aside for the stage hook."""
    from safetensors import safe_open
    targets, held = [], []
    with safe_open(str(finetune["path"]), framework="pt", device="cpu") as handle:
        for key, module_name in finetune["modules"].items():
            owner, attr = _owner(lm, module_name)
            current = getattr(owner, attr)
            value = handle.get_tensor(key).to(torch_dtype)
            if value.shape != current.shape or value.dtype != current.dtype:
                raise ValueError(f"ACE Music finetune tensor {key} does not fit {module_name}")
            if staged:
                targets.append((owner, attr))
                held.append(value)
            else:
                with torch.no_grad():
                    current.copy_(value)
    metadata = finetune["metadata"]
    return StageOverlay(finetune["path"].name, str(metadata.get("step", "")), finetune["stages"],
                        targets, held if staged else None, str(metadata.get("ace_music_loop_depth", "")))


def covers_every_stage(stages) -> bool:
    from .ace_music_lora import STAGES
    return set(STAGES) <= set(stages)


class StageOverlay:
    """The finetuned tensors are in the LM only while one of ``stages`` runs; otherwise the base values are.

    Swaps happen in place, tensor by tensor, so module wrappers (LoRA) and captured buffers keep their
    storage; the CPU holds whichever set the LM does not. ``held is None``: applied once for every stage.
    """

    def __init__(self, name: str, step: str, stages, targets=(), held=None, loop_depth: str = ""):
        self.name, self.step, self.stages, self.loop_depth = name, step, tuple(stages), loop_depth
        self._targets = list(targets)
        self._held = held
        self._applied = [False] * len(self._targets)

    @property
    def resident(self) -> bool:
        return self._held is None

    def stage(self, stage) -> None:
        """Before an LM stage (``None`` once the LM is done)."""
        if self._held is not None:
            self._set(stage is not None and stage in self.stages)

    def rest(self) -> None:
        self.stage(None)

    def _set(self, use: bool) -> None:
        with torch.inference_mode():
            for index, (owner, attr) in enumerate(self._targets):
                if self._applied[index] == use:
                    continue
                current = getattr(owner, attr)
                outgoing = current.detach().to("cpu", copy=True)
                current.copy_(self._held[index])
                self._held[index] = outgoing
                self._applied[index] = use

    def report(self, stages_run) -> dict:
        return {"file": self.name, "step": self.step, "apply_stages": list(self.stages),
                "stages": [stage for stage in dict.fromkeys(stages_run) if stage in self.stages]}


def prepare_full_finetune(lm, train_embeddings: bool) -> list[str]:
    """Make the loop injection's buffers parameters and mark the trained set; returns its module names."""
    from .vendor.lm import LoopInjection
    loop = lm.loop
    for attr in (*LoopInjection.STORED, *LoopInjection.DERIVED):
        value = getattr(loop, attr)
        if not isinstance(value, nn.Parameter):
            setattr(loop, attr, nn.Parameter(value.detach(), requires_grad=False))
    lm.requires_grad_(False)
    names = [name for name, _ in lm.named_parameters() if train_embeddings or name != EMBEDDING]
    for name in names:
        lm.get_parameter(name).requires_grad_(True)
    return names


def check_trained_dtypes(lm, module_names, root: Path) -> None:
    """Every written tensor must keep the release dtype, or the overlay would not load."""
    from .loader import _DTYPES
    names, specs = overlay_layout(root)
    for module_name in module_names:
        expected = _DTYPES[specs[names[module_name]][1]]
        actual = tensor_of(lm, module_name).dtype
        if actual != expected:
            raise ValueError(f"ACE Music full finetune keeps the release dtype {expected}; {module_name} is "
                             f"{actual} (set weight_dtype=bf16)")


def overlay_state(lm, module_names, root: Path) -> dict:
    """Overlay key -> live tensor for ``module_names``."""
    names, _ = overlay_layout(root)
    return {names[module_name]: tensor_of(lm, module_name).detach() for module_name in module_names}
