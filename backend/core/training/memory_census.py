"""One-shot census of live host-side tensors/arrays, triggered by a request file in the run directory."""
from collections import Counter, defaultdict
import gc
import sys
import json
from pathlib import Path

REQUEST = "memory_census.request"


def maybe_write(output_dir, step):
    request = Path(output_dir) / REQUEST
    if not request.exists():
        return None
    request.unlink(missing_ok=True)
    import importlib
    import sys
    # Reloaded per request so a fix to the census reaches a running trainer.
    module = importlib.reload(sys.modules[__name__])
    path = Path(output_dir) / f"memory_census_step_{int(step):06d}.json"
    path.write_text(json.dumps(module.census(step), indent=1), encoding="utf-8")
    print(f"[MemoryCensus] wrote {path.name}")
    return path


def census(step):
    import numpy as np
    import psutil
    import torch

    objects = gc.get_objects()
    seen, storages = set(), set()
    groups = defaultdict(lambda: [0, 0])
    def visit(value):
        try:
            inspect(value)
        except Exception:
            # Dead weak proxies and similar objects cannot be inspected.
            pass
    def inspect(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            try:
                if value.device.type != "cpu":
                    return
                storage = value.untyped_storage()
                key = storage.data_ptr()
                nbytes = 0 if key in storages else storage.nbytes()
            except ReferenceError:
                raise
            except Exception:
                groups[("tensor", "unreadable", "", ())][0] += 1
                return
            storages.add(key)
            group = groups[("tensor", str(value.dtype), "pinned" if value.is_pinned() else "pageable",
                            tuple(value.shape) if value.ndim <= 2 else tuple(value.shape[:1]) + ("...",))]
        elif isinstance(value, np.ndarray):
            base = value if value.base is None else value.base
            if not isinstance(base, np.ndarray) or id(base) in storages:
                return
            storages.add(id(base))
            nbytes = base.nbytes
            group = groups[("ndarray", str(value.dtype), "pageable", tuple(value.shape[:1]))]
        else:
            return
        group[0] += 1
        group[1] += nbytes
    # Arrays and dicts holding only arrays are not GC-tracked; reach them through their holders.
    for obj in objects:
        visit(obj)
        for child in gc.get_referents(obj):
            visit(child)
            if type(child) is dict:
                for value in child.values():
                    visit(value)
    types = Counter(type(obj).__name__ for obj in objects)
    families = []
    fusion = sys.modules.get("core.models.anima.training_pointwise")
    if fusion is not None:
        # The lru_cache wrapper reports its cache dict as a referent; keys are (kind, signature).
        for cache in gc.get_referents(fusion._compiled):
            if type(cache) is dict and not all(type(key) is str for key in cache):
                families = [repr(tuple(key)) for key in cache]
    info = psutil.Process().memory_info()
    rows = sorted(groups.items(), key=lambda item: -item[1][1])
    return {
        "step": int(step),
        "process_commit_gib": getattr(info, "private", info.vms) / 2**30,
        "process_working_set_gib": info.rss / 2**30,
        "host_tensor_bytes_gib": sum(v[1] for k, v in groups.items() if k[0] == "tensor") / 2**30,
        "host_ndarray_bytes_gib": sum(v[1] for k, v in groups.items() if k[0] == "ndarray") / 2**30,
        "groups": [{"kind": k[0], "dtype": k[1], "memory": k[2], "shape": list(k[3]), "count": v[0],
                    "gib": v[1] / 2**30} for k, v in rows[:200]],
        "object_types": types.most_common(60),
        "fusion_families": families,
    }
