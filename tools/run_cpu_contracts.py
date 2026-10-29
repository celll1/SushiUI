"""Run the curated CPU contracts with CUDA import stubs installed before collection.

Use the repo venv. Optional pytest arguments (e.g. -k) filter this suite.
The before/after checks are import evidence, not GPU-model acceptance.
"""
from pathlib import Path
import json
import sys

TESTS = (
    "dataset_defaults_contract_test.py",
    "dataset_preview_cache_test.py",
    "dataset_preview_route_test.py",
    "dataset_query_semantics_test.py",
    "dataset_batch_scope_test.py",
    "dataset_revision_cache_test.py",
    "training_metrics_reader_test.py",
    "training_metrics_store_routing_test.py",
    "epoch_timeline_test.py",
    "params_roundtrip_defaults_test.py",
)


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "backend"))
    import torch
    import pytest

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU contracts require a fresh process without CUDA initialization")
    torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
    torch.cuda._lazy_init = lambda *a, **k: None
    torch._C._cuda_init = lambda *a, **k: None
    files = [str(root / "backend/tests" / name) for name in TESTS]
    result = int(pytest.main(["-q", *files, *sys.argv[1:]]))
    initialized = torch.cuda.is_initialized()
    print(json.dumps({"cpu_contracts": {"pytest_exit": result,
        "cuda_initialized": initialized, "files": len(files)}}))
    return result if not initialized else 1


if __name__ == "__main__":
    raise SystemExit(main())
