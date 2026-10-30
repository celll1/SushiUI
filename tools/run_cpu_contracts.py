"""Run the curated CPU contracts with CUDA import stubs installed before collection.

Use the repo venv. Optional pytest arguments (e.g. -k) filter this suite.
The before/after checks are import evidence, not GPU-model acceptance.
"""
from pathlib import Path
import json
import sys

TESTS = (
    "dataset_defaults_contract_test.py",
    "cpu_readiness_test.py",
    "training_capability_test.py",
    "component_discovery_cache_test.py",
    "component_identity_test.py",
    "generation_cancel_code_test.py",
    "acestep_cancellation_test.py",
    "generation_identity_test.py",
    "refusal_error_code_cheap_test.py",
    "anima_te_reference_test.py",
    "anima_te_load_contract_test.py",
    "te_store_borrow_test.py",
    "component_switching_test.py",
    "dataset_preview_cache_test.py",
    "dataset_preview_route_test.py",
    "dataset_query_semantics_test.py",
    "tag_identity_policy_test.py",
    "concept_matching_test.py",
    "concept_caption_matching_test.py",
    "dataset_batch_scope_test.py",
    "dataset_caption_update_test.py",
    "dataset_caption_batch_test.py",
    "dataset_revision_cache_test.py",
    "training_metrics_reader_test.py",
    "training_metrics_worker_test.py",
    "resume_batch_plan_test.py",
    "concept_plan_cache_test.py",
    "optimizer_empty_named_metadata_test.py",
    "training_metric_writer_test.py",
    "lr_schedule_trigger_test.py",
    "training_metrics_store_routing_test.py",
    "epoch_timeline_test.py",
    "params_roundtrip_defaults_test.py",
)


def install_cpu_guard():
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU contracts require a fresh process without CUDA initialization")
    torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
    torch.cuda._lazy_init = lambda *a, **k: None
    torch._C._cuda_init = lambda *a, **k: None
    torch.cuda.is_available = lambda: False
    blocked = []
    def runtime_tripwire(name):
        def refused(*args, **kwargs):
            blocked.append(name)
            raise RuntimeError("CUDA runtime access is forbidden in CPU contracts")
        return refused
    for name in ("synchronize", "empty_cache", "ipc_collect", "set_device"):
        setattr(torch.cuda, name, runtime_tripwire(name))
    return torch, blocked


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "backend"))
    torch, blocked = install_cpu_guard()
    import pytest

    files = [str(root / "backend/tests" / name) for name in TESTS]
    result = int(pytest.main(["-q", *files, *sys.argv[1:]]))
    initialized = torch.cuda.is_initialized()
    print(json.dumps({"cpu_contracts": {"pytest_exit": result,
        "cuda_initialized": initialized, "blocked_runtime_calls": len(blocked), "files": len(files)}}))
    return result if not initialized and not blocked else 1


if __name__ == "__main__":
    raise SystemExit(main())
