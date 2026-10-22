"""A standalone backend import must work before the API router is loaded."""
import os
from pathlib import Path
import subprocess
import sys


def test_moss_backend_then_api_in_fresh_cpu_process():
    root = Path(__file__).resolve().parents[2]
    source = """
import torch
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
from core.pipeline_backends.moss_image import MossImageMixin
from core.pipeline_backends.iris_3b import Iris3BMixin
import api.routes
assert MossImageMixin and Iris3BMixin
assert not torch.cuda.is_initialized()
"""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", source], cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "backend")},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
