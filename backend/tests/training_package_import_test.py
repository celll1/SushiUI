"""Configuration imports stay light; legacy public trainer exports still resolve."""

import json
from pathlib import Path
import subprocess
import sys

BACKEND = Path(__file__).resolve().parents[1]


def test_config_import_in_fresh_worker_does_not_load_torch_or_trainers():
    code = """
import json, sys
sys.path.insert(0, sys.argv[1])
import core.training as package
from core.training.concept_support import CONCEPT_ORDER_SUPPORT
from core.training.dataset_params import DATASET_LEVEL_PARAMS
from core.training import training_config
from api.param_defaults import TRAINING_DEFAULTS
import api
assert "batch_size" in TRAINING_DEFAULTS
assert set(api.__all__) <= set(dir(api))
assert "api.routes" not in sys.modules
assert CONCEPT_ORDER_SUPPORT
assert set(package.__all__) <= set(dir(package))
assert 'torch' not in sys.modules
assert 'core.training.base_trainer' not in sys.modules
assert 'core.models.minimax_h3.loader' not in sys.modules
try:
    package.not_a_training_export
except AttributeError:
    pass
else:
    raise AssertionError('unknown package export accepted')
print(json.dumps({'torch': False, 'base_trainer': False}))
"""
    result = subprocess.run([sys.executable, "-c", code, str(BACKEND)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"torch": False, "base_trainer": False}


def test_legacy_exports_keep_class_identity_and_submodule_imports():
    import core.training as package
    from core.training import BaseTrainer, FullParameterTrainer, LoRATrainer
    from core.training.base_trainer import BaseTrainer as DirectBase
    from core.training.full_parameter_trainer import FullParameterTrainer as DirectFull
    from core.training.lora_trainer import LoRATrainer as DirectLoRA
    from core.training import training_control_rpc, training_sample_rpc
    assert BaseTrainer is DirectBase is package.BaseTrainer
    assert FullParameterTrainer is DirectFull is package.FullParameterTrainer
    assert LoRATrainer is DirectLoRA is package.LoRATrainer
    assert training_control_rpc.__name__.endswith('.training_control_rpc')
    assert training_sample_rpc.__name__.endswith('.training_sample_rpc')


def test_api_legacy_exports_preserve_real_router_and_websocket_identity():
    import api
    from api import manager, router, websocket_endpoint
    from api.routes import router as direct_router
    from api.websocket import manager as direct_manager, websocket_endpoint as direct_endpoint
    assert router is direct_router is api.router
    assert manager is direct_manager is api.manager
    assert websocket_endpoint is direct_endpoint is api.websocket_endpoint


def test_minimax_package_exports_and_recipe_constants_keep_identity():
    import core.models.minimax_h3 as package
    from core.models.minimax_h3 import loader, hybrid_constants, hybrid_spec
    for name in package.__all__:
        assert getattr(package, name) is getattr(loader, name)
    for name in ("DEFAULT_BLOCK_RANGE_START", "DEFAULT_BLOCK_RANGE_END",
                 "DEFAULT_FINAL_ADALN_FROM_OVERLAY", "PRESET_BLOCK_RANGE_ADALN"):
        assert getattr(hybrid_constants, name) == getattr(hybrid_spec, name)


def test_capability_import_in_fresh_worker_leaves_api_and_trainer_deferred():
    code = """
import sys
sys.path.insert(0, sys.argv[1])
import torch
def refuse(*args, **kwargs):
    raise AssertionError('metadata import attempted CUDA initialization')
torch.cuda._lazy_init = refuse
torch._C._cuda_init = refuse
from api.arch_capabilities import TRAINING_DECLARED_ARCHS
assert TRAINING_DECLARED_ARCHS
assert 'api.routes' not in sys.modules
assert 'core.training.base_trainer' not in sys.modules
assert not torch.cuda.is_initialized()
"""
    result = subprocess.run([sys.executable, "-c", code, str(BACKEND)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_quantization_metadata_uses_the_same_objects_as_runtime_conversion():
    from core.models.common import quantization_catalog as catalog, int8_runtime_quantize as runtime
    for name in ("ARCH_DISPLAY_NAMES", "RUNTIME_INT8_ARCHS", "CONVROT_RUNTIME_INT8_ARCHS",
                 "QUANTIZED_LINEAR_ARCHS", "runtime_int8_archs", "arch_names"):
        assert getattr(catalog, name) is getattr(runtime, name)
    assert catalog.arch_names(("anima", "unknown")) == "Anima and unknown"
