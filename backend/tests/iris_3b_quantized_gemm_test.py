"""Public Iris GEMM selection and reporting over real CPU native/packed forwards."""


def _shared_repo_path(relative):
    from pathlib import Path
    import subprocess
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists())
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=checkout, text=True,
    ).strip()
    return str(Path(common).parent / relative)

import asyncio
import json
from types import SimpleNamespace
import pytest
import torch
from api.quantized_gemm import apply_quantized_gemm_mode, report_quantized_gemm_outcome
from api.generation_utils import extract_fp8_gemm_info
from api.schema_routes import get_arch_capabilities
from core.models.iris_3b.quantization import convert_model
from core.models.iris_3b.training_quantization import packed_contract, generation_policy
from iris_3b_quantization_test import fixture
from iris_3b_generation_test import manager, request


@pytest.fixture(autouse=True)
def isolated_cpu_flags(monkeypatch):
    from core.models.ideogram4.vendor import int8_linear, fp8_linear
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for module, key in ((int8_linear, "_INT8_MM_ENABLED"), (int8_linear, "_INT8_MM_ORIGIN"),
                        (fp8_linear, "_SCALED_MM_ENABLED"), (fp8_linear, "_SCALED_MM_ORIGIN")):
        monkeypatch.setattr(module, key, getattr(module, key))


def test_served_capability_and_native_component_boundary():
    payload=asyncio.run(get_arch_capabilities())
    assert "iris_3b" in payload["quantized_linear_archs"]
    assert "quantized_gemm" not in payload["unsupported"].get("iris_3b", {})
    from core.models.common.quantized_export import EXPORT_LAYOUTS, layout_module_specs
    assert layout_module_specs("iris_3b")==(("transformer", "transformer."),)
    assert "iris_3b" not in EXPORT_LAYOUTS  # Native writer retains topology and decoder contracts.


@pytest.mark.parametrize("format", ["int8", "int8_convrot", "fp8", "fp8_e5m2"])
@pytest.mark.parametrize("mode", ["w8a8", "dequant"])
def test_api_switch_real_generation_and_resolved_path(format,mode,monkeypatch):
    model,cfg=fixture()
    convert_model(model,format)
    pipeline=manager()
    pipeline.current_model_info={"type":"iris_3b"}
    pipeline.iris_3b_components.update(transformer=model,config=cfg)
    warnings=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,**kwargs:warnings.append(message))
    flags=apply_quantized_gemm_mode(mode)
    assert flags["int8"]["enabled"] is (mode=="w8a8")
    assert flags["fp8"]["enabled"] is (mode=="w8a8")
    image,seed,_=pipeline._generate_txt2img_iris_3b(request() | {"quantized_gemm_mode":mode})
    assert image.size==(8,12) and seed==14
    label=extract_fp8_gemm_info(pipeline)
    assert label and ("convrot_int8" in label if format=="int8_convrot" else "dequant" in label)
    message=report_quantized_gemm_outcome(mode,label,"iris_3b")
    if format=="int8_convrot":
        assert "fixed" in message and repr(mode) in message
    elif mode=="w8a8":
        assert "dequantized" in message  # CPU receipt cannot establish a CUDA W8A8 kernel.
    else:
        assert message is None
    assert bool(warnings) is (message is not None)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("format", ["int8", "int8_convrot", "fp8", "fp8_e5m2"])
def test_w8a8_request_preserves_packed_adapter_contract(format):
    model,_=fixture();convert_model(model,format)
    apply_quantized_gemm_mode("w8a8")
    before={id(module):(getattr(module,"_allow_int8_mm",None),
                          getattr(module,"_allow_scaled_mm",None),
                          getattr(module,"_force_dequant",None)) for module in model.modules()}
    file=SimpleNamespace(metadata={"iris_packed_base_training":json.dumps(packed_contract(model))})
    manager=SimpleNamespace(current_model_info={"type":"iris_3b"},iris_3b_components={"transformer":model})
    with generation_policy(model,[file]):
        label=extract_fp8_gemm_info(manager)
        assert "dequant" in label
        for module in model.modules():
            assert not getattr(module,"_allow_int8_mm",False)
            assert not getattr(module,"_allow_scaled_mm",False)
    after={id(module):(getattr(module,"_allow_int8_mm",None),
                         getattr(module,"_allow_scaled_mm",None),
                         getattr(module,"_force_dequant",None)) for module in model.modules()}
    assert after==before


def test_default_and_floating_checkpoint_reporting(monkeypatch):
    pipeline=manager();pipeline.current_model_info={"type":"iris_3b"}
    apply_quantized_gemm_mode("w8a8")
    from core.models.ideogram4.vendor.int8_linear import get_int8_mm_state
    before=get_int8_mm_state()
    assert apply_quantized_gemm_mode(None) is None
    assert get_int8_mm_state()==before
    label=extract_fp8_gemm_info(pipeline)
    assert label==""
    assert "no weight-only" in report_quantized_gemm_outcome("w8a8",label,"iris_3b")
    assert report_quantized_gemm_outcome(None,label,"iris_3b") is None
    assert report_quantized_gemm_outcome("dequant",label,"iris_3b") is None


def test_served_capability_reaches_actual_frontend_selector(tmp_path):
    import os, subprocess, shutil
    from pathlib import Path
    payload=asyncio.run(get_arch_capabilities())
    fixture=tmp_path/"capabilities.json";fixture.write_text(json.dumps(payload),encoding="utf-8")
    node=shutil.which("node") or "C:/Program Files/nodejs/node.exe"
    typescript=Path("frontend/node_modules/typescript")
    if not typescript.is_dir():typescript=Path(_shared_repo_path('frontend/node_modules/typescript'))
    environment=dict(os.environ,SUSHIUI_IRIS_CAPABILITIES_JSON=str(fixture),
                     SUSHIUI_TEST_TYPESCRIPT_PATH=str(typescript.resolve()))
    result=subprocess.run([node,"--test","frontend/tests/iris-quantized-gemm-contract.test.cjs"],
                          env=environment,text=True,encoding="utf-8",capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert "# pass 14" in result.stdout and "# skipped 0" in result.stdout


@pytest.mark.parametrize("format", ["int8", "int8_convrot"])
def test_generation_records_active_policy_before_adapter_teardown(format,monkeypatch):
    from contextlib import contextmanager
    from core.models.iris_3b import lora
    model,cfg=fixture();convert_model(model,format)
    pipeline=manager();pipeline.current_model_info={"type":"iris_3b"}
    pipeline.iris_3b_components.update(transformer=model,config=cfg)
    file=SimpleNamespace(metadata={"iris_packed_base_training":json.dumps(packed_contract(model))})
    original=lora.generation_adapters
    labels=[]
    @contextmanager
    def saved_policy(*args,**kwargs):
        with original(*args,**kwargs) as session, generation_policy(model,[file]):
            yield session
            labels.append(extract_fp8_gemm_info(pipeline))
    monkeypatch.setattr(lora,"generation_adapters",saved_policy)
    apply_quantized_gemm_mode("w8a8")
    pipeline._generate_txt2img_iris_3b(request())
    assert labels and "dequant" in labels[0]
    assert extract_fp8_gemm_info(pipeline)==labels[0]
    assert all(not getattr(module,"_force_dequant",False) for module in model.modules())
    monkeypatch.setattr(lora,"generation_adapters",original)
    pipeline._generate_txt2img_iris_3b(request())
    if format=="int8_convrot":assert ",dequant" not in extract_fp8_gemm_info(pipeline)


@pytest.mark.parametrize("label",["int8_dequant","dequant"])
def test_iris_policy_pin_warning_names_native_or_adapter_contract(label,monkeypatch):
    from api import quantized_gemm
    monkeypatch.setattr(quantized_gemm,"_gemm_flags_enabled",lambda:{"int8":True,"fp8":True})
    message=quantized_gemm._dequant_cause(label,"iris_3b")
    assert "adapter contract" in message and "device capability" in message
    assert "by its loader" not in message
