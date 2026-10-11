"""Native runtime packing, atomic failures and public image-operation continuity."""
from copy import deepcopy
import numpy as np
from PIL import Image
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_quantization_test import fixture, assert_aliases
from iris_3b_generation_test import manager, request
from core.models.iris_3b.quantization import convert_model
from core.models.iris_3b.runtime import IrisCancelled
from core.models.iris_3b.generation_quantization import RUNTIME_FORMATS
from core.models.iris_3b.loader import save_model, load_model


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)


def pipeline():
    model,cfg=fixture()
    owner=manager();owner.current_model_info={"type":"iris_3b"}
    owner.iris_3b_components.update(transformer=model,config=cfg)
    return owner,model,cfg


def state(model):
    return {key:value.detach().view(torch.uint8).clone() for key,value in model.state_dict().items()}


def unchanged(model,saved):
    assert set(saved)==set(model.state_dict())
    for key,value in model.state_dict().items():assert torch.equal(saved[key],value.view(torch.uint8)),key
    assert_aliases(model)


@pytest.mark.parametrize("selection",list(RUNTIME_FORMATS))
@pytest.mark.parametrize("operation",["txt2img","img2img","inpaint"])
def test_runtime_packing_repeated_image_operations_and_native_export(tmp_path,monkeypatch,selection,operation):
    owner,model,cfg=pipeline();warnings=[];phases=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,**kw:warnings.append((message,kw)))
    params=request()|{"unet_quantization":selection}
    source=Image.new("RGB",(8,12),(52,80,99));mask=Image.new("L",(8,12),180)
    def progress(*args,**kwargs):
        if "phase_label" in kwargs:phases.append((args,kwargs))
    def generate():
        if operation=="txt2img":return owner._generate_txt2img_iris_3b(params,progress_callback=progress)
        if operation=="img2img":return owner._generate_img2img_iris_3b(params,source,progress_callback=progress)
        return owner._generate_inpaint_iris_3b(params,source,mask,progress_callback=progress)
    first=generate();saved=state(model);report=model._iris_runtime_quantization
    assert first[0].size==(8,12) and first[1]==14 and report["converted"]>0
    assert report["selection"]==selection and report["format"]==RUNTIME_FORMATS[selection]
    assert phases and phases[-1][0][0]==phases[-1][0][1]==report["converted"]
    assert all("Iris weight quantization" in row[1]["phase_label"] for row in phases)
    phases.clear();second=generate()
    assert not phases and model._iris_runtime_quantization is report
    assert np.array_equal(np.asarray(first[0]),np.asarray(second[0]))
    unchanged(model,saved)
    from api.generation_utils import extract_fp8_gemm_info
    assert extract_fp8_gemm_info(owner)
    path=save_model(model,cfg,tmp_path/"runtime.safetensors")
    restored,_=load_model(path,dtype=torch.float32);unchanged(restored,saved)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("selection",list(RUNTIME_FORMATS))
def test_default_persists_and_format_change_requires_reload(monkeypatch,selection):
    owner,model,_=pipeline();warnings=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,**kw:warnings.append((message,kw)))
    owner._generate_txt2img_iris_3b(request()|{"unet_quantization":selection})
    saved=state(model)
    owner._generate_txt2img_iris_3b(request()|{"unet_quantization":None,"width":16,"height":16})
    assert any(row[1]["code"]=="runtime_quantization_persistent" for row in warnings)
    alternative=next(value for value in RUNTIME_FORMATS if value!=selection)
    with pytest.raises(ValueError,match="Reload original Iris"):
        owner._generate_txt2img_iris_3b(request()|{"unet_quantization":alternative})
    unchanged(model,saved)


@pytest.mark.parametrize("format",["int8","int8_convrot","fp8","fp8_e5m2"])
def test_prepared_artifact_keeps_its_stored_function(format,monkeypatch):
    owner,model,_=pipeline();convert_model(model,format);saved=state(model);warnings=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,**kw:warnings.append((message,kw)))
    result=owner._generate_txt2img_iris_3b(request()|{"unet_quantization":"int8"})
    assert result[0].size==(8,12)
    assert not hasattr(model,"_iris_runtime_quantization")
    unchanged(model,saved)
    assert any(row[1]["code"]=="quantization_superseded" for row in warnings)


@pytest.mark.parametrize("selection",list(RUNTIME_FORMATS))
def test_cancelled_conversion_is_atomic_and_retry_works(selection):
    owner,model,_=pipeline();saved=state(model);native_forward=model.t_embedder.forward.__func__
    rng=torch.get_rng_state().clone();parameter_ids=tuple(map(id,model.parameters()))
    def cancel(done,total,clean,**kwargs):
        if kwargs.get("phase_label") and done>=2:owner.cancel_requested=True
    with pytest.raises(IrisCancelled,match="runtime quantization cancelled"):
        owner._generate_txt2img_iris_3b(request()|{"unet_quantization":selection},progress_callback=cancel)
    unchanged(model,saved)
    assert model.t_embedder.forward.__func__ is native_forward
    assert torch.equal(torch.get_rng_state(),rng)
    assert tuple(map(id,model.parameters()))==parameter_ids
    assert not hasattr(model,"_iris_runtime_quantization")
    owner.cancel_requested=False
    assert owner._generate_txt2img_iris_3b(request()|{"unet_quantization":selection})[0].size==(8,12)


@pytest.mark.parametrize("failure",["progress","publish","forward","nonfinite","nonfinite_bias","nonfinite_norm"])
def test_offline_converter_failure_restores_native_state_and_hidden_aliases(monkeypatch,failure):
    from core.models.iris_3b import quantization
    model,_=fixture()
    if failure=="nonfinite":
        target=[layer for layer in model.modules() if isinstance(layer,torch.nn.Linear)
                and layer.in_features%8==0 and layer.out_features%8==0][-1]
        target.weight[0,0]=float("inf")
    if failure=="nonfinite_bias":model.final_layer.linear.bias[0]=float("inf")
    if failure=="nonfinite_norm":
        linear_ids={id(value) for layer in model.modules() if isinstance(layer,torch.nn.Linear)
                    for value in layer.parameters(recurse=False)}
        next(value for value in model.parameters() if id(value) not in linear_ids).reshape(-1)[0]=float("inf")
    saved=state(model);native_forward=model.t_embedder.forward.__func__
    rng=torch.get_rng_state().clone();parameter_ids=tuple(map(id,model.parameters()))
    callback=None
    if failure=="progress":
        def callback(done,path):
            if done==3:raise RuntimeError("injected progress failure")
    elif failure=="publish":
        original=quantization.replace_linear;calls=[]
        def fail(model,path,replacement):
            original(model,path,replacement);calls.append(path)
            if len(calls)==5:raise RuntimeError("injected publication failure")
        monkeypatch.setattr(quantization,"replace_linear",fail)
    elif failure=="forward":
        original=quantization.install_packed_runtime
        def fail(model,dtype):
            original(model,dtype);raise RuntimeError("injected forward publication failure")
        monkeypatch.setattr(quantization,"install_packed_runtime",fail)
    with pytest.raises((RuntimeError,ValueError)):
        convert_model(model,"int8",progress_callback=callback)
    unchanged(model,saved)
    assert model.t_embedder.forward.__func__ is native_forward
    assert torch.equal(torch.get_rng_state(),rng)
    assert tuple(map(id,model.parameters()))==parameter_ids


@pytest.mark.parametrize("format",["int8","int8_convrot","fp8","fp8_e5m2"])
def test_repacking_prepared_weights_is_refused_without_mutation(format):
    model,_=fixture();convert_model(model,format);saved=state(model)
    with pytest.raises(ValueError,match="original floating weights"):convert_model(model,"int8")
    unchanged(model,saved)


@pytest.mark.parametrize("hybrid",[False,True])
@pytest.mark.parametrize("selection",list(RUNTIME_FORMATS))
def test_residual_and_hybrid_runtime_generation_and_restore(tmp_path,hybrid,selection):
    from iris_3b_rewiring_test import fixture as rewired_fixture
    from core.models.iris_3b.residual_unet import restore_topology, stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model,cfg,spec=rewired_fixture()
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec)
    owner=manager();owner.current_model_info={"type":"iris_3b"}
    owner.iris_3b_components.update(transformer=model,config=cfg)
    params=request()|{"width":16,"height":16,"unet_quantization":selection}
    image=owner._generate_txt2img_iris_3b(params)[0]
    assert image.size==(16,16) and np.isfinite(np.asarray(image)).all()
    saved=state(model);path=save_model(model,cfg,tmp_path/"rewired.safetensors")
    loaded,_=load_model(path,dtype=torch.float32);unchanged(loaded,saved)
    assert loaded._residual_unet_spec==model._residual_unet_spec


def test_public_allowed_values_and_unsupported_values_before_mutation():
    import asyncio
    from api.schema_routes import get_arch_capabilities
    from api.arch_capabilities import arch_supports_feature
    payload=asyncio.run(get_arch_capabilities())
    assert "iris_3b" in payload["runtime_int8_archs"]
    assert payload["supported_values"]["iris_3b"]["unet_quantization"]==list(RUNTIME_FORMATS)
    for value in RUNTIME_FORMATS:assert arch_supports_feature("iris_3b","unet_quantization",value)
    owner,model,_=pipeline();saved=state(model)
    for value in ["int4","nf4","int8_convrot","fp8","bad"]:
        assert not arch_supports_feature("iris_3b","unet_quantization",value)
        with pytest.raises(ValueError,match="runtime quantization requires"):
            owner._generate_txt2img_iris_3b(request()|{"unet_quantization":value})
        unchanged(model,saved)


def test_phase_display_failure_does_not_abort_runtime_publication():
    owner,model,_=pipeline()
    def progress(*args,**kwargs):
        if kwargs.get("phase_label"):raise RuntimeError("display unavailable")
    image=owner._generate_txt2img_iris_3b(request()|{"unet_quantization":"int8"},progress_callback=progress)[0]
    assert image.size==(8,12) and model._iris_runtime_quantization["converted"]>0


def test_cancellation_without_display_callback_preserves_native_state(monkeypatch):
    from core.models.ideogram4.vendor import int8_linear
    owner,model,_=pipeline();saved=state(model)
    original=int8_linear.quantize_weight_to_int8
    def cancelled(weight):
        result=original(weight);owner.cancel_requested=True;return result
    monkeypatch.setattr(int8_linear,"quantize_weight_to_int8",cancelled)
    with pytest.raises(IrisCancelled):owner._generate_txt2img_iris_3b(request()|{"unet_quantization":"int8"})
    unchanged(model,saved)
    assert not hasattr(model,"_iris_runtime_quantization")


def test_active_adapter_blocks_packing_before_mutation():
    from core.adapters import LoRALinearLayer
    owner,model,_=pipeline()
    model.t_embedder.mlp[0]=LoRALinearLayer(model.t_embedder.mlp[0],rank=4,alpha=4,lora_name="active")
    saved=state(model)
    assert owner._iris_3b_runtime_int8({"unet_quantization":None}) is None
    with pytest.raises(ValueError,match="before installing adapters"):
        owner._iris_3b_runtime_int8({"unet_quantization":"int8"})
    for key,value in model.state_dict().items():assert torch.equal(saved[key],value.view(torch.uint8))
    assert not hasattr(model,"_iris_runtime_quantization")


@pytest.mark.parametrize("selection",list(RUNTIME_FORMATS))
def test_shared_public_outpaint_canvas_and_exact_preserved_region(selection):
    from core.pipeline import DiffusionPipelineManager
    from api.param_defaults import OUTPAINT_DEFAULTS,image_defaults_for_arch
    owner,model,_=pipeline()
    owner.is_ming_image_01_model=False
    owner._validate_ming_partition_arch=lambda params:None
    owner.generate_inpaint=owner._generate_inpaint_iris_3b
    source=Image.new("RGB",(16,16),(41,79,123))
    params=OUTPAINT_DEFAULTS|image_defaults_for_arch("iris_3b")|request()|{
        "unet_quantization":selection,"canvas_width":32,"canvas_height":32,
        "place_x":8,"place_y":8,"place_width":16,"place_height":16,"denoising_strength":1.}
    image,seed,_=DiffusionPipelineManager.generate_outpaint(owner,params,source)
    assert image.size==(32,32) and seed==14
    assert (params["width"],params["height"])==(32,32)
    assert np.array_equal(np.asarray(image.crop((8,8,24,24))),np.asarray(source))
    assert model._iris_runtime_quantization["selection"]==selection
