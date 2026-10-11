"""Real block AOT graphs, request composition and compiler failure ownership."""
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_generation_test import manager,request
from iris_3b_generation_memory_test import cpu_transport,settings as swap_settings
from iris_3b_control_job_api_test import client,png
from core.models.iris_3b.generation_compile import generation_compile
from core.models.iris_3b.training_memory import block_layers


@pytest.fixture
def aot(monkeypatch):
    from torch._dynamo.backends.registry import lookup_backend
    native=torch.compile;backend=lookup_backend("aot_eager")
    graphs=[];calls=[];executions=[]
    def compiler(fn,**options):
        calls.append((fn,options))
        def counted(graph,inputs):
            graphs.append((type(fn.__self__).__name__,graph))
            return backend(graph,inputs)
        compiled=native(fn,backend=counted,dynamic=options["dynamic"])
        def execute(*args,**kwargs):
            executions.append(type(fn.__self__).__name__)
            return compiled(*args,**kwargs)
        return execute
    monkeypatch.setattr(torch,"compile",compiler)
    warnings=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,code=None:warnings.append((message,code)))
    try:yield graphs,calls,warnings,executions
    finally:torch._dynamo.reset()


@pytest.mark.parametrize("profile,packed",[("native",None),("residual",None),("hybrid",None),("native","int8_convrot"),("native","fp8")])
def test_real_aot_main_and_pixel_solver_geometry_and_restoration(aot,profile,packed):
    owner=manager()
    if profile!="native":
        from iris_3b_rewiring_test import fixture
        from core.models.iris_3b.residual_unet import restore_topology,stream_widths
        from core.rewiring.hybrid_spec import default_hybrid_spec
        model,cfg,spec=fixture()
        restore_topology(model,spec if profile=="residual" else default_hybrid_spec(spec,stream_widths(cfg.model)))
        owner.iris_3b_components.update(transformer=model,config=cfg)
    model=owner.iris_3b_components["transformer"]
    if packed:
        from core.models.iris_3b.quantization import convert_model
        convert_model(model,packed)
    keys=list(model.state_dict());ids=[id(p) for p in model.parameters()]
    before={name:value.clone() for name,value in model.state_dict().items()}
    for width in (24,32):
        params=request()|dict(width=width,height=16,steps=2,sampler="heun",attention_type="native",loop_decode="none")
        expected=owner._generate_txt2img_iris_3b(params)[0]
        actual=owner._generate_txt2img_iris_3b(params|dict(use_torch_compile=True))[0]
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        assert all("forward" not in block.__dict__ for block in block_layers(model))
    graphs,calls,warnings,executions=aot
    assert graphs and len(calls)==2*len(block_layers(model))
    assert {kind for kind,_ in graphs}=={type(block).__name__ for block in block_layers(model)}
    assert all(options==dict(dynamic=None,options={"triton.cudagraphs":False}) for _,options in calls)
    assert not any(code=="iris_compile_fallback" for _,code in warnings),warnings
    assert list(model.state_dict())==keys and [id(p) for p in model.parameters()]==ids
    assert all(torch.equal(value,model.state_dict()[name]) for name,value in before.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("failure",["setup","forward"])
@pytest.mark.parametrize("index",[0,1,2])
def test_compiler_failure_retries_eager_once_preserves_rng_and_next_request(monkeypatch,failure,index):
    from torch._dynamo.exc import Unsupported
    owner=manager();model=owner.iris_3b_components["transformer"]
    params=request()|dict(loop_decode="none",attention_type="native")
    expected=owner._generate_txt2img_iris_3b(params)[0]
    calls=[];executed=[];warnings=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,code=None:warnings.append((message,code)))
    def compiler(fn,**options):
        current=len(calls);calls.append(current)
        torch.rand(11)
        if failure=="setup" and current==index:raise RuntimeError("compiler setup")
        def compiled(*args,**kwargs):
            executed.append(current)
            result=fn(*args,**kwargs)
            if failure=="forward" and current==index:
                torch.rand(13)
                raise Unsupported("compiled forward")
            return result
        return compiled
    monkeypatch.setattr(torch,"compile",compiler)
    saved=torch.get_rng_state().clone()
    actual=owner._generate_txt2img_iris_3b(params|dict(use_torch_compile=True))[0]
    assert torch.equal(torch.get_rng_state(),saved)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert len(warnings)==1 and warnings[0][1]=="iris_compile_fallback"
    if failure=="forward":assert executed==list(range(index+1))
    assert all("forward" not in block.__dict__ for block in block_layers(model))
    monkeypatch.setattr(torch,"compile",lambda fn,**options:fn)
    warnings.clear()
    torch.testing.assert_close(owner._generate_txt2img_iris_3b(params|dict(use_torch_compile=True))[0],expected,rtol=0,atol=0)
    assert warnings==[]


@pytest.mark.parametrize("error",[RuntimeError("native model failure"),ValueError("bad tensor"),KeyboardInterrupt()])
def test_noncompiler_errors_propagate_restore_original_instance_forward(monkeypatch,error):
    model=manager().iris_3b_components["transformer"]
    block=block_layers(model)[0];original=block.forward
    def preexisting(*args,**kwargs):return original(*args,**kwargs)
    block.forward=preexisting
    def compiler(fn,**options):
        def compiled(*args,**kwargs):raise error
        return compiled
    monkeypatch.setattr(torch,"compile",compiler)
    warnings=[]
    with pytest.raises(type(error)):
        with generation_compile(model,{"use_torch_compile":True},"cpu",warn=lambda *args:warnings.append(args)):
            block()
    assert block.forward is preexisting and warnings==[]
    assert all("forward" not in b.__dict__ for b in block_layers(model)[1:])


def test_compile_cancellation_after_first_kernel_cleans_before_next_block(monkeypatch):
    from core.models.iris_3b.runtime import IrisCancelled
    owner=manager();model=owner.iris_3b_components["transformer"]
    calls=[]
    def compiler(fn,**options):
        def compiled(*args,**kwargs):
            calls.append(fn);result=fn(*args,**kwargs);owner.cancel_requested=True
            return result
        return compiled
    monkeypatch.setattr(torch,"compile",compiler)
    with pytest.raises(IrisCancelled):owner._generate_txt2img_iris_3b(request()|dict(use_torch_compile=True,attention_type="native"))
    assert len(calls)==1 and all("forward" not in block.__dict__ for block in block_layers(model))
    assert all(p.device.type=="cpu" for p in model.parameters())


def test_compile_real_frozen_conductor_cpu_transport(aot,cpu_transport):
    owner=manager();model=owner.iris_3b_components["transformer"]
    expected=owner._generate_txt2img_iris_3b(request()|dict(attention_type="native",loop_decode="none"))[0]
    actual=owner._generate_txt2img_iris_3b(request()|swap_settings()|dict(use_torch_compile=True,attention_type="native",loop_decode="none"))[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert aot[0] and not any(code=="iris_compile_fallback" for _,code in aot[2])
    assert len(cpu_transport)==1 and cpu_transport[0]._closed and not hasattr(model,"_block_offloader")
    assert all(not block._forward_hooks and not block._forward_pre_hooks for block in block_layers(model))


@pytest.mark.parametrize("options",[dict(nag_enable=True,nag_scale=2.),dict(fbcache_enable=True,fbcache_threshold=1e6,fbcache_warmup_steps=2),dict(spectrum_enable=True,spectrum_warmup_steps=2,spectrum_window_size=4,spectrum_flex_window=0.,spectrum_tail=.15,spectrum_max_cache=4)])
def test_real_aot_dynamic_attention_and_forecast_compositions(aot,options):
    from iris_3b_fbcache_test import trained
    owner=trained(manager());params=request()|dict(steps=20 if options.get("spectrum_enable") else 12 if options.get("fbcache_enable") else 4,attention_type="native",loop_decode="none")|options
    calls=[]
    handle=owner.iris_3b_components["transformer"].register_forward_pre_hook(lambda *args:calls.append(1))
    try:
        eager_work=[]
        probe=owner.iris_3b_components["transformer"].blocks[-1].attn_proj.register_forward_pre_hook(lambda *args:eager_work.append(1))
        try:expected=owner._generate_txt2img_iris_3b(params)[0]
        finally:probe.remove()
        count=len(calls);calls.clear()
        if options.get("fbcache_enable"):assert 0<len(eager_work)<params["steps"]
        actual=owner._generate_txt2img_iris_3b(params|dict(use_torch_compile=True))[0]
        assert len(calls)==count
        if options.get("spectrum_enable"):assert count<params["steps"]
        if options.get("fbcache_enable"):
            assert aot[3].count(type(owner.iris_3b_components["transformer"].blocks[-1]).__name__)<params["steps"]
    finally:handle.remove()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert aot[0] and not any(code=="iris_compile_fallback" for _,code in aot[2])


def test_public_compile_model_capability_and_refusal_without_mutation(monkeypatch):
    from core.models.iris_3b.generation_compile import validate
    from api.arch_capabilities import ARCH_UNSUPPORTED
    assert "use_torch_compile" not in ARCH_UNSUPPORTED["iris_3b"]
    assert not validate({}) and validate({"use_torch_compile":True})
    owner=manager()
    monkeypatch.setattr(torch,"compile",lambda *args,**kwargs:pytest.fail("invalid preflight reached compiler"))
    for bad in (None,0,1,"true"):
        with pytest.raises(ValueError,match="boolean"):owner._generate_txt2img_iris_3b(request()|dict(use_torch_compile=bad))
    assert owner.iris_3b_components["text_encoder"].moves==[]


def test_actual_multipart_compile_fallback_publishes_warning_and_image(client,monkeypatch):
    connection,sessions,pipeline,_=client
    monkeypatch.setattr(torch,"compile",lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError("missing compiler")))
    response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=8,height=12,steps=2,attention_type="native",seed=14,use_torch_compile="true",preview_enabled="false"))
    assert response.status_code==200,response.text
    assert len([entry for entry in response.json()["warnings"] if entry["code"]=="iris_compile_fallback"])==1
    from database.models import GeneratedImage
    with sessions() as db:assert db.query(GeneratedImage).count()==1
    assert all("forward" not in block.__dict__ for block in block_layers(pipeline.iris_3b_components["transformer"]))


@pytest.mark.parametrize("operation",["txt2img","img2img","inpaint","outpaint"])
def test_all_public_image_operations_reach_block_compiler(client,monkeypatch,operation):
    from PIL import Image
    connection,sessions,pipeline,_=client
    called=[]
    def compiler(fn,**options):
        def compiled(*args,**kwargs):called.append(fn);return fn(*args,**kwargs)
        return compiled
    monkeypatch.setattr(torch,"compile",compiler)
    data=dict(prompt="fox",width=8,height=12,steps=2,seed=14,attention_type="native",use_torch_compile="true",preview_enabled="false")
    files=None
    if operation!="txt2img":files={"image":("source.png",png(Image.new("RGB",(8,12),(40,70,110))),"image/png")}
    if operation=="inpaint":files["mask"]=("mask.png",png(Image.new("L",(8,12),255)),"image/png")
    if operation=="outpaint":
        data.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,place_width=32,place_height=32)
    response=connection.request("POST","/api/v1/generate/"+operation,data=data,files=files)
    assert response.status_code==200,response.text
    assert called and not any(entry["code"]=="iris_compile_fallback" for entry in response.json()["warnings"])
    from config.settings import settings
    from pathlib import Path
    with Image.open(Path(settings.outputs_dir)/response.json()["image"]["filename"]) as image:
        assert image.size==((64,64) if operation=="outpaint" else (8,12))
    from database.models import GeneratedImage
    with sessions() as db:assert db.query(GeneratedImage).count()==1
    assert all("forward" not in block.__dict__ for block in block_layers(pipeline.iris_3b_components["transformer"]))


def test_real_aot_style_guide_and_control_hooks_preserve_composed_target(tmp_path,monkeypatch,aot):
    from iris_3b_control_generation_test import setup
    from iris_3b_style_generation_test import entry,trained
    from iris_3b_reference_guide_test import guide
    owner,control_manager,controls=setup(tmp_path,monkeypatch);trained(owner)
    params=request()|dict(steps=3,sampler="heun",attention_type="native",loop_decode="none",
        style_transfers=[entry()],controlnets=controls+[guide()])
    expected=owner._generate_txt2img_iris_3b(params)[0]
    actual=owner._generate_txt2img_iris_3b(params|dict(use_torch_compile=True))[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert aot[0] and not any(code=="iris_compile_fallback" for _,code in aot[2]),aot[2]
    model=owner.iris_3b_components["transformer"]
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())
    assert all("forward" not in block.__dict__ for block in block_layers(model))


def test_real_aot_scheduled_adapter_activation_and_teardown(tmp_path,aot):
    from iris_3b_training_test import fixture
    from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
    trainer,_,_,_=fixture();adapter=Iris3BLoRAAdapter(trainer,4,6,torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    with torch.no_grad():
        for layer in layers.values():
            for tensor in layer.branch_tensors().values():tensor.uniform_(-.1,.1)
    path=tmp_path/"scheduled.safetensors";adapter.save_checkpoint(layers,1,1,path)
    owner=manager();model=owner.iris_3b_components["transformer"]
    before={name:module for name,module in model.named_modules()}
    params=request()|dict(steps=4,attention_type="native",loop_decode="none",loras=[dict(path=str(path),strength=.8,step_range=[250,750])])
    expected=owner._generate_txt2img_iris_3b(params)[0]
    actual=owner._generate_txt2img_iris_3b(params|dict(use_torch_compile=True))[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert aot[0] and not any(code=="iris_compile_fallback" for _,code in aot[2]),aot[2]
    assert all(dict(model.named_modules())[name] is module for name,module in before.items())
    assert all("forward" not in block.__dict__ for block in block_layers(model))


def test_default_generation_never_invokes_compiler(monkeypatch):
    monkeypatch.setattr(torch,"compile",lambda *args,**kwargs:pytest.fail("default invoked compiler"))
    assert manager()._generate_txt2img_iris_3b(request())[0].size==(8,12)


@pytest.mark.parametrize("phase",["setup","forward"])
def test_cancel_during_compiler_failure_precedes_warning_and_eager_retry(monkeypatch,phase):
    from torch._dynamo.exc import Unsupported
    from core.models.iris_3b.runtime import IrisCancelled
    owner=manager();model=owner.iris_3b_components["transformer"]
    warnings=[];executed=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda *args,**kwargs:warnings.append(args))
    def compiler(fn,**options):
        if phase=="setup":
            owner.cancel_requested=True
            raise RuntimeError("cancelled setup")
        def compiled(*args,**kwargs):
            executed.append(1);owner.cancel_requested=True
            raise Unsupported("cancelled compiler")
        return compiled
    monkeypatch.setattr(torch,"compile",compiler)
    with pytest.raises(IrisCancelled):owner._generate_txt2img_iris_3b(request()|dict(use_torch_compile=True))
    assert executed==([] if phase=="setup" else [1]) and warnings==[]
    assert all("forward" not in block.__dict__ for block in block_layers(model))


def test_official_block_counts_compile_every_block_again_on_next_request(monkeypatch):
    from dataclasses import replace
    from iris_3b_native_test import tiny_config,IrisDiT
    native=torch.compile;owner=manager();cfg=tiny_config()
    cfg.model.depth=24;cfg.model.dual_depth=8;cfg.model.pixel=replace(cfg.model.pixel,depth=4)
    model=IrisDiT(cfg.model);torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    owner.iris_3b_components.update(transformer=model,config=cfg)
    codes=[];graphs=[];warnings=[]
    def compiler(fn,**options):
        code=fn.__func__.__code__;codes.append(code)
        def backend(graph,inputs):
            graphs.append(code)
            return graph.forward
        return native(fn,backend=backend,dynamic=options["dynamic"])
    monkeypatch.setattr(torch,"compile",compiler)
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,code=None:warnings.append((message,code)))
    params=request()|dict(steps=1,attention_type="native",loop_decode="none")
    try:
        expected=owner._generate_txt2img_iris_3b(params)[0]
        for _ in range(2):
            actual=owner._generate_txt2img_iris_3b(params|dict(use_torch_compile=True))[0]
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        assert len(codes)==56 and len({id(code) for code in codes})==56
        assert {id(code) for code in codes}=={id(code) for code in graphs}
        assert warnings==[] and all("forward" not in block.__dict__ for block in block_layers(model))
    finally:torch._dynamo.reset()
    assert not torch.cuda.is_initialized()
