"""Real frozen conductor/CPU transport oracle; physical CUDA acceptance is separate."""
import pytest
import torch
from core.models.iris_3b import generation_memory as memory
from iris_3b_generation_test import manager, request
from iris_3b_full_trainer_test import cpu_threads


def settings(**kw):
    return dict(enable_block_swap=True,blocks_to_swap=1,use_pinned_memory=False,
                block_swap_h2d_only=False,block_swap_ring_size=2)|kw


@pytest.mark.parametrize("key,value",[("enable_block_swap",1),("blocks_to_swap",True),
    ("blocks_to_swap",-1),("blocks_to_swap",999),("use_pinned_memory",1),
    ("block_swap_h2d_only",1),("block_swap_ring_size",0),("block_swap_ring_size",True)])
def test_preflight_rejects_invalid_settings_before_staging(key,value):
    model=manager().iris_3b_components["transformer"]
    with pytest.raises(ValueError):memory.validate(model,settings(**{key:value}),"cuda")
    assert all(p.device.type=="cpu" for p in model.parameters())
    assert not hasattr(model,"_block_offloader")


def test_cpu_requires_explicit_disabled_or_zero_swap():
    model=manager().iris_3b_components["transformer"]
    with pytest.raises(ValueError,match="requires CUDA"):memory.validate(model,settings(),"cpu")
    memory.validate(model,settings(blocks_to_swap=0),"cpu")
    memory.validate(model,settings(enable_block_swap=False,blocks_to_swap=999),"cpu")


@pytest.fixture
def cpu_transport(monkeypatch):
    import core.memory_management.frozen_module_offload_conductor as shared
    from core.memory_management.offload_transfer_engine import FrozenSequentialTransferEngine
    monkeypatch.setattr(memory,"require_cuda",lambda device:None)
    original_stage=shared._FrozenBundleStore.stage_unmanaged
    def stage(store,root):
        device=store.device;store.device=torch.device("cpu")
        try:return original_stage(store,root)
        finally:store.device=device
    monkeypatch.setattr(shared._FrozenBundleStore,"stage_unmanaged",stage)
    monkeypatch.setattr(shared,"FrozenSequentialTransferEngine",
        lambda **kw:FrozenSequentialTransferEngine(**(kw|dict(device=torch.device("cpu")))))
    conductors=[]
    def factory(**kw):
        conductor=shared.FrozenModuleOffloadConductor(**(kw|dict(device=torch.device("cuda"))))
        conductors.append(conductor)
        return conductor
    monkeypatch.setattr(memory,"conductor_factory",factory)
    return conductors


@pytest.mark.parametrize("ring",[1,2,3])
@pytest.mark.parametrize("h2d",[False,True])
def test_public_generation_real_conductor_matches_resident_and_cleans_up(cpu_transport,ring,h2d):
    instance=manager();model=instance.iris_3b_components["transformer"]
    expected=instance._generate_txt2img_iris_3b(request())[0].tobytes()
    before={key:value.clone() for key,value in model.state_dict().items()}
    params=request()|settings(blocks_to_swap=len(memory.block_layers(model))-1,
                              block_swap_ring_size=ring,block_swap_h2d_only=h2d)
    for _ in range(2):
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==expected
        assert not hasattr(model,"_block_offloader")
        assert all(not block._forward_hooks and not block._forward_pre_hooks for block in memory.block_layers(model))
        assert all(torch.equal(before[key],value) for key,value in model.state_dict().items())
    assert len(cpu_transport)==2 and all(c._closed for c in cpu_transport)


def test_suspend_rebuild_and_exception_restore_real_backings(cpu_transport):
    model=manager().iris_3b_components["transformer"]
    before={key:value.clone() for key,value in model.state_dict().items()}
    with pytest.raises(RuntimeError,match="request failure"):
        with memory.ModelPlacement(model,settings(),"cpu") as placement:
            placement.stage();assert placement.active
            assert placement.suspend();assert not placement.active
            assert not hasattr(model,"_block_offloader")
            placement.stage();assert placement.active
            raise RuntimeError("request failure")
    assert len(cpu_transport)==2 and all(c._closed for c in cpu_transport)
    assert not hasattr(model,"_block_offloader")
    assert all(torch.equal(before[key],value) for key,value in model.state_dict().items())


def test_partial_hook_registration_failure_is_cleaned(cpu_transport,monkeypatch):
    import core.memory_management.frozen_module_offload_conductor as shared
    original=shared.FrozenModuleOffloadConductor.register_hooks
    def fail(conductor):
        original(conductor)
        raise RuntimeError("prime failure")
    monkeypatch.setattr(shared.FrozenModuleOffloadConductor,"register_hooks",fail)
    model=manager().iris_3b_components["transformer"]
    with pytest.raises(RuntimeError,match="prime failure"):
        with memory.ModelPlacement(model,settings(),"cpu") as placement:placement.stage()
    assert cpu_transport[0]._closed and not hasattr(model,"_block_offloader")
    assert all(not block._forward_hooks and not block._forward_pre_hooks for block in memory.block_layers(model))

@pytest.mark.parametrize("topology",["native","residual","hybrid"])
@pytest.mark.parametrize("format",[None,"int8","int8_convrot","fp8","fp8_e5m2"])
def test_rewired_and_packed_blocks_preserve_output_and_raw_bytes(cpu_transport,topology,format):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.iris_3b.quantization import convert_model
    model,cfg,spec=fixture()
    if topology!="native":
        if topology=="hybrid":spec=default_hybrid_spec(spec,stream_widths(cfg.model))
        restore_topology(model,spec)
    if format is not None:convert_model(model,format)
    instance=manager();instance.iris_3b_components.update(transformer=model,config=cfg)
    params=request()|dict(width=16,height=16)
    expected=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    before={key:value.view(torch.uint8).clone() for key,value in model.state_dict().items()}
    result=instance._generate_txt2img_iris_3b(params|settings(blocks_to_swap=6))[0]
    assert result.tobytes()==expected
    assert all(torch.equal(before[key],value.view(torch.uint8)) for key,value in model.state_dict().items())
    assert not hasattr(model,"_block_offloader")


def test_public_cancel_and_forward_failure_release_hooks(cpu_transport):
    from core.models.iris_3b.runtime import IrisCancelled
    instance=manager();model=instance.iris_3b_components["transformer"]
    expected=instance._generate_txt2img_iris_3b(request())[0].tobytes()
    def cancel(index,total):instance.cancel_requested=True
    with pytest.raises(IrisCancelled):instance._generate_txt2img_iris_3b(request()|settings(),step_callback=cancel)
    instance.cancel_requested=False
    def fail(module,args):raise RuntimeError("block failure")
    handle=model.pixel_blocks[-1].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError,match="block failure"):
            instance._generate_txt2img_iris_3b(request()|settings())
    finally:handle.remove()
    assert all(c._closed for c in cpu_transport)
    assert not hasattr(model,"_block_offloader")
    assert all(not b._forward_hooks and not b._forward_pre_hooks for b in memory.block_layers(model))
    assert instance._generate_txt2img_iris_3b(request()|settings())[0].tobytes()==expected
