"""Independent base/control transfer replay against resident native training."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_network_test import models
from iris_3b_memory_test import cpu_conductor, fused_updates
from core.models.iris_3b.training_memory import block_layers
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.standard_control import IrisStandardControl


@pytest.mark.parametrize("kind", ["lllite", "standard"])
@pytest.mark.parametrize("profile", ["native", "residual", "hybrid"])
@pytest.mark.parametrize("format", [None, "int8_convrot"])
@pytest.mark.parametrize("ring_size", [1, 2])
def test_control_separate_transfer_ownership_matches_resident(kind, profile, format, ring_size,routing=None,skip_state=None):
    torch.manual_seed(53)
    resident=models(profile,True)
    resident.train();resident.activation_checkpointing="full"
    if format:
        from core.models.iris_3b.quantization import convert_model
        convert_model(resident,format)
    if kind=="standard":
        control=IrisStandardControl(resident,input_channels=4,conditioning_channels=5,init_from_base=True)
        control.branch.activation_checkpointing="full"
        with torch.no_grad():
            for module in control.outputs.values():module.weight.normal_(std=.02)
    else:
        control=IrisLLLiteControl(resident,input_channels=4,conditioning_channels=5,rank=3)
        with torch.no_grad():
            for module in control.residuals.values():module.up.weight.normal_(std=.02)
    streamed=deepcopy(resident);other=deepcopy(control)
    conductors=[cpu_conductor(block_layers(streamed),ring_size)]
    if kind=="standard":conductors.append(cpu_conductor(block_layers(other.branch),ring_size))
    for conductor in conductors:conductor.register_hooks()
    resident_grad={};streamed_grad={}
    handles=[]
    def capture(network,destination):
        for name,parameter in network.named_parameters():
            if parameter.requires_grad:
                handles.append(parameter.register_post_accumulate_grad_hook(
                    lambda value,name=name:destination.__setitem__(name,value.grad.detach().clone())))
    capture(control,resident_grad);capture(other,streamed_grad)
    handles.extend(fused_updates(control));handles.extend(fused_updates(other))
    for conductor in conductors:conductor.register_optimizer_hooks()
    from core.models.iris_3b.training_memory import optimizer_partitions
    parameters=[parameter for parameter in other.parameters() if parameter.requires_grad]
    owner=SimpleNamespace(layer_offload_conductor=conductors[0],_layer_offload_conductors=lambda:conductors)
    partitions=optimizer_partitions(owner,parameters)
    flattened=[id(parameter) for group in partitions for parameter in group]
    assert len(flattened)==len(set(flattened))==len(parameters)
    assert set(flattened)=={id(parameter) for parameter in parameters}
    assert not set(flattened).intersection(id(parameter) for parameter in streamed.parameters())
    if kind=="lllite":assert len(partitions)==1
    else:assert len(partitions)==1+len(conductors[1].swappable)
    frozen={name:value.clone() for name,value in resident.state_dict().items()}
    identities=[id(parameter) for parameter in other.parameters()]
    initial=deepcopy(control.state_dict())
    try:
        for step in range(2):
            resident_grad.clear();streamed_grad.clear()
            pixels=torch.randn(2,3,16,24);condition=torch.rand(2,4,16,24)
            text=torch.randn(2,8,2,32);time=torch.tensor([200.,600.])
            mask=torch.tensor([[1]*6+[0]*2,[1]*8])
            left=pixels.clone().requires_grad_();right=pixels.clone().requires_grad_()
            lc=condition.clone().requires_grad_();rc=condition.clone().requires_grad_()
            lt=text.clone().requires_grad_();rt=text.clone().requires_grad_()
            kept=torch.arange(0,24,2) if routing is not None else None
            route=dict(tread_config=routing,tread_indices=kept) if routing is not None else {}
            if skip_state is not None:
                eligible=[i for i in range(len(resident.blocks)) if routing is None or not routing['start_block']<=i<routing['end_block']]
                route.update(block_skip_config=dict(skip_rate=.35,protect_start=0,protect_end=0),block_skip_state=(skip_state,eligible))
            expected=resident(left,time,lt,y_mask=mask,control_context=control.context(lc,strength=1.),**route).x
            actual=streamed(right,time,rt,y_mask=mask,control_context=other.context(rc,strength=1.),**route).x
            torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
            expected.square().mean().backward();actual.square().mean().backward()
            for conductor in conductors:conductor.finish_backward();conductor.flush()
            assert all(not conductor.engine.active and not conductor._backward_seen and not conductor._recompute_seen for conductor in conductors)
            assert resident_grad.keys()==streamed_grad.keys()
            if skip_state is None:assert len(resident_grad)==sum(parameter.requires_grad for parameter in control.parameters())
            else:
                for name,p in control.named_parameters():
                    if any(name.startswith(prefix) for i,skipped in enumerate(skip_state) if skipped
                        for prefix in (f"branch.blocks.{i}.",f"outputs.blocks__{i}.",f"residuals.blocks__{i}__")):
                        assert name not in resident_grad and torch.equal(p,initial[name]),name
            for name in resident_grad:
                torch.testing.assert_close(streamed_grad[name],resident_grad[name],rtol=1e-5,atol=1e-7,msg=name)
            for a,b in [(left,right),(lc,rc),(lt,rt)]:
                torch.testing.assert_close(b.grad,a.grad,rtol=1e-5,atol=1e-7)
            for (name,a),(_,b) in zip(control.named_parameters(),other.named_parameters()):
                torch.testing.assert_close(b,a,rtol=1e-6,atol=1e-7,msg=name)
            for name,value in frozen.items():
                assert torch.equal(resident.state_dict()[name],value),name
                assert torch.equal(streamed.state_dict()[name],value),name
            assert [id(parameter) for parameter in other.parameters()]==identities
            assert all(parameter.grad is None for parameter in streamed.parameters())
    finally:
        for handle in handles:handle.remove()
        for conductor in conductors:conductor.cleanup()


def test_optimizer_partition_refuses_overlapping_stream_ownership():
    from core.models.iris_3b.training_memory import optimizer_partitions
    parameter=torch.nn.Parameter(torch.ones(2))
    layer=torch.nn.ParameterList([parameter])
    first=SimpleNamespace(swappable=(0,),layers=[layer])
    second=SimpleNamespace(swappable=(0,),layers=[layer])
    owner=SimpleNamespace(_layer_offload_conductors=lambda:(first,second))
    with pytest.raises(ValueError,match="multiple mutable blocks"):
        optimizer_partitions(owner,[parameter])


@pytest.mark.parametrize("kind", ["lllite", "standard"])
def test_real_control_grouped_updates_artifacts_and_resume(tmp_path, monkeypatch, kind):
    from iris_3b_full_trainer_test import setup
    from iris_3b_control_trainer_test import make
    from core.training.ops import iris_3b_ops
    donor,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");donor.cleanup()
    def trainer(resume=None):
        return make(root,tmp_path/"control/run","outpaint",resume,controlnet_type=kind,
            train_config={"text_encoding_mode":"pre_encoded_cache","gradient_checkpointing":True})
    def attach(owner):
        conductors=[cpu_conductor(block_layers(owner.transformer),2)]
        if kind=="standard":conductors.append(cpu_conductor(block_layers(owner.controlnet.branch),2))
        for conductor in conductors:conductor.register_hooks()
        owner.layer_offload_conductor=conductors[0]
        owner._layer_offload_conductors=lambda:conductors
        owner.blocks_to_swap=conductors[0].blocks_to_swap
        owner.num_optimizer_groups=1+len(conductors[-1].swappable)
        return conductors
    options=dict(num_epochs=3,batch_size=1,max_grad_norm=0,multi_noise_timesteps=1,
        save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",optimizer_type="adamw")
    owner=trainer();conductors=attach(owner)
    frozen={name:value.clone() for name,value in owner.transformer.state_dict().items()}
    try:
        owner.train([data],total_steps=2,**options)
        assert owner.fused_optimizer_groups is not None
        states=deepcopy([optimizer.state_dict() for optimizer in owner.fused_optimizer_groups.optimizers])
        assert all(state["state"] for state in states)
        assert (owner.output_dir/"run_step_000002_optimizer.pt").is_file()
        if kind=="standard":assert conductors[1].engine.stats().d2h_bytes>0
        for name,value in frozen.items():assert torch.equal(owner.transformer.state_dict()[name],value),name
        resumed=trainer("latest");attach(resumed)
        seen=[];original=iris_3b_ops.train_step
        def record(current,ctx):
            if not seen:
                actual=[optimizer.state_dict() for optimizer in current.fused_optimizer_groups.optimizers]
                assert len(actual)==len(states)
                for expected,restored in zip(states,actual):
                    assert expected["state"].keys()==restored["state"].keys()
                    for index,entry in expected["state"].items():
                        for key,value in entry.items():
                            if torch.is_tensor(value):torch.testing.assert_close(restored["state"][index][key],value,rtol=0,atol=0)
                            else:assert restored["state"][index][key]==value
            seen.append(ctx)
            return original(current,ctx)
        monkeypatch.setattr(iris_3b_ops,"train_step",record)
        try:
            resumed.train([data],total_steps=3,resume_from_checkpoint="latest",**options)
            assert len(seen)==1
            assert (resumed.output_dir/"run_step_000003.safetensors").is_file()
            for name,value in frozen.items():assert torch.equal(resumed.transformer.state_dict()[name],value),name
        finally:resumed.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("offload", [None, "blocking", "pinned"])
def test_frozen_eval_control_base_replays_only_when_requested(tmp_path, monkeypatch, checkpointing, offload):
    from iris_3b_full_trainer_test import setup
    from iris_3b_control_trainer_test import make
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    owner=make(root,tmp_path/"control/run","outpaint",train_config={"gradient_checkpointing":checkpointing,
        "cpu_offload_checkpointing":offload=="blocking","async_cpu_offload_checkpointing":offload=="pinned"})
    calls=[]
    handle=owner.transformer.blocks[0].register_forward_pre_hook(lambda *args:calls.append(1))
    try:
        assert not owner.transformer.training
        assert all(not parameter.requires_grad for parameter in owner.transformer.parameters())
        image=torch.randn(1,3,32,32)
        condition=torch.rand(1,4,32,32)
        text=torch.randn(1,8,2,32);time=torch.tensor([400.])
        def forward():
            return owner.transformer(image,time,text,y_mask=torch.ones(1,8,dtype=torch.long),
                control_context=owner.controlnet.context(condition,strength=1.)).x
        forward().square().mean().backward()
        assert len(calls)==(2 if checkpointing else 1)
        assert any(parameter.grad is not None for parameter in owner.controlnet.parameters())
        assert all(parameter.grad is None for parameter in owner.transformer.parameters())
        calls.clear()
        with torch.no_grad():forward()
        assert len(calls)==1
    finally:
        handle.remove();owner.cleanup()


@pytest.mark.parametrize("kind", ["lllite", "standard"])
@pytest.mark.parametrize("groups", [False, True])
@pytest.mark.parametrize("format", [None, "int8_convrot"])
def test_public_control_swap_constructor_update_sample_and_resume(tmp_path, monkeypatch, kind, groups, format,routing=None):
    from iris_3b_full_trainer_test import setup
    from iris_3b_control_trainer_test import make
    from core.models.iris_3b import training_memory
    from core.models.iris_3b.loader import inspect_package
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    if format:
        from core.models.iris_3b.loader import load_model,save_model
        from core.models.iris_3b.quantization import convert_model
        model,config=load_model(root,dtype=torch.float32)
        convert_model(model,format);save_model(model,config,root)
    cfg=inspect_package(root)[0].model
    count=cfg.depth+cfg.pixel.depth;swapped=count-1
    validate=training_memory.validate_configuration
    def cpu_validation(owner,config):
        proxy=SimpleNamespace(**vars(owner));proxy.device="cuda"
        validate(proxy,config)
    monkeypatch.setattr(training_memory,"validate_configuration",cpu_validation)
    created=[]
    def conductor(**kwargs):
        assert kwargs["blocks_to_swap"]==len(kwargs["layers"])-1
        value=cpu_conductor(kwargs["layers"],kwargs["ring_size"])
        created.append(value)
        return value
    monkeypatch.setattr("core.memory_management.LayerOffloadConductor",conductor)
    optimizer="adafactor" if kind=="standard" and not groups else "adamw"
    def trainer(resume=None):
        return make(root,tmp_path/"control/run","outpaint",resume,controlnet_type=kind,
            blocks_to_swap=swapped,num_optimizer_groups=count if groups else 0,unet_lr=2e-4,
            train_config={"gradient_checkpointing":True,"block_swap_h2d_only":False,"optimizer":optimizer,**(routing or {})})
    options=dict(num_epochs=3,batch_size=1,max_grad_norm=0,multi_noise_timesteps=1,
        save_every_n_steps=1,sample_every_n_steps=1,sample_prompts=[{"positive":"red fox"}],
        sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode="cpu_prefetch",
        latent_encoding_mode="onthefly_gpu",optimizer_type=optimizer)
    reference=None;reference_rng=None
    if routing is not None:
        resident=make(root,tmp_path/"resident/run","outpaint",controlnet_type=kind,unet_lr=2e-4,
            train_config={"gradient_checkpointing":True,"optimizer":optimizer,**routing})
        try:
            resident.train([data],total_steps=3,**options)
            reference=deepcopy(resident.controlnet.state_dict());reference_rng=torch.random.get_rng_state()
        finally:resident.cleanup()
    owner=trainer()
    assert len(owner._layer_offload_conductors())==(2 if kind=="standard" else 1)
    frozen={name:value.clone() for name,value in owner.transformer.state_dict().items()}
    try:
        owner.train([data],total_steps=2,**options)
        assert (owner.fused_optimizer_groups is not None)==groups
        if groups:
            assert all(optimizer.param_groups[0]["lr"]==owner.unet_lr for optimizer in owner.fused_optimizer_groups.optimizers)
        assert (owner.output_dir/"run_step_000002.safetensors").is_file()
        assert list((owner.output_dir/"samples").glob("*.webp"))
        assert all(value._closed for value in created)
        for name,value in frozen.items():assert torch.equal(owner.transformer.state_dict()[name],value),name
        resumed=trainer("latest")
        try:
            resumed.train([data],total_steps=3,resume_from_checkpoint="latest",**options)
            assert (resumed.output_dir/"run_step_000003.safetensors").is_file()
            for name,value in frozen.items():assert torch.equal(resumed.transformer.state_dict()[name],value),name
            if reference is not None:
                assert torch.equal(torch.random.get_rng_state(),reference_rng)
                for name,value in reference.items():
                    torch.testing.assert_close(resumed.controlnet.state_dict()[name],value,rtol=2e-5,atol=1e-6 if optimizer=="adafactor" else 3e-7,msg=lambda details,name=name:f"{name}: {details}")
            assert all(value._closed for value in created)
        finally:resumed.cleanup()
    finally:owner.cleanup()


def test_branch_swap_initialization_failure_releases_base_hooks(tmp_path, monkeypatch):
    from iris_3b_full_trainer_test import setup
    from iris_3b_control_trainer_test import make
    from core.models.iris_3b import training_memory
    from core.models.iris_3b.loader import inspect_package
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    cfg=inspect_package(root)[0].model;count=cfg.depth+cfg.pixel.depth
    validate=training_memory.validate_configuration
    def cpu_validation(owner,config):
        proxy=SimpleNamespace(**vars(owner));proxy.device="cuda";validate(proxy,config)
    monkeypatch.setattr(training_memory,"validate_configuration",cpu_validation)
    created=[]
    def factory(**kwargs):
        if created:raise RuntimeError("branch allocation failure")
        conductor=cpu_conductor(kwargs["layers"],kwargs["ring_size"])
        created.append(conductor);return conductor
    monkeypatch.setattr("core.memory_management.LayerOffloadConductor",factory)
    with pytest.raises(RuntimeError,match="branch allocation failure"):
        make(root,tmp_path/"control/run","outpaint",controlnet_type="standard",
             blocks_to_swap=count-1,num_optimizer_groups=count)
    assert len(created)==1 and created[0]._closed
    assert not created[0].hook_handles
