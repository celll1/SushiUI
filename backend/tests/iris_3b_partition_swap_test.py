"""Region gradients reach one ordinary optimizer through mutable CPU rings."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_memory_test import cpu_conductor
from core.models.iris_3b.training_memory import block_layers
from core.models.iris_3b.partition_memory import accumulated_blocks


def attach_region_conductors(monkeypatch,ring):
    import iris_3b_partition_repa_test as cases
    original=cases.fixture;owners=[];active=[]
    def fixture():
        owner,*rest=original();owners.append(owner)
        def resolve():
            if not active:
                roots=[owner.transformer]
                branch=getattr(getattr(owner,'controlnet',None),'branch',None)
                if branch is not None:
                    owner.controlnet.enable_gradient_checkpointing()
                    roots.append(branch)
                for model in roots:
                    conductor=cpu_conductor(block_layers(model),ring)
                    conductor.register_hooks();model._layer_offload_conductor=conductor
                    from core.models.iris_3b.checkpointing import configure
                    configure(model,dict(blocks_to_swap=conductor.blocks_to_swap))
                    model._iris_control_checkpoint_replay=True
                    active.append(conductor)
            return active
        owner._layer_offload_conductors=resolve
        return (owner,*rest)
    monkeypatch.setattr(cases,'fixture',fixture)
    return owners,active


@pytest.mark.parametrize('profile',['native','residual'])
@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('depth',[0,3])
@pytest.mark.parametrize('auxiliary',[False,True])
@pytest.mark.parametrize('ring',[1,2])
def test_streamed_core_teacher_all_gradients(monkeypatch,profile,count,depth,auxiliary,ring):
    import iris_3b_partition_repa_test as cases
    owners,active=attach_region_conductors(monkeypatch,ring)
    try:
        cases.test_full_teacher_core_loss_and_all_gradients(profile,count,depth,auxiliary,True)
        assert active and all(not c.engine.active and not c._backward_seen and not c.engine.key_slot for c in active)
        assert all(c.engine.stats().d2h_bytes>0 for c in active)
    finally:
        for conductor in active:conductor.cleanup()


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile',['native','residual'])
@pytest.mark.parametrize('auxiliary',[False,True])
@pytest.mark.parametrize('ring',[1,2])
def test_streamed_control_core_condition_branch_gradients(monkeypatch,kind,profile,auxiliary,ring):
    import iris_3b_partition_repa_test as cases
    owners,active=attach_region_conductors(monkeypatch,ring)
    try:
        cases.test_control_teacher_core_and_branch_gradients(kind,profile,auxiliary,True)
        assert len(active)==(2 if kind=='standard' else 1)
        assert all(not c.engine.active and not c._backward_seen and not c.engine.key_slot for c in active)
    finally:
        for conductor in active:conductor.cleanup()


def emulate_cuda_contract(monkeypatch):
    from core.models.iris_3b import training_memory
    original=training_memory.validate_configuration
    def validate(owner,configuration):
        proxy=SimpleNamespace(**vars(owner));proxy.device='cuda'
        original(proxy,configuration)
    monkeypatch.setattr(training_memory,'validate_configuration',validate)
    active=[]
    def create(**kw):
        from core.memory_management.offload_transfer_engine import MutableLruTransferEngine
        from core.memory_management.layer_offload_strategy import LayerOffloadStrategy
        conductor=cpu_conductor(kw['layers'],kw['ring_size']);conductor.engine.close()
        count=kw['blocks_to_swap'];conductor.blocks_to_swap=count
        conductor.swappable=tuple(range(conductor.num_layers-count,conductor.num_layers))
        conductor.strategy=LayerOffloadStrategy(conductor.num_layers,count,conductor.device)
        conductor._trainable={key:conductor._trainable[key] for key in conductor.swappable}
        conductor._update_fences={key:conductor._update_fences[key] for key in conductor.swappable}
        conductor.engine=MutableLruTransferEngine(keys=conductor.swappable,masters=conductor._masters,
            ring_size=kw['ring_size'],device='cpu',point_bundle=conductor._point_bundle)
        active.append(conductor)
        return conductor
    monkeypatch.setattr('core.memory_management.LayerOffloadConductor',create)
    return active


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('profile',['native','residual'])
def test_actual_adamw_region_projector_save_optimizer_latest(tmp_path,monkeypatch,method,profile):
    from iris_3b_repa_test import test_shared_train_projector_group_sidecar_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch)
    import importlib
    module=importlib.import_module('core.training.full_parameter_trainer' if method=='full' else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method=='full' else 'LoRATrainer';original=getattr(module,name)
    def construct(**kwargs):
        if kwargs.get('train_config',{}).get('dit_partition_training_enabled'):kwargs['blocks_to_swap']=1
        return original(**kwargs)
    monkeypatch.setattr(module,name,construct)
    options=dict(blocks_to_swap=1,block_swap_h2d_only=False,dit_partition_training_enabled=True,
        dit_partition_mode='fixed',dit_partition_fixed_count=4,dit_partition_halo_tokens=2,
        regularization_type='both',crop_decode_loss_enable=True,crop_decode_loss_weight=.2,
        crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8)
    if profile=='native':options.update(dit_rewiring_mode='inherit',dit_rewiring_spec=None)
    actual(tmp_path,monkeypatch,method,False,3,'latest',partition_options=options)
    assert active and all(c.engine.stats().d2h_bytes>0 for c in active)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile',['native','residual'])
def test_actual_public_control_adamw_region_optimizer_continuation(tmp_path,monkeypatch,kind,profile):
    import iris_3b_partition_repa_test as cases
    from iris_3b_control_runner_test import prepare
    active=emulate_cuda_contract(monkeypatch)
    def swapped(*args,**kwargs):
        return prepare(*args,**dict(kwargs,blocks_to_swap=1,block_swap_h2d_only=False,gradient_checkpointing=True))
    monkeypatch.setattr('iris_3b_control_runner_test.prepare',swapped)
    cases.test_actual_public_control_region_projector_resume(tmp_path,monkeypatch,kind,profile)
    assert active and all(c.engine.stats().acquire_misses>0 for c in active)


@pytest.mark.parametrize('ring',[1,2])
def test_accumulation_abort_restores_old_gradients_and_clean_storage(ring):
    from torch.utils.checkpoint import checkpoint
    layers=[torch.nn.Linear(8,8) for _ in range(3)]
    conductor=cpu_conductor(layers,ring);conductor.register_hooks()
    owner=SimpleNamespace(_layer_offload_conductors=lambda:[conductor])
    parameters=list(p for layer in layers for p in layer.parameters())
    for p in parameters:p.grad=torch.randn_like(p)
    initial={id(p):p.grad for p in parameters};weights=[p.detach().clone() for p in parameters]
    try:
        with pytest.raises(RuntimeError,match='Injected'):
            with accumulated_blocks(owner) as complete:
                value=torch.randn(2,8,requires_grad=True)
                for layer in layers:value=checkpoint(layer,value,use_reentrant=False)
                value.square().mean().backward();complete()
                raise RuntimeError('Injected cancellation')
        assert not conductor.engine.active and not conductor._backward_seen and not conductor.engine.key_slot
        for p,before in zip(parameters,weights):
            torch.testing.assert_close(p,before,rtol=0,atol=0)
            if id(p) in {id(v) for values in conductor._trainable.values() for v in values}:assert p.grad is initial[id(p)]
    finally:conductor.cleanup()


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile',['native','residual'])
@pytest.mark.parametrize('fallback',[False,True])
def test_actual_swap_mnt_gas_resume_matches_uninterrupted(tmp_path,monkeypatch,method,profile,fallback):
    import importlib
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch)
    module=importlib.import_module('core.training.full_parameter_trainer' if method=='full_finetune' else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method=='full_finetune' else 'LoRATrainer';original=getattr(module,name)
    def construct(**kwargs):
        kwargs['blocks_to_swap']=1
        return original(**kwargs)
    monkeypatch.setattr(module,name,construct)
    options=dict(blocks_to_swap=1,block_swap_h2d_only=False)
    if fallback:options.update(dit_partition_mode='token_threshold',dit_partition_full_frame_max_tokens=1000000)
    actual(tmp_path,monkeypatch,method,profile,4,extra_options=options)
    assert active and all(c.engine.stats().d2h_bytes>0 for c in active)


@pytest.mark.parametrize('attribute',['use_fused_backward','fused_optimizer_groups'])
def test_region_swap_refuses_fused_ownership_before_mutation(attribute):
    layers=[torch.nn.Linear(4,4) for _ in range(3)]
    conductor=cpu_conductor(layers,1)
    owner=SimpleNamespace(_layer_offload_conductors=lambda:[conductor],**{attribute:True})
    try:
        with pytest.raises(ValueError,match='conventional optimizer'):
            with accumulated_blocks(owner):pytest.fail('fused context entered')
        assert not conductor.engine.active and not conductor.engine.key_slot
    finally:conductor.cleanup()


@pytest.mark.parametrize('explicit',[False,True])
@pytest.mark.parametrize('iris',[False,True])
def test_public_factory_memory_configuration_and_explicit_precedence(monkeypatch,explicit,iris):
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.train_runner import create_controlnet_trainer
    monkeypatch.setattr('core.model_loader.ModelLoader.detect_model_type',lambda path:'iris_3b' if iris else 'sdxl')
    target='core.training.iris_3b_control_trainer.Iris3BControlTrainer' if iris else 'core.training.controlnet_trainer.ControlNetTrainer'
    monkeypatch.setattr(target,lambda **kw:kw)
    config=dict(blocks_to_swap=2,num_optimizer_groups=4,use_pinned_memory=False)
    kwargs=dict(model_path='base',train_config=config)
    if explicit:kwargs.update(blocks_to_swap=1,num_optimizer_groups=0,use_pinned_memory=True)
    result=create_controlnet_trainer(**kwargs)
    for key in config:
        if explicit:assert result[key]==kwargs[key]
        elif iris:assert result[key]==config[key]
        else:assert key not in result
    assert result['train_config']==config


@pytest.mark.parametrize('hybrid',[False,True])
def test_frozen_rewired_body_checkpoint_replay_uses_control_flag(monkeypatch,hybrid):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.iris_3b.vendor.models import ac
    model,cfg,spec=fixture()
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec);model.requires_grad_(False).eval();model.activation_checkpointing='full'
    seen=[];original=ac.run
    def observe(fn,args,policy,index,every):
        seen.append(policy)
        return original(fn,args,policy,index,every)
    monkeypatch.setattr(ac,'run',observe)
    x=torch.randn(1,3,16,16,requires_grad=True);text=torch.randn(1,8,2,32)
    for enabled in (False,True):
        model._iris_control_checkpoint_replay=enabled;seen.clear()
        value=x.detach().clone().requires_grad_()
        model(value,torch.tensor([200.]),text,y_mask=torch.ones(1,8,dtype=torch.long)).x.sum().backward()
        assert seen and all(policy==('full' if enabled else 'none') for policy in seen)
        assert value.grad is not None and torch.isfinite(value.grad).all()
