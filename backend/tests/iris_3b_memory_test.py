"""Iris native checkpoint replay through shared CPU transfer-engine oracles."""
from copy import deepcopy
import pytest
import torch
from iris_3b_rewiring_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_quantization_test import cpu_only
from core.memory_management.layer_offload_conductor import LayerOffloadConductor
from core.memory_management.layer_offload_strategy import LayerOffloadStrategy
from core.memory_management.offload_transfer_engine import MutableLruTransferEngine
from core.memory_management.parameter_update_fence import ParameterUpdateFence
from core.models.iris_3b.residual_unet import restore_topology


def cpu_conductor(layers,ring_size):
    conductor=LayerOffloadConductor.__new__(LayerOffloadConductor)
    conductor.layers=layers;conductor.num_layers=len(layers);conductor.blocks_to_swap=len(layers)-1
    conductor.device=torch.device('cpu');conductor.use_pinned_memory=False
    conductor.enable_prefetch=True;conductor.enable_activation_offload=False
    conductor.strategy=LayerOffloadStrategy(len(layers),conductor.blocks_to_swap,conductor.device)
    conductor.swappable=tuple(range(1,len(layers)));conductor.ring_size=ring_size
    conductor._masters={};conductor._layouts={};conductor._trainable={};conductor.layer_cpu_copies={}
    conductor._backward_seen=set();conductor._recompute_seen=set();conductor._optimizer_hooks_ready=False
    conductor._closed=False;conductor.hook_handles=[];conductor.optimizer_hook_handles=[]
    conductor._internal_checkpoint_layers=[];conductor.saved_activations={}
    conductor._initialize_layers()
    conductor._update_fences={index:ParameterUpdateFence(params) for index,params in conductor._trainable.items()}
    conductor.engine=MutableLruTransferEngine(keys=conductor.swappable,masters=conductor._masters,
        ring_size=ring_size,device='cpu',point_bundle=conductor._point_bundle)
    conductor.layer_states={index:'cpu' if index in conductor.swappable else 'gpu' for index in range(len(layers))}
    return conductor


def fused_updates(model):
    handles=[]
    for parameter in model.parameters():
        if not parameter.requires_grad:continue
        def apply(tensor):
            tensor.data.add_(tensor.grad,alpha=-.0001);tensor.grad=None
        handles.append(parameter.register_post_accumulate_grad_hook(apply))
    return handles


@pytest.mark.parametrize('algorithm,format',[('full',None)]+[(algorithm,format) for algorithm in ('lora','loha','lokr') for format in (None,'int8','int8_convrot','fp8')])
@pytest.mark.parametrize('residual',[False,True])
@pytest.mark.parametrize('ring_size',[1,2])
def test_native_main_pixel_shared_core_updates_match_resident_with_transfer_replay(residual,ring_size,algorithm,format):
    resident,cfg,spec=fixture();resident.train();resident.activation_checkpointing='full'
    if residual:restore_topology(resident,spec)
    if format is not None:
        from core.models.iris_3b.quantization import convert_model
        convert_model(resident,format)
    if algorithm!='full':
        from iris_3b_training_test import fixture as training_fixture
        from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
        owner,_,_,_=training_fixture();owner.transformer=resident;owner.iris_3b_config=cfg
        owner.adapter_algorithm=algorithm;owner.weight_decompose=False;owner.output_dtype=torch.float32
        adapter=Iris3BLoRAAdapter(owner,4,6,torch.float32)
        adapter.apply_lora_to_unet({})
    streamed=deepcopy(resident)
    layers=list(streamed.blocks)+list(streamed.pixel_blocks)
    conductor=cpu_conductor(layers,ring_size);conductor.register_hooks()
    left=fused_updates(resident);right=fused_updates(streamed);conductor.register_optimizer_hooks()
    managed=conductor.managed_tensor_ids()
    assert not managed.intersection(id(p) for p in streamed.modulation_cores.parameters())
    identities=[id(p) for p in streamed.parameters()]
    try:
        for step in range(2):
            data=torch.randn(2,3,16,24);text=torch.randn(2,8,2,32)
            x=data.clone().requires_grad_();y=data.clone().requires_grad_()
            condition=text.clone().requires_grad_();other=text.clone().requires_grad_()
            time=torch.tensor([200.,600.]);mask=torch.tensor([[1]*6+[0]*2,[1]*8])
            expected=resident(x,time,condition,y_mask=mask).x
            actual=streamed(y,time,other,y_mask=mask).x
            torch.testing.assert_close(actual,expected,rtol=0 if step==0 or algorithm=="full" else 1e-6,atol=0 if step==0 or algorithm=="full" else 1e-7)
            expected.square().mean().backward();actual.square().mean().backward()
            conductor.finish_backward();conductor.flush()
            assert not conductor.engine.active
            torch.testing.assert_close(y.grad,x.grad,rtol=1e-5,atol=1e-7)
            torch.testing.assert_close(other.grad,condition.grad,rtol=1e-5,atol=1e-7)
            for (name,a),(_,b) in zip(resident.named_parameters(),streamed.named_parameters()):
                torch.testing.assert_close(b,a,rtol=0 if algorithm=="full" else 1e-6,atol=0 if algorithm=="full" else 1e-12,msg=name)
            assert [id(p) for p in streamed.parameters()]==identities
        assert conductor.engine.stats().d2h_bytes>0
        conductor.park_device_slots();conductor.resume_device_slots()
    finally:
        conductor.cleanup()
        for handle in left+right:handle.remove()


@pytest.mark.parametrize('format',[None,'int8','int8_convrot','fp8'])
def test_initial_staging_preserves_native_core_aliases_and_packed_block_ownership(format):
    from core.training.model_staging import stage_block_model
    from core.models.iris_3b.training_memory import block_layers
    model,_,_=fixture()
    if format is not None:
        from core.models.iris_3b.quantization import convert_model
        convert_model(model,format)
    blocks=block_layers(model);dtypes={name:value.dtype for name,value in model.state_dict().items()}
    stage_block_model(model,blocks,len(blocks)-1,'meta')
    assert all(value.is_meta for value in model.modulation_cores.parameters())
    assert all(value.is_meta for value in blocks[0].parameters())
    assert all(value.device.type=='cpu' for layer in blocks[1:] for value in list(layer.parameters())+list(layer.buffers()))
    assert {name:value.dtype for name,value in model.state_dict().items()}==dtypes
    for module in model.modules():
        core=getattr(module,'_core',None)
        if core is not None:assert any(core[0] is owned for owned in model.modulation_cores.values())


@pytest.mark.parametrize('setting,value,match',[('blocks_to_swap',-1,'between'),('blocks_to_swap',7,'between'),
    ('blocks_to_swap',True,'between'),('gradient_checkpointing',False,'checkpointing'),
    ('device','cpu','CUDA'),('block_swap_h2d_only',True,'h2d_only'),
    ('num_optimizer_groups',2,'optimizer group')])
def test_invalid_mutable_settings_refuse_before_tensor_moves(setting,value,match):
    from types import SimpleNamespace
    from core.models.iris_3b.training_memory import validate_configuration
    model,cfg,_=fixture()
    owner=SimpleNamespace(blocks_to_swap=2,device='cuda',gradient_checkpointing=True,config={})
    if setting=='block_swap_h2d_only':owner.config[setting]=value
    else:setattr(owner,setting,value)
    with pytest.raises(ValueError,match=match):validate_configuration(owner,cfg.model)
    assert all(value.device.type=='cpu' for value in model.parameters())


def test_setup_snapshots_wrapped_native_trunk_and_pixel_head_once(monkeypatch):
    from types import SimpleNamespace
    from core.models.iris_3b.training_memory import setup_block_swap,block_layers
    from mutable_offload_arch_wiring_test import FakeConductor
    from core.training.base_trainer import BaseTrainer
    import core.memory_management
    monkeypatch.setattr(core.memory_management,'LayerOffloadConductor',FakeConductor)
    FakeConductor.calls.clear()
    model,cfg,_=fixture()
    owner=SimpleNamespace(transformer=model,blocks_to_swap=6,device='cuda',config={},
        gradient_checkpointing=True,use_pinned_memory=False,block_swap_ring_size=2,
        layer_offload_conductor=None)
    setup_block_swap(owner);setup_block_swap(owner)
    assert len(FakeConductor.calls)==1 and owner.layer_offload_conductor.registered
    assert owner.layer_offload_conductor.kwargs['layers']==block_layers(model)
    assert owner.layer_offload_conductor.kwargs['ring_size']==2
    assert BaseTrainer._layer_offload_conductors(owner)==[owner.layer_offload_conductor]
    assert model._layer_offload_conductor is owner.layer_offload_conductor
    from api.arch_capabilities import training_feature_unsupported_reason
    assert training_feature_unsupported_reason('iris_3b','block_swap') is None
    assert training_feature_unsupported_reason('iris_3b','fused_optimizer_groups')


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8'])
def test_full_initial_materialization_precedes_staging_without_repeating_moves(monkeypatch,format):
    from types import SimpleNamespace
    from core.models.iris_3b.training_memory import stage_model
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.training_quantization import packed_contract
    model,_,_=fixture();convert_model(model,format)
    owner=SimpleNamespace(blocks_to_swap=6,device='cuda',gradient_checkpointing=True,
        trains_base_weights=True,weight_dtype=torch.float32,
        config={'full_finetune_dequantize_int8_base':True})
    staged=[]
    def stage(value,layers,count,device):
        assert packed_contract(value) is None
        assert value._iris_full_initialization['lossy_source']
        assert all(parameter.device.type=='cpu' for parameter in value.parameters())
        staged.append(value);return value
    monkeypatch.setattr('core.training.model_staging.stage_block_model',stage)
    assert stage_model(owner,model) is model and staged==[model]


def test_pixel_activation_dispatch_family_does_not_reuse_latent_predictor():
    from types import SimpleNamespace
    from core.training.base_trainer import BaseTrainer
    value=torch.empty(2,3,32,48)
    assert BaseTrainer._actdispatch_workload_key(value,architecture='iris_3b')==('iris_3b',32,48,1,2)
    assert BaseTrainer._actdispatch_workload_key(value,architecture='sdxl')==('image',32,48,1,2)
    owner=SimpleNamespace(activation_dispatch_seed_coef=.0001,activation_dispatch_margin_gb=1.,
        activation_dispatch_residual_frac=.25,activation_dispatch_threshold_mb=1,arch=None)
    iris=BaseTrainer._activation_dispatcher_for_family(owner,'iris_3b',48.)
    latent=BaseTrainer._activation_dispatcher_for_family(owner,'image',48.)
    assert iris is not latent
    iris.record(32,48,2,'base',peak_gb=4.,resident_gb=1.)
    assert iris.base_act(32,48,2)!=latent.base_act(32,48,2)



def test_invalid_block_count_is_refused_before_text_encoder_load(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from core.models.iris_3b.loader import save_model
    from core.training.ops.iris_3b_ops import load_components
    model,cfg,_=fixture();root=save_model(model,cfg,tmp_path/'native.safetensors')
    def forbidden(*args,**kwargs):raise AssertionError('text encoder loaded before memory preflight')
    monkeypatch.setattr('core.models.iris_3b.loader.load_text_encoder',forbidden)
    owner=SimpleNamespace(model_path=str(root),attention_backend='native',train_text_encoder=False,
        device='cuda',gradient_checkpointing=True,blocks_to_swap=7,config={})
    with pytest.raises(ValueError,match='between'):load_components(owner)
