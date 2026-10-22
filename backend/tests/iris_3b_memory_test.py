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
def test_native_main_pixel_shared_core_updates_match_resident_with_transfer_replay(residual,ring_size,algorithm,format,routing=None,skip_state=None):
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
    initial={name:p.detach().clone() for name,p in resident.named_parameters()}
    try:
        for step in range(2):
            data=torch.randn(2,3,16,24);text=torch.randn(2,8,2,32)
            x=data.clone().requires_grad_();y=data.clone().requires_grad_()
            condition=text.clone().requires_grad_();other=text.clone().requires_grad_()
            time=torch.tensor([200.,600.]);mask=torch.tensor([[1]*6+[0]*2,[1]*8])
            kept=torch.arange(0,24,2) if routing is not None else None
            route=dict(tread_config=routing,tread_indices=kept) if routing is not None else {}
            if skip_state is not None:
                eligible=[i for i in range(len(resident.blocks)) if routing is None or not routing['start_block']<=i<routing['end_block']]
                route.update(block_skip_config=dict(skip_rate=.35,protect_start=0,protect_end=0),block_skip_state=(skip_state,eligible))
            expected=resident(x,time,condition,y_mask=mask,**route).x
            actual=streamed(y,time,other,y_mask=mask,**route).x
            torch.testing.assert_close(actual,expected,rtol=0 if step==0 or algorithm=="full" else 1e-6,atol=0 if step==0 or algorithm=="full" else 1e-7)
            expected.square().mean().backward();actual.square().mean().backward()
            conductor.finish_backward();conductor.flush()
            assert not conductor.engine.active
            torch.testing.assert_close(y.grad,x.grad,rtol=1e-5,atol=1e-7)
            torch.testing.assert_close(other.grad,condition.grad,rtol=1e-5,atol=1e-7)
            for (name,a),(_,b) in zip(resident.named_parameters(),streamed.named_parameters()):
                torch.testing.assert_close(b,a,rtol=0 if algorithm=="full" else 1e-6,atol=0 if algorithm=="full" else 1e-12,msg=name)
            assert [id(p) for p in streamed.parameters()]==identities
            if skip_state is not None:
                for name,p in resident.named_parameters():
                    if any(name.startswith(f'blocks.{i}.') for i,skipped in enumerate(skip_state) if skipped):
                        assert torch.equal(p,initial[name]),name
            assert not conductor._backward_seen and not conductor._recompute_seen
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


@pytest.mark.parametrize("pinned",[False,True])
def test_setup_snapshots_wrapped_native_trunk_and_pixel_head_once(monkeypatch,pinned):
    from types import SimpleNamespace
    from core.models.iris_3b.training_memory import setup_block_swap,block_layers
    from mutable_offload_arch_wiring_test import FakeConductor
    from core.training.base_trainer import BaseTrainer
    import core.memory_management
    monkeypatch.setattr(core.memory_management,'LayerOffloadConductor',FakeConductor)
    FakeConductor.calls.clear()
    model,cfg,_=fixture()
    owner=SimpleNamespace(transformer=model,blocks_to_swap=6,device='cuda',config={},
        gradient_checkpointing=True,use_pinned_memory=pinned,block_swap_ring_size=2,
        layer_offload_conductor=None)
    setup_block_swap(owner);setup_block_swap(owner)
    assert len(FakeConductor.calls)==1 and owner.layer_offload_conductor.registered
    assert owner.layer_offload_conductor.kwargs['layers']==block_layers(model)
    assert owner.layer_offload_conductor.kwargs['ring_size']==2
    assert owner.layer_offload_conductor.kwargs['use_pinned_memory'] is pinned
    assert BaseTrainer._layer_offload_conductors(owner)==[owner.layer_offload_conductor]
    assert model._layer_offload_conductor is owner.layer_offload_conductor
    from api.arch_capabilities import training_feature_unsupported_reason
    assert training_feature_unsupported_reason('iris_3b','block_swap') is None
    assert training_feature_unsupported_reason('iris_3b','fused_optimizer_groups') is None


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



@pytest.mark.parametrize('blocks,groups,match',[(7,0,'between'),(0,1,'optimizer groups'),(3,3,'optimizer groups')])
def test_invalid_block_count_is_refused_before_text_encoder_load(tmp_path,monkeypatch,blocks,groups,match):
    from types import SimpleNamespace
    from core.models.iris_3b.loader import save_model
    from core.training.ops.iris_3b_ops import load_components
    model,cfg,_=fixture();root=save_model(model,cfg,tmp_path/'native.safetensors')
    def forbidden(*args,**kwargs):raise AssertionError('text encoder loaded before memory preflight')
    monkeypatch.setattr('core.models.iris_3b.loader.load_text_encoder',forbidden)
    owner=SimpleNamespace(model_path=str(root),attention_backend='native',train_text_encoder=False,
        device='cuda',gradient_checkpointing=True,blocks_to_swap=blocks,num_optimizer_groups=groups,config={})
    with pytest.raises(ValueError,match=match):load_components(owner)


@pytest.mark.parametrize('format',[None,'int8','int8_convrot','fp8'])
@pytest.mark.parametrize('optimizer',['adafactor','adamw_groups'])
@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('residual',[False,True])
def test_real_shared_trainer_fused_optimizer_checkpoint_and_resume(tmp_path,monkeypatch,method,residual,optimizer,format,routing=None):
    from iris_3b_full_trainer_test import setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.models.iris_3b.loader import save_model,load_model
    initial,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    model,cfg,spec=fixture()
    if format is not None:
        from core.models.iris_3b.quantization import convert_model
        convert_model(model,format)
    root=save_model(model,cfg,tmp_path/'native.safetensors')
    kind=FullParameterTrainer if method=='full' else LoRATrainer
    config={'seed':17,'gradient_checkpointing':True}
    if format is not None and method=='full':config['full_finetune_dequantize_int8_base']=True
    if residual:config.update(dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    options=dict(model_path=str(root),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='native')
    if routing is not None:
        from types import SimpleNamespace
        from core.models.iris_3b import training_memory
        config.update(routing)
        config['block_swap_h2d_only']=False
        count=cfg.model.depth+cfg.model.pixel.depth
        options.update(blocks_to_swap=count-1,num_optimizer_groups=count if optimizer=='adamw_groups' else 0)
        validate=training_memory.validate_configuration
        def cpu_validation(owner,configuration):
            proxy=SimpleNamespace(**vars(owner));proxy.device='cuda';validate(proxy,configuration)
        monkeypatch.setattr(training_memory,'validate_configuration',cpu_validation)
        monkeypatch.setattr('core.memory_management.LayerOffloadConductor',
            lambda **kw:cpu_conductor(kw['layers'],kw['ring_size']))
    owner=kind(**options,train_config=config)
    from core.models.iris_3b.training_quantization import packed_contract
    from iris_3b_quantization_test import assert_aliases
    def check_base(trainer):
        assert_aliases(trainer.transformer)
        contract=packed_contract(trainer.transformer)
        if format is not None and method=='lora':
            assert contract is not None and contract['formats'][format]>0
        else:assert contract is None
        if format is not None and method=='full':
            assert trainer.transformer._iris_full_initialization['formats'][format]>0
    check_base(owner)
    frozen={name:value.detach().clone() for name,value in owner.transformer.named_buffers()}
    from core.training.base_trainer import all_optimizers
    def optimizer_states(trainer):
        return [deepcopy(item.state_dict()['state']) for item in all_optimizers(trainer)]
    def equal_states(expected,actual):
        if isinstance(expected,torch.Tensor):
            assert actual.dtype==expected.dtype and torch.equal(actual,expected)
        elif isinstance(expected,dict):
            assert actual.keys()==expected.keys()
            for key,value in expected.items():equal_states(value,actual[key])
        elif isinstance(expected,list):
            assert len(actual)==len(expected)
            for left,right in zip(expected,actual):equal_states(left,right)
        else:assert actual==expected
    def attach(trainer):
        if routing is not None:
            assert trainer.layer_offload_conductor is not None
            if routing.get('tread_enable'):assert trainer.tread_config['drop_ratio']==.5
            if routing.get('block_skip_rate'):assert trainer.block_skip_config['skip_rate']==routing['block_skip_rate']
            return trainer.layer_offload_conductor
        conductor=cpu_conductor(list(trainer.transformer.blocks)+list(trainer.transformer.pixel_blocks),2)
        conductor.register_hooks();trainer.layer_offload_conductor=conductor
        trainer.transformer._layer_offload_conductor=conductor
        trainer.blocks_to_swap=conductor.blocks_to_swap
        if optimizer=='adamw_groups':trainer.num_optimizer_groups=len(conductor.layers)
        return conductor
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            resume_from_checkpoint=trainer.resume_from_checkpoint,optimizer_type='adamw' if optimizer=='adamw_groups' else optimizer,
            max_grad_norm=0,save_every_n_steps=1,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode='pre_encoded_cache',
            latent_encoding_mode='onthefly_gpu')
    try:
        conductor=attach(owner)
        before={name:value.detach().clone() for name,value in owner.transformer.named_parameters() if value.requires_grad}
        run(owner,1)
        assert (owner.fused_optimizer_groups is not None if optimizer=="adamw_groups" else owner.use_fused_backward) and conductor.engine.stats().d2h_bytes>0
        path=owner.output_dir/'run_step_000001.safetensors'
        assert path.is_file() and (owner.output_dir/'run_step_000001_optimizer.pt').is_file()
        assert any(not torch.equal(value,before[name]) for name,value in owner.transformer.named_parameters() if name in before)
        assert all(value.grad is None for value in owner.transformer.parameters())
        if method=='lora':
            for name,value in owner.transformer.named_buffers():assert torch.equal(value,frozen[name]),name
        saved_states=optimizer_states(owner)
        assert any(saved_states)
        resumed=kind(**options,resume_from_checkpoint=str(path),train_config={'seed':17,'gradient_checkpointing':True,**(routing or {})})
        try:
            check_base(resumed)
            after={name:value.detach().clone() for name,value in resumed.transformer.named_parameters() if value.requires_grad}
            replay=attach(resumed)
            loaded=[];restore=resumed.load_optimizer_state
            def load_and_verify(step):
                result=restore(step)
                assert result is True and step==1
                equal_states(saved_states,optimizer_states(resumed))
                loaded.append(step)
                return result
            monkeypatch.setattr(resumed,'load_optimizer_state',load_and_verify)
            run(resumed,2)
            assert loaded==[1]
            assert (resumed.fused_optimizer_groups is not None if optimizer=="adamw_groups" else resumed.use_fused_backward) and replay.engine.stats().d2h_bytes>0
            assert (resumed.output_dir/'run_step_000002.safetensors').is_file()
            assert any(not torch.equal(value,after[name]) for name,value in resumed.transformer.named_parameters() if name in after)
            if method=='full':
                restored,_=load_model(resumed.output_dir/'run_step_000002.safetensors',dtype=torch.float32)
                for name,value in restored.state_dict().items():assert torch.equal(value,resumed.transformer.state_dict()[name]),name
        finally:resumed.cleanup()
    finally:owner.cleanup()



@pytest.mark.parametrize("participation",[True,False])
def test_grouped_adamw_all_dual_unused_parameters_release_ring_one(participation):
    from types import SimpleNamespace
    from core.models.iris_3b.vendor.models import IrisDiT
    from core.models.iris_3b.training_memory import optimizer_partitions,expected_group_parameters
    from core.training.optimizers.fused_optimizer_groups import create_optimizer_groups,FusedOptimizerGroups
    _,cfg,_=fixture();cfg.model.dual_depth=cfg.model.depth;cfg.model.final_block_text='keep'
    resident=IrisDiT(cfg.model).train();resident.activation_checkpointing='full'
    torch.nn.init.normal_(resident.final_layer.linear.weight,std=.03)
    resident.blocks[-1].register_parameter('unused_probe',torch.nn.Parameter(torch.randn(4)))
    streamed=deepcopy(resident)
    conductor=cpu_conductor(list(streamed.blocks)+list(streamed.pixel_blocks),1);conductor.register_hooks()
    owner=SimpleNamespace(layer_offload_conductor=conductor)
    parameters=[p for p in streamed.parameters() if p.requires_grad]
    partitions=optimizer_partitions(owner,parameters)
    groups=create_optimizer_groups(parameters,'adamw',len(partitions),.001,
        parameter_partitions=partitions)
    fused=FusedOptimizerGroups(groups,expected_parameter_ids=(lambda params:expected_group_parameters(owner,params)) if participation else None)
    fused.register_hooks();conductor.register_optimizer_hooks()
    ordinary=torch.optim.AdamW(resident.parameters(),lr=.001)
    try:
        for step in range(2):
            data=torch.randn(2,3,16,24);condition=torch.randn(2,8,2,32)
            time=torch.tensor([100.,700.]);mask=torch.ones(2,8,dtype=torch.long)
            expected=resident(data,time,condition,y_mask=mask).x
            actual=streamed(data,time,condition,y_mask=mask).x
            torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
            fused.reset_counters();expected.square().mean().backward()
            if not participation:
                with pytest.raises(RuntimeError,match='slot|active'):
                    actual.square().mean().backward()
                conductor.abort_step()
                return
            actual.square().mean().backward()
            assert any(len(ids)<fused.num_parameters_per_group[index] for index,ids in fused.expected_groups.items())
            assert not conductor.engine.active
            assert fused.step_incomplete_groups()==[]
            ordinary.step();ordinary.zero_grad(set_to_none=True)
            conductor.finish_backward();conductor.flush()
            for (name,left),(_,right) in zip(resident.named_parameters(),streamed.named_parameters()):
                torch.testing.assert_close(right,left,rtol=1e-5,atol=1e-7,msg=name)
    finally:fused.remove_hooks();conductor.cleanup()


@pytest.mark.parametrize('extra',[0,2,5])
def test_optimizer_partition_count_preserves_exact_disjoint_ownership(extra):
    from types import SimpleNamespace
    from core.models.iris_3b.training_memory import optimizer_partitions
    from core.training.optimizers.fused_optimizer_groups import create_optimizer_groups
    model,_,_=fixture();conductor=cpu_conductor(list(model.blocks)+list(model.pixel_blocks),1)
    owner=SimpleNamespace(layer_offload_conductor=conductor)
    parameters=list(model.parameters());partitions=optimizer_partitions(owner,parameters)
    optimizers=create_optimizer_groups(parameters,'adamw',len(partitions)+extra,.001,parameter_partitions=partitions)
    assert len(optimizers)==len(partitions)+extra
    owners={id(parameter):index for index,partition in enumerate(partitions) for parameter in partition}
    seen=[]
    for optimizer in optimizers:
        current=[parameter for group in optimizer.param_groups for parameter in group['params']]
        assert len({owners[id(parameter)] for parameter in current})==1
        seen.extend(id(parameter) for parameter in current)
    assert len(seen)==len(set(seen))==len(parameters)
    conductor.cleanup()


def test_invalid_optimizer_partition_does_not_construct_optimizers(monkeypatch):
    from core.training.optimizers.fused_optimizer_groups import create_optimizer_groups
    parameters=[torch.nn.Parameter(torch.ones(2)) for _ in range(3)]
    def forbidden(*args,**kwargs):raise AssertionError('optimizer created before partition validation')
    monkeypatch.setattr('core.training.optimizer_factory.OptimizerFactory.create_optimizer',forbidden)
    for partitions,count in [([parameters[:2],parameters[1:]],2),([parameters[:2]],1),([[p] for p in parameters],2)]:
        with pytest.raises(ValueError,match='ownership|partitions'):
            create_optimizer_groups(parameters,'adamw',count,.001,parameter_partitions=partitions)
