"""Compile streamed block math without capturing residency or host ownership."""
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import training_compile as policy
from moss_image_compile_test import backend


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_host_gradient_aot_math_matches_eager_resident(monkeypatch,profile,dtype,*,physical=False):
    import moss_image_host_gradient_swap_test as helpers
    from core.models.moss_image.partition_offload import HostGradientConductor
    if physical:
        from moss_image_compile_adapters_inductor_test import setup,report
        metrics,counters=setup(monkeypatch)
        monkeypatch.setattr(torch._inductor.config,'freezing',True)
        monkeypatch.setattr(torch._inductor.config.triton,'cudagraphs',True)
    else:graphs,calls=backend(monkeypatch)
    original=HostGradientConductor.attach_root;models=[]
    def attach(self,model):
        original(self,model)
        trainer=SimpleNamespace(transformer=model,config=dict(training_method='full_finetune'),torch_compile='default',
            torch_compile_dynamic=False,blocks_to_swap=3,log_prefix='CPU streamed compile')
        policy.configure(trainer)
        self.remove_hooks();self.register_hooks();original(self,model)
        models.append(model)
    monkeypatch.setattr(HostGradientConductor,'attach_root',attach)
    helpers.test_host_master_gradients_and_updates_match_resident(monkeypatch,profile,dtype,1,2)
    assert models
    if physical:report(metrics,counters,'streamed-host-gradient')
    else:
        assert graphs
        assert all('_HostWeight' not in graph.code and '_acquire' not in graph.code for graph in graphs)
    for model in models:
        report=model._moss_compile_report
        assert report['recipe']['format']=='moss-block-compile-v2' and report['recipe']['cuda_graphs'] is False
        assert all(entry['status']=='executed' for entry in report['blocks'].values())
        assert all(entry['effective_options']['triton.cudagraphs'] is False and entry['effective_options']['freezing'] is False for entry in report['blocks'].values())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','relora','lora','controlnet'])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_aot_streaming_qwen_pending_resume_and_preview(tmp_path,monkeypatch,method,packed):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    graphs,calls=backend(monkeypatch)
    cls=dict(full=FullParameterTrainer,relora=ReLoRATrainer,lora=LoRATrainer,controlnet=ControlNetTrainer)[method]
    original=cls.__init__;owners=[]
    def initialize(self,**kwargs):
        kwargs['train_config']=dict(kwargs['train_config'],torch_compile='default',torch_compile_dynamic=False)
        original(self,**kwargs);owners.append(self)
    monkeypatch.setattr(cls,'__init__',initialize)
    if method in ('full','relora'):
        from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
        test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,'parent_hybrid',packed,preview=True)
    else:
        from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
        test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,method,'parent',packed,True,preview=True)
    assert len(owners)==2 and graphs
    for own in owners:
        record=own.transformer._moss_compile_report
        assert record['recipe']['cuda_graphs'] is False
        assert all(item['status']=='executed' for item in record['blocks'].values())
        assert not any('_orig_mod' in key for key in own.transformer.state_dict())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',sorted(policy.MODES-{'off'}))
def test_streamed_modes_disable_graph_capture_and_preserve_tuning(monkeypatch,mode):
    from moss_image_unet_partition_test import model
    from core.models.moss_image.partition_offload import HostGradientConductor
    from ming_image_01_block_offload_test import cpu_transfers
    cpu_transfers(monkeypatch);value=model('native',True);calls=[]
    conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False)
    value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
    def compile(fn,**kwargs):
        calls.append((fn,kwargs))
        assert not isinstance(fn,__import__('functools').partial)
        return fn
    monkeypatch.setattr(torch,'compile',compile)
    own=SimpleNamespace(transformer=value,config={},torch_compile=mode,torch_compile_dynamic=None,blocks_to_swap=3,log_prefix='CPU mode policy')
    policy.configure(own)
    expected=dict(torch._inductor.list_mode_options(mode),**{'triton.cudagraphs':False,'freezing':False})
    assert calls and all(kw['options']==expected and 'mode' not in kw for fn,kw in calls)
    conductor.remove_hooks()
    assert all(value.layers[index].forward is conductor._originals[index] for index in conductor.swappable)
    conductor.register_hooks();conductor.attach_root(value)
    policy.configure(own)
    conductor.cleanup()


@pytest.mark.parametrize('failure',['setup','forward'])
def test_host_compiler_fallback_preserves_residency_and_updates(monkeypatch,failure):
    import moss_image_host_gradient_swap_test as helpers
    from core.models.moss_image.partition_offload import HostGradientConductor
    original=HostGradientConductor.attach_root;models=[]
    def compile(fn,**kwargs):
        if failure=='setup':raise RuntimeError('injected setup')
        def broken(*args,**kw):raise RuntimeError('injected forward')
        return broken
    monkeypatch.setattr(torch,'compile',compile)
    def attach(self,model):
        original(self,model)
        policy.configure(SimpleNamespace(transformer=model,config={},torch_compile='default',torch_compile_dynamic=False,
            blocks_to_swap=3,log_prefix='CPU failure policy'))
        models.append(model)
    monkeypatch.setattr(HostGradientConductor,'attach_root',attach)
    helpers.test_host_master_gradients_and_updates_match_resident(monkeypatch,'parent_hybrid',torch.float32,1,2)
    assert models and all(item['status']==failure+'-fallback' for item in models[0]._moss_compile_report['blocks'].values())


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_streamed_compile_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_frozen_caption_relora_test import source
    root=tmp_path/'source';root.mkdir();source(root,'native')
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        return_config=True,extra_training_options=dict(torch_compile='default',torch_compile_dynamic=False,
            blocks_to_swap=1,block_swap_h2d_only=method in ('lora','controlnet'),gradient_checkpointing=True,optimizer='adamw'))
    assert config['torch_compile']=='default' and config['blocks_to_swap']==1
    assert process['train']['torch_compile']=='default'


def test_runtime_requires_matching_active_conductor():
    from moss_image_native_test import CONFIG
    from core.models.moss_image.model import MOSSImageTransformer
    own=SimpleNamespace(transformer=MOSSImageTransformer(**CONFIG),config={},torch_compile='default',torch_compile_dynamic=False,
        blocks_to_swap=1,log_prefix='CPU policy')
    with pytest.raises(ValueError,match='active matching'):policy.configure(own)


@pytest.mark.parametrize('method',['full','relora','lora','controlnet'])
def test_actual_aot_grouped_updates_and_continuation(tmp_path,monkeypatch,method):
    from moss_image_optimizer_groups_test import test_actual_groups_qwen_continuation
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    graphs,calls=backend(monkeypatch)
    cls=dict(full=FullParameterTrainer,relora=ReLoRATrainer,lora=LoRATrainer,controlnet=ControlNetTrainer)[method]
    original=cls.__init__;owners=[]
    def initialize(self,**kwargs):
        kwargs['train_config']=dict(kwargs['train_config'],torch_compile='default',torch_compile_dynamic=False)
        original(self,**kwargs);owners.append(self)
    monkeypatch.setattr(cls,'__init__',initialize)
    test_actual_groups_qwen_continuation(tmp_path,monkeypatch,method)
    assert len(owners)==2 and graphs
    assert all(entry['status']=='executed' for own in owners for entry in own.transformer._moss_compile_report['blocks'].values())


@pytest.mark.parametrize('kind',['fp8_e4m3fn','fp8_e5m2'])
def test_aot_fp8_host_slots_preserve_codes_and_all_gradients(monkeypatch,kind):
    from moss_image_fp8_owned_swap_test import test_mixed_fp8_host_gradient_slots_match_resident_all_gradients
    from core.models.moss_image.partition_offload import HostGradientConductor
    graphs,calls=backend(monkeypatch);original=HostGradientConductor.attach_root;models=[]
    def attach(self,model):
        original(self,model)
        policy.configure(SimpleNamespace(transformer=model,config={},torch_compile='default',torch_compile_dynamic=False,
            blocks_to_swap=3,log_prefix='CPU FP8 compile'))
        models.append(model)
    monkeypatch.setattr(HostGradientConductor,'attach_root',attach)
    test_mixed_fp8_host_gradient_slots_match_resident_all_gradients(monkeypatch,kind,torch.float32,1)
    assert graphs and models
    assert all(entry['status']=='executed' for entry in models[0]._moss_compile_report['blocks'].values())


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_aot_fused_fp8_update_hooks_preview_and_resume(tmp_path,monkeypatch,method):
    from moss_image_fp8_mutable_swap_test import test_real_fused_fp8_updates_preview_and_checkpoint_continuation
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    graphs,calls=backend(monkeypatch);cls=LoRATrainer if method=='lora' else ControlNetTrainer
    original=cls.__init__;owners=[]
    def initialize(self,**kwargs):
        kwargs['train_config']=dict(kwargs['train_config'],torch_compile='default',torch_compile_dynamic=False)
        original(self,**kwargs);owners.append(self)
    monkeypatch.setattr(cls,'__init__',initialize)
    test_real_fused_fp8_updates_preview_and_checkpoint_continuation(tmp_path,monkeypatch,'fp8_e4m3fn',method,False)
    assert graphs and len(owners)==2
    assert all(entry['status']=='executed' for own in owners for entry in own.transformer._moss_compile_report['blocks'].values())


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_aot_streamed_refiner_pending_qwen_ema_and_generation(tmp_path,monkeypatch,mode):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    from moss_image_frozen_swap_integration_test import cpu_setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    cpu_setup(monkeypatch);graphs,calls=backend(monkeypatch);original=FullParameterTrainer.__init__;owners=[]
    def initialize(self,**kwargs):
        kwargs['train_config']=dict(kwargs['train_config'],torch_compile='default',torch_compile_dynamic=False)
        original(self,**kwargs);owners.append(self)
    monkeypatch.setattr(FullParameterTrainer,'__init__',initialize)
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,False,mode,
        extra=dict(blocks_to_swap=3,block_swap_h2d_only=False,block_swap_ring_size=1,gradient_checkpointing=True,optimizer='adamw'))
    assert graphs and len(owners)==3
    assert all(entry['status']=='executed' for own in owners for entry in own.transformer._moss_compile_report['blocks'].values())


def test_host_backward_compiler_failure_propagates_and_cleanup_releases_slots(monkeypatch):
    from ming_image_01_block_offload_test import cpu_transfers
    from moss_image_unet_partition_test import model
    from moss_image_native_test import inputs
    from core.models.moss_image.partition_offload import HostGradientConductor
    cpu_transfers(monkeypatch);value=model('native',True);value.gradient_checkpointing=True
    conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False)
    value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
    class Fail(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return x
        @staticmethod
        def backward(ctx,gradient):raise RuntimeError('injected compiled backward')
    monkeypatch.setattr(torch,'compile',lambda fn,**kw:lambda *a,**k:Fail.apply(fn(*a,**k)))
    policy.configure(SimpleNamespace(transformer=value,config={},torch_compile='default',torch_compile_dynamic=False,
        blocks_to_swap=3,log_prefix='CPU backward failure'))
    try:
        with pytest.raises(RuntimeError,match='injected compiled backward'):value(*inputs()).sample.sum().backward()
        assert not any(entry['status']=='forward-fallback' for entry in value._moss_compile_report['blocks'].values())
    finally:conductor.cleanup()
    assert not conductor.engine.active and not torch.cuda.is_initialized()



def test_recreated_conductor_fallback_keeps_current_host_proxy(monkeypatch):
    from copy import deepcopy
    from functools import partial
    from ming_image_01_block_offload_test import cpu_transfers
    from moss_image_unet_partition_test import model
    from moss_image_native_test import inputs
    from core.models.moss_image.partition_offload import HostGradientConductor
    cpu_transfers(monkeypatch);value=model('native',True);reference=deepcopy(value);broken=[False];calls=[]
    def compile(fn,**kwargs):
        calls.append(fn)
        def forward(*args,**kw):
            if broken[0]:raise RuntimeError('injected later compiler failure')
            return fn(*args,**kw)
        return forward
    monkeypatch.setattr(torch,'compile',compile)
    own=SimpleNamespace(transformer=value,config={},torch_compile='default',torch_compile_dynamic=False,
        blocks_to_swap=3,log_prefix='CPU recreate')
    def attach():
        conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False)
        value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
        policy.configure(own)
        return conductor
    first=attach()
    with torch.no_grad():torch.testing.assert_close(value(*inputs()).sample,reference(*inputs()).sample,atol=0,rtol=0)
    count=len(calls);first.cleanup();second=attach();assert len(calls)==count
    broken[0]=True
    try:
        with torch.no_grad():
            for _ in range(2):torch.testing.assert_close(value(*inputs()).sample,reference(*inputs()).sample,atol=0,rtol=0)
        for index in second.swappable:
            assert isinstance(value.layers[index].forward,partial)
            assert value.layers[index].forward.func.__self__ is second
        assert all(entry['status']=='forward-fallback' for entry in value._moss_compile_report['blocks'].values())
        assert not second.engine.active
    finally:second.cleanup()
    assert not torch.cuda.is_initialized()



def test_dynamic_shapes_host_proxy_matches_all_eager_gradients(monkeypatch):
    from copy import deepcopy
    from ming_image_01_block_offload_test import cpu_transfers
    from core.models.moss_image.partition_offload import HostGradientConductor
    from core.models.moss_image.model import MOSSImageTransformer
    from moss_image_native_test import CONFIG
    graphs,calls=backend(monkeypatch);cpu_transfers(monkeypatch)
    torch.manual_seed(41);value=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).train();value.gradient_checkpointing=True
    reference=deepcopy(value)
    conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False)
    value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
    policy.configure(SimpleNamespace(transformer=value,config={},torch_compile='default',torch_compile_dynamic=True,
        blocks_to_swap=3,log_prefix='CPU dynamic streaming'))
    try:
        for h,w,tokens in [(2,3,5),(3,4,3)]:
            reference.zero_grad(set_to_none=True);value.zero_grad(set_to_none=True)
            left=[torch.randn(2,8,h,w,requires_grad=True),torch.tensor([100.,700.],requires_grad=True),torch.randn(2,tokens,16,requires_grad=True)]
            right=[arg.detach().clone().requires_grad_() for arg in left]
            mask=torch.ones(2,tokens,dtype=torch.bool);mask[0,-1]=False
            expected=reference(*left,mask).sample;actual=value(*right,mask).sample
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
            expected.square().mean().backward();actual.square().mean().backward();conductor.finish_backward()
            for a,b in zip(left,right):torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-6)
            for name,p in reference.named_parameters():
                q=dict(value.named_parameters())[name];assert (p.grad is None)==(q.grad is None)
                if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-6,msg=name)
            assert not conductor.engine.active
        assert graphs and all(entry['status']=='executed' for entry in value._moss_compile_report['blocks'].values())
    finally:conductor.cleanup()
    assert not torch.cuda.is_initialized()
