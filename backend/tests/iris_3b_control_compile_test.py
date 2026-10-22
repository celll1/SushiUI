"""Native Control compile graphs, parameter ownership and fallback lifecycles."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads,setup
from iris_3b_control_trainer_test import make
from core.training.base_trainer import BaseTrainer
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.standard_control import IrisStandardControl


@pytest.fixture(autouse=True)
def cpu_compile_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def counted_compiler(monkeypatch):
    from torch._dynamo.backends.registry import lookup_backend
    native=torch.compile;backend=lookup_backend('aot_eager');graphs=[];options=[]
    def counted(graph,inputs):graphs.append(graph);return backend(graph,inputs)
    def compile(fn,**kw):
        options.append(kw.copy());return native(fn,backend=counted,dynamic=kw['dynamic'])
    monkeypatch.setattr(torch,'compile',compile)
    return graphs,options


def compile_owner(model,dynamic=None,**options):
    return SimpleNamespace(torch_compile='default',torch_compile_dynamic=dynamic,device='cpu',is_iris_3b=True,
        transformer=model,blocks_to_swap=0,trains_base_weights=False,config={'training_method':'controlnet'},log_prefix='test',**options)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('dynamic',[None,False,True])
def test_actual_aot_control_output_all_gradients_and_resolution_changes(monkeypatch,kind,checkpoint,dynamic,profile='native',packed=None):
    from iris_3b_native_test import fixture_model
    from iris_3b_control_network_test import models
    model=fixture_model()[0] if profile=='native' else models(profile,True)
    if packed:
        from core.models.iris_3b.quantization import convert_model
        assert convert_model(model,packed)['converted']>0
    model.requires_grad_(False).eval();model.activation_checkpointing='full' if checkpoint else 'none'
    model._iris_control_checkpoint_replay=checkpoint
    network=(IrisStandardControl(model,input_channels=4,conditioning_channels=5,init_from_base=True)
        if kind=='standard' else IrisLLLiteControl(model,input_channels=4,conditioning_channels=5,rank=3))
    if checkpoint and kind=='standard':network.enable_gradient_checkpointing()
    with torch.no_grad():
        for p in network.parameters():
            if p.requires_grad:p.add_(torch.randn_like(p)*.03)
    reference=deepcopy(model);other=deepcopy(network);graphs,options=counted_compiler(monkeypatch)
    owner=compile_owner(model,dynamic);names=list(model.state_dict());control_names=list(network.state_dict())
    ids=[id(p) for p in model.parameters()];control_ids=[id(p) for p in network.parameters()]
    BaseTrainer._maybe_compile_transformer(owner)
    try:
        for width in ([12,16] if profile=='native' else [24,32]):
            height=8 if profile=='native' else 16
            x=torch.randn(2,3,height,width,requires_grad=True);rc=x.detach().clone().requires_grad_()
            condition=torch.rand(2,4,height,width,requires_grad=True);other_condition=condition.detach().clone().requires_grad_()
            text=torch.randn(2,8,2,32,requires_grad=True);other_text=text.detach().clone().requires_grad_()
            time=torch.tensor([200.,700.]);mask=torch.ones(2,8,dtype=torch.long)
            expected=reference(rc,time,other_text,y_mask=mask,control_context=other.context(other_condition,strength=.7)).x
            actual=model(x,time,text,y_mask=mask,control_context=network.context(condition,strength=.7)).x
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=3e-7)
            actual.square().mean().backward();expected.square().mean().backward()
            for (name,p),(_,q) in zip(network.named_parameters(),other.named_parameters()):
                assert (p.grad is None)==(q.grad is None),name
                if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=3e-7,msg=name)
            for a,b in [(x.grad,rc.grad),(condition.grad,other_condition.grad),(text.grad,other_text.grad)]:
                torch.testing.assert_close(a,b,rtol=2e-4,atol=3e-7)
            assert all(p.grad is None for p in model.parameters())
            network.zero_grad();other.zero_grad()
        assert graphs and owner._transformer_compiled
        assert options==[dict(mode='default',dynamic=dynamic)]
        assert list(model.state_dict())==names and list(network.state_dict())==control_names
        assert [id(p) for p in model.parameters()]==ids and [id(p) for p in network.parameters()]==control_ids
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in network.modules())
        assert not torch.cuda.is_initialized()
    finally:torch._dynamo.reset()


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile',['residual','hybrid','convrot'])
def test_aot_control_topology_and_packed_graphs(monkeypatch,kind,profile):
    test_actual_aot_control_output_all_gradients_and_resolution_changes(monkeypatch,kind,True,False,
        profile='native' if profile=='convrot' else profile,packed='int8_convrot' if profile=='convrot' else None)

@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('failure',['setup','forward'])
def test_control_compile_failure_retries_with_exact_rng_updates_and_hooks(tmp_path,monkeypatch,kind,failure):
    donor,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    data.items[0]['reference_images']=[data.items[0]['image_path']]
    values=[];rngs=[];calls=[]
    def compiler(fn,**kw):
        calls.append(kw)
        if failure=='setup':torch.rand(13);raise RuntimeError('injected setup failure')
        def broken(*a,**k):fn(*a,**k);torch.rand(13);raise RuntimeError('injected forward failure after draws')
        return broken
    monkeypatch.setattr(torch,'compile',compiler)
    options=dict(num_epochs=4,total_steps=3,batch_size=1,save_every_n_steps=0,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='onthefly_gpu',text_encoding_mode='cpu_prefetch')
    for mode in ['off','default']:
        owner=make(root,tmp_path/mode,controlnet_type=kind,train_config=dict(torch_compile=mode,seed=19,
            block_skip_rate=.2,block_skip_protect_start=0,block_skip_protect_end=0,gradient_checkpointing=True))
        names=list(owner.controlnet.state_dict());ids=[id(p) for p in owner.controlnet.parameters()]
        try:
            owner.train([data],**options)
            values.append(deepcopy(owner.controlnet.state_dict()));rngs.append(torch.random.get_rng_state())
            assert list(owner.controlnet.state_dict())==names and [id(p) for p in owner.controlnet.parameters()]==ids
            assert not owner._transformer_compiled
            for network in [owner.transformer,owner.controlnet]:
                assert all(not m._forward_hooks and not m._forward_pre_hooks for m in network.modules())
        finally:owner.cleanup()
    assert calls==[dict(mode='default',dynamic=None)] and torch.equal(rngs[0],rngs[1])
    for k,v in values[0].items():torch.testing.assert_close(v,values[1][k],rtol=0,atol=0,msg=k)


@pytest.mark.parametrize('gate',['lora','foreign_control','swap','off'])
def test_only_native_control_compiles_and_preserves_existing_gates(monkeypatch,gate):
    owner=compile_owner(torch.nn.Linear(4,4))
    if gate=='lora':owner.config['training_method']='lora'
    if gate=='foreign_control':owner.is_iris_3b=False
    if gate=='swap':owner.blocks_to_swap=1
    if gate=='off':owner.torch_compile='off'
    def fail(*a,**k):raise AssertionError('compiler invoked for gated recipe')
    monkeypatch.setattr(torch,'compile',fail);BaseTrainer._maybe_compile_transformer(owner)
    assert not getattr(owner,'_transformer_compiled',False)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_control_backward_failure_propagates_without_forward_retry(monkeypatch,kind):
    from iris_3b_native_test import fixture_model
    from dataclasses import replace
    class Broken(torch.autograd.Function):
        @staticmethod
        def forward(ctx,value):return value.clone()
        @staticmethod
        def backward(ctx,gradient):raise RuntimeError('injected Control AOT backward failure')
    model,_,text,_=fixture_model();model.requires_grad_(False).eval()
    network=(IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
        if kind=='standard' else IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3))
    calls=[]
    def compiler(fn,**kw):
        def forward(*a,**k):
            calls.append(True);result=fn(*a,**k);return replace(result,x=Broken.apply(result.x))
        return forward
    monkeypatch.setattr(torch,'compile',compiler);owner=compile_owner(model);BaseTrainer._maybe_compile_transformer(owner)
    x=torch.rand(2,3,8,12)
    result=model(x,torch.tensor([200.,700.]),text.embeddings,y_mask=text.mask,control_context=network.context(x,strength=.7))
    with pytest.raises(RuntimeError,match='AOT backward failure'):result.x.square().mean().backward()
    assert calls==[True] and owner._transformer_compiled


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('mode',['default','reduce-overhead','max-autotune','max-autotune-no-cudagraphs'])
@pytest.mark.parametrize('dynamic',[None,False,True])
def test_public_control_compile_modes_yaml_runner_and_edit(tmp_path,monkeypatch,kind,mode,dynamic):
    from iris_3b_control_runner_test import prepare,runner_constructor
    from api.routes import _extract_request_params_from_yaml
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    process,train,network=prepare(root,tmp_path/'public','outpaint','cpu_prefetch',control_type=kind,
        torch_compile=mode,torch_compile_dynamic=dynamic)
    restored=_extract_request_params_from_yaml(process,job='controlnet')
    assert train['torch_compile']==restored['torch_compile']==mode
    assert train['torch_compile_dynamic']==restored['torch_compile_dynamic']==dynamic
    owner,_=runner_constructor(process,train,network,root,tmp_path/'public')
    try:assert owner.torch_compile==mode and owner.torch_compile_dynamic==dynamic
    finally:owner.cleanup()


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_actual_aot_control_training_sampling_and_latest_resume(tmp_path,monkeypatch,kind):
    import shutil
    donor,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    data.items[0]['reference_images']=[data.items[0]['image_path']]
    graphs,_=counted_compiler(monkeypatch)
    options=dict(num_epochs=8,total_steps=3,batch_size=1,save_every_n_steps=1,sample_every_n_steps=1,
        sample_prompts=[{'positive':'fox'}],sample_width=32,sample_height=32,sample_steps=2,sample_sampler='euler',
        max_step_saves_to_keep=4,max_optimizer_saves_to_keep=4,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='onthefly_gpu',text_encoding_mode='cpu_prefetch')
    def trainer(folder,mode,resume=None):
        return make(root,folder,'outpaint',resume,controlnet_type=kind,
            train_config=dict(seed=19,gradient_checkpointing=True,torch_compile=mode))
    eager=trainer(tmp_path/'eager/run','off');compiled=None
    try:
        eager.train([data],**options);eager_rng=torch.random.get_rng_state()
        compiled=trainer(tmp_path/'compiled/run','default')
        base=deepcopy(compiled.transformer.state_dict());initial=deepcopy(compiled.controlnet.state_dict())
        compiled.train([data],**options);final_rng=torch.random.get_rng_state()
        assert graphs and compiled._transformer_compiled
        assert torch.equal(eager_rng,final_rng)
        assert (compiled.output_dir/'samples/step_000003_sample_0.webp').is_file()
        for k,v in eager.controlnet.state_dict().items():
            torch.testing.assert_close(v,compiled.controlnet.state_dict()[k],rtol=1e-5,atol=3e-7,msg=k)
        assert any(not torch.equal(v,compiled.controlnet.state_dict()[k]) for k,v in initial.items())
        destination=tmp_path/'resumed/run';destination.mkdir(parents=True)
        for path in compiled.output_dir.glob('run_step_000002*'):shutil.copy2(path,destination/path.name)
        resumed=trainer(destination,'default','latest')
        try:
            before=len(graphs);resumed.train([data],**(options|dict(resume_from_checkpoint='latest')))
            assert len(graphs)>before and resumed._transformer_compiled
            assert torch.equal(torch.random.get_rng_state(),final_rng)
            for k,v in compiled.controlnet.state_dict().items():
                torch.testing.assert_close(v,resumed.controlnet.state_dict()[k],rtol=1e-5,atol=3e-7,msg=k)
            def counters(owner):
                return {n:float(owner.optimizer.state[p]['step']) for n,p in owner.controlnet.named_parameters()
                    if p in owner.optimizer.state}
            assert counters(compiled)==counters(resumed) and set(counters(compiled).values())=={3.}
            for owner in [compiled,resumed]:
                for k,v in base.items():assert torch.equal(v,owner.transformer.state_dict()[k]),k
                for network in [owner.transformer,owner.controlnet]:
                    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in network.modules())
        finally:resumed.cleanup()
        assert not torch.cuda.is_initialized()
    finally:
        eager.cleanup()
        if compiled is not None:compiled.cleanup()
        torch._dynamo.reset()
