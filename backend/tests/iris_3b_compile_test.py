"""Iris compile contracts, real AOT graphs and RNG-preserving forward fallback."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads
from core.training.compile_rng import MODES
from core.training.base_trainer import BaseTrainer


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dynamic", [None, False, True])
def test_public_config_defaults_modes_and_edit_roundtrip(tmp_path, method, mode, dynamic):
    import yaml
    from pydantic import ValidationError
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/"iris.safetensors")
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=4,
        torch_compile=mode,torch_compile_dynamic=dynamic)
    generator=TrainingConfigGenerator()
    generate=generator.generate_lora_config if method=="lora" else generator.generate_full_finetune_config
    process=yaml.safe_load(generate(request.model_dump(),run_name="compile",base_model_path=str(root),
        output_dir=str(tmp_path/"out"),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))["config"]["process"][0]
    restored=_extract_request_params_from_yaml(process,job=method)
    schema=yaml.safe_load((Path(__file__).parents[2]/"openapi.yaml").read_text(encoding="utf-8"))["components"]["schemas"]["TrainingRunCreateRequest"]["properties"]
    for key,value in dict(torch_compile=mode,torch_compile_dynamic=dynamic).items():
        assert process["train"][key] == restored[key] == value
        assert schema[key]["default"] == TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]
    assert set(schema["torch_compile"]["enum"])==set(MODES)
    with pytest.raises(ValidationError):TrainingRunCreateRequest(torch_compile="typo")


@pytest.mark.parametrize("failure", ["setup", "forward"])
def test_actual_iris_failed_compile_keeps_updates_and_rng(tmp_path, monkeypatch, failure):
    from core.training.full_parameter_trainer import FullParameterTrainer
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    values,losses,rngs=[],[],[]
    compiler_calls=[]
    import torch._dynamo
    original_setting=torch._dynamo.config.suppress_errors
    def compiler(fn, **kwargs):
        compiler_calls.append(kwargs)
        if failure=="setup":
            torch.rand(13)
            raise RuntimeError("injected compiler setup error")
        def compiled(*args,**kw):
            assert torch._dynamo.config.suppress_errors
            fn(*args,**kw)
            torch.rand(13)
            raise RuntimeError("injected compiled forward error after draws")
        return compiled
    monkeypatch.setattr(torch,"compile",compiler)
    for mode in ("off","default"):
        torch.manual_seed(17)
        owner=FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/mode/"run"),
            device="cpu",weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,attention_backend="native",
            train_config=dict(seed=17,torch_compile=mode,block_skip_rate=.2,gradient_checkpointing=True,
                text_encoding_mode="pre_encoded_cache"))
        loss=[]
        def progress(**event):
            if event.get("phase")=="training":loss.append(event["loss"])
        try:
            before={k:id(p) for k,p in owner.transformer.named_parameters()}
            owner.train([data],num_epochs=2,total_steps=4,batch_size=1,multi_noise_timesteps=2,
                multi_noise_mode="shared",gradient_accumulation_steps=2,optimizer_type="adamw",
                save_every_n_steps=0,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
                text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",progress_callback=progress)
            values.append({k:v.detach().clone() for k,v in owner.transformer.state_dict().items()})
            losses.append(loss);rngs.append(torch.random.get_rng_state().clone())
            assert before=={k:id(p) for k,p in owner.transformer.named_parameters()}
            assert not any(k.startswith("_orig_mod.") for k in values[-1])
            assert not getattr(owner,"_transformer_compiled",False)
            assert torch._dynamo.config.suppress_errors==original_setting
        finally:owner.cleanup()
    assert len(compiler_calls)==1 and compiler_calls[0]==dict(mode="default",dynamic=None)
    assert losses[0]==losses[1] and torch.equal(rngs[0],rngs[1])
    for k in values[0]:torch.testing.assert_close(values[0][k],values[1][k],rtol=0,atol=0)


@pytest.mark.parametrize("gate", ["lora","swap","no_transformer","off"])
def test_existing_compile_gates_do_not_invoke_compiler(monkeypatch, gate):
    owner=SimpleNamespace(torch_compile="off" if gate=="off" else "default",device="cpu",is_iris_3b=True,
        torch_compile_dynamic=None,transformer=None if gate=="no_transformer" else torch.nn.Linear(4,4),
        blocks_to_swap=1 if gate=="swap" else 0,trains_base_weights=gate!="lora",config={},log_prefix="test")
    def compiler(*a,**kw):raise AssertionError("gated compiler was invoked")
    monkeypatch.setattr(torch,"compile",compiler)
    BaseTrainer._maybe_compile_transformer(owner)
    assert not getattr(owner,"_transformer_compiled",False)


@pytest.mark.parametrize("dynamic", [None,False,True])
@pytest.mark.parametrize("checkpoint", [False,True])
def test_real_aot_forward_backward_graphs_preserve_native_gradients(monkeypatch,dynamic,checkpoint):
    from iris_3b_rewiring_test import fixture
    from iris_3b_checkpoint_prefix_test import inputs
    from torch._dynamo.backends.registry import lookup_backend
    model,_,_=fixture();model.train()
    model.activation_checkpointing="full" if checkpoint else "none"
    reference=deepcopy(model)
    native_compile=torch.compile
    backend=lookup_backend("aot_eager");graphs=[]
    def counted(graph,example_inputs):
        graphs.append(graph)
        return backend(graph,example_inputs)
    def compiler(fn,**kwargs):
        return native_compile(fn,backend=counted,dynamic=kwargs["dynamic"])
    monkeypatch.setattr(torch,"compile",compiler)
    owner=SimpleNamespace(torch_compile="default",torch_compile_dynamic=dynamic,device="cpu",is_iris_3b=True,
        transformer=model,blocks_to_swap=0,trains_base_weights=True,config={},log_prefix="test")
    names=list(model.state_dict());ids=[id(p) for p in model.parameters()]
    BaseTrainer._maybe_compile_transformer(owner)
    for width in (24,32):
        x,t,text,mask=inputs();x=torch.randn(2,3,16,width)
        a,b=x.clone().requires_grad_(),x.clone().requires_grad_()
        left=reference(a,t,text,y_mask=mask).x;right=model(b,t,text,y_mask=mask).x
        torch.testing.assert_close(right,left,rtol=0,atol=0)
        left.square().mean().backward();right.square().mean().backward()
        torch.testing.assert_close(b.grad,a.grad,rtol=1e-5,atol=1e-7)
        for (name,p),(_,q) in zip(reference.named_parameters(),model.named_parameters()):
            if p.grad is None:assert q.grad is None,name
            else:torch.testing.assert_close(q.grad,p.grad,rtol=1e-5,atol=1e-7,msg=name)
        model.zero_grad();reference.zero_grad()
    assert graphs and owner._transformer_compiled
    assert list(model.state_dict())==names and [id(p) for p in model.parameters()]==ids
    torch._dynamo.reset()


def test_raw_compile_contract_rejects_invalid_values():
    from core.models.iris_3b.training_contract import validate_training_options
    for value in (None,False,"typo"):
        with pytest.raises(ValueError,match="compilation mode"):validate_training_options(dict(torch_compile=value))
    for value in (0,"true"):
        with pytest.raises(ValueError,match="boolean or null"):validate_training_options(dict(torch_compile_dynamic=value))



def test_backward_failure_propagates_without_retry(monkeypatch):
    class BrokenBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):return value.clone()
        @staticmethod
        def backward(ctx, gradient):raise RuntimeError("injected AOT backward failure")
    calls=[]
    def compiler(fn,**kwargs):
        def forward(*args,**kw):
            calls.append(1)
            return BrokenBackward.apply(fn(*args,**kw))
        return forward
    monkeypatch.setattr(torch,"compile",compiler)
    model=torch.nn.Linear(4,4)
    owner=SimpleNamespace(torch_compile="default",torch_compile_dynamic=None,device="cpu",is_iris_3b=True,
        transformer=model,blocks_to_swap=0,trains_base_weights=True,config={},log_prefix="test")
    BaseTrainer._maybe_compile_transformer(owner)
    value=model(torch.ones(2,4))
    with pytest.raises(RuntimeError,match="AOT backward failure"):value.sum().backward()
    assert calls==[1] and owner._transformer_compiled
