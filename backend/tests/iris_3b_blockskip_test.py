"""Folded Iris outputs, approximate gradients, dropout RNG and real resumes."""
from copy import deepcopy
from dataclasses import replace
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_native_test import tiny_config
from iris_3b_component_contract_test import package
from core.models.iris_3b.vendor.models import IrisDiT
from core.models.iris_3b.loader import save_model


def model4(packed=None):
    cfg=tiny_config();cfg.model=replace(cfg.model,depth=4,dual_depth=2,hidden_size=256 if packed else cfg.model.hidden_size)
    model=IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    if packed:
        from core.models.iris_3b.quantization import convert_model
        convert_model(model,packed)
    return model,cfg


def recipe(front,back):
    return dict(blockskip_enable=True,blockskip_front=front,blockskip_back=back)


@pytest.mark.parametrize("front,back",[(1,1),(0,1),(1,0),(0,0),(2,1)])
@pytest.mark.parametrize("policy",["none","full"])
@pytest.mark.parametrize("dropout",[0.,.25])
@pytest.mark.parametrize("packed",[None,"int8_convrot"])
def test_output_rng_and_independent_identity_gradient_oracle(front,back,policy,dropout,packed):
    from iris_3b_training_test import fixture
    from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
    trainer,_,_,_=fixture()
    model,cfg=model4(packed);trainer.transformer=model;trainer.iris_3b_config=cfg
    trainer.adapter_algorithm="lora";trainer.weight_decompose=False
    layers={};Iris3BLoRAAdapter(trainer,4,6,torch.float32).apply_lora_to_unet(layers)
    class StochasticLinear(torch.nn.Linear):
        def forward(self,x):
            return torch.nn.functional.linear(torch.nn.functional.dropout(x,p=dropout,training=self.training),self.weight,self.bias)
    active=0
    for module in layers.values():
        if hasattr(module,"lora_up"):
            torch.nn.init.normal_(module.lora_up.weight,std=.02)
            down=module.lora_down
            replay=StochasticLinear(down.in_features,down.out_features,bias=False)
            replay.weight=down.weight
            module.lora_down=replay
            active+=1
    assert active>0
    model.activation_checkpointing=policy
    oracle=deepcopy(model);dense=deepcopy(model)
    inputs=(torch.randn(2,3,8,12),torch.tensor([125.,775.]),torch.randn(2,8,2,32))
    mask=torch.ones(2,8,dtype=torch.long)
    initial=torch.get_rng_state()
    with torch.no_grad():expected=dense(*inputs,y_mask=mask).x
    expected_rng=torch.get_rng_state()
    torch.set_rng_state(initial)
    actual=model(*inputs,y_mask=mask,capture=(front+1,),blockskip_config=recipe(front,back))
    assert actual.features[front+1].requires_grad
    torch.testing.assert_close(actual.x,expected,rtol=1e-5,atol=1e-6)
    assert torch.equal(torch.get_rng_state(),expected_rng)
    actual.x.square().mean().backward()
    assert torch.equal(torch.get_rng_state(),expected_rng)
    # Independent one-pass oracle: skipped block Jacobians become identities.
    handles=[]
    def identity(module,args,out):
        return tuple(source+(target-source).detach() for source,target in zip(args[:2],out))
    for index,block in enumerate(oracle.blocks):
        if index<front or index>=4-back:handles.append(block.register_forward_hook(identity))
    torch.set_rng_state(initial)
    reference=oracle(*inputs,y_mask=mask).x
    reference.square().mean().backward()
    for handle in handles:handle.remove()
    torch.testing.assert_close(actual.x,reference,rtol=1e-5,atol=1e-6)
    oracle_params=dict(oracle.named_parameters())
    for name,param in model.named_parameters():
        other=oracle_params[name]
        assert (param.grad is None)==(other.grad is None),name
        if param.grad is not None:
            torch.testing.assert_close(param.grad,other.grad,rtol=2e-4,atol=2e-7,msg=name)
    for index,block in enumerate(model.blocks):
        grads=[p.grad for p in block.parameters() if p.requires_grad]
        if index<front or index>=4-back:assert all(g is None for g in grads)
        else:assert any(g is not None for g in grads)
    assert any(p.grad is not None for p in model.pixel_blocks.parameters())
    model.eval()
    torch.testing.assert_close(model(*inputs,y_mask=mask).x,
        model(*inputs,y_mask=mask,blockskip_config=recipe(front,back)).x,rtol=0,atol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("front,back",[(1,1),(0,1),(1,0),(0,0)])
@pytest.mark.parametrize("checkpoint",[False,True])
def test_actual_training_save_resume_keeps_span_ownership(tmp_path,monkeypatch,method,front,back,checkpoint):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    model,cfg=model4();save_model(model,cfg,root)
    cls=LoRATrainer if method=="lora" else FullParameterTrainer
    config=dict(seed=17,text_encoding_mode="pre_encoded_cache",training_method=method,gradient_checkpointing=checkpoint,**recipe(front,back))
    args=dict(model_path=str(root),output_dir=str(tmp_path/"folded"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",train_config=config)
    if method=="lora":args.update(lora_rank=4,lora_alpha=6)
    owner=cls(**args)
    opts=dict(num_epochs=2,total_steps=2,batch_size=1,optimizer_type="adamw",
        save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode="pre_encoded_cache",multi_noise_timesteps=2,gradient_accumulation_steps=2)
    before={name:value.clone() for name,value in owner.transformer.state_dict().items()}
    try:
        owner.train([data],**opts)
        after=owner.transformer.state_dict()
        skipped=[name for name in before if any(name.startswith(f"blocks.{index}.")
            for index in range(4) if index<front or index>=4-back)]
        assert all(torch.equal(before[name],after[name]) for name in skipped)
        middle=[name for name in before if any(name.startswith(f"blocks.{index}.")
            for index in range(front,4-back))]
        assert any(not torch.equal(before[name],after[name]) for name in middle)
        assert any(not torch.equal(before[name],after[name]) for name in before if name.startswith("pixel_blocks."))
        checkpoint_path=next(owner.output_dir.glob("*step_000002.safetensors"))
        owner.cleanup()
        resumed=cls(**dict(args,resume_from_checkpoint=str(checkpoint_path)))
        try:
            for name,value in after.items():
                torch.testing.assert_close(resumed.transformer.state_dict()[name],value,rtol=0,atol=0)
            resumed.train([data],**dict(opts,total_steps=4,num_epochs=4))
            final=resumed.transformer.state_dict()
            assert all(torch.equal(before[name],final[name]) for name in skipped)
            assert any(not torch.equal(after[name],final[name]) for name in middle)
            assert list(resumed.output_dir.glob("*step_000004.safetensors"))
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("options",[
    {"blockskip_enable":"true"},{"blockskip_front":-1},{"blockskip_back":1.5},
    {"blockskip_front":True},{"blockskip_back":None},
    {"blockskip_front":2,"blockskip_back":2},{"tread_enable":True},
    {"block_skip_rate":.1},{"blocks_to_swap":1},{"training_method":"relora"}])
def test_raw_refusal(options):
    from core.models.iris_3b.blockskip import validate
    with pytest.raises(ValueError):validate(dict(recipe(1,1),**options),4)


@pytest.mark.parametrize("strict",[False,True])
def test_api_span_refusal_before_model_load(package,monkeypatch,strict):
    from api.routes import TrainingRunCreateRequest
    def forbidden(*args,**kwargs):pytest.fail("invalid span reached weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError,match="middle trunk"):
        TrainingRunCreateRequest(base_model_path=str(package),training_method="lora",
            strict_validation=strict,**recipe(1,1))


@pytest.mark.parametrize("method",["lora","full_finetune"])
def test_direct_invalid_span_precedes_weights(package,tmp_path,monkeypatch,method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*args,**kwargs):pytest.fail("invalid span reached weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    cls=LoRATrainer if method=="lora" else FullParameterTrainer
    with pytest.raises(ValueError,match="middle trunk"):
        cls(model_path=str(package),output_dir=str(tmp_path/"invalid"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,
            train_config=recipe(1,1))


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("enabled",[False,True])
def test_api_generator_edit_and_public_capability_round_trip(package,tmp_path,method,enabled):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from api.arch_capabilities import TRAINING_FEATURE_PARAMS,training_feature_unsupported_reason
    from core.training.training_config import TrainingConfigGenerator,preserve_unmodelled_train_keys
    request=TrainingRunCreateRequest(base_model_path=str(package),training_method=method,total_steps=4,
        **dict(recipe(0,1),blockskip_enable=enabled))
    generate=getattr(TrainingConfigGenerator,"generate_"+method+"_config")
    kwargs=dict(run_name="folded",base_model_path=str(package),output_dir=str(tmp_path))
    original=generate(request.model_dump(),**kwargs)
    cleared=generate(dict(request.model_dump(),blockskip_enable=False),**kwargs)
    result,preserved=preserve_unmodelled_train_keys(original,cleared)
    section=yaml.safe_load(result)["config"]["process"][0]["train"]
    assert section["blockskip_enable"] is False and section["blockskip_front"]==0 and section["blockskip_back"]==1
    section=yaml.safe_load(original)["config"]["process"][0]["train"]
    assert section["blockskip_enable"] is enabled
    assert not preserved
    assert set(TRAINING_FEATURE_PARAMS["folded_blockskip"])==set(recipe(0,1))
    assert training_feature_unsupported_reason("iris_3b","folded_blockskip",method) is None
    assert training_feature_unsupported_reason("iris_3b","folded_blockskip","relora")
    assert training_feature_unsupported_reason("sdxl","folded_blockskip",method)


@pytest.mark.parametrize("depth",[0,1,2,3])
def test_repa_middle_tap_receives_projector_and_model_gradients(depth):
    from iris_3b_training_test import fixture
    from iris_3b_repa_test import Teacher
    from core.training.repa import assert_repa_depth_compatible,RepaProjector
    from core.training.arch.iris_3b import Iris3BArchHandler
    owner,ctx,_,_=fixture();model,cfg=model4()
    owner.transformer=model;owner.iris_3b_config=cfg
    owner.blockskip_config=dict(front=1,back=1)
    owner.config.update(recipe(1,1));model._repa_tap_depth=depth
    if depth in (0,3):
        with pytest.raises(ValueError,match="skipped span"):assert_repa_depth_compatible(owner,depth,4)
        return
    assert_repa_depth_compatible(owner,depth,4)
    owner.repa_enable=True;owner.repa_weight=.6;owner.repa_size=16
    owner.repa_encoder=Teacher();owner.repa_projector=RepaProjector(cfg.model.hidden_size,3,hidden=16)
    owner._ensure_repa_on_device=lambda:None
    owner.log_extra_metric=lambda *args:None
    ctx.repa_pixels=ctx.latents.detach().clone()
    loss=Iris3BArchHandler().train_step(owner,ctx)[0]
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in owner.repa_projector.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.blocks[depth].parameters())
    assert all(p.grad is None for index in (0,3) for p in model.blocks[index].parameters())
