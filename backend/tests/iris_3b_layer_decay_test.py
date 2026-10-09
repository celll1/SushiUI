"""Iris LR depth covers the complete trunk/PiT forward stack."""
from types import SimpleNamespace
import pytest
import torch

from iris_3b_rewiring_test import fixture, cpu_threads, cpu_only
from core.models.iris_3b.residual_unet import restore_topology, stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.training.arch.iris_3b import Iris3BArchHandler
from core.training.base_trainer import apply_layer_lr_decay


def assert_rates(model, groups, factor, base):
    expected = {}
    layers = list(model.blocks)+list(model.pixel_blocks)
    for depth, layer in enumerate(layers):
        for parameter in layer.parameters():
            expected[id(parameter)] = base * factor ** (len(layers)-1-depth)
    seen = set()
    for group in groups:
        assert group["component"] == "unet"
        for parameter in group["params"]:
            assert id(parameter) not in seen
            seen.add(id(parameter))
            assert group["lr"] == pytest.approx(expected.get(id(parameter),base),rel=1e-12)
    assert seen == {id(p) for p in model.parameters() if p.requires_grad}
    assert any(id(p) in seen for layer in model.pixel_blocks for p in layer.parameters() if p.requires_grad)


@pytest.mark.parametrize("hybrid", [False,True])
@pytest.mark.parametrize("factor", [.5,.9,1.])
def test_native_and_hybrid_block_lrs_match_independent_depth_oracle(hybrid,factor):
    model,cfg,spec = fixture()
    if hybrid:
        restore_topology(model,default_hybrid_spec(spec,stream_widths(cfg.model)))
    owner = SimpleNamespace(transformer=model,arch=Iris3BArchHandler(),config={"lr_layer_decay":factor},
                            num_optimizer_groups=0,blocks_to_swap=0)
    group = dict(params=list(model.parameters()),lr=.003,name="unet",component="unet")
    groups = [group]
    result = apply_layer_lr_decay(owner,groups)
    assert_rates(model,result,factor,.003)
    if factor == 1.:
        assert result is groups
    else:
        assert len(result) == cfg.model.depth+cfg.model.pixel.depth


@pytest.mark.parametrize("factor", [0.,-1.,1.1,float("nan"),float("inf")])
def test_invalid_decay_refuses(factor):
    model,_,_ = fixture()
    owner=SimpleNamespace(transformer=model,arch=Iris3BArchHandler(),config={"lr_layer_decay":factor},
                          num_optimizer_groups=0,blocks_to_swap=0)
    with pytest.raises(ValueError,match="lr_layer_decay"):
        apply_layer_lr_decay(owner,[dict(params=list(model.parameters()),lr=.003)])


@pytest.mark.parametrize("method", ["full","lora"])
def test_real_optimizer_depth_groups_update_and_resume(tmp_path,monkeypatch,method):
    from iris_3b_full_trainer_test import setup
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    original,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    original.cleanup()
    kind=FullParameterTrainer if method=="full" else LoRATrainer
    options=dict(model_path=str(root),output_dir=str(tmp_path/"decay"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",learning_rate=.003,
        train_config={"seed":17,"text_encoding_mode":"pre_encoded_cache","lr_layer_decay":.5,
                      "lr_warmup_steps":0})
    owner=kind(**options)
    counts=[]
    def observe(trainer):
        original_setup=trainer.setup_optimizer
        def setup_optimizer(*args,**kwargs):
            result=original_setup(*args,**kwargs)
            assert_rates(trainer.transformer,trainer.optimizer.param_groups,.5,.003)
            counts.append(len(trainer.optimizer.param_groups))
            return result
        monkeypatch.setattr(trainer,"setup_optimizer",setup_optimizer)
    def train(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            resume_from_checkpoint=trainer.resume_from_checkpoint,optimizer_type="adamw",
            lr_scheduler_type="constant",save_every_n_steps=1,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode="pre_encoded_cache",
            latent_encoding_mode="onthefly_gpu")
    observe(owner)
    before={name:p.detach().clone() for name,p in owner.transformer.named_parameters() if p.requires_grad}
    try:
        train(owner,1)
        assert any(not torch.equal(value,dict(owner.transformer.named_parameters())[name]) for name,value in before.items())
        path=owner.output_dir/"decay_step_000001.safetensors"
        resumed=kind(**options,resume_from_checkpoint=str(path))
        observe(resumed)
        loaded=[]
        load_state=resumed.load_optimizer_state
        def load(*args,**kwargs):
            result=load_state(*args,**kwargs)
            loaded.append(result)
            return result
        monkeypatch.setattr(resumed,"load_optimizer_state",load)
        try:
            train(resumed,2)
            assert loaded == [True]
            assert (resumed.output_dir/"decay_step_000002.safetensors").is_file()
        finally:
            resumed.cleanup()
        assert counts == [3,3]
    finally:
        owner.cleanup()


@pytest.mark.parametrize("saved", [None, {"enabled":False,"batch_multiplier":3}])
def test_edited_run_defaults_are_plain_json_and_safe_yaml(saved):
    import json
    import yaml
    from api.routes import _extract_request_params_from_yaml
    process = {"train":{"lr_layer_decay":.5}}
    if saved is not None:
        process["train"]["concept_batch_order"] = saved
    params = _extract_request_params_from_yaml(process,job="lora")
    assert isinstance(params["concept_batch_order"],dict)
    assert params["lr_layer_decay"] == .5
    assert json.loads(json.dumps(params)) == params
    assert yaml.safe_load(yaml.safe_dump(params)) == params
    if saved is not None:
        for key,value in saved.items():
            assert params["concept_batch_order"][key] == value
