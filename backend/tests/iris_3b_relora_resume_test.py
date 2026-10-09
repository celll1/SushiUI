"""Iris merged-base resume before public ReLoRA bundle enablement."""
from copy import deepcopy
import json

import pytest
import torch

from iris_3b_full_trainer_test import setup,cpu_threads
from core.training.relora_trainer import ReLoRATrainer


@pytest.mark.parametrize("checkpoint_step", [4, 6])
@pytest.mark.parametrize("unit",["steps","epochs"])
@pytest.mark.parametrize("interval",[1,2])
@pytest.mark.parametrize("residual",[False,True])
def test_merged_base_optimizer_and_lr_continuation(tmp_path,monkeypatch,unit,interval,residual,checkpoint_step):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    data.items = data.items * interval
    if residual:
        from iris_3b_rewiring_test import fixture
        from core.models.iris_3b.loader import save_model
        from core.models.iris_3b.residual_unet import restore_topology
        model,cfg,spec=fixture();restore_topology(model,spec)
        root=save_model(model,cfg,tmp_path/"base.safetensors")
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    options=dict(model_path=str(root),output_dir=str(tmp_path/"relora_run"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",lora_rank=4,lora_alpha=6,relora_merge_every=2,
        relora_merge_unit=unit,restart_warmup_steps=2,train_config={"seed":17})
    def run(owner):
        owner.train([data],num_epochs=8,total_steps=8,batch_size=1,
            resume_from_checkpoint=owner.resume_from_checkpoint,
            gradient_accumulation_steps=interval,save_every_n_steps=2,
            max_step_saves_to_keep=30,max_optimizer_saves_to_keep=3,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    from core.training.ops import iris_3b_ops
    original_step = iris_3b_ops.train_step
    traces = []
    def trace_step(trainer, ctx):
        groups = [(g.get("betas"), g.get("eps"), g.get("weight_decay"), g.get("initial_lr"))
                  for g in trainer.optimizer.param_groups]
        flags = [(name, parameter.requires_grad)
                 for name, parameter in trainer.transformer.named_parameters()]
        record = (torch.random.get_rng_state().clone(), deepcopy(trainer.transformer.state_dict()),
                  [g["lr"] for g in trainer.optimizer.param_groups], deepcopy(ctx), groups, flags)
        result = original_step(trainer, ctx)
        traces.append((*record, result[0].detach().clone()))
        return result
    monkeypatch.setattr(iris_3b_ops, "train_step", trace_step)
    owner=ReLoRATrainer(**options)
    try:
        run(owner)
        final=deepcopy(owner.transformer.state_dict())
        rates=[group["lr"] for group in owner.optimizer.param_groups]
        epoch=owner.lr_scheduler.last_epoch
        merge_count=owner.merge_count
        path=owner.output_dir/f"relora_run_step_{checkpoint_step:06d}.safetensors"
        state=json.loads(path.with_name(path.stem+"_state.json").read_text(encoding="utf-8"))
        assert state["merge_count"] >= 0
        if checkpoint_step == 6:
            assert state["merge_count"] > 0
        baseline_traces = list(traces); traces.clear()
        resumed=ReLoRATrainer(**(options|{"resume_from_checkpoint":str(path)}))
        assert resumed._iris_relora_resume_base.endswith("_relora_base.safetensors")
        loaded=[];original_load=resumed.load_optimizer_state
        def load(*args,**kwargs):
            result=original_load(*args,**kwargs);loaded.append(result);return result
        monkeypatch.setattr(resumed,"load_optimizer_state",load)
        try:
            run(resumed)
            assert len(traces) == 8-checkpoint_step
            for i, (rng, weights, trace_rates, context, groups, gradflags, loss) in enumerate(traces):
                saved_rng, saved_weights, saved_rates, saved_context, saved_groups, saved_gradflags, saved_loss = baseline_traces[checkpoint_step+i]
                assert groups==saved_groups, f"groups call {i}: {groups} != {saved_groups}"
                assert gradflags==saved_gradflags, f"gradflags call {i}"
                assert trace_rates == saved_rates, f"LR mismatch call {i}: {trace_rates} != {saved_rates}"
                assert torch.equal(rng, saved_rng), f"RNG mismatch at resumed call {i}"
                for attr in ("latents", "text_embeddings", "attention_mask", "timesteps"):
                    a,b=getattr(context,attr),getattr(saved_context,attr)
                    if a is not None:
                        torch.testing.assert_close(a,b,rtol=0,atol=0,msg=f"context {attr} call {i}")
                for key in weights:
                    torch.testing.assert_close(weights[key], saved_weights[key], rtol=0, atol=1e-7, msg=f"call {i}: {key}, maxdiff={(weights[key]-saved_weights[key]).abs().max().item()}")
                torch.testing.assert_close(loss,saved_loss,rtol=0,atol=2*torch.finfo(torch.float32).eps,msg=f"loss call {i}, diff={(loss-saved_loss).abs().item()}")
            assert loaded==[True]
            assert resumed.merge_count==merge_count and resumed.lr_scheduler.last_epoch==epoch
            assert [group["lr"] for group in resumed.optimizer.param_groups]==rates
            assert set(final)==set(resumed.transformer.state_dict())
            for name,value in final.items():
                torch.testing.assert_close(resumed.transformer.state_dict()[name],value,rtol=0,atol=1e-7,msg=name)
        finally:resumed.cleanup()
        def forbid_encoder(*args, **kwargs):
            pytest.fail("Invalid resume reached text encoder loading")
        monkeypatch.setattr("core.models.iris_3b.text_encoder.IrisTextEncoder", forbid_encoder)
        state_path = path.with_name(path.stem + "_state.json")
        from core.models.iris_3b.relora_bundle import bundle_path
        from core.models.iris_3b.relora_artifacts import file_digest
        manifest_path = bundle_path(path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for patch, message in [({"merge_count": state["merge_count"]+1}, "disagrees"),
                ({"relora_rng_state": None}, "RNG state"),
                ({"relora_optimizer_reset": {"step": checkpoint_step+1, "strategy": "full_reset"}}, "reset record")]:
            state_path.write_text(json.dumps(state | patch), encoding="utf-8")
            changed = deepcopy(manifest)
            changed["files"][state_path.name] = file_digest(state_path)
            manifest_path.write_text(json.dumps(changed), encoding="utf-8")
            with pytest.raises(ValueError, match=message):
                ReLoRATrainer(**(options | {"resume_from_checkpoint": str(path)}))
        state_path.write_text(json.dumps(state), encoding="utf-8")
        manifest["files"][state_path.name] = file_digest(state_path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("fault", [None, "missing", "stale", "names", "class"])
def test_empty_optimizer_restore_requires_exact_reset_receipt(monkeypatch, fault):
    from core.training.base_trainer import BaseTrainer
    owner = object.__new__(ReLoRATrainer)
    owner.log_prefix = "[ReLoRA test]"
    owner._iris_relora_empty_reset_step = 6
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))])
    state = optimizer.state_dict() | {"_sushi_opt_class": "AdamW"}
    names = [["adapter.weight"]]
    label = "run_step_000006_optimizer.pt"
    if fault == "missing":
        del owner._iris_relora_empty_reset_step
    elif fault == "stale":
        owner._iris_relora_empty_reset_step = 4
    elif fault == "names":
        names = [[None]]
    elif fault == "class":
        state["_sushi_opt_class"] = "SGD"
    calls = []
    def fallback(*args):
        calls.append(True)
        return False
    monkeypatch.setattr(BaseTrainer, "_load_optimizer_state_by_parameter_name", fallback)
    assert owner._load_optimizer_state_by_parameter_name(optimizer, state, names, names, label) == (fault is None)
    assert bool(calls) == (fault is not None)
