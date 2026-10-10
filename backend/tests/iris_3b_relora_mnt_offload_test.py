"""Actual Iris ReLoRA MNT/checkpoint-input offload and continuation parity."""
from copy import deepcopy
import pytest
import torch
from core.training.relora_trainer import ReLoRATrainer
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_checkpoint_offload_test import options as offload_options


@pytest.mark.parametrize("mode,offload",[("independent","blocking"),("shared","pinned"),
                                        ("antithetic","both"),("trajectory","blocking")])
def test_actual_mnt_offload_merge_and_resume(tmp_path,monkeypatch,mode,offload):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    initial.cleanup()
    data.items=data.items*4
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    arguments=dict(model_path=str(root),device="cpu",weight_dtype="fp32",training_dtype="fp32",
        mixed_precision=False,attention_backend="native",lora_rank=4,lora_alpha=6,
        relora_merge_every=2,restart_warmup_steps=2)
    config=dict(seed=17,gradient_checkpointing=True,stratified_timesteps=True,
                text_encoding_mode="pre_encoded_cache")
    train=dict(num_epochs=10,total_steps=8,batch_size=1,gradient_accumulation_steps=2,
        multi_noise_timesteps=3,multi_noise_mode=mode,trajectory_blend_alpha=.7,
        optimizer_type="adamw",save_every_n_steps=2,sample_every_n_steps=0,
        max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,
        enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    from core.training.ops import iris_3b_ops
    original=iris_3b_ops.train_step
    traces=[]
    noises=[]
    noise_like=iris_3b_ops.training_noise_like
    def draw(owner,clean):
        value=noise_like(owner,clean)
        noises.append(value.detach().clone())
        return value
    monkeypatch.setattr(iris_3b_ops,"training_noise_like",draw)
    def step(owner,ctx):
        row=dict(rng=torch.get_rng_state().clone(),
            time=ctx.timesteps.detach().clone(),
            rates=[group["lr"] for group in owner.optimizer.param_groups])
        result=original(owner,ctx)
        active=owner._active_mnt_noise
        row["noise"]=noises[-1] if active is None else active.detach().clone()
        row["loss"]=result[0].detach().clone()
        traces.append(row)
        return result
    monkeypatch.setattr(iris_3b_ops,"train_step",step)
    def snapshot(owner):
        return dict(weights=deepcopy(owner.transformer.state_dict()),
            optimizer=deepcopy(owner.optimizer.state_dict()),rng=torch.get_rng_state().clone(),
            merges=owner.merge_count,scheduler=owner.lr_scheduler.last_epoch)
    def compare(owner,reference):
        assert torch.equal(reference["rng"],torch.get_rng_state())
        assert (owner.merge_count,owner.lr_scheduler.last_epoch)==(reference["merges"],reference["scheduler"])
        for name,value in owner.transformer.state_dict().items():
            torch.testing.assert_close(value,reference["weights"][name],rtol=2e-5,atol=1e-6)
        current=owner.optimizer.state_dict()
        assert current["param_groups"]==reference["optimizer"]["param_groups"]
        assert current["state"].keys()==reference["optimizer"]["state"].keys()
        for index,state in current["state"].items():
            for name,value in state.items():
                expected=reference["optimizer"]["state"][index][name]
                if torch.is_tensor(value):
                    torch.testing.assert_close(value,expected,rtol=2e-5,atol=1e-6)
                else:
                    assert value==expected
    reference=None
    expected_traces=None
    for setting in ("off",offload):
        owner=ReLoRATrainer(**arguments,output_dir=str(tmp_path/setting/"run"),
            train_config=config|offload_options(setting))
        resumed=None
        try:
            traces.clear()
            owner.train([data],**train)
            assert owner.merge_count==4
            if setting=="off":
                reference=snapshot(owner)
                expected_traces=deepcopy(traces)
                continue
            compare(owner,reference)
            assert len(traces)==len(expected_traces)
            for current,expected in zip(traces,expected_traces):
                assert torch.equal(current["rng"],expected["rng"])
                assert current["rates"]==expected["rates"]
                for key in ("time","noise","loss"):
                    torch.testing.assert_close(current[key],expected[key],rtol=0,atol=0)
            checkpoint=owner.output_dir/"run_step_000006.safetensors"
            assert checkpoint.is_file()
            traces.clear()
            resumed=ReLoRATrainer(**arguments,output_dir=str(tmp_path/"resume"/"run"),
                resume_from_checkpoint=str(checkpoint),train_config=config|offload_options(setting))
            resumed.train([data],**train)
            compare(resumed,reference)
            assert traces and len(traces)<len(expected_traces)
            for current,expected in zip(traces,expected_traces[-len(traces):]):
                assert torch.equal(current["rng"],expected["rng"])
                assert current["rates"]==expected["rates"]
                for key in ("time","noise","loss"):
                    torch.testing.assert_close(current[key],expected[key],rtol=2e-5,atol=1e-6)
        finally:
            for active in (resumed,owner):
                if active is not None:
                    active.cleanup()
    assert not torch.cuda.is_initialized()
