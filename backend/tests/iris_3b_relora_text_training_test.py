"""Actual ReLoRA decoder merge/reset/preview and checkpoint continuation gates."""
from copy import deepcopy
import shutil
import pytest
import torch
from core.training.relora_trainer import ReLoRATrainer
from iris_3b_full_text_training_test import setup
from iris_3b_full_trainer_test import cpu_threads


@pytest.fixture
def experimental_te(monkeypatch):
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    from api.arch_capabilities import TRAINING_FEATURE_UNSUPPORTED
    from core.models.iris_3b import training_contract
    monkeypatch.setitem(TRAINING_FEATURE_UNSUPPORTED["iris_3b"]["text_encoder_training"],"methods",["controlnet"])
    original = training_contract.validate_training_components
    def validate(options):
        if options.get("training_method") == "relora":
            options = dict(options,training_method="lora")
        return original(options)
    monkeypatch.setattr(training_contract,"validate_training_components",validate)


def run(owner,data,mode,mnt,gas):
    owner.train([data],num_epochs=10,total_steps=8,batch_size=2,
        gradient_accumulation_steps=gas,multi_noise_timesteps=mnt,
        save_every_n_steps=2,sample_every_n_steps=2,
        sample_prompts=[dict(positive="red fox",negative="blue dog")],
        sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",sample_guidance_scale=3.,
        sample_seed=17,max_step_saves_to_keep=30,max_optimizer_saves_to_keep=8,
        enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode=mode,latent_encoding_mode="onthefly_gpu")


@pytest.mark.parametrize("denoiser,strategy,unit,mode,mnt,gas", [
    (False,"full_reset","steps","pre_encoded_cache",2,2),
    (True,"full_reset","steps","onthefly_gpu",1,1),
    (False,"magnitude_pruning","steps","cpu_prefetch",2,2),
    (True,"random_pruning","steps","swap_onthefly",1,1),
    (False,"full_reset","epochs","onthefly_gpu",1,1),
    (True,"magnitude_pruning","epochs","onthefly_gpu",2,2)])
def test_actual_relora_te_merge_preview_and_continuation(tmp_path,monkeypatch,experimental_te,
                                                        denoiser,strategy,unit,mode,mnt,gas):
    root,data = setup(tmp_path,monkeypatch)
    options = dict(model_path=root,output_dir=str(tmp_path/"run"),device="cpu",weight_dtype="fp32",
        training_dtype="fp32",mixed_precision=False,attention_backend="native",lora_rank=4,lora_alpha=6,
        train_unet=denoiser,train_text_encoder=True,text_encoder_1_lr=.0003,
        relora_merge_every=2,relora_merge_unit=unit,restart_warmup_steps=2,
        optimizer_reset_strategy=strategy,optimizer_pruning_ratio=.5,
        train_config=dict(seed=17,gradient_checkpointing=True,train_adapter=False,cfg_uncond_drop_rate=0.))
    from core.training.ops import iris_3b_ops
    native_step = iris_3b_ops.train_step
    traces = []
    def trace(owner,ctx):
        record = dict(rng=torch.get_rng_state().clone(),
            weights=[{key:value.clone() for key,value in module.state_dict().items()}
                     for module in (owner.transformer,owner.text_encoder)],
            rates=[group["lr"] for group in owner.optimizer.param_groups],
            inputs=[None if getattr(ctx,key) is None else getattr(ctx,key).detach().clone()
                    for key in ("latents","text_embeddings","attention_mask","timesteps")])
        result = native_step(owner,ctx)
        record["loss"] = result[0].detach().clone()
        traces.append(record)
        return result
    monkeypatch.setattr(iris_3b_ops,"train_step",trace)
    owner = ReLoRATrainer(**options)
    resumed = None
    try:
        original_decoder = {key:value.clone() for key,value in owner.text_encoder.state_dict().items()}
        original_dit = {key:value.clone() for key,value in owner.transformer.state_dict().items()}
        run(owner,data,mode,mnt,gas)
        assert owner.merge_count > 0
        assert owner._text_encoding_mode == "onthefly_gpu"
        assert owner.text_encoder.training and owner.text_encoder.is_gradient_checkpointing
        assert any(not torch.equal(value,owner.text_encoder.state_dict()[key])
                   for key,value in original_decoder.items() if ".original_module." in key)
        if not denoiser:
            assert all(torch.equal(value,owner.transformer.state_dict()[key]) for key,value in original_dit.items())
        assert list(owner.output_dir.rglob("step_*_sample_*.png"))
        reference = deepcopy(traces)
        final_rng = torch.get_rng_state().clone()
        final_weights = [{key:value.clone() for key,value in module.state_dict().items()}
                         for module in (owner.transformer,owner.text_encoder)]
        final_count,final_epoch = owner.merge_count,owner.lr_scheduler.last_epoch
        final_optimizer = deepcopy(owner.optimizer.state_dict())
        path = owner.output_dir/f"{owner.run_name}_step_000006.safetensors"
        assert path.is_file()
        from core.models.iris_3b.relora_bundle import bundle_path, validate_bundle
        record = validate_bundle(path)
        directory = tmp_path/"latest"/"run"
        directory.mkdir(parents=True)
        for name in [*record["files"],bundle_path(path).name]:
            source,target = path.parent/name,directory/name
            assert source.resolve().is_relative_to(tmp_path.resolve())
            assert target.resolve().is_relative_to(tmp_path.resolve())
            shutil.copy2(source,target)
        assert validate_bundle(directory/path.name) == record
        traces.clear()
        resumed = ReLoRATrainer(**(options|dict(output_dir=str(directory),resume_from_checkpoint="latest")))
        assert resumed.text_encoder._iris_relora_base_sha256 == resumed.transformer._iris_relora_base_sha256
        run(resumed,data,mode,mnt,gas)
        assert traces and len(traces) < len(reference)
        for current,expected in zip(traces,reference[-len(traces):]):
            assert torch.equal(current["rng"],expected["rng"])
            assert current["rates"] == expected["rates"]
            for actual,saved in zip(current["inputs"],expected["inputs"]):
                if actual is not None:
                    torch.testing.assert_close(actual,saved,rtol=2e-5,atol=1e-6)
            for actual,saved in zip(current["weights"],expected["weights"]):
                for key in actual:
                    torch.testing.assert_close(actual[key],saved[key],rtol=2e-5,atol=1e-6)
            torch.testing.assert_close(current["loss"],expected["loss"],rtol=2e-5,atol=1e-6)
        assert torch.equal(final_rng,torch.get_rng_state())
        assert (resumed.merge_count,resumed.lr_scheduler.last_epoch) == (final_count,final_epoch)
        for actual,saved in zip((resumed.transformer,resumed.text_encoder),final_weights):
            for key,value in actual.state_dict().items():
                torch.testing.assert_close(value,saved[key],rtol=2e-5,atol=1e-6)
        assert resumed.optimizer.state_dict()["param_groups"] == final_optimizer["param_groups"]
        assert set(resumed.optimizer.state_dict()["state"]) == set(final_optimizer["state"])
        for index,state in resumed.optimizer.state_dict()["state"].items():
            for key,value in state.items():
                expected = final_optimizer["state"][index][key]
                if torch.is_tensor(value):
                    torch.testing.assert_close(value,expected,rtol=2e-5,atol=1e-6)
                else:
                    assert value == expected
    finally:
        for current in (resumed,owner):
            if current is not None:
                current.cleanup()
    assert not torch.cuda.is_initialized()
