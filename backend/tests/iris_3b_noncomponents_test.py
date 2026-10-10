"""Native RGB ownership and dormant foreign settings must not create components."""
from copy import deepcopy
import pytest
import torch
from safetensors import safe_open
from iris_3b_component_contract_test import package
from iris_3b_full_trainer_test import setup,cpu_threads

BAD=[{"bundle_vae":True},{"vae_swap_source":"registry:flux1"},
     {"vae_swap_source":"file:missing.safetensors"},{"sdxl_vae_type":"flux1"}]
LR_KEYS=("text_encoder_lr","text_encoder_1_lr","text_encoder_2_lr","image_encoder_lr","vision_encoder_lr")


@pytest.mark.parametrize("options",BAD)
@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("strict",[False,True])
def test_public_explicit_vae_refused_before_weights(package,monkeypatch,options,method,strict):
    from api.routes import TrainingRunCreateRequest
    def forbidden(*args,**kw):pytest.fail("unsupported VAE request reached weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError,match="Iris uses native RGB pixels without a VAE"):
        TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
            strict_validation=strict,**options)


@pytest.mark.parametrize("options",BAD+[{"vae_path":"missing.safetensors"},{"bundle_vae":"false"}])
@pytest.mark.parametrize("method",["lora","full"])
def test_direct_explicit_vae_refused_before_weights(package,tmp_path,monkeypatch,options,method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*args,**kw):pytest.fail("unsupported VAE request reached weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    with pytest.raises(ValueError,match="Iris .*VAE|Iris bundle_vae"):
        cls(model_path=str(package),output_dir=str(tmp_path/"invalid"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,train_config=options)


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("dtype",["fp32","fp16","bf16"])
@pytest.mark.parametrize("micro",[False,True])
def test_dormant_settings_keep_native_rgb_frozen_encoder_and_optimizer_ownership(tmp_path,monkeypatch,method,dtype,micro):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    first,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");first.cleanup()
    config=dict(seed=17,vae_dtype=dtype,bundle_vae=None if micro else False,
        vae_swap_source="",sdxl_vae_type="sdxl" if micro else "none",
        vae_swap_new_channel_init="paired_spatial",vae_swap_calibration_samples=7,
        vae_swap_calibration_resolution=128,sdxl_micro_conditioning=micro,
        minit2i_label_drop_rate=.4,text_encoding_mode="pre_encoded_cache")
    config.update({key:.03+index*.01 for index,key in enumerate(LR_KEYS)})
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    args=dict(model_path=str(root),output_dir=str(tmp_path/"native"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype=dtype,mixed_precision=False,
        attention_backend="native",learning_rate=.0003,train_config=config)
    if method=="lora":args.update(lora_rank=4,lora_alpha=6)
    owner=cls(**args)
    def run(trainer,steps):
        forward=trainer.transformer.forward
        def checked_forward(*a,**kw):
            assert "time_ids" not in kw and "added_cond_kwargs" not in kw
            return forward(*a,**kw)
        monkeypatch.setattr(trainer.transformer,"forward",checked_forward)
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            optimizer_type="adamw",save_every_n_steps=1,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode="pre_encoded_cache",
            latent_encoding_mode="onthefly_gpu",multi_noise_timesteps=2)
    def assert_components(trainer,encoder_before):
        assert trainer.vae is None and trainer.vae_latent_channels==3
        assert trainer.text_encoder_2 is None
        assert trainer._last_micro_cond==(32,32,0,0,32,32)
        assert all(not p.requires_grad and p.grad is None for p in trainer.text_encoder.parameters())
        for name,value in trainer.text_encoder.state_dict().items():
            torch.testing.assert_close(value,encoder_before[name],rtol=0,atol=0)
        frozen={id(p) for p in trainer.text_encoder.parameters()}
        assert not any(id(p) in frozen for group in trainer.optimizer.param_groups for p in group["params"])
        assert all(group["lr"]==pytest.approx(.0003) for group in trainer.optimizer.param_groups)
    try:
        encoder_before=deepcopy(owner.text_encoder.state_dict());before=deepcopy(owner.transformer.state_dict())
        run(owner,2);assert_components(owner,encoder_before)
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
        checkpoint=next(owner.output_dir.glob("*step_000002.safetensors"))
        with safe_open(checkpoint,framework="pt",device="cpu") as payload:
            assert not any(key.startswith(("component.vae.","first_stage_model.")) for key in payload.keys())
            assert not any(key.startswith("component.vae.") for key in (payload.metadata() or {}))
        owner.cleanup()
        resumed=cls(**dict(args,resume_from_checkpoint=str(checkpoint)))
        try:
            encoder_before=deepcopy(resumed.text_encoder.state_dict())
            restored=[];original=resumed.load_optimizer_state
            def load(*a,**kw):
                value=original(*a,**kw);restored.append(value);return value
            monkeypatch.setattr(resumed,"load_optimizer_state",load)
            run(resumed,4);assert_components(resumed,encoder_before)
            assert restored==[True] and list(resumed.output_dir.glob("*step_000004.safetensors"))
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("method",["lora","full_finetune"])
def test_dormant_settings_public_yaml_round_trip(package,tmp_path,method):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    options=dict(vae_dtype="bf16",bundle_vae=False,vae_swap_source="",sdxl_vae_type="none",
        sdxl_micro_conditioning=False,vae_swap_new_channel_init="paired_spatial",
        vae_swap_calibration_samples=7,vae_swap_calibration_resolution=128)
    options.update({key:.04 for key in LR_KEYS})
    request=TrainingRunCreateRequest(base_model_path=str(package),training_method=method,total_steps=2,**options)
    generate=getattr(TrainingConfigGenerator,"generate_"+method+"_config")
    document=yaml.safe_load(generate(request.model_dump(),run_name="native",base_model_path=str(package),output_dir=str(tmp_path)))
    process=document["config"]["process"][0];section=process["train"]
    assert process["dtype"]["vae"]==options["vae_dtype"]
    for key,value in options.items():
        if key!="vae_dtype":assert section[key]==value


def test_explicit_alignment_exclusion_and_cfg_null_legacy_ownership():
    from core.training.vae_swap import VAE_SWAP_ALIGNMENT,resolve_vae_swap_source
    from core.training.arch import ARCH_REGISTRY
    from api.cfg_null_resolver import resolve_cfg_uncond_drop_rate
    assert set(ARCH_REGISTRY)==set(VAE_SWAP_ALIGNMENT)
    assert VAE_SWAP_ALIGNMENT["iris_3b"] is None
    assert resolve_vae_swap_source(dict(sdxl_vae_type=" SDXL "))==""
    from api.param_defaults import CFG_UNCOND_DROP_DEFAULTS_BY_ARCH
    from api.error_handlers import ValidationError
    resolution=resolve_cfg_uncond_drop_rate(dict(minit2i_label_drop_rate=.4),arch="iris_3b")
    assert resolution.source=="arch_default"
    assert resolution.rate==CFG_UNCOND_DROP_DEFAULTS_BY_ARCH.get("iris_3b")
    with pytest.raises(ValidationError,match="Supply either"):
        resolve_cfg_uncond_drop_rate(dict(minit2i_label_drop_rate=.4,cfg_uncond_drop_rate=0.),arch="iris_3b")
