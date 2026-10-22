"""Local real vision teachers reach Iris updates without loader/teacher mocks."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
import torch
from safetensors.torch import save_file,load_file
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_component_contract_test import package
from core.training.repa import repa_sidecar_path


@pytest.fixture
def teacher_files(tmp_path):
    from transformers import SiglipConfig,SiglipVisionConfig,SiglipTextConfig,SiglipModel
    torch.manual_seed(239)
    vision=SiglipVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=4,image_size=16,patch_size=4)
    text=SiglipTextConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=4,vocab_size=32,max_position_embeddings=8)
    teacher=SiglipModel(SiglipConfig(vision_config=vision.to_dict(),text_config=text.to_dict()))
    base=tmp_path/"teacher_base";teacher.save_pretrained(base)
    expected=deepcopy(teacher.vision_model)
    with torch.no_grad():expected.embeddings.position_embedding.weight[0,0]+=.03125
    tagger=tmp_path/"tagger";tagger.mkdir()
    tensors={"vision_encoder."+name:value.contiguous() for name,value in expected.state_dict().items()}
    tensors.update({"head.weight":torch.zeros(2,16),"head.bias":torch.zeros(2)})
    checkpoint=tagger/"best_f1.safetensors";save_file(tensors,checkpoint)
    metadata={"vision_encoder_repo":str(base)}
    (tagger/"base_model_metadata.json").write_text(json.dumps(metadata),encoding="utf-8")
    (tagger/"best_f1_metadata.json").write_text(json.dumps(metadata),encoding="utf-8")
    return base,tagger,checkpoint,teacher.vision_model.state_dict(),expected.state_dict()


def options_for(source,teacher_files):
    base,tagger,checkpoint,_,_=teacher_files
    return dict(repa_enable=True,repa_encoder_source="siglip2" if source=="siglip2" else "tagger",
        repa_siglip2_repo=str(base),repa_tagger_model_dir=str(checkpoint if source=="tagger_file" else tagger),
        repa_encoder_resolution=16,repa_align_depth=0,repa_weight=.6,repa_proj_lr_factor=2.,
        repa_profile_steps=2,text_encoding_mode="pre_encoded_cache",seed=17)


def make_owner(tmp_path,monkeypatch,method,source,teacher_files,hybrid=False):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    first,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");first.cleanup()
    config=options_for(source,teacher_files)
    if hybrid:
        from iris_3b_rewiring_test import fixture
        from core.models.iris_3b.loader import save_model
        from core.models.iris_3b.residual_unet import stream_widths
        from core.rewiring.hybrid_spec import default_hybrid_spec
        model,cfg,spec=fixture()
        root=save_model(model,cfg,tmp_path/"hybrid_base.safetensors")
        config.update(dit_rewiring_mode="configure",dit_rewiring_spec=default_hybrid_spec(spec,stream_widths(cfg.model)))
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    args=dict(model_path=str(root),output_dir=str(tmp_path/"real_repa"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",learning_rate=.0003,train_config=config)
    if method=="lora":args.update(lora_rank=4,lora_alpha=6)
    return cls(**args),data,cls,args


def train(owner,data,steps):
    owner.train([data],num_epochs=steps,total_steps=steps,batch_size=1,optimizer_type="adamw",
        save_every_n_steps=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",
        multi_noise_timesteps=2,gradient_accumulation_steps=2)


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("source",["siglip2","tagger_file","tagger_dir"])
@pytest.mark.parametrize("hybrid",[False,True])
def test_real_teacher_frozen_updates_projector_and_survives_resume(tmp_path,monkeypatch,teacher_files,method,source,hybrid):
    owner,data,cls,args=make_owner(tmp_path,monkeypatch,method,source,teacher_files,hybrid)
    expected=teacher_files[3 if source=="siglip2" else 4]
    before=deepcopy(owner.repa_projector.state_dict())
    denoiser=deepcopy(owner.transformer.state_dict())
    try:
        assert owner.repa_enc_dim==16 and owner.repa_size==16
        assert not owner.repa_encoder.training
        assert all(not p.requires_grad for p in owner.repa_encoder.parameters())
        for name,value in owner.repa_encoder.state_dict().items():
            torch.testing.assert_close(value,expected[name],rtol=0,atol=0)
        train(owner,data,2)
        assert any(not torch.equal(value,owner.repa_projector.state_dict()[name]) for name,value in before.items())
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in denoiser.items())
        assert all(p.grad is None for p in owner.repa_encoder.parameters())
        for name,value in owner.repa_encoder.state_dict().items():
            torch.testing.assert_close(value,expected[name],rtol=0,atol=0)
        assert owner._repa_profile_calls==0 and owner._repa_profile_events is None
        assert owner._repa_profile_cuda_warned
        checkpoint=next(owner.output_dir.glob("*step_000002.safetensors"))
        saved=load_file(repa_sidecar_path(checkpoint))
        for name,value in owner.repa_projector.state_dict().items():
            torch.testing.assert_close(value,saved[name],rtol=0,atol=0)
        owner.cleanup()
        resumed=cls(**dict(args,resume_from_checkpoint=str(checkpoint)))
        try:
            for name,value in resumed.repa_projector.state_dict().items():
                torch.testing.assert_close(value,saved[name],rtol=0,atol=0)
            restored=[];original=resumed.load_optimizer_state
            def load(*a,**kw):
                result=original(*a,**kw);restored.append(result);return result
            monkeypatch.setattr(resumed,"load_optimizer_state",load)
            train(resumed,data,4)
            assert restored==[True]
            assert any(not torch.equal(value,resumed.repa_projector.state_dict()[name]) for name,value in saved.items())
            assert list(resumed.output_dir.glob("*step_000004.safetensors"))
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("damage",["truncated","geometry","keys","nonfinite"])
def test_existing_bad_projector_refuses_instead_of_initializing_fresh(tmp_path,monkeypatch,teacher_files,method,damage):
    owner,data,cls,args=make_owner(tmp_path,monkeypatch,method,"siglip2",teacher_files)
    try:
        train(owner,data,2)
        checkpoint=next(owner.output_dir.glob("*step_000002.safetensors"))
        sidecar=Path(repa_sidecar_path(checkpoint))
        state={name:value.clone() for name,value in load_file(sidecar).items()}
        if damage=="truncated":sidecar.write_bytes(b"invalid projector")
        else:
            key=next(iter(state))
            if damage=="geometry":state[key]=state[key][:-1]
            if damage=="keys":del state[key]
            if damage=="nonfinite":state[key].reshape(-1)[0]=float("nan")
            save_file(state,sidecar)
        owner.cleanup()
        from core.training import base_trainer
        writers=[];original=base_trainer.SummaryWriter
        def writer(*a,**kw):
            value=original(*a,**kw);writers.append(value);return value
        monkeypatch.setattr(base_trainer,"SummaryWriter",writer)
        with pytest.raises(ValueError,match="Iris REPA projector restore failed"):
            cls(**dict(args,resume_from_checkpoint=str(checkpoint)))
        assert len(writers)==1 and writers[0].file_writer is None
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("options",[
    {"repa_encoder_source":"other"},{"repa_target_source":"latent_stem"},
    {"repa_profile_steps":-1},{"repa_profile_steps":True},{"repa_profile_steps":1.5},
    {"repa_enable":"true"}])
def test_invalid_raw_repa_refused_before_weights(package,tmp_path,monkeypatch,options):
    from core.training.full_parameter_trainer import FullParameterTrainer
    def forbidden(*a,**kw):pytest.fail("invalid REPA request reached Iris weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError,match="Iris .*repa|Iris REPA"):
        FullParameterTrainer(model_path=str(package),output_dir=str(tmp_path/"invalid"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,
            train_config=dict(repa_enable=True)|options)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("source", ["siglip2", "tagger_file", "tagger_dir"])
def test_public_teacher_configuration_preserves_sources(package, teacher_files, strict, source):
    from api.routes import TrainingRunCreateRequest
    request = TrainingRunCreateRequest(base_model_path=str(package), training_method="lora",
        strict_validation=strict, **options_for(source, teacher_files))
    record = request.model_dump()
    for key, value in options_for(source, teacher_files).items():
        assert record[key] == value


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("options", [{"repa_encoder_source":"other"}, {"repa_target_source":"latent_stem"}])
def test_public_invalid_teacher_refuses(package, strict, options):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError, match="Iris .*repa|Iris REPA"):
        TrainingRunCreateRequest(base_model_path=str(package), training_method="lora",
            strict_validation=strict, repa_enable=True, **options)
