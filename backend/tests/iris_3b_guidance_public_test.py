"""Actual Iris null teacher, public trainer continuation and API transport."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_training_test import fixture as training_fixture
from iris_3b_rewiring_test import fixture as model_fixture
from core.models.iris_3b.partition_training import training_plan,backward_regions
from core.models.iris_3b.partition import IrisPartitionInput
from core.models.iris_3b.residual_unet import restore_topology,stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.models.iris_3b.partition_global import install,declaration as global_declaration
from core.training.ops.iris_3b_ops import prepare_training_pair,train_step


def fixture():
    owner,ctx,positive,negative=training_fixture()
    owner.text_encoder.requires_grad_(False)
    return owner,ctx,positive,negative


def settings(mode="stochastic",**extra):
    return dict(qwen_guidance_loss_weight=.4,qwen_guidance_loss_high_noise_weight=.85,
        qwen_guidance_loss_weight_schedule="high_noise_smoothstep",
        qwen_guidance_loss_ramp_start=.1,qwen_guidance_loss_ramp_end=.8,
        qwen_guidance_loss_mix_mode=mode,qwen_guidance_loss_scale=4.,
        qwen_guidance_loss_schedule="sigma",qwen_guidance_loss_extrapolation_max_rms=.15,**extra)


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("count",[1,2,4])
@pytest.mark.parametrize("mode",["blend","stochastic"])
@pytest.mark.parametrize("globals",[False,True])
def test_actual_teacher_loss_all_parameter_and_input_gradients(profile,count,mode,globals):
    owner,ctx,_,_=fixture();model,cfg,spec=model_fixture()
    if profile!="native":restore_topology(model,spec if profile=="residual" else default_hybrid_spec(spec,stream_widths(cfg.model)))
    if globals:
        module=install(model,global_declaration(model,rank=3,summary_tokens=2))
        torch.nn.init.normal_(module.out.weight,std=.01)
    model.activation_checkpointing="full"
    owner.transformer=model;owner.iris_3b_config=cfg
    owner.config=settings(mode,dit_partition_training_enabled=count>1,dit_partition_mode="fixed",
        dit_partition_fixed_count=max(2,count),dit_partition_halo_tokens=2,dit_partition_gradient_checkpointing_blocks=1)
    cfg.flow.shift=3.
    owner._guidance_draw=torch.tensor([0.,.9])
    owner.reconstruction_loss_weight=.35;owner._collect_concept_sample_loss=True
    owner.use_grad_scaler=False
    ctx.latents=torch.randn(2,3,16,24).requires_grad_()
    ctx.text_embeddings=torch.randn(2,8,2,32,requires_grad=True)
    ctx.attention_mask=torch.ones(2,8,dtype=torch.long);ctx.timesteps=torch.tensor([.3,.7])
    ctx.cfg_drop_mask=torch.tensor([False,True])
    blank=torch.randn(1,5,2,32,requires_grad=True);blank_mask=torch.tensor([1,1,1,1,0])
    owner._qwen_guidance_blank_encoding=(blank,blank_mask)
    owner._active_mnt_noise=torch.randn_like(ctx.latents)
    reference=deepcopy(model);reference._training_gradient_checkpointing_blocks=1 if count>1 else None
    text=ctx.text_embeddings.detach().clone().requires_grad_();pixels=ctx.latents.detach().clone().requires_grad_()
    noisy,time,noise,sigma=prepare_training_pair(owner,pixels,ctx.timesteps);target=(noise-pixels).float()
    p=cfg.model.patch_size
    crop=lambda v,b:v[...,p*b.top:p*b.bottom,p*b.left:p*b.right]
    plan=training_plan(owner,pixels) if count>1 else None
    t=((sigma.flatten()-.1)/.7).clamp(0,1);probability=(.4+.45*t*t*(3-2*t))*torch.tensor([1.,0.])
    mix=probability if mode=="blend" else (owner._guidance_draw<probability).float()
    predictions=[];nulls=[];fractions=[];targets=[];noisy_cores=[];clean_cores=[]
    regions=[None] if plan is None else plan.regions
    for r in regions:
        context=None if r is None else IrisPartitionInput(plan.full_height,plan.full_width,r.input,noisy)
        local=noisy if r is None else crop(noisy,r.input)
        kwargs={} if context is None else {"partition_input":context}
        with torch.no_grad():
            teacher_kwargs={} if context is None else {"partition_input":IrisPartitionInput(plan.full_height,plan.full_width,r.input,noisy[:1])}
            teacher=reference(local[:1],time[:1],blank.detach(),y_mask=blank_mask.view(1,-1),**teacher_kwargs).x
            null=torch.zeros_like(local);null[:1]=teacher
        prediction=reference(local,time,text,y_mask=ctx.attention_mask,**kwargs).x
        if r is not None:prediction=crop(prediction,r.core_in_input);null=crop(null,r.core_in_input)
        predictions.append(prediction);nulls.append(null);fractions.append(1. if r is None else r.core.tokens/plan.full_tokens)
        targets.append(target if r is None else crop(target,r.core))
        noisy_cores.append(noisy if r is None else crop(noisy,r.core));clean_cores.append(pixels if r is None else crop(pixels,r.core))
    distance=sum(f*(sigma*(target-null)).square().mean((1,2,3)) for f,target,null in zip(fractions,targets,nulls))
    effective=1+torch.minimum(3*sigma.flatten(),.15/distance.detach().sqrt().clamp_min(torch.finfo(torch.float32).tiny))
    prediction_items=torch.zeros(2);recon_items=torch.zeros(2);expected=0.
    for f,pred,null,target,xt,clean in zip(fractions,predictions,nulls,targets,noisy_cores,clean_cores):
        ordinary=(pred-target).square().mean((1,2,3))
        guided_target=null+effective[:,None,None,None]*(target-null)
        guided=(pred-guided_target).square().mean((1,2,3))
        per_item=(1-mix)*ordinary+mix*guided
        recon=(xt-sigma*pred-clean).square().mean((1,2,3))
        prediction_items+=f*per_item.detach();recon_items+=f*recon.detach()
        expected=expected+f*((1-.35)*per_item+.35*recon).mean()
    (expected*.37).backward()
    records=[];original=model.forward
    def capture(*args,**kwargs):
        records.append((torch.is_grad_enabled(),args[0].shape[0],args[2].shape[1],kwargs.get("partition_input")))
        return original(*args,**kwargs)
    model.forward=capture
    if plan is None:
        loss,pred_loss,recon_loss=train_step(owner,ctx);(loss*.37).backward()
        result=(float(loss.detach()),float(pred_loss),float(recon_loss))
    else:result=backward_regions(owner,ctx,plan=plan,backward_scale=.37)
    torch.testing.assert_close(torch.tensor(result),torch.tensor([float(expected.detach()),float(prediction_items.mean()),float(recon_items.mean())]),rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(ctx.latents.grad,pixels.grad,rtol=2e-5,atol=2e-7)
    torch.testing.assert_close(ctx.text_embeddings.grad,text.grad,rtol=2e-5,atol=2e-7)
    for (name,a),(other,b) in zip(model.named_parameters(),reference.named_parameters()):
        assert name==other and (a.grad is None)==(b.grad is None),name
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-7,msg=name)
    assert blank.grad is None
    teacher_records=[r for r in records if not r[0]]
    assert len(teacher_records)==count and all(r[1:3]==(1,5) for r in teacher_records)
    if globals and count>1:assert all(r[3].full_pixels.shape[0]==1 for r in teacher_records)
    assert ctx.text_embeddings.grad.abs().sum()>0
    torch.testing.assert_close(owner._pending_concept_sample_loss,(1-.35)*prediction_items+.35*recon_items,rtol=1e-6,atol=1e-7)


@pytest.mark.parametrize("method",["full_finetune","lora"])
@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("mode",["blend","stochastic"])
@pytest.mark.parametrize("execution",["partition","full_frame"])
def test_actual_partition_guidance_mnt_gas_summary_save_resume(tmp_path,monkeypatch,method,profile,mode,execution):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run
    options=settings(mode,dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,dit_partition_global_tokens=2)
    if execution=="full_frame":options.update(dit_partition_mode="token_threshold",dit_partition_full_frame_max_tokens=100000)
    if mode=="stochastic":options.update(qwen_cfg_null_sigma_schedule=True,cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=True)
    actual_run(tmp_path,monkeypatch,method,profile,2,global_options=options)


@pytest.mark.parametrize("options",[
    dict(qwen_cfg_null_sigma_schedule=True,qwen_guidance_loss_weight=.5),
    dict(qwen_cfg_null_sigma_schedule=True,qwen_guidance_loss_weight=.5,cfg_uncond_drop_rate=.5,multi_noise_timesteps=2,cfg_uncond_drop_per_mnt=False),
    dict(qwen_guidance_loss_weight=.5,qwen_guidance_loss_scale=11),
    dict(qwen_guidance_loss_weight=.5,qwen_guidance_loss_schedule="bad"),
    dict(qwen_guidance_loss_weight=float("nan"))])
def test_public_and_raw_guidance_prerequisites_refuse_before_weights(tmp_path,monkeypatch,options):
    from api.routes import TrainingRunCreateRequest
    from core.training.full_parameter_trainer import FullParameterTrainer
    initial,_,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    def forbidden(*a,**k):pytest.fail("invalid guidance reached weight loading")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError):TrainingRunCreateRequest(base_model_path=str(root),training_method="full_finetune",**options)
    with pytest.raises(ValueError):FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/"bad"),device="cpu",weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,train_config=options)


@pytest.mark.parametrize("method",["full_finetune","lora"])
@pytest.mark.parametrize("text_mode",["onthefly_gpu","swap_onthefly","pre_encoded_cache","cpu_prefetch"])
def test_sigma_null_guidance_across_real_text_residency_modes(tmp_path,monkeypatch,method,text_mode):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,root=setup(tmp_path,monkeypatch,text_mode);initial.cleanup()
    cls=FullParameterTrainer if method=="full_finetune" else LoRATrainer
    options=settings(qwen_cfg_null_sigma_schedule=True,cfg_uncond_drop_rate=.6,cfg_uncond_drop_per_mnt=True)
    owner=cls(model_path=str(root),output_dir=str(tmp_path/"guided"),device="cpu",weight_dtype="fp32",
        training_dtype="fp32",mixed_precision=False,attention_backend="native",train_config=dict(seed=17,text_encoding_mode=text_mode,**options))
    from core.models.iris_3b import training_guidance
    records=[];original=training_guidance.condition
    def capture(trainer,sigma,labels=None):
        declaration,mix,selected=original(trainer,sigma,labels)
        draw=trainer._guidance_draw
        t=((sigma-.1)/.7).clamp(0,1);probability=.4+.45*t*t*(3-2*t)
        assert torch.equal(labels,(draw>=probability)&(draw<probability+(1-probability)*.6))
        assert torch.equal(selected,draw<probability) if declaration is not None else not bool((draw<probability).any())
        records.append((labels.clone(),None if selected is None else selected.clone()))
        return declaration,mix,selected
    monkeypatch.setattr(training_guidance,"condition",capture)
    try:
        before=deepcopy(owner.transformer.state_dict())
        owner.train([data],num_epochs=4,total_steps=4,batch_size=1,multi_noise_timesteps=2,
            gradient_accumulation_steps=2,save_every_n_steps=2,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode=text_mode,latent_encoding_mode="onthefly_gpu")
        assert len(records)>=4
        assert owner._qwen_guidance_blank_encoding[0].ndim==4
        assert not owner._qwen_guidance_blank_encoding[0].requires_grad
        assert any(not torch.equal(v,owner.transformer.state_dict()[k]) for k,v in before.items())
        assert next(owner.output_dir.glob("*step_000004.safetensors")).is_file()
    finally:owner.cleanup()


def test_actual_teacher_autocast_scope_preserves_positive_parameter_gradients():
    from core.models.iris_3b.training_guidance import teacher_prediction
    owner,ctx,_,_=fixture();model,cfg,_=model_fixture()
    owner.transformer=model;owner.iris_3b_config=cfg;owner.mixed_precision=True;owner.training_dtype=torch.bfloat16
    owner._qwen_guidance_blank_encoding=(torch.zeros(1,5,2,32),torch.ones(5,dtype=torch.long))
    teacher=teacher_prediction(owner,ctx.latents,torch.tensor([200.,700.]),torch.tensor([True,False]))
    assert not teacher.requires_grad
    with torch.autocast("cpu",dtype=torch.bfloat16):output=model(ctx.latents,torch.tensor([200.,700.]),ctx.text_embeddings,y_mask=ctx.attention_mask).x
    output.float().square().mean().backward()
    assert model.final_layer.linear.weight.grad.abs().sum()>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if n.startswith("blocks."))


@pytest.mark.parametrize("method",["full_finetune","lora"])
@pytest.mark.parametrize("canonical",[False,True])
def test_guidance_request_yaml_runner_edit_and_openapi_preserve_all_ten_options(tmp_path,monkeypatch,method,canonical):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from core.models.iris_3b.training_contract import validate_training_options
    initial,_,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    options=settings(qwen_cfg_null_sigma_schedule=True,cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=True)
    if canonical:
        options={key.removeprefix("qwen_") if key.startswith("qwen_guidance_loss_") else key:value for key,value in options.items()}
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=4,multi_noise_timesteps=2,**options)
    generate=getattr(TrainingConfigGenerator,"generate_"+method+"_config")
    process=yaml.safe_load(generate(request.model_dump(),run_name="guided",base_model_path=str(root),output_dir=str(tmp_path)))["config"]["process"][0]
    validate_training_options(process["train"])
    restored=_extract_request_params_from_yaml(process,job=method)
    properties=yaml.safe_load(open("openapi.yaml",encoding="utf-8"))["components"]["schemas"]["TrainingRunCreateRequest"]["properties"]
    keys=[key for key in options if key.startswith(("qwen_","guidance_loss_"))]
    assert len(keys)==10
    for key in keys:
        field=key.removeprefix("qwen_") if key.startswith("qwen_guidance_loss_") else key
        assert process["train"][field]==restored[field]==options[key],field
        assert properties[key]["description"]
        if key.startswith("qwen_guidance_loss_"):
            assert properties[key]["deprecated"] is True
        assert properties[key]["default"]==TrainingRunCreateRequest.model_fields[key].default==TRAINING_DEFAULTS[key]


@pytest.mark.parametrize("count",[1,2])
@pytest.mark.parametrize("micro",[1,2])
def test_real_two_stage_microbatch_slices_draw_null_labels_and_shared_input_gradients(count,micro):
    from core.training.base_trainer import BaseTrainer
    from core.training.arch.base_arch import TrainStepContext
    from cfg_null_minit2i_test import _micro_batch
    owner,ctx,_,_=fixture();model,cfg,_=model_fixture()
    owner.transformer=model;owner.iris_3b_config=cfg
    owner.config=settings(dit_partition_training_enabled=count>1,dit_partition_mode="fixed",dit_partition_fixed_count=2,dit_partition_halo_tokens=2)
    owner._qwen_guidance_blank_encoding=(torch.zeros(1,5,2,32),torch.ones(5,dtype=torch.long))
    owner.reconstruction_loss_weight=.2;owner.use_grad_scaler=False
    source=torch.randn(4,3,16,24,requires_grad=True);text_source=torch.randn(4,8,2,32,requires_grad=True)
    pixels=source*.8;text=text_source*1.1
    noise=torch.randn_like(pixels);time=torch.tensor([.2,.4,.6,.8]);draw=torch.tensor([0.,.9,.99,.1]);labels=torch.tensor([False,False,True,False])
    owner._active_mnt_noise=noise;owner._guidance_draw=draw
    full=TrainStepContext(latents=pixels,text_embeddings=text,attention_mask=torch.ones(4,8,dtype=torch.long),timesteps=time,cfg_drop_mask=labels)
    reference=deepcopy(model);original=model
    owner.transformer=reference
    if count==1:train_step(owner,full)[0].backward()
    else:backward_regions(owner,full,plan=training_plan(owner,pixels),backward_scale=1.)
    expected_source=source.grad.clone();expected_text=text_source.grad.clone()
    source.grad=None;text_source.grad=None
    owner.transformer=original
    batch=_micro_batch(4,labels)
    batch.update(mnt_latents=source*.8,mnt_text_embeddings=text_source*1.1,mnt_attention_mask=full.attention_mask,
        timesteps=time,mnt_noise=noise,guidance_draw=draw)
    seen=[]
    def execute(**kw):
        owner._guidance_draw=kw["guidance_draw"];owner._active_mnt_noise=kw["mnt_noise"]
        seen.append((kw["guidance_draw"].clone(),kw["cfg_drop_mask"].clone()))
        context=TrainStepContext(latents=kw["mnt_latents"],text_embeddings=kw["mnt_text_embeddings"],
            attention_mask=kw["mnt_attention_mask"],timesteps=kw["timesteps"],cfg_drop_mask=kw["cfg_drop_mask"])
        if count==1:
            loss,pred,recon=train_step(owner,context);(loss*kw["loss_scale"]).backward()
            return float(loss.detach()),float(pred),float(recon)
        return backward_regions(owner,context,plan=training_plan(owner,context.latents),backward_scale=kw["loss_scale"])
    stub=SimpleNamespace(_execute_forward_backward=execute,_slice_aux=BaseTrainer._slice_aux,
        _reset_fused_group_counters=lambda:None,_flush_fused_group_partials=lambda:None)
    BaseTrainer._microbatch_two_stage(stub,micro,4,batch)
    assert torch.equal(torch.cat([v[0] for v in seen]),draw)
    assert torch.equal(torch.cat([v[1] for v in seen]),labels)
    torch.testing.assert_close(source.grad,expected_source,rtol=2e-5,atol=2e-7)
    torch.testing.assert_close(text_source.grad,expected_text,rtol=2e-5,atol=2e-7)
    for (name,a),(_,b) in zip(original.named_parameters(),reference.named_parameters()):
        assert (a.grad is None)==(b.grad is None),name
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-7,msg=name)


@pytest.mark.parametrize("stop_at",[2,4])
def test_guidance_partition_cancellation_restores_checkpoint_scope_and_parameter_bits(stop_at):
    owner,ctx,_,_=fixture();model,cfg,_=model_fixture()
    owner.transformer=model;owner.iris_3b_config=cfg;owner.use_grad_scaler=False
    owner.config=settings("blend",dit_partition_training_enabled=True,dit_partition_mode="fixed",dit_partition_fixed_count=2,
        dit_partition_halo_tokens=2,dit_partition_gradient_checkpointing_blocks=1)
    ctx.latents=torch.randn(2,3,16,24);owner._active_mnt_noise=torch.randn_like(ctx.latents)
    owner._qwen_guidance_blank_encoding=(torch.zeros(1,5,2,32),torch.ones(5,dtype=torch.long))
    model._training_gradient_checkpointing_blocks=3
    snapshot=deepcopy(model.state_dict());checks=[]
    def stop():
        checks.append(1)
        if len(checks)==stop_at:raise RuntimeError("cancelled")
    owner._check_stop_requested=stop
    with pytest.raises(RuntimeError,match="cancelled"):
        backward_regions(owner,ctx,plan=training_plan(owner,ctx.latents),backward_scale=1.)
    assert model._training_gradient_checkpointing_blocks==3
    for key,value in snapshot.items():assert torch.equal(value,model.state_dict()[key])


@pytest.mark.parametrize("method",["full_finetune","lora"])
def test_high_noise_only_public_guidance_initializes_teacher_and_resumes(tmp_path,monkeypatch,method):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run
    options=settings(qwen_cfg_null_sigma_schedule=True,cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=True,
        dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,dit_partition_global_tokens=2)
    options.update(qwen_guidance_loss_weight=0.,qwen_guidance_loss_high_noise_weight=1.)
    actual_run(tmp_path,monkeypatch,method,"native",2,global_options=options)


@pytest.mark.parametrize("fp8",["fp8_e4m3fn","fp8_e5m2"])
def test_guidance_frozen_fp8_base_actual_lora_optimizer_and_generation_restore(tmp_path,monkeypatch,fp8):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run
    options=settings("blend",dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,dit_partition_global_tokens=2)
    actual_run(tmp_path,monkeypatch,"lora","native",2,fp8=fp8,global_options=options)


def test_public_guidance_accepts_trainable_text_encoder(tmp_path,monkeypatch):
    from api.routes import TrainingRunCreateRequest
    from core.models.iris_3b.training_contract import validate_training_options
    initial,_,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    options=settings(train_text_encoder=True,text_encoding_mode="onthefly_gpu")
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method="full_finetune",**options)
    assert request.train_text_encoder and request.guidance_loss_weight==.4
    validate_training_options(options)


def test_implicit_iris_mix_mode_keeps_shared_batch_draw(tmp_path,monkeypatch):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.iris_3b import training_guidance
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    initial.cleanup()
    owner=FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/"implicit"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,attention_backend="native",
        train_config={"seed":17,"guidance_loss_weight":.5})
    original=training_guidance.condition
    draws=[]
    def capture(trainer,sigma,labels=None):
        assert trainer._guidance_draw is not None
        draws.append(trainer._guidance_draw.clone())
        return original(trainer,sigma,labels)
    monkeypatch.setattr(training_guidance,"condition",capture)
    try:
        owner.train([data],num_epochs=4,total_steps=2,batch_size=1,multi_noise_timesteps=2,
            gradient_accumulation_steps=2,save_every_n_steps=0,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode="pre_encoded_cache",
            latent_encoding_mode="onthefly_gpu")
        assert len(draws)==2
    finally:
        owner.cleanup()
