"""Control partition loss/gradient oracle and real lifecycle acceptance."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from iris_3b_training_test import fixture
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_control_trainer_test import make
from core.models.iris_3b.partition_training import training_plan,backward_regions
from core.models.iris_3b.partition import IrisPartitionInput
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.standard_control import IrisStandardControl
from core.models.iris_3b.control_training import RGBControlReduction
from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
from core.training.partition import PartitionBox
from core.training.ops.iris_3b_ops import prepare_training_pair


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("count",[2,4])
@pytest.mark.parametrize("normalize",[False,True])
@pytest.mark.parametrize("checkpointing",[False,True])
@pytest.mark.parametrize("seam_lambda",[0.,.3])
def test_control_region_gradients_match_independent_stitched_objective(kind,count,normalize,checkpointing,seam_lambda,replay_probe=False,fail_replay=False,base_format=None,skip_kwargs=None,regularization_options=None,crop_options=None,crop_oracle=None):
    owner,ctx,_,_=fixture()
    if base_format:
        from core.models.iris_3b.quantization import convert_model
        assert convert_model(owner.transformer,base_format)["converted"]>0
    owner.transformer.requires_grad_(False).eval()
    owner.transformer.activation_checkpointing="full" if checkpointing else "none"
    owner.transformer._iris_control_checkpoint_replay=checkpointing
    owner.config=dict(training_method="controlnet",dit_partition_training_enabled=True,dit_partition_mode="fixed",
        dit_partition_fixed_count=count,dit_partition_halo_tokens=2,
        dit_partition_gradient_checkpointing_blocks=1 if checkpointing else 0)
    if skip_kwargs and 'tread_config' in skip_kwargs:
        owner.tread_config=skip_kwargs['tread_config']
        owner.config.update(tread_enable=True,tread_drop_ratio=owner.tread_config['drop_ratio'],
            tread_start_block=owner.tread_config['start_block'],tread_end_block=owner.tread_config['end_block'])
    if skip_kwargs and 'blockskip_config' in skip_kwargs:
        owner.blockskip_config=skip_kwargs['blockskip_config']
        owner.config.update(owner.blockskip_config)
    if skip_kwargs and 'block_skip_config' in skip_kwargs:
        owner.block_skip_config=skip_kwargs['block_skip_config']
        owner.config.update(block_skip_rate=owner.block_skip_config['skip_rate'],
            block_skip_protect_start=owner.block_skip_config['protect_start'],
            block_skip_protect_end=owner.block_skip_config['protect_end'])
    owner.outpaint_loss_normalize=normalize;owner.outpaint_seam_grad_lambda=seam_lambda
    if regularization_options:
        from core.training.losses.regularization import setup_regularization_losses
        owner.config.update(regularization_options);owner.log_prefix='[Oracle]'
        setup_regularization_losses(owner,owner.config)
    owner.use_grad_scaler=False;owner.reconstruction_loss_weight=.35
    owner._collect_concept_sample_loss=True
    if crop_options:
        owner.config.update(crop_options);owner.vae=None
        for key,value in crop_options.items():setattr(owner,key,value)
        owner._crop_metrics={};owner.log_extra_metric=lambda key,value:owner._crop_metrics.__setitem__(key,value)
    if kind=="standard":
        network=IrisStandardControl(owner.transformer,input_channels=4,conditioning_channels=5,init_from_base=True)
        if checkpointing:network.enable_gradient_checkpointing()
    else:
        network=IrisLLLiteControl(owner.transformer,input_channels=4,conditioning_channels=5,rank=3)
    # Nonzero outputs make every upstream trainable gradient observable.
    with torch.no_grad():
        for parameter in network.parameters():
            if parameter.requires_grad:parameter.add_(torch.randn_like(parameter)*.03)
    owner.controlnet=network;owner.adapter=Iris3BControlAdapter(owner,kind,4)
    ctx.latents=torch.randn(2,3,16,24).clamp(-1,1)
    if replay_probe:ctx.latents.requires_grad_()
    owner._active_mnt_noise=torch.randn_like(ctx.latents)
    ctx.use_condition_images=True;ctx.condition_images=torch.rand(2,4,16,24,requires_grad=True)
    weights=torch.zeros(2,1,16,24);weights[0,:,:,13:]=2.;weights[1,:,:7,:]=.3
    ctx.condition_loss_weight_map=weights
    ctx.text_embeddings=ctx.text_embeddings.detach().clone().requires_grad_()
    reference=deepcopy(owner.transformer);ref_control=deepcopy(network)
    text=ctx.text_embeddings.detach().clone().requires_grad_()
    reference_condition=ctx.condition_images.detach().clone().requires_grad_()
    plan=training_plan(owner,ctx.latents)
    noisy,time,noise,sigma=prepare_training_pair(owner,ctx.latents,ctx.timesteps)
    p=owner.iris_3b_config.model.patch_size
    crop=lambda v,b:v[...,p*b.top:p*b.bottom,p*b.left:p*b.right]
    replay_modes=[];scaler_calls=[]
    if replay_probe:
        original=owner.transformer.forward;ref_original=reference.forward
        def randomized(*args,**kwargs):
            result=original(*args,**kwargs)
            factor=.75+torch.rand(())
            replay_modes.append(torch.is_grad_enabled())
            if fail_replay and torch.is_grad_enabled():raise RuntimeError("injected seam replay failure")
            return replace(result,x=result.x*factor)
        def ref_randomized(*args,**kwargs):
            result=ref_original(*args,**kwargs)
            return replace(result,x=result.x*(.75+torch.rand(())))
        owner.transformer.forward=randomized;reference.forward=ref_randomized
        owner.use_grad_scaler=True
        def scale_loss(loss):scaler_calls.append(True);return loss*16
        owner.grad_scaler=SimpleNamespace(scale=scale_loss)
    rng_start=torch.random.get_rng_state()
    predictions=[]
    for region in plan.regions:
        context=ref_control.context(reference_condition,strength=1.)
        output=reference(crop(noisy,region.input),time,text,y_mask=ctx.attention_mask,
            partition_input=IrisPartitionInput(plan.full_height,plan.full_width,region.input),control_context=context,
            **(skip_kwargs or {})).x
        predictions.append((region.core,crop(output,region.core_in_input)))
    # CopySlices preserves all region graphs for the independent full-frame oracle.
    stitched=torch.zeros_like(ctx.latents)
    for box,prediction in predictions:stitched[...,p*box.top:p*box.bottom,p*box.left:p*box.right]=prediction
    target=noise-ctx.latents
    pred=RGBControlReduction(owner,weights,ctx.latents)(stitched,target)
    recon=(noisy-sigma*stitched-ctx.latents).square().mean((1,2,3))
    combined=.65*pred+.35*recon
    total=combined.mean()
    for loss in (getattr(owner,'snr_regularization_loss',None),getattr(owner,'energy_regularization_loss',None)):
        if loss is not None:total=total+loss(noisy-sigma*stitched,ctx.latents,sigma.flatten())
    if crop_options:
        aux=crop_oracle(owner,stitched,noisy,sigma,ctx.latents,total)
        if aux is not None:total=total+aux
    scale=.37
    (total*scale*(16 if replay_probe else 1)).backward()
    rng_final=torch.random.get_rng_state()
    if replay_probe:
        image_grad=ctx.latents.grad.clone();ctx.latents.grad=None
        torch.random.set_rng_state(rng_start)
    elif crop_options:torch.random.set_rng_state(rng_start)
    base_policy=getattr(owner.transformer,"_training_gradient_checkpointing_blocks",None)
    branch_policy=getattr(getattr(network,"branch",None),"_training_gradient_checkpointing_blocks",None)
    if fail_replay:
        with pytest.raises(RuntimeError,match="injected seam replay failure"):
            backward_regions(owner,ctx,plan=plan,backward_scale=scale)
        assert torch.equal(torch.random.get_rng_state(),rng_final)
        assert len(scaler_calls)==1
        assert getattr(owner.transformer,"_training_gradient_checkpointing_blocks",None)==base_policy
        assert getattr(getattr(network,"branch",None),"_training_gradient_checkpointing_blocks",None)==branch_policy
        return
    result=backward_regions(owner,ctx,plan=plan,backward_scale=scale)
    if crop_options:
        assert torch.equal(torch.random.get_rng_state(),rng_final)
        for key,value in owner._expected_crop_metrics.items():
            torch.testing.assert_close(torch.as_tensor(owner._crop_metrics[key]),value,rtol=1e-4,atol=1e-7)
    if replay_probe:
        assert replay_modes==[False]*count+[True]*count
        assert torch.equal(torch.random.get_rng_state(),rng_final)
        assert len(scaler_calls)==1
        torch.testing.assert_close(ctx.latents.grad,image_grad,rtol=1e-4,atol=1e-7)
    assert getattr(owner.transformer,"_training_gradient_checkpointing_blocks",None)==base_policy
    assert getattr(getattr(network,"branch",None),"_training_gradient_checkpointing_blocks",None)==branch_policy
    torch.testing.assert_close(torch.tensor(result),torch.stack((total,pred.mean(),recon.mean())).detach(),rtol=1e-5,atol=1e-7)
    torch.testing.assert_close(ctx.text_embeddings.grad,text.grad,rtol=1e-4,atol=1e-7)
    for (name,a),(other,b) in zip(network.named_parameters(),ref_control.named_parameters()):
        assert name==other and (a.grad is None)==(b.grad is None),name
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=1e-4,atol=1e-7,msg=name)
    torch.testing.assert_close(ctx.condition_images.grad,reference_condition.grad,rtol=1e-4,atol=1e-7)
    assert all(parameter.grad is None for parameter in owner.transformer.parameters())
    torch.testing.assert_close(owner._last_loss_per_sample,pred.detach(),rtol=1e-5,atol=1e-7)
    assert owner._last_loss_vs_t is not None
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("mode",["preprocessor","outpaint"])
@pytest.mark.parametrize("count",[2,4])
@pytest.mark.parametrize("guided",[False,True])
def test_actual_partition_control_update_sample_save_and_resume(tmp_path,monkeypatch,kind,mode,count,guided,extra_options=None):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    data.items[0]["reference_images"]=[data.items[0]["image_path"]]
    config=dict(dit_partition_training_enabled=True,dit_partition_mode="fixed",dit_partition_fixed_count=count,
        dit_partition_halo_tokens=2,gradient_checkpointing=True)
    config.update(extra_options or {})
    if guided:config.update(qwen_guidance_loss_weight=.5,qwen_guidance_loss_mix_mode="blend",
        qwen_guidance_loss_scale=2.,qwen_guidance_loss_extrapolation_max_rms=.1)
    def trainer(resume=None):
        result=make(root,tmp_path/"control/run",mode,resume,controlnet_type=kind,train_config=config,outpaint_seam_grad_lambda=.2)
        if (extra_options or {}).get('regularization_type'):
            from core.training.losses.regularization import setup_regularization_losses
            setup_regularization_losses(result,result.config)
        return result
    options=dict(num_epochs=3,batch_size=1,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        save_every_n_steps=1,sample_every_n_steps=1,sample_prompts=[{"positive":"fox"}],
        sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",enable_bucketing=False,
        base_resolutions=[32],latent_encoding_mode="onthefly_gpu",text_encoding_mode="cpu_prefetch")
    from core.models.iris_3b.training_contract import CROP_LOSS_KEYS
    options.update({key:value for key,value in (extra_options or {}).items() if key in CROP_LOSS_KEYS})
    owner=trainer();frozen=deepcopy(owner.transformer.state_dict());initial=deepcopy(owner.controlnet.state_dict())
    try:
        owner.train([data],total_steps=2,**options)
        assert (owner.output_dir/"run_step_000002.safetensors").is_file()
        assert any(not torch.equal(value,owner.controlnet.state_dict()[name]) for name,value in initial.items())
        assert list((owner.output_dir/"samples").glob("*.webp"))
        for name,value in frozen.items():assert torch.equal(value,owner.transformer.state_dict()[name]),name
        resumed=trainer("latest")
        try:
            for name,value in owner.controlnet.state_dict().items():assert torch.equal(value,resumed.controlnet.state_dict()[name]),name
            resumed.train([data],total_steps=4,resume_from_checkpoint="latest",**options)
            assert (resumed.output_dir/"run_step_000004.safetensors").is_file()
        finally:resumed.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("legacy",[False,True])
def test_public_request_yaml_runner_partition_control(tmp_path,monkeypatch,kind,legacy):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from iris_3b_control_runner_test import runner_constructor
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    key="qwen_partition_training_enabled" if legacy else "dit_partition_training_enabled"
    request=TrainingRunCreateRequest(training_method="controlnet",base_model_path=str(root),total_steps=1,
        controlnet_type=kind,lllite_conditioning_channels=5,lllite_rank=3,conditioning_mode="outpaint",
        train_text_encoder=False,bucket_strategy="resize",optimizer="adamw",weight_dtype="fp32",
        training_dtype="fp32",mixed_precision=False,attention_backend="native",attention_impl="conduit",
        dit_partition_mode="fixed",dit_partition_fixed_count=2,outpaint_loss_normalize=True,outpaint_seam_grad_lambda=.2,**{key:True})
    payload=request.model_dump();payload["_explicit_fields"]=sorted(request.model_fields_set)
    output=tmp_path/"public"
    config=yaml.safe_load(TrainingConfigGenerator.generate_controlnet_config(payload,
        run_name="public",base_model_path=str(root),output_dir=str(output)))
    process,train,network,method=_prepare_training_process_config(config,str(root))
    assert method=="controlnet" and train["dit_partition_training_enabled"]
    owner,forwarded=runner_constructor(process,train,network,root,output)
    try:
        owner.train([data],total_steps=1,num_epochs=2,batch_size=1,multi_noise_timesteps=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            latent_encoding_mode="onthefly_gpu",text_encoding_mode="cpu_prefetch",optimizer_type="adamw")
        assert (output/"public_step_000001.safetensors").is_file()
    finally:owner.cleanup()


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("fail",[False,True])
def test_seam_replay_rng_scaled_input_gradients_and_failure_restore(kind,fail):
    test_control_region_gradients_match_independent_stitched_objective(
        kind,4,True,True,.3,replay_probe=True,fail_replay=fail)


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("count",[2,4])
def test_packed_base_partition_seam_gradient_oracle(kind,count):
    test_control_region_gradients_match_independent_stitched_objective(
        kind,count,True,True,.3,base_format="int8_convrot")
