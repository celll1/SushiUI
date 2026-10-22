"""Native RGB control through Iris ops and the actual shared backward dispatcher."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads,setup
from iris_3b_training_test import fixture
from iris_3b_control_network_test import models
from core.models.iris_3b.control_training import RGBControlReduction
from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
from core.training.ops.iris_3b_ops import train_step


def configure(profile,mode="normal",weighted=True,normalize=False,seam=.3):
    owner,ctx,positive,negative=fixture()
    owner.transformer=models(profile,True)
    owner.transformer.activation_checkpointing="full"
    owner.iris_3b_config.model=owner.transformer.cfg;owner.iris_3b_config.flow.shift=3.
    owner.train_unet=False;owner.lllite_conditioning_channels=5;owner.lllite_rank=3;owner.unet_lr=.01
    owner.adapter=Iris3BControlAdapter(owner,"lllite",4)
    owner.controlnet=owner.adapter.create_controlnet(True,None)
    with torch.no_grad():
        for layer in owner.controlnet.residuals.values():layer.up.weight.normal_(std=.03)
    owner.outpaint_loss_normalize=normalize;owner.outpaint_seam_grad_lambda=seam
    owner.reconstruction_loss_weight=.25;owner._collect_concept_sample_loss=True
    owner.config={} if mode=="normal" else dict(qwen_guidance_loss_weight=.4,qwen_guidance_loss_mix_mode=mode,
        qwen_guidance_loss_scale=3.,qwen_guidance_loss_schedule="constant",qwen_guidance_loss_extrapolation_max_rms=.15)
    owner._qwen_guidance_draw=torch.tensor([0.,.99])
    owner._qwen_guidance_blank_encoding=(negative.embeddings,negative.mask)
    ctx.latents=torch.randn(2,3,16,24,requires_grad=True)
    ctx.text_embeddings=torch.randn(2,8,2,32,requires_grad=True)
    ctx.attention_mask=torch.ones(2,8,dtype=torch.long);ctx.timesteps=torch.tensor([.125,.775])
    owner._active_mnt_noise=torch.randn_like(ctx.latents)
    ctx.use_condition_images=True;ctx.condition_images=torch.rand(2,4,16,24,requires_grad=True)
    weights=torch.ones(2,1,16,24);weights[0,:,2:13,3:18]=.2;weights[1,:,4:8,:6]=.49
    weights[0,:,2:13,2]=.55;weights[1,:,4:8,6]=1.5
    ctx.condition_loss_weight_map=weights if weighted else None
    return owner,ctx


def oracle_items(prediction,target,weights,normalize,seam):
    errors=prediction-target
    if weights is None:return errors.square().flatten(1).mean(1)
    rows=[]
    for batch in range(len(errors)):
        values=[];jumps=[];height,width=errors.shape[-2:]
        for y in range(height):
            for x in range(width):
                for channel in range(3):
                    e=errors[batch,channel,y,x];values.append(e.square()*weights[batch,0,y,x])
                    known=bool(weights[batch,0,y,x]<.5)
                    if x+1<width and known!=bool(weights[batch,0,y,x+1]<.5):
                        jumps.append((errors[batch,channel,y,x+1]-e).square())
                    if y+1<height and known!=bool(weights[batch,0,y+1,x]<.5):
                        jumps.append((errors[batch,channel,y+1,x]-e).square())
        value=torch.stack(values).mean()
        if normalize:value=value/weights[batch].mean().clamp_min(1e-8)
        if jumps:value=value+seam*torch.stack(jumps).sum()/(len(jumps)+1e-8)
        rows.append(value)
    return torch.stack(rows)


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("mode",["normal","blend","stochastic"])
@pytest.mark.parametrize("weights",[False,True])
@pytest.mark.parametrize("normalize",[False,True])
def test_native_control_ops_loss_all_gradients_and_conditional_null_teacher(profile,mode,weights,normalize):
    owner,ctx=configure(profile,mode,weights,normalize)
    reference=deepcopy(owner.transformer);other=deepcopy(owner.controlnet)
    images=ctx.latents.detach().clone().requires_grad_();text=ctx.text_embeddings.detach().clone().requires_grad_()
    condition=ctx.condition_images.detach().clone().requires_grad_()
    flow=owner.iris_3b_config.flow;indices=(ctx.timesteps*flow.num_train_timesteps).long()
    base=1-torch.linspace(1.,.001,flow.num_train_timesteps,dtype=torch.float64)
    schedule=flow.shift*base/(1+(flow.shift-1)*base)
    sigma=schedule.float()[indices].view(-1,1,1,1)
    time=(schedule*flow.num_train_timesteps).long()[indices].float()
    noisy=(1-sigma)*images+sigma*owner._active_mnt_noise
    context=other.context(condition,strength=1.)
    prediction=reference(noisy,time,text,y_mask=ctx.attention_mask,control_context=context).x.float()
    target=owner._active_mnt_noise-images
    normal=oracle_items(prediction,target,ctx.condition_loss_weight_map,normalize,.3)
    if mode=="normal":items=normal
    else:
        selected=torch.ones(2,dtype=torch.bool) if mode=="blend" else torch.tensor([True,False])
        blank,mask=owner._qwen_guidance_blank_encoding
        with torch.no_grad():
            null=reference(noisy,time,blank.expand(2,*blank.shape[1:]),y_mask=mask.expand(2,-1),control_context=context).x.float()
        distance=sigma.flatten()*((target-null).square().flatten(1).mean(1).sqrt())
        scale=(1+torch.minimum(torch.full_like(distance,2.),.15/distance.clamp_min(1e-8))).detach()
        guided_target=null+scale[:,None,None,None]*(target-null)
        guided=oracle_items(prediction,guided_target,ctx.condition_loss_weight_map,normalize,.3)
        mix=torch.full((2,),.4) if mode=="blend" else selected.float()
        items=(1-mix)*normal+mix*guided
    clean=noisy-sigma*prediction
    recon_items=(clean-images).square().flatten(1).mean(1)
    expected=.75*items.mean()+.25*recon_items.mean()
    actual,pred_loss,recon_loss=train_step(owner,ctx)
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-7)
    torch.testing.assert_close(pred_loss,items.mean(),rtol=2e-5,atol=2e-7)
    torch.testing.assert_close(recon_loss,recon_items.mean(),rtol=2e-5,atol=2e-7)
    actual.backward();expected.backward()
    for a,b in ((ctx.latents.grad,images.grad),(ctx.text_embeddings.grad,text.grad),(ctx.condition_images.grad,condition.grad)):
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-7)
    for (name,a),(other_name,b) in zip(owner.controlnet.named_parameters(),other.named_parameters()):
        assert name==other_name and a.grad is not None and b.grad is not None,name
        torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-7,msg=name)
    torch.testing.assert_close(owner._last_loss_per_sample,items.detach(),rtol=2e-5,atol=2e-7)
    torch.testing.assert_close(owner._pending_concept_sample_loss,(.75*items+.25*recon_items).detach(),rtol=2e-5,atol=2e-7)
    assert all(p.grad is None for p in owner.transformer.parameters())
    assert all(not m._forward_pre_hooks for m in owner.transformer.modules())
    if weights:
        assert set(owner._last_loss_vs_t)=={"t","snr","eps_known","eps_gen","eps_seam","x0_known","x0_gen"}
        torch.testing.assert_close(owner._last_loss_vs_t["t"],sigma.flatten(),rtol=0,atol=0)
    else:assert owner._last_loss_vs_t is None


@pytest.mark.parametrize("normalize",[False,True])
@pytest.mark.parametrize("seam",[0.,.3,1.])
@pytest.mark.parametrize("pattern",["rect","empty","full","threshold"])
def test_rgb_reduction_independent_cell_and_edge_loss_gradients(normalize,seam,pattern):
    from types import SimpleNamespace
    images=torch.zeros(2,3,3,5);prediction=torch.randn_like(images).requires_grad_();target=torch.randn_like(images)
    weights=torch.ones(2,1,3,5)
    if pattern=="rect":weights[0,:,:2,1:4]=.2;weights[1,:,1:,2:]=.3
    if pattern=="empty":weights.zero_()
    if pattern=="full":weights.fill_(.3)
    if pattern=="threshold":weights.fill_(.5);weights[0,:,:,2]=1.5
    reduction=RGBControlReduction(SimpleNamespace(outpaint_loss_normalize=normalize,outpaint_seam_grad_lambda=seam),weights,images)
    expected=oracle_items(prediction,target,weights,normalize,seam)
    actual=reduction(prediction,target)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    actual_grad=torch.autograd.grad(actual.mean(),prediction,retain_graph=True)[0]
    expected_grad=torch.autograd.grad(expected.mean(),prediction)[0]
    torch.testing.assert_close(actual_grad,expected_grad,rtol=1e-6,atol=1e-7)
    owner=SimpleNamespace();reduction.monitor(owner,prediction,target,images,images,torch.tensor([.2,.8]))
    for index in range(2):
        count=int((weights[index]<.5).sum())
        if not count:assert torch.isnan(owner._last_loss_vs_t["eps_known"][index])
        else:
            cells=[(prediction[index,:,y,x]-target[index,:,y,x]).square().mean() for y in range(3) for x in range(5) if weights[index,0,y,x]<.5]
            torch.testing.assert_close(owner._last_loss_vs_t["eps_known"][index],torch.stack(cells).mean())


@pytest.mark.parametrize("bad",["missing","wrong_adapter","geometry","negative_map","map_shape","map_nan","map_overflow","normalize","seam_lambda","undeclared"])
def test_control_context_and_map_refusals_do_not_consume_noise_or_mutate_base(bad):
    owner,ctx=configure("native");base=deepcopy(owner.transformer.state_dict());rng=torch.get_rng_state().clone()
    if bad=="missing":ctx.condition_images=None
    if bad=="wrong_adapter":owner.adapter=object()
    if bad=="geometry":ctx.condition_images=ctx.condition_images[...,4:]
    if bad=="negative_map":ctx.condition_loss_weight_map[0,0,0,0]=-1
    if bad=="map_shape":ctx.condition_loss_weight_map=ctx.condition_loss_weight_map[...,4:]
    if bad=="map_nan":ctx.condition_loss_weight_map[0,0,0,0]=float("nan")
    if bad=="map_overflow":ctx.condition_loss_weight_map=ctx.condition_loss_weight_map.double()*1e100
    if bad=="normalize":owner.outpaint_loss_normalize="true"
    if bad=="seam_lambda":owner.outpaint_seam_grad_lambda=float("nan")
    if bad=="undeclared":ctx.use_condition_images=False
    with pytest.raises(ValueError,match="Iris"):train_step(owner,ctx)
    assert torch.equal(rng,torch.get_rng_state())
    for name,value in base.items():assert torch.equal(value,owner.transformer.state_dict()[name])
    assert all(p.grad is None for p in owner.transformer.parameters())


@pytest.mark.parametrize("weighted",[False,True])
def test_actual_shared_dispatcher_passes_condition_and_weights_to_native_op(tmp_path,monkeypatch,weighted):
    owner,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch")
    owner.transformer.requires_grad_(False);owner.train_unet=False
    owner.lllite_conditioning_channels=5;owner.lllite_rank=3
    owner.adapter=Iris3BControlAdapter(owner,"lllite",3);owner.controlnet=owner.adapter.create_controlnet(True,None)
    with torch.no_grad():
        for layer in owner.controlnet.residuals.values():layer.up.weight.normal_(std=.03)
    pixels=torch.randn(2,3,16,24);features=torch.randn(2,8,2,32);mask=torch.ones(2,8,dtype=torch.long)
    conditions=torch.rand(2,3,16,24);weights=torch.ones(2,1,16,24)*.7 if weighted else None
    noise=torch.randn_like(pixels)
    base=deepcopy(owner.transformer.state_dict())
    result=owner._execute_forward_backward(mnt_latents=pixels,mnt_text_embeddings=features,mnt_attention_mask=mask,
        mnt_pooled_embeddings=None,timesteps=torch.tensor([.125,.775]),debug_save_path=None,batch_captions=None,
        batch_reference_paths=None,alphas_cumprod_cached=None,use_condition_images=True,condition_images_batch=conditions,
        reference_latents_nested=None,loss_weight_maps_batch=weights,mnt_noise=noise)
    assert all(isinstance(value,float) for value in result)
    assert all(p.grad is not None for p in owner.controlnet.parameters())
    assert sum(p.grad.abs().sum() for p in owner.controlnet.parameters())>0
    assert all(p.grad is None for p in owner.transformer.parameters())
    for name,value in base.items():assert torch.equal(value,owner.transformer.state_dict()[name])


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_native_control_reaches_real_pixel_crop_aux_regularizers_and_diagnostics(monkeypatch,profile):
    import core.training.ops.crop_decode_loss as crop
    owner,ctx=configure(profile,weighted=True)
    baseline=train_step(owner,ctx)[0]
    calls=[];auxiliaries=[];captures=[];original=crop.compute_crop_decode_loss
    def snr(clean,images,sigma):
        value=.01*clean.square().mean();calls.append(value);return value
    def energy(clean,images,sigma):
        value=.03*(clean-images).abs().mean();calls.append(value);return value
    def observe(*args,**kwargs):
        result=original(*args,**kwargs)
        assert kwargs["pixel_space"] is True and result[0] is not None
        auxiliaries.append(result[0]);return result
    monkeypatch.setattr(crop,"compute_crop_decode_loss",observe)
    owner.snr_regularization_loss=snr;owner.energy_regularization_loss=energy
    owner.crop_decode_loss_enable=True;owner.crop_decode_loss_weight=.2;owner.crop_decode_loss_metric="mse"
    owner.crop_decode_loss_margin_cells=0;owner.crop_decode_loss_out_cells=4
    owner.convergence_diagnostics_enable=True;owner.capture_predicted_latent=lambda value:captures.append(value)
    actual=train_step(owner,ctx)[0]
    assert len(calls)==2 and len(auxiliaries)==1 and len(captures)==1
    assert tuple(captures[0].shape)==tuple(ctx.latents.shape) and not captures[0].requires_grad
    expected=baseline+sum(calls)+auxiliaries[0]
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    params=tuple(owner.controlnet.parameters())
    grad_actual=torch.autograd.grad(actual,params,retain_graph=True)
    grad_expected=torch.autograd.grad(expected,params)
    for a,b in zip(grad_actual,grad_expected):torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-7)
    assert all(p.grad is None for p in owner.transformer.parameters())


@pytest.mark.parametrize("bad",["target_channel","prediction_channel","target_integer","prediction_complex"])
def test_rgb_reduction_refuses_broadcast_or_non_rgb_prediction_contracts(bad):
    from types import SimpleNamespace
    pixels=torch.zeros(2,3,3,5)
    reduction=RGBControlReduction(SimpleNamespace(),torch.ones(2,1,3,5),pixels)
    prediction=pixels.clone();target=pixels.clone()
    if bad=="target_channel":target=target[:,:1]
    if bad=="prediction_channel":prediction=prediction[:,:1]
    if bad=="target_integer":target=target.long()
    if bad=="prediction_complex":prediction=prediction.to(torch.complex64)
    with pytest.raises(ValueError,match="matching RGB"):reduction(prediction,target)


@pytest.mark.parametrize("mode",["normal","blend"])
def test_weighted_control_logs_guidance_only_when_enabled(mode):
    owner,ctx=configure("native",mode,weighted=True)
    metrics={};owner.log_extra_metric=lambda name,value:metrics.__setitem__(name,value)
    train_step(owner,ctx)
    assert bool(metrics)==(mode!="normal")
    assert all(name.startswith("iris_guidance_loss_") for name in metrics)
