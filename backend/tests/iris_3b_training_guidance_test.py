"""Independent native-sigma, RGB guidance target and layerwise null oracles."""
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_training_test import fixture
from core.models.iris_3b.training_guidance import (
    validate_options,condition,objective,model_sigma,apply_null_condition,sigma_null_drop_mask)
from core.training.ops.iris_3b_ops import prepare_training_pair


@pytest.mark.parametrize('canonical',[False,True])
@pytest.mark.parametrize('mode',['blend','stochastic'])
@pytest.mark.parametrize('schedule',['constant','sigma'])
@pytest.mark.parametrize('ramp',['constant','high_noise_smoothstep'])
@pytest.mark.parametrize('cap',[0.,.05,10.])
def test_loss_target_per_item_and_gradients_against_independent_rgb_math(mode,schedule,ramp,cap,canonical):
    config=dict(qwen_guidance_loss_weight=.2,qwen_guidance_loss_high_noise_weight=.8,
        qwen_guidance_loss_ramp_start=.2,qwen_guidance_loss_ramp_end=.8,
        qwen_guidance_loss_mix_mode=mode,qwen_guidance_loss_schedule=schedule,
        qwen_guidance_loss_weight_schedule=ramp,qwen_guidance_loss_scale=4.,
        qwen_guidance_loss_extrapolation_max_rms=cap)
    if canonical:
        config={key.removeprefix("qwen_"):value for key,value in config.items()}
    draw=torch.tensor([.0,.9,.4,.3])
    owner=SimpleNamespace(config=config,**{"_guidance_draw" if canonical else "_qwen_guidance_draw":draw})
    sigma=torch.tensor([0.,.3,.7,1.]);null_labels=torch.tensor([False,False,False,True])
    torch.manual_seed(93)
    prediction=torch.randn(4,3,4,6,requires_grad=True);reference=prediction.detach().clone().requires_grad_()
    target=torch.randn_like(prediction);null=torch.randn_like(prediction,requires_grad=True)
    declaration,mix,selected=condition(owner,sigma,null_labels)
    loss,per_item,metrics=objective(owner,prediction,target,null,sigma,declaration,mix,selected)
    t=((sigma-.2)/.6).clamp(0,1)
    probability=(torch.full_like(sigma,.2) if ramp=='constant' else .2+.6*t*t*(3-2*t))*(~null_labels)
    selection=probability if mode=='blend' else ((draw<probability)&~null_labels).float()
    scale=torch.full_like(sigma,4.) if schedule=='constant' else 1+3*sigma
    rms=(sigma[:,None,None,None]*(target-null.detach())).square().mean((1,2,3)).sqrt()
    if cap:scale=1+torch.minimum(scale-1,cap/rms.clamp_min(torch.finfo(torch.float32).tiny))
    extrapolated=null.detach()+scale[:,None,None,None]*(target-null.detach())
    normal=(reference-target).square().mean((1,2,3));guided=(reference-extrapolated).square().mean((1,2,3))
    expected=(1-selection)*normal+selection*guided
    torch.testing.assert_close(per_item,expected,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(loss,expected.mean(),rtol=1e-6,atol=1e-7)
    loss.backward();expected.mean().backward()
    torch.testing.assert_close(prediction.grad,reference.grad,rtol=1e-6,atol=1e-7)
    assert null.grad is None
    torch.testing.assert_close(metrics['effective_scale'],scale)
    torch.testing.assert_close(metrics['mix_weight'],probability.mean())
    assert not selected[-1]
    if cap:assert ((scale-1)*rms<=cap+1e-6).all()


@pytest.mark.parametrize('height,width',[(16,24),(32,48)])
@pytest.mark.parametrize('shift',[1.,3.])
@pytest.mark.parametrize('law',['none','sd3','flux'])
def test_guidance_model_sigma_matches_actual_noise_pair_without_rng_draw(height,width,shift,law):
    owner,ctx,_,_=fixture();owner.iris_3b_config.flow.shift=shift;owner.iris_3b_config.flow.shift_law=law
    images=torch.randn(5,3,height,width);times=torch.tensor([0.,.001,.12345,.7,1.])
    owner._active_mnt_noise=torch.randn_like(images)
    before=torch.random.get_rng_state().clone()
    actual=model_sigma(owner,images,times)
    assert torch.equal(before,torch.random.get_rng_state())
    noisy,time,noise,sigma=prepare_training_pair(owner,images,times)
    assert torch.equal(actual,sigma.flatten())
    count=owner.iris_3b_config.flow.num_train_timesteps
    index=(times*count).long().clamp(max=count-1)
    base=1-torch.linspace(1.,.001,count,dtype=torch.float64)
    import math
    tokens=height*width//owner.iris_3b_config.model.patch_size**2
    resolved=shift if law=='none' else shift*math.sqrt(tokens/owner.iris_3b_config.flow.shift_base_tokens) if law=='sd3' else math.exp(.5+(tokens-256)*(.65/(4096-256)))
    expected=(resolved*base/(1+(resolved-1)*base))[index].float()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert not torch.equal(actual,times)
    assert torch.equal(noisy,(1-sigma)*images+sigma*noise)


@pytest.mark.parametrize('layers',[None,2])
@pytest.mark.parametrize('length,empty_length',[(5,3),(3,5),(5,5)])
def test_null_replacement_token_axis_input_and_blank_gradients(layers,length,empty_length):
    shape=(3,length,4) if layers is None else (3,length,layers,4)
    blank_shape=(1,empty_length,4) if layers is None else (1,empty_length,layers,4)
    features=torch.randn(shape,requires_grad=True);empty=torch.randn(blank_shape,requires_grad=True)
    mask=torch.ones(3,length,dtype=torch.long);empty_mask=torch.tensor([1]*(empty_length-1)+[0])
    labels=torch.tensor([True,False,True])
    snapshot=features.detach().clone();mask_snapshot=mask.clone()
    result,result_mask=apply_null_condition(features,mask,labels,(empty,empty_mask))
    padded=max(length,empty_length)
    expected=features.new_zeros((3,padded,*shape[2:]))
    expected[1,:length]=features.detach()[1]
    expected[0,:empty_length]=empty.detach()[0];expected[2,:empty_length]=empty.detach()[0]
    assert torch.equal(result,expected)
    assert torch.equal(features,snapshot) and torch.equal(mask,mask_snapshot)
    assert result_mask.shape==(3,padded)
    assert torch.equal(result_mask[0,:empty_length],empty_mask)
    result.sum().backward()
    assert torch.equal(features.grad[1],torch.ones_like(features.grad[1]))
    assert torch.equal(features.grad[0],torch.zeros_like(features.grad[0]))
    assert torch.equal(features.grad[2],torch.zeros_like(features.grad[2]))
    assert torch.equal(empty.grad,torch.full_like(empty.grad,2.))


def test_high_noise_only_guidance_and_coupled_sigma_null_share_one_draw():
    config=dict(qwen_guidance_loss_weight=0.,qwen_guidance_loss_high_noise_weight=1.,
        qwen_guidance_loss_weight_schedule='high_noise_smoothstep',qwen_guidance_loss_mix_mode='stochastic',
        qwen_cfg_null_sigma_schedule=True,qwen_guidance_loss_ramp_start=.2,qwen_guidance_loss_ramp_end=.8)
    sigma=torch.tensor([0.,.3,.5,.7,1.]);draw=torch.tensor([.02,.7,.3,.1,.99])
    before=torch.random.get_rng_state().clone()
    labels,actual=sigma_null_drop_mask(config,sigma,.25,draw=draw)
    owner=SimpleNamespace(config=config,_qwen_guidance_draw=actual)
    declaration,mix,selected=condition(owner,sigma,labels)
    t=((sigma-.2)/.6).clamp(0,1);probability=t*t*(3-2*t)
    assert torch.equal(labels,(draw>=probability)&(draw<probability+(1-probability)*.25))
    assert torch.equal(selected,draw<probability)
    assert not (labels&selected).any()
    assert torch.equal(before,torch.random.get_rng_state())
    assert selected[-1] and not selected[0]


@pytest.mark.parametrize('options',[
    dict(qwen_guidance_loss_weight=float('nan')),dict(qwen_guidance_loss_scale=True),
    dict(qwen_guidance_loss_scale=11),dict(qwen_guidance_loss_extrapolation_max_rms=-1),
    dict(qwen_guidance_loss_extrapolation_max_rms=float('inf')),
    dict(qwen_guidance_loss_mix_mode='typo'),dict(qwen_guidance_loss_weight_schedule=[]),
    dict(qwen_guidance_loss_schedule='typo'),dict(qwen_guidance_loss_ramp_start=.8,qwen_guidance_loss_ramp_end=.2),
    dict(qwen_guidance_loss_weight=.8,qwen_guidance_loss_high_noise_weight=.1,qwen_guidance_loss_weight_schedule='high_noise_smoothstep'),
    dict(qwen_cfg_null_sigma_schedule='yes'),dict(qwen_cfg_null_sigma_schedule=True),
    dict(qwen_cfg_null_sigma_schedule=True,qwen_guidance_loss_weight=.5,qwen_guidance_loss_mix_mode='blend')])
def test_invalid_guidance_contract_refuses(options):
    with pytest.raises(ValueError):validate_options(options)


def test_all_null_and_zero_guidance_do_not_draw_or_require_teacher(monkeypatch):
    def forbidden(*a,**k):pytest.fail('inactive guidance drew randomness')
    monkeypatch.setattr(torch,'rand_like',forbidden)
    for config,drop in [({},None),(dict(qwen_guidance_loss_weight=.5),torch.ones(2,dtype=torch.bool))]:
        owner=SimpleNamespace(config=config)
        declaration,mix,selected=condition(owner,torch.tensor([.3,.7]),drop)
        assert declaration is None
        pred=torch.randn(2,3,4,4);target=torch.randn_like(pred)
        loss,per_item,_=objective(owner,pred,target,None,torch.tensor([.3,.7]),declaration,mix,selected)
        assert torch.equal(loss,(pred-target).square().mean((1,2,3)).mean())


def test_bad_labels_draws_layer_dimensions_and_missing_shared_draw_refuse():
    owner=SimpleNamespace(config=dict(qwen_guidance_loss_weight=.5))
    for labels in (torch.ones(2),torch.ones(3,dtype=torch.bool)):
        with pytest.raises(ValueError):condition(owner,torch.tensor([.3,.7]),labels)
    owner._qwen_guidance_draw=torch.tensor([float('nan'),.5])
    with pytest.raises(ValueError):condition(owner,torch.tensor([.3,.7]))
    owner.config['qwen_cfg_null_sigma_schedule']=True;owner._qwen_guidance_draw=None
    with pytest.raises(ValueError,match='shared batch draw'):condition(owner,torch.tensor([.3,.7]))
    with pytest.raises(ValueError):apply_null_condition(torch.ones(2,4,2,8),torch.ones(2,4),
        torch.tensor([True,False]),(torch.ones(1,3,3,8),torch.ones(3)))


@pytest.mark.parametrize("schedule", ["constant", "sigma"])
def test_global_cap_override_preserves_tiled_rgb_objective_and_gradients(schedule):
    from core.training.ops.qwen_image_21_ops import _capped_guidance_scale
    owner=SimpleNamespace(config=dict(qwen_guidance_loss_weight=.6,
        qwen_guidance_loss_mix_mode="blend",qwen_guidance_loss_scale=4.,
        qwen_guidance_loss_schedule=schedule,qwen_guidance_loss_extrapolation_max_rms=.15))
    sigma=torch.tensor([.2,.8]);declaration,mix,selected=condition(owner,sigma)
    torch.manual_seed(21)
    pred=torch.randn(2,3,4,8,requires_grad=True);target=torch.randn_like(pred)
    null=torch.randn_like(pred,requires_grad=True)
    full,_,_=objective(owner,pred,target,null,sigma,declaration,mix,selected)
    full_gradient=torch.autograd.grad(full,pred)[0]
    distance=(sigma[:,None,None,None]*(target-null.detach())).square().mean((1,2,3))
    effective=_capped_guidance_scale(sigma,declaration,distance,.15)
    reference=pred.detach().clone().requires_grad_();tiled=reference.new_zeros(())
    for start,end in ((0,2),(2,8)):
        region,_,metrics=objective(owner,reference[:,:,:,start:end],target[:,:,:,start:end],
            null[:,:,:,start:end],sigma,declaration,mix,selected,effective_scale_override=effective)
        tiled=tiled+region*((end-start)/8)
        torch.testing.assert_close(metrics["effective_scale"],effective,rtol=0,atol=0)
    torch.testing.assert_close(tiled,full,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(torch.autograd.grad(tiled,reference)[0],full_gradient,rtol=1e-6,atol=1e-7)
    assert null.grad is None


@pytest.mark.parametrize("override", [torch.tensor([.5,.7]),torch.tensor([float("nan"),2.]),torch.ones(3)])
def test_invalid_shared_scale_override_refuses(override):
    owner=SimpleNamespace(config=dict(qwen_guidance_loss_weight=.5,qwen_guidance_loss_mix_mode="blend"))
    sigma=torch.tensor([.3,.7]);declaration,mix,selected=condition(owner,sigma)
    pred=torch.zeros(2,3,4,4)
    with pytest.raises(ValueError,match="scale override"):
        objective(owner,pred,pred,pred,sigma,declaration,mix,selected,effective_scale_override=override)


@pytest.mark.parametrize("times", [None,torch.ones(3),torch.tensor([float("nan")]),torch.tensor([-1.]),torch.tensor([1.1])])
def test_sigma_lookup_requires_valid_already_sampled_batch_times(times):
    owner,ctx,_,_=fixture()
    with pytest.raises(ValueError):model_sigma(owner,ctx.latents,times)
