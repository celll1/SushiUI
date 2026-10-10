"""Native RGB crop losses: independent values/gradients and trainer resume."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from iris_3b_training_test import fixture
from iris_3b_rewiring_test import cpu_threads,cpu_only
from core.training.arch.iris_3b import Iris3BArchHandler
from core.training.ops.crop_decode_loss import compute_crop_decode_loss
from core.models.iris_3b.training_contract import validate_crop_loss,CROP_LOSS_KEYS
from api.param_defaults import TRAINING_DEFAULTS


def settings(metric='mse',out=4,band=''):
    return dict(crop_decode_loss_enable=True,crop_decode_loss_weight=.3,
        crop_decode_loss_metric=metric,crop_decode_loss_out_cells=out,
        crop_decode_loss_margin_cells=16,crop_decode_loss_snr_range=band)


def independent_metric(left,right,metric):
    if metric=='mse':return (left-right).square().mean()
    if metric=='l1':return (left-right).abs().mean()
    matrix=left.new_tensor([[.299,.587,.114],[-.168736,-.331264,.5],[.5,-.418688,-.081312]])
    difference=torch.einsum('ij,bjhw->bihw',matrix,(left-right)*.5)
    weights=left.new_tensor([1.,.5,.5]).reshape(1,3,1,1)
    smooth=lambda value:(value.square()+1e-8).sqrt()-1e-4
    return (smooth(difference)*weights).mean()+(smooth(difference.mean((-2,-1),keepdim=True))*weights).mean()


@pytest.mark.parametrize('metric',['mse','l1','ycbcr_dc'])
@pytest.mark.parametrize('out',[4,64])
@pytest.mark.parametrize('band',['','1,none','none,1','100,200'])
def test_actual_native_flow_crop_independent_all_gradient_oracle(metric,out,band):
    owner,ctx,_,_=fixture();owner.vae=None
    for key,value in settings(metric,out,band).items():setattr(owner,key,value)
    metrics={};owner.log_extra_metric=lambda key,value:metrics.__setitem__(key,value)
    reference=deepcopy(owner.transformer);cfg=owner.iris_3b_config.flow
    indices=(ctx.timesteps*cfg.num_train_timesteps).long()
    base=1-torch.linspace(1.,.001,cfg.num_train_timesteps,dtype=torch.float64)
    sigma64=cfg.shift*base/(1+(cfg.shift-1)*base);sigma=sigma64.float()[indices].reshape(-1,1,1,1)
    noisy=(1-sigma)*ctx.latents+sigma*owner._active_mnt_noise
    pred=reference(noisy,(sigma64*cfg.num_train_timesteps).long()[indices].float(),ctx.text_embeddings,y_mask=ctx.attention_mask).x.float()
    main=(pred-(owner._active_mnt_noise-ctx.latents)).square().mean();x0=noisy-sigma*pred
    snr=((1-sigma.flatten())/sigma.flatten().clamp_min(1e-6)).square()
    mask=torch.ones_like(snr,dtype=torch.bool)
    if band=='1,none':mask &= snr>=1
    elif band=='none,1':mask &= snr<=1
    elif band=='100,200':mask &= (snr>=100)&(snr<=200)
    torch.manual_seed(419);rng=torch.get_rng_state().clone()
    expected=main
    if mask.any():
        h,w=ctx.latents.shape[-2:];ch,cw=min(out,h),min(out,w)
        y=int(torch.randint(0,h-ch+1,(1,))) if h>ch else 0
        x=int(torch.randint(0,w-cw+1,(1,))) if w>cw else 0
        raw=independent_metric(x0[mask,...,y:y+ch,x:x+cw],ctx.latents[mask,...,y:y+ch,x:x+cw].detach(),metric)
        expected=main+.3*raw
        aux_grad=torch.autograd.grad(raw,pred,retain_graph=True)[0]
        main_grad=torch.autograd.grad(main,pred,retain_graph=True)[0]
        ratio=aux_grad.flatten().norm()/(main_grad.flatten().norm()+1e-12)
    end=torch.get_rng_state().clone();expected.backward();torch.set_rng_state(rng)
    actual,pred_loss,_=Iris3BArchHandler().train_step(owner,ctx)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(pred_loss,main,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),end)
    actual.backward()
    for (name,p),(_,q) in zip(owner.transformer.named_parameters(),reference.named_parameters()):
        if p.grad is None:assert q.grad is None,name
        else:torch.testing.assert_close(p.grad,q.grad,rtol=1e-5,atol=1e-7,msg=name)
    if mask.any():
        torch.testing.assert_close(metrics['crop_decode_loss'],raw.detach(),rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(metrics['crop_decode_grad_norm_ratio'],ratio.detach(),rtol=1e-5,atol=1e-7)
    else:assert not metrics and not hasattr(owner,'_crop_decode_loss_module')
    assert owner.vae is None


@pytest.mark.parametrize('enabled,weight',[(False,.3),(True,0.)])
def test_disabled_loss_no_metric_allocation_or_rng(enabled,weight):
    owner,ctx,_,_=fixture();baseline=deepcopy(owner.transformer)
    owner.crop_decode_loss_enable=enabled;owner.crop_decode_loss_weight=weight
    owner.crop_decode_loss_metric='lpips';owner.vae=None
    rng=torch.get_rng_state().clone();actual=Iris3BArchHandler().train_step(owner,ctx)[0]
    assert not hasattr(owner,'_crop_decode_loss_module') and torch.equal(torch.get_rng_state(),rng)
    other,context,_,_=fixture();other.transformer=baseline
    expected=Iris3BArchHandler().train_step(other,context)[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_actual_cached_vgg_lpips_is_frozen_and_preserves_construction_rng(monkeypatch):
    import torch.hub
    def forbidden(*a,**k):raise AssertionError('Perceptual test must use existing cached weights')
    monkeypatch.setattr(torch.hub,'download_url_to_file',forbidden)
    owner=SimpleNamespace(device=torch.device('cpu'),vae=None,**settings('lpips',32))
    pred=torch.linspace(-.7,.9,3*32*32).reshape(1,3,32,32).requires_grad_()
    target=torch.zeros_like(pred);sigma=torch.tensor([.4]);main=pred.square().mean()
    rng=torch.get_rng_state().clone()
    aux,raw=compute_crop_decode_loss(owner,pred,pred,sigma,target,'flow','velocity',None,
        predicted_latent=pred,main_loss=main,pixel_space=True)
    assert torch.equal(torch.get_rng_state(),rng)
    bank=owner._crop_decode_loss_module.loss_bank
    expected=bank.lpips_model(pred,target).mean()
    torch.testing.assert_close(raw,expected.detach(),rtol=0,atol=0)
    torch.testing.assert_close(aux,.3*expected,rtol=0,atol=0)
    aux.backward();assert pred.grad is not None and pred.grad.abs().sum()>0
    assert all(not p.requires_grad and p.grad is None for p in bank.parameters())
    assert owner.vae is None and owner._crop_decode_loss_module.vae is None


@pytest.mark.parametrize('metric',['mse','l1','ycbcr_dc'])
@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('hybrid',[False,True])
def test_real_mnt_gas_checkpoint_and_relocated_resume(tmp_path,monkeypatch,metric,method,hybrid):
    import iris_3b_checkpoint_offload_test as cases
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    train=cls.train
    def cropped(self,*args,**kwargs):
        return train(self,*args,**dict(kwargs,**settings(metric,32 if metric=='lpips' else 8)))
    monkeypatch.setattr(cls,'train',cropped)
    if hybrid:
        from iris_3b_hybrid_checkpoint_offload_test import hybrid as make
        from core.models.iris_3b.loader import save_model
        setup=cases.setup
        def prepared(path,patch,mode):
            owner,data,_=setup(path,patch,mode);model,cfg=make()
            cfg.text_encoder.pretrained=str(path/'text_encoder')
            return owner,data,save_model(model,cfg,path/'hybrid.safetensors')
        monkeypatch.setattr(cases,'setup',prepared)
    cases.test_actual_mnt_gas_updates_and_checkpoint_resume(tmp_path,monkeypatch,method,'blocking',True)


@pytest.mark.parametrize('key,value',[
    ('crop_decode_loss_enable',1),('crop_decode_loss_weight',True),('crop_decode_loss_weight',float('nan')),
    ('crop_decode_loss_weight',-.1),('crop_decode_loss_out_cells',3),('crop_decode_loss_out_cells',False),
    ('crop_decode_loss_margin_cells',-1),('crop_decode_loss_metric','unknown'),('crop_decode_loss_snr_range',None),
    ('crop_decode_loss_snr_range','2,1'),('crop_decode_loss_snr_range','nan,10'),('crop_decode_loss_snr_range','0,inf'),
    ('crop_decode_loss_snr_range',',10'),('crop_decode_loss_snr_range','0,1,2'),('crop_decode_loss_snr_range','-1,2')])
def test_invalid_raw_options(key,value):
    with pytest.raises(ValueError):validate_crop_loss(dict(settings(),**{key:value}))


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_public_config_yaml_edit_schema_and_defaults(tmp_path,method):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'base.safetensors')
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=4,**settings('ycbcr_dc',12,'0.1,10'))
    generator=TrainingConfigGenerator();make=generator.generate_lora_config if method=='lora' else generator.generate_full_finetune_config
    process=yaml.safe_load(make(request.model_dump(),run_name='crop',base_model_path=str(root),output_dir=str(tmp_path/'run')))['config']['process'][0]
    restored=_extract_request_params_from_yaml(process,job=method)
    spec=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    for key in CROP_LOSS_KEYS:
        assert restored[key]==process['train'][key]==request.model_dump()[key]
        assert spec[key]['default']==TrainingRunCreateRequest.model_fields[key].default==TRAINING_DEFAULTS[key]


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_lpips_native_trainer_checkpoint_continuation(tmp_path,monkeypatch,method):
    test_real_mnt_gas_checkpoint_and_relocated_resume(tmp_path,monkeypatch,'lpips',method,False)


@pytest.mark.parametrize('metric',['l1','mse','ycbcr_dc'])
def test_rgb_target_detached_and_margin_has_no_effect(metric):
    prediction=torch.randn(2,3,8,12,requires_grad=True);target=torch.randn_like(prediction,requires_grad=True)
    values=[]
    for margin in (0,100):
        owner=SimpleNamespace(device=torch.device('cpu'),vae=None,**dict(settings(metric,4),crop_decode_loss_margin_cells=margin))
        torch.manual_seed(43)
        aux,_=compute_crop_decode_loss(owner,prediction,prediction,torch.tensor([.2,.5]),target,'flow','velocity',None,
            predicted_latent=prediction,pixel_space=True)
        values.append(aux)
    torch.testing.assert_close(values[0],values[1],rtol=0,atol=0)
    values[0].backward();assert target.grad is None and prediction.grad is not None


def test_lpips_crop_constraints_and_public_errors(tmp_path):
    from api.routes import TrainingRunCreateRequest
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'base.safetensors')
    for values in (settings('lpips',4),settings('invalid'),settings(band='2,1')):
        with pytest.raises(ValueError):TrainingRunCreateRequest(base_model_path=str(root),total_steps=4,**values)
    owner=SimpleNamespace(device=torch.device('cpu'),vae=None,**settings('lpips',32))
    pred=torch.ones(1,3,16,16,requires_grad=True)
    with pytest.raises(ValueError,match='images at least 32'):
        compute_crop_decode_loss(owner,pred,pred,torch.tensor([.4]),pred.detach(),'flow','velocity',None,
            predicted_latent=pred,pixel_space=True)
    assert not hasattr(owner,'_crop_decode_loss_module')


def test_excluded_snr_band_does_not_construct_lpips(monkeypatch):
    import core.training.ops.crop_decode_loss as op
    monkeypatch.setattr(op,'CropDecodeLossModule',lambda *a,**kw:pytest.fail('Excluded band constructed a metric'))
    owner=SimpleNamespace(device=torch.device('cpu'),vae=None,**settings('lpips',32,'100,200'))
    pred=torch.randn(1,3,32,32,requires_grad=True);rng=torch.get_rng_state().clone()
    aux,raw=op.compute_crop_decode_loss(owner,pred,pred,torch.tensor([.5]),pred.detach(),'flow','velocity',None,
        predicted_latent=pred,pixel_space=True)
    assert aux is None and raw==0 and torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize('band,index',[('1,1',1),('none,0',2)])
def test_snr_endpoints_are_inclusive(band,index):
    owner=SimpleNamespace(device=torch.device('cpu'),vae=None,**settings('mse',64,band))
    prediction=torch.randn(3,3,4,4,requires_grad=True);target=torch.randn_like(prediction)
    aux,raw=compute_crop_decode_loss(owner,prediction,prediction,torch.tensor([0.,.5,1.]),target,'flow','velocity',None,
        predicted_latent=prediction,pixel_space=True)
    expected=(prediction[index]-target[index]).square().mean()
    torch.testing.assert_close(raw,expected.detach(),rtol=0,atol=0)
    aux.backward()
    assert all(prediction.grad[i].abs().sum()==0 for i in range(3) if i!=index)
    assert prediction.grad[index].abs().sum()>0


@pytest.mark.parametrize('invalid',[dict(crop_decode_loss_metric='unknown'),dict(crop_decode_loss_snr_range='2,1')])
def test_raw_train_arguments_refused_before_any_update(tmp_path,monkeypatch,invalid):
    from iris_3b_full_trainer_test import setup
    owner,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache')
    before={name:p.detach().clone() for name,p in owner.transformer.named_parameters()}
    try:
        with pytest.raises(ValueError):
            owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=0,
                sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
                text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',
                **dict(settings('mse',8),**invalid))
        for name,p in owner.transformer.named_parameters():torch.testing.assert_close(p,before[name],rtol=0,atol=0)
        assert not list(owner.output_dir.glob('*step*.safetensors'))
    finally:owner.cleanup()
