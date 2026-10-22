"""One global RGB crop keeps native metrics, gradient diagnostics and replay RNG."""
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_crop_loss_test import settings,independent_metric
from iris_3b_partition_training_test import (
    test_core_weighted_loss_all_parameter_and_bridge_gradients as gradient_oracle,
    test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run,
    test_public_api_yaml_runner_contract_and_restore as public_contract)
from iris_3b_control_partition_test import (
    test_control_region_gradients_match_independent_stitched_objective as control_oracle,
    test_actual_partition_control_update_sample_save_and_resume as actual_control)
from iris_3b_partition_regularization_test import options as regularization_options
from iris_3b_partition_stochastic_depth_test import shared_mask


@pytest.fixture(autouse=True)
def cached_only(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Crop tests must use cached perceptual weights')
    monkeypatch.setattr('torch.hub.download_url_to_file',forbidden)


def crop_oracle(owner,prediction,noisy,sigma,clean,main):
    owner._expected_crop_metrics={}
    if not owner.crop_decode_loss_enable or owner.crop_decode_loss_weight<=0:return None
    snr=((1-sigma.flatten())/sigma.flatten().clamp_min(1e-6)).square()
    selected=torch.ones_like(snr,dtype=torch.bool)
    bounds=owner.crop_decode_loss_snr_range.split(',') if owner.crop_decode_loss_snr_range else []
    if bounds and bounds[0].lower()!='none':selected &= snr>=float(bounds[0])
    if len(bounds)>1 and bounds[1].lower()!='none':selected &= snr<=float(bounds[1])
    if not selected.any():return None
    recovered=noisy-sigma*prediction
    height,width=clean.shape[-2:];out=owner.crop_decode_loss_out_cells
    h,w=min(out,height),min(out,width)
    y=int(torch.randint(0,height-h+1,(1,))) if height>h else 0
    x=int(torch.randint(0,width-w+1,(1,))) if width>w else 0
    left=recovered[selected,...,y:y+h,x:x+w]
    right=clean.detach()[selected,...,y:y+h,x:x+w]
    metric=owner.crop_decode_loss_metric
    if metric=='lpips':
        from core.training.ops.crop_decode_loss import CropDecodeLossModule
        with torch.random.fork_rng(devices=[]):
            owner._crop_decode_loss_module=CropDecodeLossModule(None,metric=metric,
                margin_cells=owner.crop_decode_loss_margin_cells,out_cells=out,
                snr_range=owner.crop_decode_loss_snr_range,device=owner.device)
        bank=owner._crop_decode_loss_module.loss_bank
        raw=bank.lpips_model(left,right).mean()
        assert all(not parameter.requires_grad for parameter in bank.parameters())
    else:raw=independent_metric(left,right,metric)
    aux_grad=torch.autograd.grad(raw,prediction,retain_graph=True)[0]
    main_grad=torch.autograd.grad(main,prediction,retain_graph=True)[0]
    owner._expected_crop_metrics=dict(crop_decode_loss=raw.detach(),
        crop_decode_grad_norm_ratio=aux_grad.flatten().norm()/(main_grad.flatten().norm()+1e-12))
    return owner.crop_decode_loss_weight*raw


def spy_actual_crop(monkeypatch):
    from core.training.ops import crop_decode_loss as op
    original=op.compute_crop_decode_loss;calls=[]
    def compute(trainer,prediction,noisy,times,clean,*args,**kwargs):
        assert tuple(prediction.shape[1:])==(3,32,32) and prediction.shape==clean.shape
        assert kwargs['pixel_space'] and trainer.vae is None
        result=original(trainer,prediction,noisy,times,clean,*args,**kwargs)
        if result[0] is not None:
            assert torch.isfinite(result[0]);calls.append(float(result[0].detach()))
            bank=trainer._crop_decode_loss_module.loss_bank
            assert all(not p.requires_grad and p.grad is None for p in bank.parameters())
        return result
    monkeypatch.setattr(op,'compute_crop_decode_loss',compute)
    return calls


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('metric',['mse','l1','ycbcr_dc'])
@pytest.mark.parametrize('band',['','1,none','none,1','100,200'])
def test_global_crop_loss_all_gradients_metrics_and_rng(monkeypatch,count,metric,band):
    gradient_oracle(count,2,.35,monkeypatch,crop_options=settings(metric,8,band),crop_oracle=crop_oracle)


@pytest.mark.parametrize('count',[2,4])
def test_actual_cached_lpips_global_crop_gradient_oracle(monkeypatch,count):
    gradient_oracle(count,2,.35,monkeypatch,canvas_shape=(32,40),
        crop_options=settings('lpips',32),crop_oracle=crop_oracle)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('metric',['mse','l1','ycbcr_dc'])
@pytest.mark.parametrize('seam',[0.,.3])
def test_control_condition_bridge_seam_and_crop_gradients(kind,metric,seam):
    control_oracle(kind,4,True,True,seam,crop_options=settings(metric,8),crop_oracle=crop_oracle)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('fail',[False,True])
def test_seam_replay_rng_scaler_and_failure_restore(kind,fail):
    control_oracle(kind,4,True,True,.3,replay_probe=True,fail_replay=fail,
        crop_options=settings('mse',8),crop_oracle=crop_oracle)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
def test_actual_regularization_crop_generation_optimizer_rng_continuation(tmp_path,monkeypatch,method,profile):
    calls=spy_actual_crop(monkeypatch)
    actual_run(tmp_path,monkeypatch,method,profile,4,
        extra_options={**settings('mse',8),**regularization_options()})
    assert calls and any(value>0 for value in calls)


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_summary_crop_update_artifacts_and_continuation(tmp_path,monkeypatch,method):
    calls=spy_actual_crop(monkeypatch)
    actual_run(tmp_path,monkeypatch,method,'native',4,
        global_options=dict(dit_partition_global_adapter_enabled=True,
                            dit_partition_global_rank=3,dit_partition_global_tokens=2),
        extra_options=settings('l1',8))
    assert calls and any(value>0 for value in calls)


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_lpips_full_lora_continuation(tmp_path,monkeypatch,method):
    calls=spy_actual_crop(monkeypatch)
    actual_run(tmp_path,monkeypatch,method,'native',4,extra_options=settings('lpips',32))
    assert calls and any(value>0 for value in calls)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_actual_control_lpips_guidance_seam_mnt_gas_latest(tmp_path,monkeypatch,kind):
    calls=spy_actual_crop(monkeypatch)
    actual_control(tmp_path,monkeypatch,kind,'outpaint',4,True,extra_options=settings('lpips',32))
    assert calls and any(value>0 for value in calls)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_settings_yaml_runner_admission_and_restoration(tmp_path,monkeypatch,method,source):
    public_contract(tmp_path,monkeypatch,method,source,stochastic_options=settings('mse',8,'1,none'))


@pytest.mark.parametrize('variant',['disabled','zero','excluded'])
def test_no_perceptual_construction_for_inactive_crop(monkeypatch,variant):
    from core.training.ops.crop_decode_loss import CropDecodeLossModule
    def forbidden(*args,**kwargs):raise AssertionError('Inactive crop constructed a perceptual module')
    monkeypatch.setattr(CropDecodeLossModule,'__init__',forbidden)
    config=settings('lpips',32,'100,200' if variant=='excluded' else '')
    if variant=='disabled':config['crop_decode_loss_enable']=False
    elif variant=='zero':config['crop_decode_loss_weight']=0.
    gradient_oracle(4,2,.35,monkeypatch,crop_options=config,crop_oracle=crop_oracle)


@pytest.mark.parametrize('count',[2,4])
def test_crop_and_shared_stochastic_depth(monkeypatch,count):
    kwargs,calls=shared_mask(monkeypatch)
    gradient_oracle(count,2,.35,monkeypatch,skip_kwargs=kwargs,
        crop_options=settings('mse',8),crop_oracle=crop_oracle)
    assert calls==[(2,.2,1,2)]


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_control_crop_regularization_seam_and_dropout(monkeypatch,kind):
    kwargs,calls=shared_mask(monkeypatch)
    control_oracle(kind,4,True,True,.3,skip_kwargs=kwargs,regularization_options=regularization_options(),
        crop_options=settings('mse',8),crop_oracle=crop_oracle)
    assert calls==[(2,.2,1,2)]
