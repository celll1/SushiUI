"""Spectrum fitting/forecasting retain FP32 math inside mixed-compute sampling."""
import os
import pytest
import torch

from core.inference.spectrum_forecaster import SpectrumForecaster


@pytest.mark.parametrize('storage',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('compute',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('physical',[False,True])
@pytest.mark.parametrize('cap',[0.,.05])
def test_spectrum_math_is_fp32_and_matches_non_autocast(monkeypatch,storage,compute,physical,cap):
    device=torch.device(os.environ.get('SUSHI_SPECTRUM_TEST_DEVICE','cpu'))
    reference=SpectrumForecaster(20,w=1.,max_cache=5,delta_cap=cap)
    actual=SpectrumForecaster(20,w=1.,max_cache=5,delta_cap=cap)
    solve=torch.linalg.solve
    seen=[]
    def checked(a,b):
        assert a.dtype==b.dtype==torch.float32
        assert not torch.is_autocast_enabled(device.type)
        seen.append(True)
        return solve(a,b)
    monkeypatch.setattr(torch.linalg,'solve',checked)
    base=torch.linspace(-1,1,24,device=device).reshape(2,3,4)
    for step in sorted(reference.anchors):
        value=(base+step*.1+base.square()*step*.01).to(storage)
        coordinate=1.-step/20 if physical else None
        point=1.-(step+1)/20 if physical else None
        reference.record(step,value,coordinate=coordinate)
        expected=reference.forecast(step+1,coordinate=point)
        with torch.autocast(device.type,dtype=compute):
            actual.record(step,value,coordinate=coordinate)
            result=actual.forecast(step+1,coordinate=point)
            assert torch.is_autocast_enabled(device.type)
        assert actual._coeffs.dtype==torch.float32
        assert result.dtype==storage and torch.isfinite(result).all()
        torch.testing.assert_close(actual._coeffs,reference._coeffs,rtol=0,atol=0)
        torch.testing.assert_close(result,expected,rtol=0,atol=0)
    assert seen and actual.stats()==reference.stats()


@pytest.mark.parametrize('compute',[torch.bfloat16,torch.float16])
def test_spectrum_math_lstsq_fallback_keeps_fp32(monkeypatch,compute):
    device=torch.device(os.environ.get('SUSHI_SPECTRUM_TEST_DEVICE','cpu'))
    least_squares=torch.linalg.lstsq
    seen=[]
    def fail(a,b):
        assert a.dtype==b.dtype==torch.float32
        raise RuntimeError('forced solver failure')
    def checked(a,b):
        assert a.dtype==b.dtype==torch.float32
        assert not torch.is_autocast_enabled(device.type)
        seen.append(True)
        return least_squares(a,b)
    monkeypatch.setattr(torch.linalg,'solve',fail)
    monkeypatch.setattr(torch.linalg,'lstsq',checked)
    with torch.autocast(device.type,dtype=compute):
        forecaster=SpectrumForecaster(20)
        forecaster.record(0,torch.linspace(-1,1,24,device=device))
        result=forecaster.forecast(1)
        assert torch.is_autocast_enabled(device.type)
    assert seen and torch.isfinite(result).all() and forecaster._coeffs.dtype==torch.float32


@pytest.mark.parametrize('route',['txt2img','img2img','inpaint'])
@pytest.mark.parametrize('hybrid',[False,True])
def test_anima_spectrum_combination_uses_actual_20_step_paths(monkeypatch,route,hybrid):
    from anima_multiscale_overfit_test import model
    from examples.anima_multiscale_overfit_support import configure
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_models import LLMAdapter
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    net=model().eval()
    if hybrid:configure(net,'6f16c6f_cnn16',8)
    net.llm_adapter=LLMAdapter(10,12,12,num_layers=1,num_heads=2,self_attn=True).eval()
    before={key:value.clone() for key,value in net.state_dict().items()}
    ids=torch.tensor([[1,2,3,0]])
    cond=dict(prompt_embeds=torch.randn(1,3,10,dtype=torch.bfloat16),
        t5_input_ids=ids,t5_attn_mask=ids.ne(0),source_mask=torch.tensor([[True,True,False]]))
    uncond=dict(cond,prompt_embeds=torch.zeros_like(cond['prompt_embeds']))
    forecasters=[];build=ops.build_output_forecaster
    def observe(*args,**kwargs):
        value=build(*args,**kwargs);forecasters.append(value);return value
    monkeypatch.setattr(ops,'build_output_forecaster',observe)
    options=dict(spectrum_enable=True,spectrum_w=1.,spectrum_w_decay=0.,spectrum_delta_cap=.05,
        spectrum_m=4,spectrum_lam=.1,spectrum_warmup_steps=3,spectrum_window_size=4,
        spectrum_flex_window=.75,spectrum_tail=.12,spectrum_feature_mode='output',spectrum_max_cache=0,
        anima_cfg_batch=False,anima_fuse_pointwise=True)
    callback=lambda *args,**kwargs:None
    callback.wants_cfg_metrics=True
    kwargs=dict(transformer=net,scheduler=AnimaFlowMatchScheduler(),cond_embeds=cond,
        uncond_embeds=uncond,num_inference_steps=20,guidance_scale=7.,
        generator=torch.Generator().manual_seed(63),device='cpu',dtype=torch.bfloat16,
        spectrum_params=options,advanced_cfg=dict(cfg_norm='global',developer_mode=True),
        step_callback=callback)
    if route=='txt2img':kwargs.update(height=64,width=64)
    else:kwargs.update(init_latents=torch.zeros(1,2,1,8,8),denoising_strength=1.)
    if route=='inpaint':kwargs['mask_latents']=torch.ones(1,1,1,8,8)
    value=getattr(ops,'sample_'+route)(**kwargs)
    assert forecasters[0].stats()==dict(anchors=11,forecasts=9,total=20)
    assert forecasters[0]._coeffs.dtype==torch.float32
    assert value.dtype==torch.float32 and torch.isfinite(value).all()
    assert options['anima_fusion_actual']['requested']
    assert all(torch.equal(value,net.state_dict()[key]) for key,value in before.items())
    assert all(parameter.dtype==torch.float32 for parameter in net.parameters())
