"""Flow-guidance stage oracles, batch isolation and public MOSS controls."""
from types import SimpleNamespace
import math
import pytest
import torch
from core.models.moss_image.guidance import normalize_guidance,needs_negative,scales_at
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler


class BranchOracle:
    config=SimpleNamespace(latent_channels=8)
    layers=[None,None]
    def __call__(self,x,time,text,mask,skip_layers=(),**kwargs):
        pattern=torch.arange(x[0].numel(),device=x.device,dtype=torch.float32).reshape(x.shape[1:])/x[0].numel()
        values=text[:,0,0].reshape(-1,1,1,1)
        return SimpleNamespace(sample=(pattern[None]+values).expand_as(x)+(0.2 if skip_layers else 0))


def oracle_run(options,*,sampler='euler',batch=1,source=False,device='cpu',slg=False):
    from moss_image_runtime_test import arguments
    model=BranchOracle()
    positive=torch.tensor([2.,5.],device=device)[:batch,None,None]
    negative=torch.tensor([.5,1.],device=device)[:batch,None,None]
    values=arguments(model,positive,negative)
    values.update(height=32,width=32,steps=4,cfg=1.,sampler=sampler,guidance=options,
        generator=[torch.Generator('cpu').manual_seed(14+i) for i in range(batch)],
        uncond_skip_layers=[],slg_layers=[0] if slg else [],slg_scale=1.4 if slg else 0.)
    if source:values.update(source=torch.zeros(batch,8,2,2,device=device),strength=.5)
    receipt={};value=sample_latents(**values,receipt=receipt)
    return value,receipt


@pytest.mark.parametrize('kind',['linear','quadratic','cosine','exponential'])
@pytest.mark.parametrize('sampler',['euler','heun','lms','dpm2','dpm2_a','ddim','ddpm','pndm'])
@pytest.mark.parametrize('partial',[False,True])
def test_native_sigma_stage_cfg_oracle(kind,sampler,partial,device='cpu'):
    options=normalize_guidance(dict(cfg_schedule_type=kind,cfg_schedule_min=.5,cfg_schedule_max=4.,cfg_schedule_power=2.))
    _,receipt=oracle_run(options,sampler=sampler,source=partial,device=device)
    trace=receipt['guidance_trace']
    count=receipt['effective_steps']
    expected=count+3*min(3,count-1) if sampler=='pndm' else 2*count-1 if sampler in ('heun','dpm2','dpm2_a') else count
    if sampler=='dpm2_a' and not partial and count>1:expected-=1
    assert len(trace)==expected
    for row in trace:
        progress=1-row['sigma']
        weight={'linear':lambda:progress,'quadratic':lambda:progress**2,
            'cosine':lambda:(1-math.cos(math.pi*progress))/2,
            'exponential':lambda:math.expm1(2*progress)/math.expm1(2)}[kind]()
        assert row['scales']==pytest.approx([.5+3.5*weight])
    if partial:assert trace[0]['sigma']<1
    if sampler=='heun':assert trace[1]['stage']=='corrector' and trace[1]['sigma']<trace[0]['sigma']


@pytest.mark.parametrize('sampler',['euler','euler_a','heun','dpmpp_2m','dpmpp_sde','unipc','lms','dpm2','dpm2_a','ddim','ddpm','pndm'])
def test_snr_guidance_is_per_image(sampler,device='cpu'):
    options=normalize_guidance(dict(cfg_schedule_type='snr_based',cfg_schedule_min=.5,cfg_schedule_max=7.,cfg_rescale_snr_alpha=.2,
        dynamic_threshold_percentile=50.,dynamic_threshold_mimic_scale=.1))
    _,single=oracle_run(options,sampler=sampler,device=device)
    _,batch=oracle_run(options,sampler=sampler,batch=2,device=device)
    for left,right in zip(single['guidance_trace'],batch['guidance_trace']):
        assert left['scales'][0]==pytest.approx(right['scales'][0],abs=1e-12)
        assert left['snr'][0]==pytest.approx(right['snr'][0],abs=1e-12)
        pattern=torch.arange(32,device=device,dtype=torch.float64)/32
        snr=float(((pattern+2)-(pattern+.5)).norm()**2/(pattern+.5).norm()**2)
        assert left['snr']==pytest.approx([snr],abs=1e-12)
        assert left['scales']==pytest.approx([max(.5,min(7.,1/(1+.2*math.sqrt(snr))))])


@pytest.mark.parametrize('values',[{'cfg_schedule_type':'bad'},{'cfg_schedule_min':True},
    {'cfg_schedule_max':float('nan')},{'cfg_schedule_power':0},{'cfg_rescale_snr_alpha':-1},
    {'dynamic_threshold_percentile':101},{'dynamic_threshold_mimic_scale':float('inf')}])
def test_invalid_guidance_refused(values):
    with pytest.raises(ValueError):normalize_guidance(values)


def test_all_unity_curves_and_subunity_negative_allocation():
    assert not needs_negative(1.,normalize_guidance())
    assert needs_negative(.5,normalize_guidance())
    assert needs_negative(1.,normalize_guidance(dict(cfg_schedule_type='linear',cfg_schedule_min=0.,cfg_schedule_max=1.)))
    assert not needs_negative(1.,normalize_guidance(dict(cfg_schedule_type='linear',cfg_schedule_min=1.,cfg_schedule_max=1.)))


@pytest.mark.parametrize('power',[51.,710.,10000.,1e100,1e308])
def test_shared_exponential_curve_remains_finite_at_extreme_power(power):
    options=normalize_guidance(dict(cfg_schedule_type='exponential',cfg_schedule_min=1.,cfg_schedule_max=7.,cfg_schedule_power=power))
    rows=[scales_at(3.,sigma,options,1)[0][0] for sigma in (1.,.75,.5,.25,0.)]
    assert rows[0]==1 and rows[-1]==7 and rows==sorted(rows)
    assert all(math.isfinite(value) for value in rows)


@pytest.mark.parametrize('curve',['constant','linear'])
@pytest.mark.parametrize('slg',[False,True])
def test_signed_quantile_clips_final_cfg_slg_velocity(curve,slg,device='cpu'):
    from moss_image_runtime_test import arguments
    class SignedOracle(BranchOracle):
        def __call__(self,x,time,text,mask,skip_layers=(),**kwargs):
            pattern=16*torch.arange(32,device=x.device,dtype=torch.float32).reshape(8,2,2)/32-8
            return SimpleNamespace(sample=pattern[None]+text[:,0,0,None,None,None]+(.2 if skip_layers else 0))
    positive=torch.tensor([[[2.]]],device=device);negative=torch.tensor([[[.5]]],device=device)
    options=normalize_guidance(dict(cfg_schedule_type=curve,cfg_schedule_min=.5,cfg_schedule_max=3.,
        dynamic_threshold_percentile=50.,dynamic_threshold_mimic_scale=.1))
    values=arguments(SignedOracle(),positive,negative)
    values.update(width=32,cfg=1.,uncond_skip_layers=[],slg_layers=[0] if slg else [],
        slg_scale=1.4 if slg else 0.,guidance=options)
    actual=sample_latents(**values)
    expected=torch.randn((1,8,2,2),generator=torch.Generator().manual_seed(148)).to(device)
    scheduler=MOSSImageScheduler();scheduler.set_timesteps(4)
    pattern=16*torch.arange(32,device=device,dtype=torch.float32).reshape(1,8,2,2)/32-8
    for sigma,next_sigma in zip(scheduler.sigmas[:-1],scheduler.sigmas[1:]):
        scale=1. if curve=='constant' else .5+2.5*(1-float(sigma))
        cond=pattern+2.;null=pattern+.5
        velocity=cond if scale==1 else null+scale*(cond-null)
        if slg:
            skipped=cond+.2
            if scale==1:velocity=skipped
            velocity=velocity+1.4*(cond-skipped)
        bound=torch.quantile(velocity.abs().flatten(1),.5,dim=1).clamp_min(.1).reshape(1,1,1,1)
        clipped=velocity.clamp(-bound,bound)
        assert clipped.min()<0<clipped.max() and not torch.equal(clipped,velocity)
        expected=expected+float(next_sigma-sigma)*clipped
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)


RECIPES=[dict(cfg_scale=1.,cfg_schedule_type='linear',cfg_schedule_min=.5,cfg_schedule_max=3.,
              sampler='heun',schedule_type='karras'),
         dict(cfg_scale=1.,cfg_schedule_type='snr_based',cfg_rescale_snr_alpha=.2,
              sampler='dpmpp_2m',schedule_type='exponential'),
         dict(cfg_scale=1.,dynamic_threshold_percentile=50.,dynamic_threshold_mimic_scale=.1,
              sampler='euler_a',schedule_type='uniform')]


@pytest.mark.parametrize('profile',['native','packed','parent_hybrid'])
@pytest.mark.parametrize('operation',['txt','img','mask','out'])
@pytest.mark.parametrize('recipe',RECIPES)
def test_advanced_guidance_production_streaming(tmp_path,monkeypatch,profile,operation,recipe,cuda=False):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,
        profile,operation,False,cuda=cuda,guidance_override=dict(recipe,ancestral_seed=44))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA mutable training integration')
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('recipe',RECIPES)
def test_cuda_guidance_preview_resume(tmp_path,profile,recipe):
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    options={'sample_'+key:value for key,value in recipe.items() if key not in ('cfg_scale','sampler','schedule_type')}
    test_cuda_shared_training_preview_save_and_resume(tmp_path,'full',profile,
        preview_sampler=recipe['sampler'],preview_schedule=recipe['schedule_type'],preview_guidance=options)


from moss_image_results_test import manager,store

@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('skip',[False,True])
def test_guidance_real_route_png_metadata(manager,store,monkeypatch,mode,skip):
    from moss_image_results_test import test_real_routes_save_every_image
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,skip,guidance_override=dict(
        cfg_scale=1.,cfg_schedule_type='linear',cfg_schedule_min=.5,cfg_schedule_max=3.,
        dynamic_threshold_percentile=50.,dynamic_threshold_mimic_scale=.1))


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_training_guidance_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,preview_guidance=dict(
        sample_cfg_schedule_type='snr_based',sample_cfg_schedule_min=.5,sample_cfg_schedule_max=3.,
        sample_cfg_schedule_power=4.,sample_cfg_rescale_snr_alpha=.2,
        sample_dynamic_threshold_percentile=99.,sample_dynamic_threshold_mimic_scale=.1))


def test_capability_and_preload_guidance_contract():
    from api.arch_capabilities import ARCH_UNSUPPORTED,training_sample_key_supported
    from core.models.moss_image.training_options import preflight_training
    from core.models.moss_image.guidance import KEYS
    assert 'cfg_schedule' not in ARCH_UNSUPPORTED['moss_image']
    assert 'advanced_cfg' not in ARCH_UNSUPPORTED['moss_image']
    assert 'nag' not in ARCH_UNSUPPORTED['moss_image']
    assert all(training_sample_key_supported('moss_image',key) for key in KEYS)
    assert training_sample_key_supported('moss_image','nag_enable')
    for key,value in [('sample_cfg_schedule_type','unknown'),('sample_cfg_schedule_power',0),
                      ('sample_dynamic_threshold_percentile',101),('sample_nag_tau',0)]:
        with pytest.raises(ValueError):preflight_training(dict(sample_every_n_steps=1,**{key:value}),method='lora')


@pytest.mark.parametrize('batch',[1,2])
def test_adaptive_unity_rows_preserve_conditional_prediction(batch,device='cpu'):
    from moss_image_runtime_test import arguments
    class CancellationOracle(BranchOracle):
        def __call__(self,x,time,text,mask,**kwargs):
            value=torch.where(text[:,0,0]>1,torch.tensor(.1234567,device=x.device),torch.tensor(9000.,device=x.device))
            return SimpleNamespace(sample=value[:,None,None,None].expand_as(x))
    positive=torch.tensor([2.,.5],device=device)[:batch,None,None]
    negative=torch.tensor([.5,.5],device=device)[:batch,None,None]
    options=normalize_guidance(dict(cfg_schedule_type='snr_based',cfg_schedule_min=1.,cfg_schedule_max=2.,cfg_rescale_snr_alpha=1.))
    values=arguments(CancellationOracle(),positive,negative)
    values.update(width=32,cfg=1.5,uncond_skip_layers=[],guidance=options,
        generator=[torch.Generator().manual_seed(14+i) for i in range(batch)])
    adapted=sample_latents(**values)
    native=sample_latents(**dict(values,cfg=1.,guidance=normalize_guidance(),
        generator=[torch.Generator().manual_seed(14+i) for i in range(batch)]))
    assert torch.equal(adapted,native)


def test_threshold_does_not_hide_nonfinite_prediction():
    from moss_image_runtime_test import arguments
    class Broken(BranchOracle):
        def __call__(self,x,*args,**kwargs):
            value=torch.ones_like(x);value.flatten()[0]=float('inf')
            return SimpleNamespace(sample=value)
    options=normalize_guidance(dict(dynamic_threshold_percentile=50.,dynamic_threshold_mimic_scale=.1))
    values=arguments(Broken(),torch.zeros(1,1,1),None)
    with pytest.raises(ValueError,match='nonfinite'):sample_latents(**dict(values,cfg=1.,guidance=options))


@pytest.mark.parametrize('null_value',[0.,1e-12])
def test_near_zero_null_uses_start_without_nonfinite_receipts(null_value):
    import json
    options=normalize_guidance(dict(cfg_schedule_type='snr_based',cfg_schedule_min=.5,cfg_schedule_max=7.,cfg_rescale_snr_alpha=.2))
    scales,ratios=scales_at(3.,.5,options,1,torch.ones(1,8,2,2),torch.full((1,8,2,2),null_value))
    assert scales==[.5] and ratios==[None]
    json.dumps(dict(scales=scales,snr=ratios),allow_nan=False)
