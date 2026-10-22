"""Native flow SSC stage algebra, batch isolation, public metadata and cleanup."""
import json
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from api.param_defaults import INPAINT_DEFAULTS
from core.models.moss_image.seam_structure import settings,describe,weight,SeamStructure,KEYS
from core.models.moss_image.runtime import sample_latents
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store
from moss_image_regional_prompt_test import values


def fake_state(mask,source,**kw):
    b,c,h,w=source.shape
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing='ij')
    grid=torch.stack((xx,yy),-1)[None]
    return dict(G=mask*.3,E_bp=torch.ones_like(source)*.2,DnuE_bp=torch.zeros_like(source),grid_plus=grid,grid_minus=grid,warn=False)


def controller(source,mask,monkeypatch,**changes):
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',fake_state)
    options=settings(dict(seam_structure_strength=.6,**changes));record=describe(options,True)
    return SeamStructure(options,source,mask,record)


def lowpass(value):
    radius=4;coords=np.arange(-radius,radius+1,dtype='float64');kernel=np.exp(-coords**2/(2*1.25**2));kernel/=kernel.sum()
    for axis in (-1,-2):
        pads=[(0,0)]*4;pads[axis]=(radius,radius)
        value=np.apply_along_axis(lambda row:np.convolve(row,kernel,'valid'),axis,np.pad(value,pads,mode='edge'))
    return value


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_velocity_matches_independent_gaussian_proximal_and_exact_keep(monkeypatch,dtype):
    source=torch.randn(2,8,4,5,dtype=dtype);mask=torch.ones(2,1,4,5);mask[...,0]=0
    seam=controller(source,mask,monkeypatch)
    value=torch.randn_like(source).float();prediction=torch.randn_like(value);sigma=.41
    clean=value.numpy()-sigma*prediction.numpy();bp=clean-lowpass(clean)
    expected=prediction.numpy()-.6*.3*mask.numpy()*(.2-bp)/sigma
    actual=seam.velocity(value,prediction,sigma,index=0,stage='oracle',progress=.2)
    np.testing.assert_allclose(actual.numpy(),expected,atol=2e-6,rtol=2e-6)
    assert torch.equal(actual[...,0],prediction[...,0]) and seam.record['applied']
    for progress,sigma in ((.8,.41),(.2,0.)):
        assert seam.velocity(value,prediction,sigma,index=0,stage='noop',progress=progress) is prediction


@pytest.mark.parametrize('sampler',['euler','euler_a','ddim','ddpm','heun','dpm2','dpm2_a','pndm','dpmpp_2m','dpmpp_sde','unipc','lms'])
@pytest.mark.parametrize('schedule',['uniform','karras','exponential'])
@pytest.mark.parametrize('fixed',[False,True])
def test_every_solver_stage_matches_independent_numpy_velocity_model(monkeypatch,sampler,schedule,fixed):
    request=values(sampler,schedule);request.update(source=torch.full((2,8,4,5),-.3),mask=torch.ones(2,1,4,5),height=64,width=80)
    request['mask'][...,0]=0;request['fix_steps']=fixed
    seam=controller(request['source'],request['mask'],monkeypatch,seam_structure_end=1.)
    model=request['model'];forward=model.forward;progress=[0.]
    def before(index,total):progress[0]=(index+(0 if fixed else 1))/4
    # Legacy .6 edits use indices 1..3; fixed edits use an active 4-step suffix.
    def oracle(value,time,text,text_mask=None,**kwargs):
        result=forward(value,time,text,text_mask,**kwargs);sigma=float(time/1000)
        if sigma<=0:return result
        rho=progress[0];z=1 if rho<=.45 else (1-rho)/.55;gain=z*z*(3-2*z)
        clean=value.numpy().astype('float64')-sigma*result.sample.numpy();bp=clean-lowpass(clean)
        delta=.6*gain*.3*request['mask'].numpy()*(.2-bp)
        result.sample=result.sample-torch.tensor(delta/sigma,dtype=torch.float32)
        return result
    # CFG commutes with this affine correction when both sides use the same source gate.
    baseline=deepcopy(request);baseline['model'].forward=oracle;baseline['before_step']=before;baseline['receipt']={};request['receipt']={}
    expected=sample_latents(**baseline)
    actual=sample_latents(**request,seam=seam)
    np.testing.assert_allclose(actual.numpy(),expected.numpy(),atol=3e-4,rtol=1e-4)
    assert torch.equal(actual[...,0],request['source'][...,0]) and seam.record['stages']
    assert request['receipt']['model_evaluations']==baseline['receipt']['model_evaluations']


@pytest.mark.parametrize('field,value',[(KEYS[0],-1),(KEYS[0],2.1),(KEYS[1],.9),(KEYS[2],1.1),(KEYS[3],-1),(KEYS[4],1.1),(KEYS[0],True),(KEYS[1],float('nan'))])
def test_invalid_options_refuse_before_codec(manager,monkeypatch,field,value):
    def fail(*a,**k):raise AssertionError('codec ran')
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',fail)
    with pytest.raises(Exception,match='MOSS seam_structure'):
        manager.generate_inpaint(params(INPAINT_DEFAULTS,**{field:value}),Image.new('RGB',(48,32)),Image.new('L',(48,32),255))


@pytest.mark.parametrize('end',[0.,.2,.45,.7,1.])
def test_weight_is_bounded_monotonic_and_cuts_off(end):
    weights=[weight(p,end) for p in np.linspace(0,1,101)]
    assert all(0<=v<=1 for v in weights) and weights==sorted(weights,reverse=True)
    assert weight(end,end)==0


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_precompute_is_per_image_fp32_and_handles_empty_and_small_grids(dtype):
    gen=torch.Generator().manual_seed(81);source=torch.randn(2,128,12,16,generator=gen).to(dtype);mask=torch.ones(2,1,12,16);mask[...,:8]=0;mask[1]=0
    options=settings(dict(seam_structure_strength=.6,seam_structure_saliency=0,seam_structure_max_area=1))
    record=describe(options,True);seam=SeamStructure(options,source,mask,record)
    assert seam.states[0] is not None and seam.states[1] is None
    assert seam.states[0]['E_bp'].dtype==torch.float32 and torch.count_nonzero(seam.states[0]['G'][...,:8])==0
    value=source.float()+.3;prediction=torch.ones_like(value)
    actual=seam.velocity(value,prediction,.5,index=0,stage='predictor',progress=0)
    assert torch.equal(actual[1],prediction[1]) and torch.equal(actual[...,:8],prediction[...,:8])
    for source,mask in [(source[:,:,:1],mask[:,:,:1]),(source,torch.ones_like(mask))]:
        record=describe(options,True);empty=SeamStructure(options,source,mask,record)
        assert all(state is None for state in empty.states)


@pytest.mark.parametrize('operation',['inpaint','outpaint'])
def test_http_png_db_receipts_with_prepared_mask(manager,store,monkeypatch,operation):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings as app_settings
    from database.models import GeneratedImage
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',fake_state)
    test_real_routes_save_every_image(manager,store,monkeypatch,operation,False,guidance_override=dict(seam_structure_strength=.5,seam_structure_end=1.,inpaint_fill_mode='erase',region_prompt='a cat'))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app_settings.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        actual=saved['moss_image_actual']['seam_structure']
        assert actual['applied'] and actual['stages'] and actual['image_index']==saved['moss_image_actual']['batch_index']
        assert row.to_dict()['parameters']['moss_image_actual']['seam_structure']==actual


def test_disabled_and_passthrough_add_no_precompute(manager,monkeypatch):
    def fail(*a,**kw):raise AssertionError('SSC precomputed')
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',fail)
    image=Image.new('RGB',(48,32),(40,80,120));mask=Image.new('L',image.size,255)
    manager.generate_inpaint(params(INPAINT_DEFAULTS),image,mask)
    request=params(INPAINT_DEFAULTS,seam_structure_strength=.6,denoising_strength=0)
    result=manager.generate_inpaint(request,image,mask)[0][0]
    assert result.tobytes()==image.tobytes() and not request['moss_image_actual']['seam_structure']['applied']


def test_capability_and_spec_preserve_existing_default_contract():
    import yaml
    from api.arch_capabilities import arch_supports_feature
    assert arch_supports_feature('moss_image','seam_structure')
    assert not arch_supports_feature('flux2','seam_structure')
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'));assert spec['components']['schemas']

@pytest.mark.parametrize('operation',['mask','out'])
@pytest.mark.parametrize('sampler',['euler','dpm2_a','pndm'])
def test_streamed_unet_lora_control_region_and_flatten_composition(tmp_path,monkeypatch,operation,sampler):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',fake_state)
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'parent_hybrid',operation,False,
        guidance_override=dict(seam_structure_strength=.4,seam_structure_end=1.,region_prompt='a cat cat',sampler=sampler,
            ancestral_seed=71,nag_enable=True,nag_negative_prompt='bad',vae_drift_correction=True,flatten_in_loop=True,inpaint_fill_mode='noise'))


def test_real_cpu_aot_with_seam_restores_forwards(manager,monkeypatch):
    from moss_image_compile_test import backend
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',fake_state)
    image=Image.new('RGB',(48,32),(20,70,130));mask=Image.new('L',image.size,255)
    request=params(INPAINT_DEFAULTS,seam_structure_strength=.4,seam_structure_end=1.,steps=3)
    expected=manager.generate_inpaint(deepcopy(request),image,mask)[0]
    graphs,calls=backend(monkeypatch);request['use_torch_compile']=True
    actual=manager.generate_inpaint(request,image,mask)[0]
    assert graphs and calls and request['moss_image_actual']['seam_structure']['applied']
    for a,b in zip(expected,actual):assert np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).max()<=1


def test_cancel_and_nonfinite_seam_restore_next_request(manager,monkeypatch):
    model=manager.moss_image_components['transformer'];state={k:v.clone() for k,v in model.state_dict().items()}
    image=Image.new('RGB',(48,32),(20,70,130));mask=Image.new('L',image.size,255)
    request=params(INPAINT_DEFAULTS,seam_structure_strength=.4,seam_structure_end=1.,steps=3)
    def cancel(*args):manager.cancel_requested=True
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',fake_state)
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_inpaint(deepcopy(request),image,mask,progress_callback=cancel)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in state.items())
    manager.cancel_requested=False
    import core.inference.custom_sampling as shared
    apply=shared._ssc_apply
    monkeypatch.setattr(shared,'_ssc_apply',lambda clean,*args:clean*float('nan'))
    with pytest.raises(ValueError,match='nonfinite'):manager.generate_inpaint(deepcopy(request),image,mask)
    assert all(parameter.device.type=='cpu' for name in ('transformer','text_encoder','vae') for parameter in manager.moss_image_components[name].parameters())
    monkeypatch.setattr(shared,'_ssc_apply',apply)
    assert manager.generate_inpaint(request,image,mask)[0] and request['moss_image_actual']['seam_structure']['applied']


def test_batch_saved_receipts_are_image_specific(manager,store,monkeypatch):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings as app_settings
    from database.models import GeneratedImage
    calls=[]
    def prepare(mask,source,**kw):
        calls.append(1)
        return fake_state(mask,source,**kw) if len(calls)%2 else None
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',prepare)
    test_real_routes_save_every_image(manager,store,monkeypatch,'inpaint',False,guidance_override=dict(seam_structure_strength=.5,seam_structure_end=1.))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app_settings.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        actual=saved['moss_image_actual']['seam_structure']
        assert actual['batch_applied'] and actual['applied']==(actual['image_index']==0)
        assert row.to_dict()['parameters']['moss_image_actual']['seam_structure']==actual
