"""Native-flow BDR numerical contract, solver pins and persisted image status."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from PIL import Image
from core.models.moss_image.boundary_relaxation import settings,describe,ratio,BoundaryRelaxation,KEYS
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store
from moss_image_regional_prompt_test import values


def fake_state(mask,source,scheduler,steps,**kw):
    gate=(1-mask)*.6
    return dict(b=gate,s_c=torch.ones_like(source[:,:,:1,:1])*.4,strip=(gate>0).float(),sigma_F=kw['sigma_endpoints'][0],sigma_E=kw['sigma_endpoints'][1])


def controller(source,mask,monkeypatch,*,outpaint=False,paste='exact',**kw):
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',fake_state)
    options=settings(dict(boundary_relax_strength=.4,boundary_relax_paste=paste,**kw));record=describe(options,True)
    return BoundaryRelaxation(options,source,mask,record,outpaint=outpaint)


def omega(sigma,full,end):
    lo=np.log(end+1e-8);hi=np.log(full+1e-8)
    if hi<=lo:return 0.
    z=np.clip((np.log(sigma+1e-8)-lo)/(hi-lo),0,1)
    return z*z*(3-2*z)


@pytest.mark.parametrize('paste',['feather','exact'])
@pytest.mark.parametrize('sigma',[0.,.1,.5,1.])
def test_outpaint_velocity_matches_independent_numpy_and_deep_pin(monkeypatch,paste,sigma):
    source=torch.randn(2,8,4,5);mask=torch.ones(2,1,4,5);mask[...,:2]=0
    bdr=controller(source,mask,monkeypatch,outpaint=True,paste=paste)
    scheduler=MOSSImageScheduler();scheduler.set_timesteps(6);noise=torch.randn_like(source);bdr.prepare(scheduler,noise,mask)
    value=torch.randn_like(source);prediction=torch.randn_like(source)
    result=bdr.velocity(value,prediction,sigma,index=1,stage='oracle')
    if not sigma:assert result is prediction;return
    clean=value.numpy()-sigma*prediction.numpy();expected=[]
    for i,state in enumerate(bdr.states):
        r=sigma/max(1-sigma,1e-8);w=omega(r,state['sigma_F'],state['sigma_E'])
        gate=state['b'].numpy();scale=state['s_c'].numpy();om=max(w,.3) if paste=='feather' else w
        deviation=.4*om*gate*(clean[i:i+1]-source[i:i+1].numpy())+.4*.35/3*(r/np.hypot(1,r))*w*gate*scale*np.clip(noise[i:i+1].numpy(),-3,3)
        known=source[i:i+1].numpy()+np.clip(deviation,-4*scale,4*scale)
        corrected=(1-mask[i:i+1].numpy())*known+mask[i:i+1].numpy()*clean[i:i+1]
        expected.append(prediction[i:i+1].numpy()+(clean[i:i+1]-corrected)/sigma)
    np.testing.assert_allclose(result.numpy(),np.concatenate(expected),atol=1e-5,rtol=2e-6)
    assert torch.equal(result[...,2:],prediction[...,2:])


@pytest.mark.parametrize('outpaint',[False,True])
@pytest.mark.parametrize('sampler',['euler','euler_a','heun','dpm2','dpm2_a','ddim','ddpm','pndm','lms','unipc','dpmpp_2m','dpmpp_sde'])
@pytest.mark.parametrize('schedule',['uniform','karras','exponential'])
def test_every_solver_consumes_actual_stage_pins(monkeypatch,outpaint,sampler,schedule):
    request=values(sampler,schedule);request.update(source=torch.full((2,8,4,5),-.3),mask=torch.ones(2,1,4,5),height=64,width=80)
    request['mask'][...,:2]=0
    bdr=controller(request['source'],request['mask'],monkeypatch,outpaint=outpaint)
    # Independent mask oracle at all solver call sites; no shared BDR functions.
    class Oracle:
        shape=bdr.shape
        def prepare(self,scheduler,noise,mask):
            self.source=request['source'];self.noise=noise;self.mask=mask;count=len(scheduler.timesteps)
            self.ends=[float(scheduler.sigmas[min(round(f*count),count-1)]) for f in (.37,.55)]
            self.ends=[s/max(1-s,1e-8) for s in self.ends]
        def pin_mask(self,mask,sigma,**kw):
            s=float(sigma);w=omega(s/max(1-s,1e-8),*self.ends)
            freedom=float(w>0) if outpaint else .4*w*.6*(1-mask)
            return mask+(1-mask)*freedom
        def velocity(self,value,prediction,sigma,**kw):
            if not outpaint or float(sigma)<=0:return prediction
            s=float(sigma);r=s/max(1-s,1e-8);w=omega(r,*self.ends)
            clean=value-s*prediction;gate=(1-self.mask)*.6
            dev=.4*w*gate*(clean-self.source)+(.4*.35/3*r/np.hypot(1,r)*w)*gate*.4*self.noise.clamp(-3,3)
            corrected=(1-self.mask)*(self.source+dev.clamp(-1.6,1.6))+self.mask*clean
            return prediction+(clean-corrected)/s
    baseline=deepcopy(request);baseline['boundary']=Oracle();expected=sample_latents(**baseline)
    actual=sample_latents(**request,boundary=bdr)
    torch.testing.assert_close(actual,expected,atol=8e-5,rtol=2e-5)
    assert bdr.record['applied'] and bdr.record['stages']
    assert torch.equal(actual[...,:2],request['source'][...,:2])


@pytest.mark.parametrize('operation',['inpaint','outpaint'])
def test_http_png_db_boundary_receipts(manager,store,monkeypatch,operation):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings as app
    from database.models import GeneratedImage
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',fake_state)
    import moss_image_results_test as helper
    png=helper.png
    def masked(image):
        if image.mode=='L':
            image=image.copy();image.paste(0,(0,0,16,image.height))
        return png(image)
    monkeypatch.setattr(helper,'png',masked)
    test_real_routes_save_every_image(manager,store,monkeypatch,operation,False,guidance_override=dict(boundary_relax_strength=.4,boundary_relax_paste='exact',steps=6,boundary_relax_full_until=0.,boundary_relax_end=1.))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        record=saved['moss_image_actual']['boundary_relaxation'];assert record['applied'] and record['stages']
        assert record['image_index']==saved['moss_image_actual']['batch_index']
        assert row.to_dict()['parameters']['moss_image_actual']['boundary_relaxation']==record


@pytest.mark.parametrize('key,value',[(KEYS[0],-1),(KEYS[0],True),(KEYS[0],float('nan')),(KEYS[1],0),(KEYS[2],2),(KEYS[3],1),(KEYS[4],-.1),(KEYS[5],'invalid')])
def test_invalid_settings_refuse_before_codec(manager,monkeypatch,key,value):
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',lambda *a,**k:pytest.fail('codec ran'))
    with pytest.raises(Exception,match='MOSS boundary_relax'):
        manager.generate_inpaint(params(**{key:value}),Image.new('RGB',(48,32)),Image.new('L',(48,32),255))


def test_disabled_passthrough_no_precompute_rng_or_changed_pixels(manager,monkeypatch):
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',lambda *a,**k:pytest.fail('disabled precompute'))
    image=Image.new('RGB',(48,32),(20,40,80));mask=Image.new('L',image.size,0)
    for options in ({},{'boundary_relax_strength':.4},{'boundary_relax_strength':.4,'denoising_strength':0}):
        request=params(**options);actual=manager.generate_inpaint(request,image,mask)[0][0]
        assert actual.tobytes()==image.tobytes() and not request['moss_image_actual']['boundary_relaxation']['applied']


def test_real_structure_gate_per_image_and_no_rng_or_source_mutation():
    y=torch.arange(32)[:,None].expand(32,32);cross=(y>16).float()
    source=torch.stack((cross.expand(8,-1,-1),torch.zeros(8,32,32)))
    mask=torch.zeros(2,1,32,32);mask[...,16:]=1
    options=settings(dict(boundary_relax_strength=.4));record=describe(options,True)
    bdr=BoundaryRelaxation(options,source,mask,record)
    scheduler=MOSSImageScheduler();scheduler.set_timesteps(12);noise=torch.zeros_like(source)
    rng=torch.get_rng_state();old=source.clone();bdr.prepare(scheduler,noise,mask)
    assert torch.equal(rng,torch.get_rng_state()) and torch.equal(source,old)
    assert bdr.states[0] is not None and bdr.states[1] is None
    assert not torch.any(bdr.states[0]['b']*mask[:1])
    assert not torch.any(bdr.states[0]['b'][...,:12])
    assert ratio(0)==0 and ratio(.5)==1 and np.isfinite(ratio(1))


@pytest.mark.parametrize('paste',['feather','exact'])
def test_outpaint_pixel_strip_preserves_deep_original(manager,monkeypatch,paste):
    from api.param_defaults import OUTPAINT_DEFAULTS
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',fake_state)
    image=Image.new('RGB',(160,160),(40,80,120))
    request=params(OUTPAINT_DEFAULTS,canvas_width=224,canvas_height=224,place_x=32,place_y=32,place_width=160,place_height=160,
        steps=4,mask_blur=4,boundary_relax_strength=.4,boundary_relax_paste=paste,outpaint_seam_fix=False,outpaint_paste_feather_px=0)
    result=manager.generate_outpaint(request,image)[0][0]
    record=request['moss_image_actual']['boundary_relaxation']
    assert record['applied'] and record['effective_paste']==paste
    assert result.crop((80,80,144,144)).tobytes()==image.crop((48,48,112,112)).tobytes()
    if paste=='exact':assert result.crop((32,32,192,192)).tobytes()==image.tobytes()
    else:assert record['paste_applied'] and record['paste_strip_pixels']==48


@pytest.mark.parametrize('operation',['mask','out'])
def test_host_streaming_unet_lora_control_nag_and_ssc(tmp_path,monkeypatch,operation):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    from moss_image_seam_structure_test import fake_state as ssc
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',fake_state)
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',ssc)
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'parent_hybrid',operation,False,
        guidance_override=dict(boundary_relax_strength=.4,boundary_relax_paste='feather',seam_structure_strength=.4,seam_structure_end=1.,region_prompt='a cat cat',sampler='pndm',
        ancestral_seed=71,nag_enable=True,nag_negative_prompt='bad',vae_drift_correction=True,flatten_in_loop=True,inpaint_fill_mode='noise'))


def test_real_aot_bdr_generation_and_cleanup(manager,monkeypatch):
    from moss_image_compile_test import backend
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',fake_state)
    source=Image.new('RGB',(48,32),(20,40,80));mask=Image.new('L',source.size,0);mask.paste(255,(16,0,48,32))
    request=params(steps=4,boundary_relax_strength=.4,boundary_relax_full_until=0.,boundary_relax_end=1.)
    expected=manager.generate_inpaint(deepcopy(request),source,mask)[0]
    graphs,calls=backend(monkeypatch);request['use_torch_compile']=True
    actual=manager.generate_inpaint(request,source,mask)[0]
    assert graphs and calls and request['moss_image_actual']['boundary_relaxation']['applied']
    for a,b in zip(expected,actual):assert np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).max()<=1


def test_cancel_and_nonfinite_pin_restore_next_request(manager,monkeypatch):
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',fake_state)
    image=Image.new('RGB',(48,32),(40,80,120));mask=Image.new('L',image.size,0);mask.paste(255,(16,0,48,32))
    request=params(steps=4,boundary_relax_strength=.4,boundary_relax_full_until=0.,boundary_relax_end=1.)
    def cancel(*a):manager.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_inpaint(deepcopy(request),image,mask,progress_callback=cancel)
    manager.cancel_requested=False
    def corrupt(*a,**kw):
        state=fake_state(*a,**kw);state['b'].fill_(float('nan'));return state
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',corrupt)
    with pytest.raises(ValueError,match='nonfinite'):manager.generate_inpaint(deepcopy(request),image,mask)
    assert all(p.device.type=='cpu' for name in ('transformer','text_encoder','vae') for p in manager.moss_image_components[name].parameters())
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',fake_state)
    assert manager.generate_inpaint(request,image,mask)[0]


def test_shared_legacy_geometry_and_endpoints_are_unchanged():
    from diffusers import EulerDiscreteScheduler
    from core.inference.custom_sampling import _bdr_precompute,_outpaint_step_sigma
    y=torch.arange(32)[:,None].expand(32,32);source=(y>16).float()[None,None].expand(1,8,32,32)
    mask=torch.zeros(1,1,32,32);mask[...,16:]=1
    scheduler=EulerDiscreteScheduler();scheduler.set_timesteps(12)
    old=_bdr_precompute(mask,source,scheduler,12)
    endpoints=tuple(_outpaint_step_sigma(scheduler,scheduler.timesteps[i],i) for i in (round(.37*12),round(.55*12)))
    explicit=_bdr_precompute(mask,source,None,12,sigma_endpoints=endpoints)
    assert old is not None
    for key in old:
        if torch.is_tensor(old[key]):assert torch.equal(old[key],explicit[key])
        else:assert old[key]==explicit[key]


def test_declared_capability_and_schema_defaults():
    import yaml
    from api.arch_capabilities import arch_supports_feature
    from api.param_defaults import GENERATION_DEFAULTS
    assert arch_supports_feature('moss_image','boundary_relax')
    assert not arch_supports_feature('flux2','boundary_relax')
    assert settings({})=={key:GENERATION_DEFAULTS[key] for key in KEYS}
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    props=spec['components']['schemas']['InpaintRequest']['allOf'][1]['properties']
    for key in KEYS:assert props[key]['default']==GENERATION_DEFAULTS[key]
