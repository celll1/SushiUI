"""Refined prediction/feature reuse, real generation receipts and failure cleanup."""
from copy import deepcopy
import json

import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from core.models.moss_image.inference_cache import TrajectoryCache, normalize, _ACTIVE
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.codec_artifact import native_metadata
from core.models.common.vae_source import read_vae_declaration
from moss_image_native_test import CONFIG
from moss_image_cache_test import MODES
from moss_image_local_refiner_test import codec, unpack
from moss_image_local_refiner_grid_test import equip, topology
from moss_image_runtime_test import arguments
from moss_image_generation_backend_test import manager
from moss_image_results_test import store


def equipped(kind='native', dtype=torch.float32):
    torch.manual_seed(821)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(dtype)
    restore_topology(model,topology(model,kind))
    branch=equip(model,read_vae_declaration(native_metadata(codec())))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    model.eval()
    return model


def policy(mode):
    return 'whole_refined_prediction_forecast' if mode=='output' else 'fresh_from_reused_joint_features'


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('kind',['native','residual','gated','parent','hybrid','parent_hybrid'])
@pytest.mark.parametrize('mode',MODES)
def test_refiner_receives_current_input_clock_and_reused_restored_features(kind,dtype,mode):
    model=equipped(kind,dtype);branch=model.latent_detail_refiner
    positive=torch.randn(2,5,16,dtype=dtype)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    states=torch.randn(2,8,4,6,dtype=dtype)
    before=deepcopy(model.state_dict());calls=[];hidden=[];current={}
    def feature(_module,args):hidden.append(args[0].detach().clone().reshape(1,4,6,-1))
    def refined(_module,args,output):
        image,base,context,time=args[:4]
        torch.testing.assert_close(image,unpack(current['states']),rtol=0,atol=0)
        torch.testing.assert_close(context,torch.cat(hidden),rtol=0,atol=0)
        torch.testing.assert_close(time,torch.full((2,1),current['sigma']),rtol=0,atol=1e-7)
        assert torch.isfinite(output).all() and not torch.equal(output,base)
        calls.append(1)
    hooks=[model.final_norm_video.register_forward_pre_hook(feature),branch.register_forward_hook(refined)]
    try:
        with torch.no_grad():
            cache=TrajectoryCache(model,12,normalize(MODES[mode],4))
            for index in range(12):
                sigma=1-index/12;value=states+index*.015
                cache.step(index,None);hidden.clear();current.update(states=value,sigma=sigma)
                output,actual=cache.predict('positive',sigma,lambda:model(value,torch.tensor(sigma*1000),positive,mask).sample)
                assert output.shape==states.shape and torch.isfinite(output).all()
                assert len(hidden)==(2 if actual else 0)
            record={};cache.close(record)
        report=record['acceleration']
        hit={'output':'output_forecasts','block':'block_forecasts','fbcache':'joint_cache_hits'}[mode]
        assert report[hit]>0 and report['local_refiner_policy']==policy(mode)
        assert len(calls)==(12-report[hit] if mode=='output' else 12)
        assert not cache.banks and _ACTIVE.get() is None
    finally:
        for handle in hooks:handle.remove()
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    assert all('forward' not in layer.__dict__ and not layer._forward_hooks for layer in model.layers)


def test_output_forecast_is_already_refined_and_does_not_apply_refiner_twice(monkeypatch):
    model=equipped();calls=[]
    hook=model.latent_detail_refiner.register_forward_hook(lambda *args:calls.append(1))
    try:
        with torch.no_grad():
            cache=TrajectoryCache(model,12,normalize(MODES['output'],4));cache.step(0,None)
            states=torch.randn(1,8,4,6);text=torch.randn(1,3,16)
            forward=lambda:model(states,torch.tensor(900.),text).sample
            first,actual=cache.predict('positive',.9,forward)
            assert actual and len(calls)==1
            fc=cache.banks[('output','positive')]
            monkeypatch.setattr(fc,'is_anchor',lambda index:False)
            monkeypatch.setattr(fc,'stats',lambda:dict(anchors=2))
            expected=torch.full_like(first,1.25)
            monkeypatch.setattr(cache,'forecast',lambda _:expected)
            cache.step(1,None);value,actual=cache.predict('positive',.8,forward)
            assert value is expected and not actual and len(calls)==1
    finally:hook.remove()


@pytest.mark.parametrize('mode',['block','fbcache'])
def test_reused_joint_feature_oracle_uses_current_base_input_and_runs_refiner(mode):
    model=equipped();states=torch.randn(1,8,4,6);text=torch.randn(1,4,16)
    with torch.no_grad():
        cache=TrajectoryCache(model,12,normalize(MODES[mode],4))
        previous={};seen=[];original=cache.joint
        def joint(index,value,prefix,execute):
            before=cache.joint_hits
            result=original(index,value,prefix,execute)
            if mode=='fbcache':
                if cache.joint_hits>before:
                    torch.testing.assert_close(result,value+previous['residual'],rtol=0,atol=0)
                    seen.append(1)
                else:previous['residual']=(result-value).clone()
            return result
        cache.joint=joint
        for index in range(12):
            cache.step(index,None)
            value,actual=cache.predict('positive',1-index/12,
                lambda:model(states+index*.02,torch.tensor(1000-index*70.),text).sample)
            assert actual and torch.isfinite(value).all()
        assert seen if mode=='fbcache' else cache.block_forecasts>0


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('failure',['cancel','refiner'])
def test_cancel_and_refiner_failure_release_reuse_hooks_and_banks(monkeypatch,mode,failure):
    model=equipped();before=deepcopy(model.state_dict());calls=[];original=model.latent_detail_refiner.forward
    def fail(*args,**kwargs):
        calls.append(1)
        if len(calls)==3:raise RuntimeError('refiner fixture failure')
        return original(*args,**kwargs)
    if failure=='refiner':monkeypatch.setattr(model.latent_detail_refiner,'forward',fail)
    checks=[]
    def cancel():
        checks.append(1)
        if failure=='cancel' and len(checks)>9:raise RuntimeError('cancel fixture')
    text=torch.randn(1,4,16);values=arguments(model,text,text)
    values.update(height=64,width=96,steps=12,cancel_check=cancel)
    record={}
    with pytest.raises(RuntimeError,match='fixture'):
        sample_latents(**values,cache_params=MODES[mode],receipt=record)
    assert _ACTIVE.get() is None
    assert all('forward' not in layer.__dict__ and not layer._forward_hooks for layer in model.layers)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    assert record['acceleration']['local_refiner_policy']==policy(mode)


@pytest.mark.parametrize('mode',MODES)
def test_grad_enabled_or_training_refiner_reuse_stays_refused(mode):
    model=equipped()
    with pytest.raises(ValueError,match='eval and no-grad'):
        TrajectoryCache(model,12,normalize(MODES[mode],4))
    with torch.no_grad():
        model.latent_detail_refiner.train()
        with pytest.raises(ValueError,match='eval and no-grad'):
            TrajectoryCache(model,12,normalize(MODES[mode],4))


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_http_refiner_cache_options_and_effective_png_db_receipts(manager,store,monkeypatch,mode,operation):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    from pathlib import Path
    from PIL import Image
    model=manager.moss_image_components['transformer']
    branch=equip(model,read_vae_declaration(native_metadata(manager.moss_image_components['vae'])))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    model.eval()
    test_real_routes_save_every_image(manager,store,monkeypatch,operation,False,
        guidance_override={**MODES[mode],'steps':12})
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:
            actual=json.loads(image.text['sushi_parameters'])['moss_image_actual']['sampling']['acceleration']
        assert actual['local_refiner_policy']==policy(mode)
        assert actual['effective_mode']==('fbcache' if mode=='fbcache' else 'spectrum_'+mode)

@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('sampler',['euler','heun'])
@pytest.mark.parametrize('kind',['native','gated','parent_hybrid'])
def test_ragged_cfg_slg_nag_and_masked_sampler_composition(mode,sampler,kind):
    model=equipped(kind);positive=torch.randn(2,5,16);negative=torch.randn(2,7,16)
    pmask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    nmask=torch.tensor([[1,1,1,1,1,1,1],[1,1,0,0,0,0,0]],dtype=torch.bool)
    values=arguments(model,positive,negative)
    values.update(height=64,width=96,steps=12,sampler=sampler,positive_mask=pmask,negative_mask=nmask,
        slg_layers=[2],slg_scale=.5,nag=dict(nag_enable=True,nag_scale=2.,nag_sigma_end=0.),
        nag_negative=negative,nag_negative_mask=nmask)
    source=torch.randn(2,8,4,6);mask=torch.ones(2,1,4,6);mask[:,:,:,:2]=0
    receipt={};result=sample_latents(**values,cache_params=MODES[mode],source=source,mask=mask,strength=1.,receipt=receipt)
    assert torch.isfinite(result).all() and torch.equal(result[:,:,:,:2],source[:,:,:,:2])
    assert receipt['acceleration']['local_refiner_policy']==policy(mode)
    assert receipt['nag']['paired_evaluations']>0
    assert _ACTIVE.get() is None and all(not layer._forward_hooks for layer in model.layers)


@pytest.mark.parametrize('mode',MODES)
def test_saved_refiner_reload_retains_cached_trajectory(tmp_path,mode):
    from moss_image_local_refiner_test import saved
    from core.models.moss_image.model import load_transformer
    from safetensors.torch import save_file
    model,path,metadata,state=saved(tmp_path)
    with torch.no_grad():model.latent_detail_refiner.out.weight.normal_(std=.03)
    state.update(model.state_dict())
    save_file(state,str(path),metadata=metadata)
    loaded=load_transformer(path,dtype=torch.float32).eval();model.eval()
    assert all(parameter.data_ptr()%64==0 and parameter.is_contiguous() for parameter in loaded.parameters())
    assert all(torch.equal(value,loaded.state_dict()[key]) for key,value in model.state_dict().items())
    positive=torch.randn(1,5,16);negative=torch.randn(1,3,16)
    values=arguments(model,positive,negative);values.update(steps=12)
    first=sample_latents(**values,cache_params=MODES[mode])
    values.update(model=loaded,generator=torch.Generator().manual_seed(148))
    second=sample_latents(**values,cache_params=MODES[mode])
    torch.testing.assert_close(first,second,rtol=0,atol=0)
