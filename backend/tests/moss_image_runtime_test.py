"""MOSS native Euler runtime parity and actual masked/cancelled operations."""
from types import SimpleNamespace

import pytest
import torch

from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.vendor.pipeline_moss_image import MOSSImagePipeline
from core.models.moss_image.model import MOSSImageTransformer, MOSSImageScheduler


def fixture():
    torch.manual_seed(127)
    model=MOSSImageTransformer(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,
        num_heads=2,num_layers=2,rope_base=10000.,text_dim=16).eval()
    positive=torch.randn(1,5,16)
    negative=torch.randn(1,3,16)
    return model,positive,negative


def arguments(model,positive,negative):
    return dict(model=model,scheduler=MOSSImageScheduler(),positive=positive,positive_mask=None,
        negative=negative,negative_mask=None,height=32,width=48,steps=4,cfg=3.,
        generator=torch.Generator().manual_seed(148),uncond_skip_layers=[1],
        slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,cancel_check=lambda:None)


@pytest.mark.parametrize('cfg,slg,scale,start,stop',[(3.,[],0.,0.,1.),(1.,[],0.,0.,1.),
    (3.,[0],2.,0.,1.),(1.,[0],1.,0.,1.),(1.,[0],2.,0.,1.),(3.,[0],2.,.25,.75)])
def test_euler_cfg_and_slg_match_upstream(cfg,slg,scale,start,stop):
    model,positive,negative=fixture()
    pipeline=MOSSImagePipeline(model,MOSSImageScheduler())
    pipeline.set_progress_bar_config(disable=True)
    expected=pipeline(prompt_embeds=positive,negative_prompt_embeds=negative,height=32,width=48,
        num_inference_steps=4,guidance_scale=cfg,uncond_skip_layers=[1],slg_layers=slg,
        slg_scale=scale,slg_start=start,slg_stop=stop,
        generator=torch.Generator().manual_seed(148),output_type='latent').images
    values=arguments(model,positive,negative)
    values.update(cfg=cfg,slg_layers=slg,slg_scale=scale,slg_start=start,slg_stop=stop)
    actual=sample_latents(**values)
    assert actual.dtype==torch.float32
    assert torch.equal(actual,expected)


def test_strength_and_mask_preserve_source_and_preview():
    model,positive,negative=fixture()
    values=arguments(model,positive,negative)
    source=torch.randn(1,8,2,3)
    assert torch.equal(sample_latents(**values,source=source,strength=0.),source)
    assert torch.equal(sample_latents(**values,source=source,strength=1.,mask=torch.zeros(1,1,2,3)),source)
    mask=torch.zeros(1,1,2,3)
    mask[:,:,:,1:]=1
    previews=[]
    values['progress']=lambda step,total,clean:previews.append((step,total,clean.clone()))
    result=sample_latents(**values,source=source,strength=.5,mask=mask,fix_steps=False)
    assert torch.equal(result[:,:,:,0],source[:,:,:,0])
    assert not torch.equal(result[:,:,:,1:],source[:,:,:,1:])
    assert [step for step,total,_ in previews]==[1,2]
    assert all(total==2 and torch.equal(clean[:,:,:,0],source[:,:,:,0]) for _,total,clean in previews)


def test_cancel_unwinds_before_next_prediction():
    model,positive,negative=fixture()
    values=arguments(model,positive,negative)
    calls=[]
    def cancel():
        calls.append(1)
        if len(calls)==3:raise RuntimeError('Generation cancelled by user')
    values['cancel_check']=cancel
    previews=[]
    values['progress']=lambda *args:previews.append(args)
    with pytest.raises(RuntimeError,match='cancelled'):
        sample_latents(**values)
    assert len(previews)==1


@pytest.mark.parametrize('change',[dict(cfg=float('nan')),dict(width=33),dict(steps=True),
    dict(slg_scale=-1),dict(uncond_skip_layers=[2]),dict(source=torch.zeros(1,8,2,3),strength=2.)])
def test_bad_runtime_contract_refused(change):
    model,positive,negative=fixture()
    values=arguments(model,positive,negative)
    values.update(change)
    with pytest.raises(ValueError):sample_latents(**values)
