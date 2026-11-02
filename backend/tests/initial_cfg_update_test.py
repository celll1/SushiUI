"""Numerical and public-contract acceptance for the opt-in Anima Euler limit."""
import asyncio
import inspect
from pathlib import Path

import pytest
import torch
import yaml

from api.param_defaults import GENERATION_DEFAULTS, TRAINING_DEFAULTS
from core.inference.initial_cfg import limit_initial_cfg, validate_initial_cfg, needs_cfg_branch
from core.models.anima import anima_pipeline_ops as ops
from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler

KEYS = ("cfg_initial_update_enabled", "cfg_initial_update_max_rms", "cfg_initial_update_sigma_min")


def settings(**extra):
    return {**GENERATION_DEFAULTS, "cfg_initial_update_enabled": True, **extra}


@pytest.mark.parametrize("dt", [-.05, -.02, -.005])
def test_bounds_each_image_without_extra_forwards(dt):
    u = torch.zeros(2, 4, 1, 3, 5)
    c = torch.stack([torch.full_like(u[0], .01), torch.full_like(u[1], 4)])
    guided = u + 7 * (c-u)
    value, metrics = limit_initial_cfg(guided, c, u, 7, 1, dt, settings(), collect_metrics=True)
    # Extra displacement relative to the conditional baseline is the bounded quantity.
    measured = ((value-c)*abs(dt)).square().flatten(1).mean(1).sqrt()
    assert (measured <= GENERATION_DEFAULTS[KEYS[1]] + 1e-6).all()
    assert torch.equal(value[0], guided[0])
    assert metrics["guidance_scale_effective"][0] == 7
    assert metrics["guidance_scale_effective"][1] < 7


@pytest.mark.parametrize("scale,sigma,enabled", [(1,1,True), (7,.5,True), (7,1,False), (0,1,True)])
def test_noop_is_exact(scale, sigma, enabled):
    u,c = torch.randn(1,4,2,3),torch.randn(1,4,2,3)
    guided=u+scale*(c-u)
    value,_=limit_initial_cfg(guided,c,u,scale,sigma,-.05,settings(cfg_initial_update_enabled=enabled))
    assert value is guided


def test_editable_mask_excludes_protected_outlier_and_empty_mask_is_identity():
    c=torch.ones(1,4,1,2,4);u=torch.zeros_like(c)
    c[...,0]=10000
    mask=torch.ones(1,1,1,2,4);mask[...,0]=0
    guided=7*c
    value,m=limit_initial_cfg(guided,c,u,7,1,-.05,settings(),mask,True)
    assert m["cfg_extra_update_rms_before"] == pytest.approx([.3])
    assert m["cfg_extra_update_rms_after"] == pytest.approx([.025])
    result,_=limit_initial_cfg(guided,c,u,7,1,-.05,settings(),torch.zeros_like(mask))
    assert torch.equal(result,guided)


def test_independent_style_guidance_is_preserved():
    c,u = torch.ones(1,4,1,2,4),torch.zeros(1,4,1,2,4)
    style=torch.randn_like(c)*3
    value,_=ops._finish_initial_cfg(7*c+style,c,u,7,1,-.05,settings(),None)
    plain,_=ops._finish_initial_cfg(7*c,c,u,7,1,-.05,settings(),None)
    torch.testing.assert_close(value-plain,style)


@pytest.mark.parametrize("route,strength", [("txt2img",1), ("img2img",1), ("img2img",.5), ("inpaint",1), ("inpaint",.5)])
def test_native_euler_routes_limit_only_absolute_high_noise(route,strength):
    cond=dict(prompt_embeds=torch.tensor(1.),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    uncond=dict(cond,prompt_embeds=torch.tensor(0.))
    calls=[]
    class Denoiser:
        in_channels=4
        patch_spatial=2
        def modules(self):
            return ()
        def modules(self):
            return ()
        def __call__(self,*,x,context,**kw):
            calls.append(1)
            return torch.full_like(x,context.item())
    base=dict(transformer=Denoiser(),cond_embeds=cond,uncond_embeds=uncond,num_inference_steps=20,
              guidance_scale=7,device="cpu",dtype=torch.bfloat16,spectrum_params={})
    if route=="txt2img":base.update(height=32,width=32)
    else:base.update(init_latents=torch.zeros(1,4,1,4,4),denoising_strength=strength)
    if route=="inpaint":base["mask_latents"]=torch.ones(1,1,1,4,4)
    def run(enabled):
        return getattr(ops,"sample_"+route)(**base,scheduler=AnimaFlowMatchScheduler(),
            generator=torch.Generator().manual_seed(42),advanced_cfg=settings(cfg_initial_update_enabled=enabled))
    normal=run(False);n=len(calls);calls.clear();limited=run(True)
    assert len(calls)==n
    if strength==.5:assert torch.equal(normal,limited)
    else:assert (limited>normal).all() and torch.isfinite(limited).all()


@pytest.mark.parametrize("extra", [{"sampler":"heun"},{"spectrum_enable":True},{KEYS[1]:0},{KEYS[1]:float('nan')},{KEYS[2]:-1},{KEYS[2]:float('inf')}])
def test_rejects_unhonorable_guarantee(extra):
    with pytest.raises(ValueError):validate_initial_cfg(settings(**extra))


def test_unsupported_arch_and_zero_schedule_branch():
    with pytest.raises(ValueError):validate_initial_cfg(settings(),"sdxl")
    assert needs_cfg_branch(1,{"cfg_schedule_type":"linear","cfg_schedule_min":0})
    assert needs_cfg_branch(0,{})
    assert not needs_cfg_branch(1,{})
    c,u=torch.ones(1),torch.zeros(1)
    v,g,_=ops._apply_advanced_cfg(c,u,7,1,1,{"cfg_schedule_type":"linear","cfg_schedule_min":0})
    assert g==0 and v.item()==0


def test_defaults_spec_forms_and_sample_yaml():
    from api import routes
    from core.training.training_config import _build_sample_section
    from core.training.arch.base_arch import SampleContext
    from core.training.base_trainer import BaseTrainer
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/"openapi.yaml").read_text(encoding="utf-8"))
    for key in KEYS:
        default=GENERATION_DEFAULTS[key]
        assert routes.GenerationParams.model_fields[key].default==default
        assert routes.TrainingRunCreateRequest.model_fields['sample_'+key].default==default
        assert spec['components']['schemas']['GenerationParams']['properties'][key]['default']==default
        for name in ('generate_txt2img','generate_img2img','generate_inpaint','generate_outpaint'):
            assert inspect.signature(getattr(routes,name)).parameters[key].default.default==default
        assert inspect.signature(BaseTrainer._dispatch_sample).parameters[key].default==default
        assert SampleContext.__dataclass_fields__[key].default==default
    section=_build_sample_section({'sample_'+KEYS[0]:True},[],"anima")
    assert section[KEYS[0]] is True
    assert all(key not in _build_sample_section({},[],"sdxl") for key in KEYS)


def test_preview_uses_real_cpu_sigma_grid():
    from api.schema_routes import GuidancePreviewRequest,preview_guidance
    request=GuidancePreviewRequest(steps=36,timestep_shift=3)
    result=asyncio.run(preview_guidance(request))
    scheduler=AnimaFlowMatchScheduler();scheduler.set_timesteps(36,torch.device('cpu'),shift=3)
    assert [p['sigma'] for p in result['points']]==scheduler.sigmas[:-1].tolist()
    assert sum(p['dt'] for p in result['points'])==pytest.approx(-1)
    assert not torch.cuda.is_initialized()


def test_interactive_training_preview_refuses_inert_setting():
    from api.routes import TrainingPreviewRequest
    with pytest.raises(ValueError, match="periodic samples"):
        TrainingPreviewRequest(prompt="test",cfg_initial_update_enabled=True)


@pytest.mark.parametrize("enabled", [False,True])
def test_png_and_gallery_metadata_retain_the_same_settings(tmp_path,monkeypatch,enabled):
    from PIL import Image
    from utils import image_utils
    from database.models import GeneratedImage
    values={key:GENERATION_DEFAULTS[key] for key in KEYS}
    values[KEYS[0]]=enabled
    monkeypatch.setattr(image_utils.settings,"outputs_dir",str(tmp_path))
    filename=image_utils.save_image_with_metadata(Image.new("RGB",(2,2)),values)
    with Image.open(tmp_path/filename) as image:
        for key in KEYS:assert image.info[key]==str(values[key])
    result=GeneratedImage(parameters=values).to_dict()
    for key in KEYS:assert result[key]==str(values[key])
