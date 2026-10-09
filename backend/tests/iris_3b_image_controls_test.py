"""Independent pixel resize and partial-flow schedule contracts."""
import numpy as np
import pytest
import torch
from PIL import Image
from iris_3b_native_test import fixture_model
from core.models.iris_3b.runtime import sample, IrisCancelled
from iris_3b_generation_test import manager, request
from core.pipeline_backends.iris_3b import source_pixels

@pytest.mark.parametrize("mode", ["image", "latent"])
@pytest.mark.parametrize("method", ["lanczos", "bicubic", "bilinear", "nearest"])
def test_resize_matches_pixel_filter_without_latent_codec(mode, method):
    raw = np.random.default_rng(12).integers(0,256,(9,7,3),dtype=np.uint8)
    image = Image.fromarray(raw)
    filt = getattr(Image.Resampling, method.upper())
    if mode == "image":
        expected = np.asarray(image.resize((12,8), filt)).astype(np.float32)
    else:
        expected = np.stack([np.asarray(Image.fromarray(raw[:,:,c].astype(np.float32)).resize((12,8),filt)) for c in range(3)], axis=-1)
    actual = source_pixels(image,12,8,mode,method)
    torch.testing.assert_close(actual, torch.from_numpy(expected.copy()).permute(2,0,1)[None]/127.5-1, rtol=0,atol=0)

@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("strength", [0., .2, .6, 1.])
def test_partial_flow_step_count_and_first_model_input(sampler,fixed,strength):
    model,cfg,positive,negative = fixture_model()
    source = torch.linspace(-.8,.8,2*3*8*12).reshape(2,3,8,12)
    seen=[]; progress=[]
    handle=model.register_forward_pre_hook(lambda _,args: seen.append((args[0].clone(),args[1].clone())))
    output=sample(model,cfg,positive,negative,height=8,width=12,steps=5,cfg_scale=1.,seed=72,device="cpu",sampler=sampler,source=source,strength=strength,fix_steps=fixed,step_callback=lambda i,n,x:progress.append((i,n)))
    handle.remove()
    if strength == 0:
        assert not seen and not progress
        torch.testing.assert_close(output,source,rtol=0,atol=0)
        return
    total=max(5,int(5/max(strength,.001))) if fixed else 5
    start=total-5 if fixed else min(4,int(5*(1-strength)))
    count=total-start
    assert progress == [(i,count) for i in range(1,count+1)]
    # Tiny fixture uses a constant shift, independent of the solver implementation.
    base=.999*(total-start)/total
    sigma=cfg.flow.shift*base/(1+(cfg.flow.shift-1)*base)
    noise=torch.randn(source.shape,generator=torch.Generator().manual_seed(72))
    torch.testing.assert_close(seen[0][0],(1-sigma)*source+sigma*noise,rtol=2e-6,atol=2e-6)
    torch.testing.assert_close(seen[0][1],torch.full((2,),sigma*cfg.flow.num_train_timesteps),rtol=2e-6,atol=2e-6)
    assert torch.isfinite(output).all()

@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
def test_outpaint_initial_noise_and_known_pixels(sampler):
    model,cfg,positive,negative=fixture_model()
    source=torch.full((2,3,8,12),.4)
    mask=torch.ones((2,1,8,12));mask[:,:,:,:4]=0
    seen=[]
    handle=model.register_forward_pre_hook(lambda _,args:seen.append(args[0].clone()))
    output=sample(model,cfg,positive,negative,height=8,width=12,steps=3,cfg_scale=1.,seed=13,device="cpu",sampler=sampler,source=source,mask=mask,outpaint_noise_init=True)
    handle.remove()
    noise=torch.randn(source.shape,generator=torch.Generator().manual_seed(13))
    torch.testing.assert_close(seen[0][:,:,:,4:],noise[:,:,:,4:],rtol=0,atol=0)
    torch.testing.assert_close(output[:,:,:,:4],source[:,:,:,:4],rtol=0,atol=0)


def test_partial_flow_cancellation_and_invalid_noise_request():
    model,cfg,positive,negative=fixture_model()
    kwargs=dict(height=8,width=12,steps=5,cfg_scale=1.,seed=1,device="cpu",sampler="euler",source=torch.zeros(2,3,8,12),strength=.2)
    progress=[]
    with pytest.raises(IrisCancelled):
        sample(model,cfg,positive,negative,**kwargs,cancelled=lambda:bool(progress),step_callback=lambda *args:progress.append(args))
    assert len(progress)==1 and progress[0][1]==5
    with pytest.raises(ValueError,match="full strength"):
        sample(model,cfg,positive,negative,**kwargs,mask=torch.ones(2,1,8,12),outpaint_noise_init=True)

@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
@pytest.mark.parametrize("strength", [1., .6])
@pytest.mark.parametrize("blur", [0, 4])
def test_public_outpaint_orchestration_preserves_placed_image(sampler,strength,blur):
    from core.pipeline import DiffusionPipelineManager
    from iris_3b_generation_test import manager, request
    from api.param_defaults import OUTPAINT_DEFAULTS
    class Harness(type(manager())):
        generate_outpaint=DiffusionPipelineManager.generate_outpaint
        generate_inpaint=DiffusionPipelineManager.generate_inpaint
        _validate_ming_partition_arch=DiffusionPipelineManager._validate_ming_partition_arch
        _validate_qwen_partition_arch=DiffusionPipelineManager._validate_qwen_partition_arch
        def __getattr__(self,name):
            if name.startswith("is_") and name.endswith("_model"):
                return name == "is_iris_3b_model"
            raise AttributeError(name)
    instance=Harness();instance.__dict__.update(manager().__dict__)
    source=Image.fromarray(np.arange(16*16*3,dtype=np.uint8).reshape(16,16,3))
    params=dict(OUTPAINT_DEFAULTS)|request()|dict(canvas_width=32,canvas_height=32,place_x=8,place_y=8,place_width=16,place_height=16,mask_blur=blur,denoising_strength=strength,sampler=sampler,outpaint_paste_feather_px=0)
    progress=[]
    output,seed,_=instance.generate_outpaint(params,source,progress_callback=lambda *args:progress.append(args))
    assert output.size==(32,32) and seed==14
    assert np.array_equal(np.asarray(output)[8:24,8:24],np.asarray(source))
    assert (params["width"],params["height"])==(32,32)
    assert params["denoising_strength"]==strength and params["mask_blur"]==blur
    assert "_outpaint_noise_init" not in params
    assert [row[:2] for row in progress]==[(0,3),(1,3),(2,3)]
    assert instance.iris_3b_components["text_encoder"].moves[-1]=="cpu"
