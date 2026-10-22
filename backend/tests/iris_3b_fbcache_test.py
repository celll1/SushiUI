"""Actual native/rewired first-block reuse and request-lifecycle contracts."""
import pytest
import numpy as np
import torch
from PIL import Image
from api.param_defaults import image_defaults_for_arch
from iris_3b_generation_test import manager,request
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.runtime import IrisCancelled


def options(**kw):
    return {key:value for key,value in image_defaults_for_arch("iris_3b").items() if key.startswith("fbcache_")}|dict(
        fbcache_enable=True,fbcache_threshold=1e6,fbcache_warmup_steps=2)|kw


def trained(instance):
    with torch.no_grad():
        for value in instance.iris_3b_components["transformer"].parameters():
            if value.ndim==2 and not value.abs().any():torch.nn.init.normal_(value,std=.03)
    return instance


@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("cfg,schedule",[(1.,"constant"),(3.,"constant"),(3.,"linear")])
def test_native_cache_skips_late_trunk_but_recomputes_first_and_pixels(sampler,cfg,schedule):
    instance=trained(manager());model=instance.iris_3b_components["transformer"]
    params=request()|options(steps=12,sampler=sampler,cfg_scale=cfg,cfg_schedule_type=schedule)
    counts=[0,0,0];handles=[]
    for index,module in enumerate((model.blocks[0],model.blocks[-1],model.pixel_blocks[0])):
        # A forward hook also runs on a passthrough; its attention child proves actual work.
        target=module if index==2 else module.attn if hasattr(module,"attn") else module
        if index==1:
            target=module.attn_proj
        def count(module,args,index=index):counts[index]+=1
        handles.append(target.register_forward_pre_hook(count))
    original_forwards=[block.__dict__.get("forward") for block in model.blocks]
    try:
        first=instance._generate_txt2img_iris_3b(params)[0]
        assert first.size==(8,12) and 0<counts[1]<counts[0]==counts[2]
        recorded=counts.copy();counts[:]=[0,0,0]
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==first.tobytes()
        assert counts==recorded
        assert [block.__dict__.get("forward") for block in model.blocks]==original_forwards
        assert not hasattr(model,"_iris_fbcache_frame")
    finally:
        for handle in handles:handle.remove()


@pytest.mark.parametrize("topology",["residual","hybrid"])
@pytest.mark.parametrize("quantization",[None,"int8"])
def test_rewired_full_trunk_cache_skips_later_blocks_and_preserves_structure(topology,quantization):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model,cfg,spec=fixture()
    if topology=="hybrid":spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec)
    instance=manager();instance.iris_3b_components.update(transformer=model,config=cfg);trained(instance)
    calls=[0,0,0];handles=[]
    for index,module in enumerate((model.blocks[0],model.blocks[-1],model.pixel_blocks[0])):
        def count(module,args,index=index):calls[index]+=1
        handles.append(module.register_forward_pre_hook(count))
    params=request()|options(steps=12,width=16,height=16,unet_quantization=quantization)
    try:
        first=instance._generate_txt2img_iris_3b(params)[0]
        assert first.size==(16,16) and 0<calls[1]<calls[0]==calls[2]
        assert model._residual_unet_spec==spec and not hasattr(model,"_iris_fbcache_frame")
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==first.tobytes()
    finally:
        for handle in handles:handle.remove()


@pytest.mark.parametrize("sampler",["euler","heun"])
def test_spectrum_priority_and_controlnet_guard_keep_reference_output(tmp_path,monkeypatch,sampler):
    from iris_3b_control_generation_test import setup
    from api import generation_status
    instance,_,configs=setup(tmp_path,monkeypatch);trained(instance)
    notices=[];monkeypatch.setattr(generation_status,"add_warning",lambda message,**kw:notices.append((message,kw)))
    params=request()|options(steps=12,sampler=sampler,controlnets=configs)
    expected=instance._generate_txt2img_iris_3b(params|dict(fbcache_enable=False))[0]
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==expected.tobytes()
    assert any(kw.get("code")=="fbcache_guard" and "ControlNet" in message for message,kw in notices)
    spectrum=params|dict(controlnets=[],spectrum_enable=True,spectrum_flex_window=0.)
    expected=instance._generate_txt2img_iris_3b(spectrum|dict(fbcache_enable=False))[0]
    assert instance._generate_txt2img_iris_3b(spectrum)[0].tobytes()==expected.tobytes()
    assert any(kw.get("code")=="fbcache_guard" and "Spectrum" in message for message,kw in notices)


@pytest.mark.parametrize("operation",["img2img","inpaint","outpaint"])
def test_source_mask_and_outpaint_preserve_known_pixels(operation):
    from core.pipeline import DiffusionPipelineManager
    from api.param_defaults import OUTPAINT_DEFAULTS
    instance=trained(manager());source=Image.new("RGB",(8,12),(50,80,120))
    params=request()|options(steps=12,denoising_strength=.6,img2img_fix_steps=True)
    if operation=="img2img":
        params["denoising_strength"]=0.
        image=instance._generate_img2img_iris_3b(params,source)[0]
        assert np.array_equal(np.asarray(image),np.asarray(source))
    elif operation=="inpaint":
        mask=Image.new("L",(8,12),255);mask.paste(0,(0,0,4,12))
        image=instance._generate_inpaint_iris_3b(params,source,mask)[0]
        assert np.array_equal(np.asarray(image)[:,:4],np.asarray(source)[:,:4])
    else:
        instance.is_ming_image_01_model=False;instance._validate_ming_partition_arch=lambda params:None
        instance.generate_inpaint=instance._generate_inpaint_iris_3b
        source=Image.new("RGB",(16,16),(41,79,123))
        params=OUTPAINT_DEFAULTS|request()|options(steps=12,canvas_width=32,canvas_height=32,
            place_x=8,place_y=8,place_width=16,place_height=16,denoising_strength=1.)
        image,_,_=DiffusionPipelineManager.generate_outpaint(instance,params,source)
        assert np.array_equal(np.asarray(image.crop((8,8,24,24))),np.asarray(source))


@pytest.mark.parametrize("failure",["cancel","model_error"])
def test_failure_restores_forward_hooks_frame_and_next_request(failure,monkeypatch):
    instance=trained(manager());model=instance.iris_3b_components["transformer"]
    params=request()|options(steps=12);expected=instance._generate_txt2img_iris_3b(params)[0]
    before={id(module):(module.__dict__.get("forward"),dict(module._forward_hooks),dict(module._forward_pre_hooks)) for module in model.modules()}
    original=model.pixel_blocks[0].forward
    if failure=="model_error":
        monkeypatch.setattr(model.pixel_blocks[0],"forward",lambda *a,**kw:(_ for _ in ()).throw(RuntimeError("injected pixel failure")))
    def cancel(index,total):
        if failure=="cancel" and index==4:instance.cancel_requested=True
    with pytest.raises(IrisCancelled if failure=="cancel" else RuntimeError):
        instance._generate_txt2img_iris_3b(params,step_callback=cancel)
    if failure=="model_error":monkeypatch.setattr(model.pixel_blocks[0],"forward",original)
    assert not hasattr(model,"_iris_fbcache_frame")
    for module in model.modules():
        saved=before[id(module)]
        if module is not model.pixel_blocks[0]:assert module.__dict__.get("forward")==saved[0]
        assert module._forward_hooks==saved[1] and module._forward_pre_hooks==saved[2]
    instance.cancel_requested=False
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==expected.tobytes()


@pytest.mark.parametrize("key,value",[("fbcache_enable",1),("fbcache_threshold",float("nan")),
    ("fbcache_threshold",-1.),("fbcache_warmup_steps",-1),("fbcache_cache_branch",True)])
def test_invalid_cache_controls_refused_before_sampling(key,value):
    with pytest.raises(ValueError,match="Iris"):
        manager()._iris_3b_preflight(request()|options(**{key:value}))


def test_zero_threshold_is_exact_noop():
    instance=trained(manager());params=request()|options(steps=12,fbcache_threshold=0.)
    reference=instance._generate_txt2img_iris_3b(params|dict(fbcache_enable=False))[0]
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==reference.tobytes()


def test_activation_changes_reset_native_cache_warmup(tmp_path):
    from iris_3b_text_adapter_test import trained_adapter
    _,cfg,_,model,encoder,path,_,_=trained_adapter(tmp_path)
    instance=manager();instance.iris_3b_components.update(transformer=model,config=cfg,text_encoder=encoder)
    calls=[];index=[-1]
    target=model.blocks[-1].attn_proj
    handle=target.register_forward_pre_hook(lambda *a:calls.append(index[0]))
    try:
        params=request()|options(steps=20,loras=[dict(path=str(path),step_range=[300,650])])
        image=instance._generate_txt2img_iris_3b(params,step_callback=lambda i,total:index.__setitem__(0,i))[0]
        assert all(i in calls for i in (0,1,6,7,14,15,19)) and len(calls)<20
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==image.tobytes()
    finally:handle.remove()


def test_native_two_stream_residual_reconstruction_matches_dense_oracle():
    from core.models.iris_3b.fbcache import Frame
    from core.inference.fbcache import FirstBlockCache
    class Block(torch.nn.Module):
        def __init__(self,amount):super().__init__();self.amount=amount;self.calls=0
        def forward(self,s,y,*args):self.calls+=1;return s+self.amount,y+2*self.amount
    model=torch.nn.Module();model.blocks=torch.nn.ModuleList([Block(1.),Block(2.),Block(4.)])
    cache=FirstBlockCache(100.,warmup_steps=1)
    for index in range(3):
        s=torch.full((2,4,3),float(index));y=torch.full((2,2,3),float(index*3))
        original_s,original_y=s.clone(),y.clone()
        with Frame(cache,index).native(model):
            for block in model.blocks:s,y=block(s,y)
        torch.testing.assert_close(s,original_s+7.,rtol=0,atol=0)
        torch.testing.assert_close(y,original_y+14.,rtol=0,atol=0)
    assert [block.calls for block in model.blocks]==[3,1,1]
    assert not any(block._forward_hooks or block._forward_pre_hooks for block in model.blocks)


@pytest.mark.parametrize("sampler",["euler","heun"])
def test_nag_threshold_keeps_separate_cache_banks_and_repeats(sampler):
    instance=trained(manager());params=request()|options(steps=12,sampler=sampler,nag_enable=True,
        nag_scale=3.,nag_sigma_end=1.,nag_negative_prompt="bad")
    image=instance._generate_txt2img_iris_3b(params)[0]
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==image.tobytes()
    assert not hasattr(instance.iris_3b_components["transformer"],"_iris_fbcache_frame")


@pytest.mark.parametrize("phase,total",[(0,12),(1,11)])
def test_final_predictor_and_corrector_trunks_are_recomputed(phase,total):
    from core.models.iris_3b.fbcache import FirstBlockForecast
    class Block(torch.nn.Module):
        def forward(self,s,y,*args):return s+1,y+2
    model=torch.nn.Module();model.blocks=torch.nn.ModuleList([Block(),Block()]);model.eval()
    controller=FirstBlockForecast(options(),12,warn=lambda *a:None,model=model)
    hits=[]
    for index in range(total):
        controller.begin_step(index,None)
        with controller.frame(model,(phase,(1,3,8,12),False)):
            s=torch.zeros(1,3,4);y=torch.zeros(1,2,4)
            for block in model.blocks:s,y=block(s,y)
            hits.append(model._iris_fbcache_frame.hit)
    assert any(hits) and hits[-1] is False
    assert controller.banks[(phase,(1,3,8,12),False)][1].total_steps==total


@pytest.mark.parametrize("reason",["training","block_swap"])
def test_training_or_mutable_offloader_disables_cache(reason):
    from core.models.iris_3b.fbcache import FirstBlockForecast
    model=trained(manager()).iris_3b_components["transformer"]
    model.eval()
    if reason=="training":model.train()
    else:model._layer_offload_conductor=object()
    notices=[];controller=FirstBlockForecast(options(),12,warn=lambda *a:notices.append(a),model=model)
    assert not controller.enabled and notices[0][1]=="fbcache_guard"


def test_untracked_conditioning_guard_preserves_actual_output(monkeypatch):
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.runtime import sample
    from api import generation_status
    model,cfg,positive,negative=fixture_model();model.eval()
    notices=[];monkeypatch.setattr(generation_status,"add_warning",lambda message,**kw:notices.append((message,kw)))
    changed=type(positive)(positive.embeddings*.5,positive.mask)
    provider=lambda index,total:(positive if index<6 else changed,negative,None)
    args=dict(height=8,width=12,steps=12,cfg_scale=3.,seed=14,device="cpu",sampler="euler",conditioning_provider=provider)
    reference=sample(model,cfg,positive,negative,**args)
    actual=sample(model,cfg,positive,negative,**args,spectrum_params=options())
    torch.testing.assert_close(actual,reference,rtol=0,atol=0)
    assert any(kw.get("code")=="fbcache_guard" and "untracked" in message for message,kw in notices)


@pytest.mark.parametrize("format",["int8","int8_convrot","fp8","fp8_e5m2"])
def test_native_packed_cache_skips_trunk_without_changing_checkpoint_bytes(format):
    from iris_3b_runtime_quantization_test import pipeline,state
    from core.models.iris_3b.quantization import convert_model
    instance,model,_=pipeline();trained(instance)
    assert convert_model(model,format)["converted"]>0
    saved=state(model);calls=[0,0]
    def first(module,args):calls[0]+=1
    def late(module,args):calls[1]+=1
    handles=[model.blocks[0].register_forward_pre_hook(first),model.blocks[-1].attn_proj.register_forward_pre_hook(late)]
    try:
        params=request()|options(steps=12)
        image=instance._generate_txt2img_iris_3b(params)[0]
        assert 0<calls[1]<calls[0]
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==image.tobytes()
        for key,value in saved.items():assert torch.equal(value,model.state_dict()[key].view(torch.uint8))
        assert not hasattr(model,"_iris_fbcache_frame")
    finally:
        for handle in handles:handle.remove()
