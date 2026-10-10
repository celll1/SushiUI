"""Real Iris generation mixin with architecture-bound control artifacts."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from PIL import Image
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_generation_test import manager,request
from core.extensions.controlnet_manager import ControlNetManager
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.control_artifacts import save_control
from core.models.iris_3b.control_generation import request_controls,generation_controls
from core.models.iris_3b.runtime import IrisCancelled


def setup(tmp_path,monkeypatch):
    instance=manager();model=instance.iris_3b_components["transformer"]
    cn_manager=ControlNetManager(str(tmp_path))
    monkeypatch.setattr("core.extensions.controlnet_manager.controlnet_manager",cn_manager)
    configs=[]
    for index,channels in enumerate([3,4]):
        network=IrisLLLiteControl(model,input_channels=channels,conditioning_channels=5,rank=3)
        with torch.no_grad():
            for layer in network.residuals.values():layer.up.weight.normal_(std=.2)
        path=tmp_path/f"control_{index}.safetensors"
        save_control(network,model,path,step=3,epoch=1)
        image=Image.new("RGB" if channels==3 else "RGBA",(13,19),(20,110,230) if channels==3 else (130,50,210,180))
        configs.append(dict(model_path=path.name,image=image,strength=.8 if index==0 else -.4,
            start_step=0 if index==0 else 250,end_step=500 if index==0 else 1000,
            layer_weights={next(iter(network.target_widths)):0.}))
    return instance,cn_manager,configs


@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("operation",["txt2img","img2img","inpaint"])
def test_real_generation_controls_source_mask_windows_and_cleanup(tmp_path,monkeypatch,sampler,operation):
    instance,cn_manager,configs=setup(tmp_path,monkeypatch)
    model=instance.iris_3b_components["transformer"];before=deepcopy(model.state_dict())
    params=request()|dict(steps=4,sampler=sampler,controlnets=configs)
    source=Image.fromarray(np.arange(12*8*3,dtype=np.uint8).reshape(12,8,3))
    mask=Image.new("L",(8,12),255);mask.paste(0,(0,0,4,12))
    call=getattr(instance,f"_generate_{operation}_iris_3b")
    args=() if operation=="txt2img" else (source,) if operation=="img2img" else (source,mask)
    plain,seed,_=call(params|dict(controlnets=[]),*args)
    active,active_seed,_=call(params,*args)
    assert seed==active_seed==14 and active.size==(8,12)
    assert not np.array_equal(np.asarray(active),np.asarray(plain))
    if operation=="inpaint":assert np.array_equal(np.asarray(active)[:,:4],np.asarray(source)[:,:4])
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    assert not any(m._forward_pre_hooks for m in model.modules())
    assert len(cn_manager.loaded_iris_controls)==2 and not cn_manager.loaded_lllites
    assert all(next(entry["module"].parameters()).device.type=="cpu" for entry in cn_manager.loaded_iris_controls.values())
    assert instance.iris_3b_components["text_encoder"].moves[-1]=="cpu"
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("failure",["cancel","model_error","bad_span","missing_second"])
def test_generation_failure_restores_native_controls_and_base(tmp_path,monkeypatch,failure):
    instance,cn_manager,configs=setup(tmp_path,monkeypatch)
    model=instance.iris_3b_components["transformer"];before=deepcopy(model.state_dict())
    if failure=="bad_span":configs[1]["start_step"]=1001
    if failure=="missing_second":configs[1]["model_path"]="missing.safetensors"
    if failure=="model_error":monkeypatch.setattr(model,"forward",lambda *a,**k:(_ for _ in ()).throw(RuntimeError("injected forward")))
    def on_step(index,total):
        if failure=="cancel":instance.cancel_requested=True
    with pytest.raises((IrisCancelled,RuntimeError,ValueError)):
        instance._generate_txt2img_iris_3b(request()|dict(controlnets=configs),step_callback=on_step)
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    assert all(next(entry["module"].parameters()).device.type=="cpu" for entry in cn_manager.loaded_iris_controls.values())
    assert next(model.parameters()).device.type=="cpu"
    assert not any(m._forward_pre_hooks for m in model.modules())


def test_decoded_image_matching_and_repeated_artifact_owned_once(tmp_path,monkeypatch):
    instance,cn_manager,configs=setup(tmp_path,monkeypatch)
    raw=[{k:v for k,v in configs[0].items() if k!="image"}]*2
    decoded=[dict(model_path=configs[0]["model_path"],image=configs[0]["image"])]*2
    resolved=request_controls(dict(controlnets=raw,controlnet_images=decoded))
    calls=[];original=cn_manager.load_iris_control
    def track(*a,**k):calls.append(a[0]);return original(*a,**k)
    monkeypatch.setattr(cn_manager,"load_iris_control",track)
    with generation_controls(instance.iris_3b_components["transformer"],resolved,width=8,height=12,device="cpu",manager=cn_manager) as bundle:
        assert len(bundle.contexts)==2 and bundle.contexts[0].network is bundle.contexts[1].network
    assert len(calls)==1


@pytest.mark.parametrize("bad",["image","count","path","prompt","reference","processor","bounds"])
def test_intake_refuses_missing_or_unsupported_semantics(tmp_path,monkeypatch,bad):
    instance,cn_manager,configs=setup(tmp_path,monkeypatch)
    params=dict(controlnets=configs)
    if bad=="image":configs[0].pop("image")
    if bad=="count":params["controlnet_images"]=[configs[0]["image"]]
    if bad=="path":params["controlnet_images"]=[dict(model_path="wrong",image=c["image"]) for c in configs];configs[0].pop("image")
    if bad=="prompt":configs[0]["prompt"]="separate prompt"
    if bad=="reference":configs[0]["is_reference_guide"]=True
    if bad=="processor":configs[0]["preprocessor"]="unknown_processor"
    if bad=="bounds":configs[0]["end_step"]=1001
    rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError):request_controls(params)
    assert torch.equal(rng,torch.get_rng_state()) and not cn_manager.loaded_iris_controls


def test_mask_artifact_refuses_implicit_known_mask(tmp_path,monkeypatch):
    instance,cn_manager,configs=setup(tmp_path,monkeypatch)
    configs[1]["image"]=configs[1]["image"].convert("RGB")
    with pytest.raises(ValueError,match="explicit condition alpha"):
        instance._generate_txt2img_iris_3b(request()|dict(controlnets=configs))
    assert all(next(entry["module"].parameters()).device.type=="cpu" for entry in cn_manager.loaded_iris_controls.values())


def test_branch_exception_removes_all_multi_control_hooks(tmp_path,monkeypatch):
    instance,cn_manager,configs=setup(tmp_path,monkeypatch)
    model=instance.iris_3b_components["transformer"]
    with generation_controls(model,configs,width=8,height=12,device="cpu",manager=cn_manager) as bundle:
        target=list(bundle.contexts[1].network.residuals.values())[1]
        monkeypatch.setattr(target,"forward",lambda *a,**k:(_ for _ in ()).throw(RuntimeError("branch failure")))
        positive=instance.iris_3b_components["text_encoder"].encode(["fox"])
        with pytest.raises(RuntimeError,match="branch failure"):
            model(torch.randn(1,3,12,8),torch.tensor([500.]),positive.embeddings,y_mask=positive.mask,control_context=bundle)
        assert not any(m._forward_pre_hooks for m in model.modules())
    assert all(next(entry["module"].parameters()).device.type=="cpu" for entry in cn_manager.loaded_iris_controls.values())


def test_rgba_known_mask_has_training_neutral_rgb_and_preserves_alpha():
    from core.models.iris_3b.control_generation import condition_pixels
    array=np.zeros((6,4,4),dtype=np.uint8)
    array[:,:,:3]=np.array([30,100,220],dtype=np.uint8)
    array[:,:,3]=np.array([0,128,255,0],dtype=np.uint8)[None,:]
    pixels=condition_pixels(Image.fromarray(array),4,6,4,"cpu",torch.float32)
    known=torch.tensor([0.,128/255,1.,0.]).reshape(1,1,1,4).expand(1,1,6,4)
    original=torch.tensor([30/255,100/255,220/255]).reshape(1,3,1,1)
    torch.testing.assert_close(pixels[:,:3],original*known+.5*(1-known),rtol=0,atol=0)
    assert torch.equal(pixels[:,3:],known)
    assert torch.equal(pixels[:,:3,:,[0,3]],torch.full((1,3,6,2),.5))
