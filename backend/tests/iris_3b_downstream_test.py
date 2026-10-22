"""Native Iris downstream math, local package contracts and cancellation."""
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest
from safetensors.torch import load_file,save_file
import torch

from iris_3b_full_trainer_test import cpu_threads
from iris_3b_native_test import tiny_config
from core.models.iris_3b.downstream import DownstreamModel,inspect_downstream_package
from core.models.iris_3b.loader import configuration,inspect_package,is_iris_package
from core.models.iris_3b.runtime import IrisCancelled
from core.models.iris_3b.vendor.downstream.depth import DepthPredictor,IrisDepth
from core.models.iris_3b.vendor.downstream.restoration import Restorer
from core.models.iris_3b.vendor.models import IrisDiT


def package(tmp_path,task):
    torch.manual_seed(23)
    cfg=tiny_config()
    model=IrisDepth(cfg.model) if task=="depth" else IrisDiT(cfg.model)
    backbone=model.pixel if task=="depth" else model
    torch.nn.init.normal_(backbone.final_layer.linear.weight,std=.03)
    raw=configuration(cfg)
    raw["task"]={"name":task}
    if task=="restoration":raw["task"].update(tile=8,sigma=.5)
    root=tmp_path/task;root.mkdir()
    OmegaConf.save(OmegaConf.create(raw),root/"config.yaml")
    save_file(model.state_dict(),root/"model.safetensors")
    save_file({"embeddings":torch.randn(1,8,2,32),"mask":torch.tensor([[True]*6+[False]*2])},root/"empty_prompt.safetensors")
    return root


def image(width,height):
    y,x=np.mgrid[:height,:width]
    return Image.fromarray(np.stack(((x*17)%256,(y*13)%256,(x+y)*5%256),axis=-1).astype(np.uint8))


@pytest.mark.parametrize("max_side", [0,8,16])
def test_depth_native_parity_raw_output_and_progress(tmp_path,max_side):
    root=package(tmp_path,"depth")
    native=DepthPredictor(str(root),device="cpu")
    runner=DownstreamModel(root/"model.safetensors","depth",device="cpu")
    source=image(13,10);events=[]
    expected=native(source,max_side=max_side)
    result=runner.depth(source,max_side=max_side,attention_type="native",progress=lambda *a:events.append(a))
    np.testing.assert_array_equal(result.relative_log_depth,expected)
    assert result.image.size==source.size and result.image.mode=="RGB"
    assert result.relative_log_depth.shape==(10,13) and events==[(1,1)]
    assert next(runner.predictor.model.parameters()).device.type=="cpu"
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("size", [(4,4),(7,5),(9,17)])
@pytest.mark.parametrize("scale", [1.,2.])
@pytest.mark.parametrize("color_fix", [False,True])
def test_restore_native_parity_tiles_and_progress(tmp_path,size,scale,color_fix):
    root=package(tmp_path,"restoration")
    native=Restorer(str(root),device="cpu")
    runner=DownstreamModel(root,"restoration",device="cpu")
    source=image(*size);events=[]
    expected=native(source,scale=scale,color_fix=color_fix)
    result=runner.restore(source,scale=scale,color_fix=color_fix,attention_type="native",progress=lambda *a:events.append(a))
    np.testing.assert_array_equal(np.asarray(result.image),np.asarray(expected))
    assert result.image.size==tuple(int(side*scale) for side in size)
    assert result.relative_log_depth is None
    total=events[-1][1]
    assert events==[(index,total) for index in range(1,total+1)]
    assert next(runner.predictor.model.parameters()).device.type=="cpu"
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("task", ["depth","restoration"])
def test_task_exports_cannot_load_as_t2i(tmp_path,task):
    root=package(tmp_path,task)
    inspect_downstream_package(root,task)
    assert not is_iris_package(root)
    with pytest.raises(ValueError,match="dedicated"):
        inspect_package(root)
    with pytest.raises(ValueError,match="not a"):
        inspect_downstream_package(root,"restoration" if task=="depth" else "depth")


@pytest.mark.parametrize("task", ["depth","restoration"])
def test_cancel_and_nonfinite_predictions_cleanup(tmp_path,monkeypatch,task):
    root=package(tmp_path,task);runner=DownstreamModel(root,task,device="cpu")
    opts=dict(attention_type="native")
    call=runner.depth if task=="depth" else runner.restore
    opts.update(max_side=0) if task=="depth" else opts.update(scale=1.,color_fix=False)
    with pytest.raises(IrisCancelled):call(image(17,17),**opts,cancelled=lambda:True)
    if task=="restoration":
        original=runner.predictor.restore_tile;events=[]
        with pytest.raises(IrisCancelled):
            call(image(17,17),**opts,progress=lambda *a:events.append(a),cancelled=lambda:bool(events))
        assert len(events)==1 and runner.predictor.restore_tile==original
        monkeypatch.setattr(runner.predictor.model,"forward",lambda x,*a,**k:SimpleNamespace(x=torch.full_like(x,float("nan"))))
    else:
        monkeypatch.setattr(runner.predictor.model,"forward",lambda x,*a,**k:torch.full_like(x[:,:1],float("nan")))
    with pytest.raises(ValueError,match="nonfinite"):call(image(17,17),**opts)
    assert next(runner.predictor.model.parameters()).device.type=="cpu"


@pytest.mark.parametrize("fault", ["missing","prompt_shape","prompt_nan","mask_empty","weights","tile","sigma"])
def test_strict_local_preflight(tmp_path,fault):
    root=package(tmp_path,"restoration")
    if fault=="missing":(root/"empty_prompt.safetensors").unlink()
    elif fault.startswith("prompt") or fault=="mask_empty":
        prompt=load_file(root/"empty_prompt.safetensors")
        if fault=="prompt_shape":prompt["embeddings"]=prompt["embeddings"][:,:,:1].contiguous()
        if fault=="prompt_nan":prompt["embeddings"][0,0,0,0]=float("nan")
        if fault=="mask_empty":prompt["mask"].zero_()
        save_file(prompt,root/"empty_prompt.safetensors")
    elif fault=="weights":save_file({"wrong":torch.ones(1)},root/"model.safetensors")
    else:
        cfg=OmegaConf.load(root/"config.yaml")
        cfg.task[fault]=7 if fault=="tile" else float("nan")
        OmegaConf.save(cfg,root/"config.yaml")
    with pytest.raises(ValueError):inspect_downstream_package(root,"restoration")


def test_missing_package_does_not_download(tmp_path,monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub,"snapshot_download",lambda *a,**k:pytest.fail("Unexpected network access"))
    with pytest.raises(ValueError,match="existing local"):
        DownstreamModel(tmp_path/"missing","depth",device="cpu")


@pytest.mark.parametrize("task", ["depth","restoration"])
def test_callback_failure_and_reentrant_call_restore_ownership(tmp_path,task):
    runner=DownstreamModel(package(tmp_path,task),task,device="cpu")
    call=runner.depth if task=="depth" else runner.restore
    opts=dict(attention_type="native")
    opts.update(max_side=0) if task=="depth" else opts.update(scale=1.,color_fix=False)
    def progress(*args):
        with pytest.raises(ValueError,match="already running"):
            call(image(8,8),**opts)
        raise RuntimeError("callback failure")
    with pytest.raises(RuntimeError,match="callback failure"):
        call(image(8,8),**opts,progress=progress)
    assert not runner._lock.locked()
    assert call(image(8,8),**opts).image.size==(8,8)
