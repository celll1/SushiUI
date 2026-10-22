"""Derived condition cache integrity, geometry and real public trainer integration."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from core.models.iris_3b.condition_cache import IrisConditionProvider,processors
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_control_runner_test import prepare,runner_constructor


def source(path):
    values=np.arange(19*37*3,dtype=np.uint8).reshape(19,37,3)
    Image.fromarray(values).save(path)
    return dict(image_path=str(path)),values


@pytest.mark.parametrize("mode",["on_the_fly","pre_generate"])
@pytest.mark.parametrize("name",["none","invert","canny"])
def test_provider_geometry_and_mode_parity(tmp_path,mode,name):
    item,values=source(tmp_path/"source.png")
    provider=IrisConditionProvider([name],mode,tmp_path,19)
    from types import SimpleNamespace
    provider.prepare([SimpleNamespace(items=[item])])
    actual=provider.load(item,24,32,0)
    if name=="none":expected=values
    elif name=="invert":expected=255-values
    else:
        import cv2
        expected=cv2.Canny(cv2.cvtColor(values,cv2.COLOR_RGB2GRAY),100,200)
        expected=cv2.cvtColor(expected,cv2.COLOR_GRAY2RGB)
    expected=np.asarray(Image.fromarray(expected).resize((24,32),Image.Resampling.LANCZOS)).copy()
    torch.testing.assert_close(actual,torch.from_numpy(expected).permute(2,0,1)[None].float()/255,rtol=0,atol=0)
    assert len(list(provider.folder.glob("*.png")))==(1 if mode=="pre_generate" else 0)
    assert not torch.cuda.is_initialized()


def test_pre_generate_prefills_all_choices_and_reuses_across_owners(tmp_path):
    item,_=source(tmp_path/"source.png")
    provider=IrisConditionProvider(["invert","canny"],"pre_generate",tmp_path,23)
    calls=[];original=provider.processor.preprocess
    provider.processor.preprocess=lambda *a,**k:calls.append(a[1]) or original(*a,**k)
    from types import SimpleNamespace
    provider.prepare([SimpleNamespace(items=[item])]);assert calls==["invert","canny"]
    for epoch in range(10):provider.load(item,24,32,epoch)
    assert calls==["invert","canny"]
    restored=IrisConditionProvider(["invert","canny"],"pre_generate",tmp_path,23)
    restored.processor.preprocess=lambda *a,**k:pytest.fail("warm cache recomputed")
    for epoch in range(10):torch.testing.assert_close(restored.load(item,24,32,epoch),provider.load(item,24,32,epoch),rtol=0,atol=0)
    assert len({provider.selected(epoch,item["image_path"]) for epoch in range(40)})==2


def test_changed_source_and_corrupt_cache_recompute_without_stale_pixels(tmp_path):
    item,_=source(tmp_path/"source.png")
    provider=IrisConditionProvider(["invert"],"pre_generate",tmp_path,23)
    before=provider.load(item,16,24,0);path=next(provider.folder.glob("*.png"));path.write_bytes(b"broken")
    torch.testing.assert_close(provider.load(item,16,24,0),before,rtol=0,atol=0)
    Image.new("RGB",(37,19),(90,140,230)).save(item["image_path"])
    after=provider.load(item,16,24,0)
    assert not torch.equal(before,after) and len(list(provider.folder.glob("*.png")))==2
    assert not list(provider.folder.glob("*.tmp"))


@pytest.mark.parametrize("mode",["on_the_fly","pre_generate"])
def test_paired_reference_priority_and_alpha_flattening(tmp_path,mode):
    item,_=source(tmp_path/"source.png")
    paired=tmp_path/"paired.png";Image.new("RGBA",(15,21),(80,90,100,0)).save(paired)
    item["reference_images"]=[str(paired)]
    provider=IrisConditionProvider(["invert"],mode,tmp_path,23)
    provider.processor.preprocess=lambda *a,**k:pytest.fail("paired reference was preprocessed")
    from types import SimpleNamespace
    provider.prepare([SimpleNamespace(items=[item])])
    assert torch.equal(provider.load(item,24,32,0),torch.ones(1,3,32,24))
    assert not provider.folder.exists()


@pytest.mark.parametrize("names",["canny",["hed"],["invalid"],[None],["invert","invert"]])
def test_processor_contract_is_strict(names):
    with pytest.raises(ValueError):processors(names)


def test_detector_failure_does_not_write_placeholder_cache(tmp_path):
    item,_=source(tmp_path/"source.png")
    provider=IrisConditionProvider(["depth_midas"],"pre_generate",tmp_path,23)
    def fail(*a,**k):raise ImportError("detector unavailable")
    provider.processor.preprocess=fail
    with pytest.raises(ValueError,match="preprocessor failed") as error:provider.load(item,24,32,0)
    assert isinstance(error.value.__cause__,ImportError) and not provider.folder.exists()


@pytest.mark.parametrize("control_type",["lllite","standard"])
def test_public_generated_condition_modes_update_and_resume_identically(tmp_path,monkeypatch,control_type):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    item,_=source(Path(data.items[0]["image_path"]));data.items[0].update(width=37,height=19)
    second=tmp_path/"second.png";source(second)
    data.items.append(dict(data.items[0],image_path=str(second),caption="blue bird"))
    states=[]
    for mode in ("on_the_fly","pre_generate"):
        output=tmp_path/mode
        process,train,network=prepare(root,output,"preprocessor","cpu_prefetch",control_type=control_type)
        network["controlnet"].update(condition_preprocessors=["invert","canny"],condition_cache_mode=mode)
        train["seed"]=23
        torch.manual_seed(913)
        owner,forwarded=runner_constructor(process,train,network,root,output)
        original_load=owner.load_native_condition;observed=[]
        def capture(item,width,height,epoch):
            result=original_load(item,width,height,epoch);observed.append((item["image_path"],epoch,result.clone()));return result
        owner.load_native_condition=capture
        options=dict(num_epochs=5,total_steps=4,batch_size=1,save_every_n_steps=2,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode="cpu_prefetch",latent_encoding_mode="swap_onthefly",optimizer_type="adamw")
        before=deepcopy(owner.controlnet.state_dict());base=deepcopy(owner.transformer.state_dict())
        try:
            owner.train([data],**options)
            assert observed and any(not torch.equal(value,owner.controlnet.state_dict()[key]) for key,value in before.items())
            for key,value in base.items():assert torch.equal(value,owner.transformer.state_dict()[key])
            states.append(deepcopy(owner.controlnet.state_dict()))
            if mode=="pre_generate":assert len(list(owner.condition_provider().folder.glob("*.png")))==2
            process2,train2,network2=prepare(root,output,"preprocessor","cpu_prefetch","latest",control_type=control_type)
            train2["seed"]=-1
            network2["controlnet"].update(condition_preprocessors=["invert","canny"],condition_cache_mode=mode)
            resumed,_=runner_constructor(process2,train2,network2,root,output)
            try:
                for key,value in owner.controlnet.state_dict().items():assert torch.equal(value,resumed.controlnet.state_dict()[key])
                resumed.train([data],**(options|dict(total_steps=6,resume_from_checkpoint="latest")))
                assert resumed.condition_provider().seed == owner.run_seed
                assert (output/"public_step_000006.safetensors").is_file()
            finally:resumed.cleanup()
        finally:owner.cleanup()
    for key,value in states[0].items():assert torch.equal(value,states[1][key]),key
    assert not torch.cuda.is_initialized()


def test_pre_generation_progress_and_stop_leave_no_partial_entry(tmp_path):
    from types import SimpleNamespace
    item,_=source(tmp_path/"source.png")
    provider=IrisConditionProvider(["invert","canny"],"pre_generate",tmp_path,23)
    progress=[]
    provider.prepare([SimpleNamespace(items=[item])],progress=lambda *a,**k:progress.append(a))
    assert progress==[("condition_cache",0,2),("condition_cache",1,2),("condition_cache",2,2)]
    def stop():raise KeyboardInterrupt("user stop")
    with pytest.raises(KeyboardInterrupt):provider.prepare([SimpleNamespace(items=[item])],stop_check=stop)
    assert not list(provider.folder.glob("*.tmp"))


def test_cache_publish_failure_leaves_no_partial_png(tmp_path,monkeypatch):
    item,_=source(tmp_path/"source.png")
    provider=IrisConditionProvider(["invert"],"pre_generate",tmp_path,23)
    def fail(*a,**k):raise OSError("disk unavailable")
    monkeypatch.setattr("core.models.iris_3b.condition_cache.os.replace",fail)
    with pytest.raises(OSError):provider.load(item,24,32,0)
    assert not list(provider.folder.iterdir())


def test_inventory_contract_and_runner_condition_progress():
    import asyncio
    from api.routes import get_available_preprocessors
    from core.training.train_runner import _apply_training_progress
    from types import SimpleNamespace
    choices=[entry["id"] for entry in asyncio.run(get_available_preprocessors())["preprocessors"]]
    assert len(processors(choices))==len(choices)
    run=SimpleNamespace(current_step=7,progress=35)
    _apply_training_progress(run,"condition_cache",2,5,detail="Preparing control conditions")
    assert run.phase=="condition_cache" and run.phase_progress==40 and run.phase_detail=="Preparing control conditions"
    assert run.current_step==7 and run.progress==35
