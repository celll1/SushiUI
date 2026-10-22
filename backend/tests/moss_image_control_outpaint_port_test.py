"""MOSS outpaint artifact input port; public trainer wiring is a later stage."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from core.models.moss_image.control import MossImageControl,OUTPAINT_FORMAT,FORMAT
from core.models.moss_image.control_generation import condition_pixels
from core.utils.crop_mask_condition import build_crop_mask_condition
from moss_image_native_test import CONFIG,inputs
from core.models.moss_image.model import MOSSImageTransformer


def condition():
    pixels=np.arange(32*48*3,dtype=np.uint8).reshape(32,48,3)
    value,_=build_crop_mask_condition(pixels,(0,0,24,32),(48,32))
    return value


@pytest.mark.parametrize('channels',[3,4])
def test_actual_gradient_updates_fp32_artifact_and_known_mask(tmp_path,channels):
    torch.manual_seed(101)
    model=MOSSImageTransformer(**CONFIG).requires_grad_(False).eval()
    clean,time,text=inputs(batch=2);noise=torch.randn_like(clean)
    noisy=.6*clean+.4*noise;target=noise-clean
    image=torch.from_numpy(condition()[...,:channels]).permute(2,0,1)[None].repeat(2,1,1,1)
    control=MossImageControl(CONFIG,rank=2,conditioning_channels=4,input_channels=channels,conditioning_mode='outpaint')
    baseline=model(noisy,time,text).sample
    assert torch.equal(model(noisy,time,text,control=control,control_images=image).sample,baseline)
    original=deepcopy(model.state_dict())
    optimizer=torch.optim.AdamW(control.parameters(),lr=.01)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        value=model(noisy,time,text,control=control,control_images=image).sample
        (value-target).square().mean().backward();optimizer.step()
    assert control.encoder.layers[0].weight.shape[1]==channels
    assert control.encoder.layers[0].weight.grad.abs().sum()>0
    actual=model(noisy,time,text,control=control,control_images=image).sample
    assert not torch.equal(actual,baseline)
    assert all(torch.equal(value,model.state_dict()[name]) for name,value in original.items())
    path=tmp_path/'outpaint.safetensors';control.save(path,step=2)
    restored=MossImageControl.load(path,CONFIG)
    assert restored.conditioning_mode=='outpaint' and restored.input_channels==channels
    assert restored.artifact_format==OUTPAINT_FORMAT
    assert torch.equal(actual,model(noisy,time,text,control=restored,control_images=image).sample)
    if channels==4:
        changed=image.clone();changed[:,3]=1-changed[:,3]
        assert not torch.equal(actual,model(noisy,time,text,control=restored,control_images=changed).sample)


def test_prebuilt_condition_keeps_shared_crop_known_mask_exact():
    control=MossImageControl(CONFIG,rank=2,conditioning_channels=4,input_channels=4,conditioning_mode='outpaint')
    value=condition();actual=condition_pixels(value,control,height=32,width=48)
    expected=torch.from_numpy(value).permute(2,0,1)[None]
    assert torch.equal(actual,expected)
    assert torch.equal(actual[:,3,:,:24],torch.ones(1,32,24))
    assert torch.equal(actual[:,3,:,24:],torch.zeros(1,32,24))
    assert torch.equal(actual[:,:3,:,24:],torch.full((1,3,32,24),.5))
    assert torch.equal(condition_pixels(expected,control,height=32,width=48),expected)
    rgba=Image.fromarray(np.rint(value*255).astype(np.uint8),'RGBA')
    resized=condition_pixels(rgba,control,height=64,width=96)
    assert torch.equal(resized[:,3].unique(),torch.tensor([0.,1.]))
    for bad in (rgba.convert('RGB'),value[:,:,:3],expected[:,:3],value*float('nan')):
        with pytest.raises(ValueError):condition_pixels(bad,control,height=32,width=48)


@pytest.mark.parametrize('damage',['missing','mode','contract','channels','legacy'])
def test_outpaint_artifacts_fail_closed_on_semantic_mismatch(tmp_path,damage):
    model=MossImageControl(CONFIG,rank=2,conditioning_channels=4,input_channels=4,conditioning_mode='outpaint')
    path=tmp_path/'control.safetensors';model.save(path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    if damage=='missing':metadata.pop('input_channels')
    elif damage=='mode':metadata['conditioning_mode']='preprocessor'
    elif damage=='contract':metadata['moss_control_condition']='other'
    elif damage=='channels':metadata['input_channels']='3'
    else:
        metadata['format']=FORMAT
        for key in ('conditioning_mode','input_channels','moss_control_condition'):metadata.pop(key)
    values=load_file(str(path));save_file(values,str(tmp_path/'bad.safetensors'),metadata=metadata)
    with pytest.raises(ValueError):MossImageControl.load(tmp_path/'bad.safetensors',CONFIG)


def test_real_manager_generation_rgba_prebuilt_schedule_and_metadata(tmp_path):
    from moss_image_loader_test import saved_components
    from moss_image_generation_backend_test import params
    from core.pipeline import DiffusionPipelineManager
    from core.extensions.controlnet_manager import controlnet_manager
    components=saved_components(tmp_path);owner=DiffusionPipelineManager();owner.device='cpu'
    owner._install_moss_image(components,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    control=MossImageControl(components['transformer'].config,rank=2,conditioning_channels=4,input_channels=4,conditioning_mode='outpaint')
    for block in control.blocks:torch.nn.init.normal_(block.up.weight,std=.2)
    path=tmp_path/'outpaint.safetensors';control.save(path)
    assert controlnet_manager._is_valid_controlnet_file(path)
    assert controlnet_manager.is_lllite_model(str(path))
    assert controlnet_manager.get_controlnet_layers(str(path))==['MMB00','MMB01']
    baseline=owner.generate_txt2img(params())[0][0].tobytes()
    def values(strength=1.,end=1000):
        item=dict(model_path=str(path),strength=strength,start_step=0,end_step=end,is_lllite=True)
        return params(controlnets=[item],controlnet_images=[dict(item,image=condition())])
    assert owner.generate_txt2img(values(0.))[0][0].tobytes()==baseline
    assert owner.generate_txt2img(values(end=0))[0][0].tobytes()==baseline
    request=values();actual=owner.generate_txt2img(request)[0][0].tobytes()
    assert actual!=baseline
    info=request['moss_image_actual']['controls'][0]
    assert info['format']==OUTPAINT_FORMAT and info['input_channels']==4 and info['conditioning_mode']=='outpaint'
    rgba=values();rgba['controlnet_images'][0]['image']=Image.fromarray(np.rint(condition()*255).astype(np.uint8),'RGBA')
    assert owner.generate_txt2img(rgba)[0][0].size==(48,32)
    assert owner.generate_txt2img(params())[0][0].tobytes()==baseline



def test_legacy_rgb_semantics_do_not_inherit_a_changed_request_default(tmp_path,monkeypatch):
    from api.param_defaults import TRAINING_DEFAULTS
    control=MossImageControl(CONFIG,rank=2,conditioning_channels=4,conditioning_mode='preprocessor')
    path=tmp_path/'rgb.safetensors';control.save(path)
    monkeypatch.setitem(TRAINING_DEFAULTS,'conditioning_mode','outpaint')
    restored=MossImageControl.load(path,CONFIG)
    assert restored.conditioning_mode=='preprocessor' and restored.artifact_format==FORMAT


@pytest.mark.parametrize('channels',[3,4])
def test_rgb_training_cannot_silently_adopt_outpaint_artifact(tmp_path,channels):
    from types import SimpleNamespace
    from core.training.adapters.moss_image_control_adapter import MossImageControlAdapter
    model=MOSSImageTransformer(**CONFIG)
    control=MossImageControl(CONFIG,rank=2,conditioning_channels=4,conditioning_mode='outpaint',input_channels=channels)
    path=tmp_path/'outpaint.safetensors';control.save(path)
    owner=SimpleNamespace(transformer=model,config={})
    adapter=MossImageControlAdapter(owner,controlnet_type='lllite',conditioning_channels=3)
    ordinary=MossImageControl(CONFIG,rank=2,conditioning_channels=4,conditioning_mode='preprocessor')
    with pytest.raises(ValueError,match='input mode'):
        adapter._load(ordinary,path,resuming=False)
