"""Inference-only adapters/Control feed conditioned joint features to MOSS refiners."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.control import MossImageControl
from core.models.moss_image.lora import make_session,component,flatten_to_key
from core.models.moss_image.topology_adapter import load_session
from core.models.moss_image.residual_unet import model_topology_metadata
from core.models.moss_image.local_refiner import validate_execution
from core.models.moss_image.vae_alignment import codec_contract
from moss_image_refiner_cache_test import equipped
from moss_image_local_refiner_test import unpack,pack,codec
from moss_image_local_refiner_grid_test import equip
from moss_image_cache_test import MODES
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def lora_file(root,model,algorithm='lora',global_module=None):
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    trainer=SimpleNamespace(adapter_algorithm='lora' if algorithm=='dora' else algorithm,
        weight_decompose=algorithm=='dora',transformer=model,config={})
    adapter=MossImageLoRAAdapter(trainer,2,2);weights={}
    for path,layer in [('layers.0.proj.q',model.layers[0].proj['q']),('text_embedder.proj',model.text_embedder.proj)]:
        stem=flatten_to_key(path);branch=adapter.build_branch(layer,stem)
        with torch.no_grad():
            for value in branch.trainable_parameters():value.normal_(std=.3)
        weights.update({stem+'.'+key:value for key,value in branch.export_tensors().items()})
        weights[stem+'.alpha']=torch.tensor(2.)
    metadata=dict(model_type='moss_image',lora_alpha='2',**model_topology_metadata(model))
    if global_module is not None:
        from core.models.moss_image.partition_global import NAME,KEY,PAYLOAD_KEY,payload_record,codec_identity,identity
        weights.update({NAME+'.'+key:value for key,value in global_module.state_dict().items()})
        metadata.update(moss_dit_lora='true',**{KEY:json.dumps(global_module.declaration()),
            PAYLOAD_KEY:json.dumps(payload_record(identity(getattr(model,NAME,None)),codec_identity(model)))})
    path=root/'adapter.safetensors';save_file(weights,str(path),metadata=metadata)
    return path


def control_model(model):
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,
        topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model))
    with torch.no_grad():
        for value in control.parameters():value.normal_(std=.03)
    return control.eval()


def session(model,path,strength=.7):
    owner=make_session(lambda value:value,lambda *args:None);part=component(model)
    load_session(owner,[dict(path=str(path),strength=strength)],model,part)
    assert len(owner.state('transformer').owned)==2
    return owner,part


def manual_refined(model,image,time,text,mask,control,pixels):
    branch=model.latent_detail_refiner;features=[]
    hook=model.final_norm_video.register_forward_pre_hook(lambda _,args:features.append(args[0].clone()))
    delattr(model,'latent_detail_refiner')
    try:base=model(image,time,text,mask,control=control,control_images=pixels).sample
    finally:
        model.add_module('latent_detail_refiner',branch);hook.remove()
    height,width=image.shape[-2:]
    hidden=torch.cat([value.reshape(1,height,width,-1) for value in features])
    return pack(branch.predict(unpack(image),unpack(base),hidden,(time/1000).reshape(len(image),1)))


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('kind',['native','residual','gated','parent','hybrid','parent_hybrid'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr','dora'])
def test_conditioned_refiner_matches_explicit_base_and_feature_oracle(tmp_path,dtype,kind,algorithm):
    model=equipped(kind,dtype);path=lora_file(tmp_path,model,algorithm)
    before=deepcopy(model.state_dict());owner,part=session(model,path)
    control=control_model(model);image=torch.randn(2,8,4,6,dtype=dtype)
    time=torch.tensor([320.,760.]);text=torch.randn(2,5,16,dtype=dtype)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool);pixels=torch.rand(2,3,64,96)
    try:
        with torch.no_grad():
            baseline=model(image,time,text,mask).sample
            expected=manual_refined(model,image,time,text,mask,control,pixels)
            actual=model(image,time,text,mask,control=control,control_images=pixels).sample
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            assert not torch.equal(actual,baseline)
            zero=model(image,time,text,mask,control=control,control_images=pixels,control_strength=0.).sample
            torch.testing.assert_close(zero,baseline,rtol=0,atol=0)
            assert torch.isfinite(actual).all()
    finally:owner.unload([part])
    assert set(before)==set(model.state_dict())
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    assert not any(layer._forward_hooks for layer in model.layers)
    with torch.no_grad():assert not torch.equal(baseline,model(image,time,text,mask).sample)


@pytest.mark.parametrize('algorithm',['lora','loha','lokr','dora'])
@pytest.mark.parametrize('control_enabled',[False,True])
def test_grad_and_training_adapter_ownership_stays_refused(tmp_path,algorithm,control_enabled):
    model=equipped();path=lora_file(tmp_path,model,algorithm);owner,part=session(model,path)
    control=control_model(model) if control_enabled else None
    try:
        with pytest.raises(ValueError,match='training-time'):
            validate_execution(model,control=control)
        with torch.no_grad():
            model.train()
            with pytest.raises(ValueError,match='training-time'):
                validate_execution(model,control=control)
    finally:owner.unload([part])
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize('existing',[False,True])
@pytest.mark.parametrize('kind',['native','gated','parent_hybrid'])
def test_source_bound_global_lora_and_control_support_refined_features(tmp_path,existing,kind):
    from moss_image_partition_global_test import adapter
    from core.models.moss_image.partition_global import NAME,identity,codec_identity,residual
    from core.models.moss_image.control_global import bind
    model=equipped(kind)
    if existing:model.add_module(NAME,adapter().eval())
    initial=deepcopy(model.state_dict());summary=adapter().eval();path=lora_file(tmp_path,model,global_module=summary)
    owner,part=session(model,path)
    control=control_model(model);control.add_module(NAME,adapter().eval())
    control._moss_global_source=identity(getattr(model,NAME,None));control._moss_global_codec=codec_identity(model)
    control_path=tmp_path/'global-control.safetensors';control.save(control_path)
    restored=MossImageControl.load(control_path,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).eval()
    bind(restored,model)
    image=torch.randn(1,8,4,6);time=torch.tensor([450.]);text=torch.randn(1,5,16);pixels=torch.rand(1,3,64,96)
    try:
        with torch.no_grad():
            expected=manual_refined(model,image,time,text,None,restored,pixels)
            actual=model(image,time,text,control=restored,control_images=pixels).sample
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            assert residual(model,image) is not None
    finally:owner.unload([part])
    assert not hasattr(model,'_moss_global_generation')
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in initial.items())
    restored._moss_global_source='mismatch'
    with pytest.raises(ValueError,match='source differs'):bind(restored,model)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr','dora'])
def test_public_refiner_adapter_control_png_db_receipts(manager,store,monkeypatch,tmp_path,mode,algorithm):
    import base64
    from pathlib import Path
    from PIL import Image
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from moss_image_results_test import test_real_routes_save_every_image,png
    from config.settings import settings
    from database.models import GeneratedImage
    model=manager.moss_image_components['transformer']
    branch=equip(model,read_vae_declaration(native_metadata(manager.moss_image_components['vae'])))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    model.eval();initial=deepcopy(model.state_dict())
    path=lora_file(tmp_path,model,algorithm);control=control_model(model)
    control_path=tmp_path/'control.safetensors';control.save(control_path)
    condition=dict(model_path=str(control_path),strength=.6,is_lllite=True,start_step=100,end_step=850,
        image_base64=base64.b64encode(png(Image.new('RGB',(48,32),(60,160,90)))).decode())
    options=dict(controlnets=json.dumps([condition]),loras=json.dumps([dict(path=str(path),strength=.7,step_range=[100,850])]),steps=12,
        **MODES['fbcache'])
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=options)
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:actual=json.loads(picture.text['sushi_parameters'])['moss_image_actual']
        assert actual['controls'] and actual['sampling']['acceleration']['local_refiner_policy']=='fresh_from_reused_joint_features'
        assert actual['sampling']['acceleration']['invalidations']>=1
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in initial.items())


def test_control_without_adapters_is_inference_only():
    model=equipped();control=control_model(model)
    with pytest.raises(ValueError,match='training-time'):validate_execution(model,control=control)
    with torch.no_grad():
        model.train()
        with pytest.raises(ValueError,match='training-time'):validate_execution(model,control=control)


@pytest.mark.parametrize('existing',[False,True])
def test_refiner_global_adapter_source_mismatch_restores_every_owner(tmp_path,existing):
    from moss_image_partition_global_test import adapter
    from core.models.moss_image.partition_global import NAME
    from core.adapters import is_adapter_covered
    model=equipped()
    if existing:model.add_module(NAME,adapter().eval())
    path=lora_file(tmp_path,model,global_module=adapter().eval())
    if existing:
        with torch.no_grad():getattr(model,NAME).out.weight.add_(.02)
    else:model.add_module(NAME,adapter().eval())
    before=deepcopy(model.state_dict());owner=make_session(lambda value:value,lambda *args:None)
    with pytest.raises(ValueError,match='source summary'):
        load_session(owner,[dict(path=str(path))],model,component(model))
    assert not hasattr(model,'_moss_global_generation')
    assert not any(is_adapter_covered(layer) for layer in model.modules())
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())


def production_owner(tmp_path,monkeypatch,profile,algorithm):
    from PIL import Image
    from moss_image_generation_offload_test import cpu_transfers,install
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    cpu_transfers(monkeypatch);owner=install(tmp_path,profile);model=owner.moss_image_components['transformer']
    branch=equip(model,read_vae_declaration(native_metadata(owner.moss_image_components['vae'])))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    model.eval();path=lora_file(tmp_path,model,algorithm)
    control=control_model(model);control_path=tmp_path/'control.safetensors';control.save(control_path)
    selection=dict(model_path=str(control_path),strength=.6,start_step=250,end_step=750,is_lllite=True)
    extra=dict(loras=[dict(path=str(path),strength=.7,step_range=[250,750])],controlnets=[selection],
        controlnet_images=[dict(selection,image=Image.new('RGB',(64,32),(70,170,90)))],steps=8)
    return owner,model,extra


@pytest.mark.parametrize('algorithm',['lora','loha','lokr','dora'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('mode',['block','fbcache'])
def test_refined_lora_control_windows_stream_like_resident(tmp_path,monkeypatch,profile,mode,algorithm,aot=False):
    import numpy as np
    from moss_image_generation_offload_test import generate,request,assert_restored
    from moss_image_generation_compile_test import snapshot,assert_restored as forwards_restored
    owner,model,extra=production_owner(tmp_path,monkeypatch,profile,algorithm);extra.update(MODES[mode])
    before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers];forwards=snapshot(model)
    expected_steps=[];actual_steps=[]
    expected=generate(owner,'txt',request('txt',extra,enabled=False,pinned=False),progress_callback=lambda *event:expected_steps.append(event[2].clone()))
    graphs=calls=None
    if aot:
        from moss_image_compile_test import backend
        graphs,calls=backend(monkeypatch)
    values=request('txt',dict(extra,use_torch_compile=aot),enabled=True,pinned=False)
    actual=generate(owner,'txt',values,progress_callback=lambda *event:actual_steps.append(event[2].clone()))
    assert len(actual_steps)==len(expected_steps)
    for left,right in zip(actual_steps,expected_steps):torch.testing.assert_close(left,right,rtol=2e-5,atol=2e-6)
    delta=np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(expected[0],dtype=np.int16))
    assert int(delta.max())<=1
    report=values['moss_image_actual'];assert report['sampling']['acceleration']['invalidations']==3
    assert report['block_swap']['enabled'] and report['block_swap']['transfers']['h2d_bytes']>0
    if aot:assert graphs and calls and report['torch_compile']['applied'] and report['torch_compile']['restored']
    assert_restored(owner,before,hooks);forwards_restored(forwards)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_real_aot_refined_adapter_control_streaming(tmp_path,monkeypatch,profile):
    test_refined_lora_control_windows_stream_like_resident(tmp_path,monkeypatch,profile,'fbcache','lora',aot=True)


@pytest.mark.parametrize('failure',['cancel','refiner','callback'])
def test_refined_streamed_adapter_control_failure_restores_next_request(tmp_path,monkeypatch,failure):
    import numpy as np
    from moss_image_generation_offload_test import generate,request,assert_restored
    from moss_image_generation_compile_test import snapshot,assert_restored as forwards_restored
    owner,model,extra=production_owner(tmp_path,monkeypatch,'native','lora');extra.update(MODES['fbcache'])
    before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers];forwards=snapshot(model)
    expected=generate(owner,'txt',request('txt',extra,enabled=False,pinned=False))
    original=model.latent_detail_refiner.forward
    def broken(*args,**kwargs):raise RuntimeError('injected refiner failure')
    if failure=='refiner':model.latent_detail_refiner.forward=broken
    def callback(*args):
        if failure=='cancel':owner.cancel_requested=True
        elif failure=='callback':raise RuntimeError('injected callback failure')
    with pytest.raises(RuntimeError,match='cancelled|injected'):
        generate(owner,'txt',request('txt',extra,enabled=True,pinned=False),progress_callback=callback)
    owner.cancel_requested=False
    if failure=='refiner':model.latent_detail_refiner.__dict__.pop('forward',None)
    assert_restored(owner,before,hooks);forwards_restored(forwards)
    actual=generate(owner,'txt',request('txt',extra,enabled=True,pinned=False))
    assert np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(expected[0],dtype=np.int16)).max()<=1
