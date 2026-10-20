"""Actual MOSS generation with CPU-simulated CUDA residency eligibility."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from api import generation_overrides as go
from api.param_defaults import GENERATION_DEFAULTS,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from core import keep_hot as shared
from core.models.moss_image import generation_residency as module
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


@pytest.fixture
def simulated_cuda(monkeypatch):
    monkeypatch.setattr(module,'cuda_device',lambda device:True)
    original=shared.should_keep_resident;budgets=[];free=[10*1024**3]
    def guard(*args,**kwargs):
        budgets.append(kwargs['component_bytes'])
        return original(*args,**kwargs,free_vram_bytes=free[0])
    monkeypatch.setattr(shared,'should_keep_resident',guard)
    return budgets,free


def request(operation,**changes):
    defaults=dict(txt=GENERATION_DEFAULTS,img=IMG2IMG_DEFAULTS,mask=INPAINT_DEFAULTS,out=OUTPAINT_DEFAULTS)[operation]
    extra=dict(keep_models_hot=True)
    if operation=='out':extra.update(canvas_width=64,canvas_height=32,place_x=8,place_y=0,place_width=48,place_height=32,outpaint_paste_feather_px=0)
    return params(defaults,**{**extra,**changes})


def generate(manager,operation,values,**callbacks):
    image=Image.new('RGB',(48,32),(40,80,120))
    if operation=='txt':return manager.generate_txt2img(values,**callbacks)[0][0]
    if operation=='img':return manager.generate_img2img(values,image,**callbacks)[0][0]
    if operation=='mask':return manager.generate_inpaint(values,image,Image.new('L',image.size,255),**callbacks)[0][0]
    return manager.generate_outpaint(values,image,**callbacks)[0][0]


@pytest.mark.parametrize('operation',['txt','img','mask','out'])
def test_repeated_generation_reuses_components_and_queue_end_releases(manager,simulated_cuda,operation):
    before={name:deepcopy(manager.moss_image_components[name].state_dict()) for name in module.NAMES}
    cold=generate(manager,operation,request(operation,keep_models_hot=False)).tobytes()
    first=request(operation);assert generate(manager,operation,first).tobytes()==cold
    assert set(first['moss_image_actual']['keep_hot']['retained'])==set(module.NAMES)
    assert shared.resident_components(manager)==set(module.NAMES)
    second=request(operation);assert generate(manager,operation,second).tobytes()==cold
    receipt=second['moss_image_actual']['keep_hot']
    assert set(receipt['reused'])==set(module.NAMES) and receipt['component_bytes']==0
    assert simulated_cuda[0][-1]==0
    final=request(operation,keep_models_hot=False);assert generate(manager,operation,final).tobytes()==cold
    assert final['moss_image_actual']['keep_hot']['invalidated'] and not shared.resident_components(manager)
    assert not manager._moss_hot_components and not torch.cuda.is_initialized()
    for name,state in before.items():assert all(torch.equal(value,manager.moss_image_components[name].state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('settings,retained,reason',[
    ({'cpu_text_encoding':True},{'transformer','vae'},'eligible'),
    ({'streaming':True},set(),'block_swap'),
    ({'adapted':True},{'vae'},'eligible'),
    ({'control':True},{'vae'},'eligible'),
])
def test_admission_uses_actual_combined_eligible_bytes(manager,simulated_cuda,settings,retained,reason):
    options=request('txt',cpu_text_encoding=settings.get('cpu_text_encoding',False))
    policy=module.GenerationResidency(manager,options)
    policy.admit(**{k:v for k,v in settings.items() if k!='cpu_text_encoding'})
    assert {name for name,allow in policy.allowed.items() if allow}==retained
    assert policy.record['reason']==reason
    assert policy.record['component_bytes']==sum(shared.component_nbytes(manager.moss_image_components[name]) for name in retained)
    policy.finish(True);assert shared.resident_components(manager)==retained


def test_cpu_requests_never_mark_gpu_residents(manager):
    values=request('txt');manager.generate_txt2img(values)
    receipt=values['moss_image_actual']['keep_hot']
    assert receipt['requested'] and not receipt['enabled'] and receipt['reason']=='cpu_inference'
    assert not shared.resident_components(manager) and not torch.cuda.is_initialized()


def test_guard_failure_evicts_old_residents(manager,simulated_cuda):
    manager.generate_txt2img(request('txt'));assert shared.resident_components(manager)
    simulated_cuda[1][0]=0;values=request('txt');manager.generate_txt2img(values)
    assert values['moss_image_actual']['keep_hot']['reason']=='vram_guard'
    assert not shared.resident_components(manager) and not manager._moss_hot_components


@pytest.mark.parametrize('kind',['vae','text_encoder'])
def test_override_invalidation_evicts_previous_snapshot_module(manager,simulated_cuda,tmp_path,monkeypatch,kind):
    manager.generate_txt2img(request('txt'))
    original=manager.moss_image_components[kind];folder=tmp_path/'replacement';original.save_pretrained(folder)
    go.apply_overrides(manager,go.plan_overrides(manager,str(folder) if kind=='vae' else None,str(folder) if kind=='text_encoder' else None))
    replacement=manager.moss_image_components[kind];assert replacement is not original
    calls=[];move=original.to
    def observe(*args,**kwargs):calls.append(str(args[0]));return move(*args,**kwargs)
    monkeypatch.setattr(original,'to',observe)
    values=request('txt',**{'vae_path' if kind=='vae' else 'text_encoder_path':str(folder)})
    manager.generate_txt2img(values)
    assert 'cpu' in calls and values['moss_image_actual']['keep_hot']['invalidated']
    assert manager._moss_hot_components[kind]() is replacement
    go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    restored=request('txt',keep_models_hot=False);manager.generate_txt2img(restored)
    assert manager.moss_image_components[kind] is original and not shared.resident_components(manager)


@pytest.mark.parametrize('failure',['cancel','validation','release'])
def test_any_failure_clears_residents_and_next_request_recovers(manager,simulated_cuda,monkeypatch,failure):
    expected=manager.generate_txt2img(request('txt'))[0][0].tobytes()
    values=request('txt')
    if failure=='validation':values['keep_models_hot']='invalid'
    if failure=='release':
        from core.models.moss_image import lora
        build=lora.make_session
        def session(*args,**kwargs):
            owner=build(*args,**kwargs);release=owner.release
            def fail():release();raise RuntimeError('injected release failure')
            owner.release=fail;return owner
        monkeypatch.setattr(lora,'make_session',session)
    def cancel(*args):manager.cancel_requested=True
    with pytest.raises(Exception):manager.generate_txt2img(values,progress_callback=cancel if failure=='cancel' else None)
    assert not shared.resident_components(manager) and not manager._moss_hot_components
    manager.cancel_requested=False;monkeypatch.undo()
    assert manager.generate_txt2img(request('txt',keep_models_hot=False))[0][0].tobytes()==expected


@pytest.mark.parametrize('feature',['lora','control'])
def test_actual_adaptation_keeps_only_vae_and_restores_body(manager,simulated_cuda,tmp_path,feature):
    model=manager.moss_image_components['transformer'];before=deepcopy(model.state_dict())
    if feature=='lora':
        from core.models.moss_image.lora import flatten_to_key
        layer=model.layers[0].proj['q'];stem=flatten_to_key('layers.0.proj.q')
        path=tmp_path/'lora.safetensors';save_file({stem+'.lora_down.weight':torch.randn(2,layer.in_features)*.01,
            stem+'.lora_up.weight':torch.randn(layer.out_features,2)*.01},str(path),metadata=dict(model_type='moss_image',lora_alpha='2'))
        extra=dict(loras=[dict(path=str(path),strength=.7)])
    else:
        from core.models.moss_image.control import MossImageControl
        control=MossImageControl(model.config,rank=2,conditioning_channels=4)
        with torch.no_grad():
            for value in control.parameters():value.normal_(std=.01)
        path=tmp_path/'control.safetensors';control.save(path)
        config=dict(model_path=str(path),strength=.6,start_step=0,end_step=1000,is_lllite=True)
        extra=dict(controlnets=[config],controlnet_images=[dict(config,image=Image.new('RGB',(48,32),(40,180,90)))])
    values=request('txt',**extra);manager.generate_txt2img(values)
    assert values['moss_image_actual']['keep_hot']['retained']==['vae']
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    manager.generate_txt2img(request('txt',keep_models_hot=False));assert not shared.resident_components(manager)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_http_png_db_record_final_retained_set(manager,store,simulated_cuda,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override={'keep_models_hot':True})
    for row in store.query(GeneratedImage).all():
        record=json.loads(row.parameters) if isinstance(row.parameters,str) else row.parameters
        receipt=record['moss_image_actual']['keep_hot'];assert receipt['enabled'] and set(receipt['retained'])==set(module.NAMES)
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            assert json.loads(picture.text['sushi_parameters'])['moss_image_actual']['keep_hot']==receipt


@pytest.mark.parametrize('kind',['vae','text_encoder'])
def test_force_gpu_release_covers_retired_override_snapshots(manager,simulated_cuda,tmp_path,monkeypatch,kind):
    import core.pipeline as pipeline
    manager.generate_txt2img(request('txt'))
    original=manager.moss_image_components[kind];folder=tmp_path/'replacement';original.save_pretrained(folder)
    go.apply_overrides(manager,go.plan_overrides(manager,str(folder) if kind=='vae' else None,str(folder) if kind=='text_encoder' else None))
    offered=list(manager._iter_loaded_components());assert any(component is original for _,component in offered)
    observed=[]
    def offload(name,component,released):
        if isinstance(component,torch.nn.Module):
            component.to('cpu');observed.append(component);released.append((name,shared.component_nbytes(component)))
    monkeypatch.setattr(pipeline,'offload_component_to_cpu',offload)
    monkeypatch.setattr(manager,'_offload_controlnets_after_generation',lambda:None)
    monkeypatch.setattr(manager,'_release_auxiliary_gpu_holders',lambda:[])
    manager.release_gpu_memory(reason='CPU simulated acceptance')
    assert any(component is original for component in observed)
    assert not shared.resident_components(manager) and not manager._moss_hot_components


def test_successful_passthrough_preserves_only_existing_residency(manager,simulated_cuda):
    manager.generate_txt2img(request('txt'))
    values=request('img',denoising_strength=0.)
    generate(manager,'img',values)
    assert set(values['moss_image_actual']['keep_hot']['retained'])==set(module.NAMES)
    assert values['moss_image_actual']['keep_hot']['reason']=='passthrough'
    generate(manager,'img',request('img',keep_models_hot=False,denoising_strength=0.))
    assert not shared.resident_components(manager)


class DeviceModule:
    def __init__(self,device):
        from types import SimpleNamespace
        self.value=SimpleNamespace(device=torch.device(device),numel=lambda:8,element_size=lambda:4)
        self.moves=[]
    def parameters(self):return iter((self.value,))
    def buffers(self):return iter(())
    def to(self,device):
        target=torch.device(device)
        self.value.device=torch.device('cuda:0') if target.type=='cuda' and target.index is None else target
        self.moves.append(str(device));return self


@pytest.mark.parametrize('device',['cuda','cuda:0','cuda:1'])
def test_cuda_device_placement_accepts_real_indexed_tensors_without_cuda_queries(simulated_cuda,device):
    from types import SimpleNamespace
    target='cuda:0' if device=='cuda' else device
    manager=SimpleNamespace(device=device,moss_image_components={name:DeviceModule('cpu') for name in module.NAMES})
    first=module.GenerationResidency(manager,request('txt'));first.admit()
    for name in module.NAMES:first.stage(name,device)
    first.finish(True)
    assert shared.resident_components(manager)==set(module.NAMES)
    assert all(item.value.device==torch.device(target) for item in manager.moss_image_components.values())
    second=module.GenerationResidency(manager,request('txt'));second.admit()
    for name in module.NAMES:second.stage(name,device)
    second.finish(True);assert set(second.record['reused'])==set(module.NAMES)
    assert not module.placed(DeviceModule('cuda:0'),'cuda:1') and not torch.cuda.is_initialized()


def test_bare_cuda_stage_resolves_changed_default_placement(simulated_cuda):
    from types import SimpleNamespace
    manager=SimpleNamespace(device='cuda',moss_image_components={name:DeviceModule('cuda:1') for name in module.NAMES})
    first=module.GenerationResidency(manager,request('txt'));first.admit();first.finish(True)
    second=module.GenerationResidency(manager,request('txt'));second.admit()
    second.stage('transformer','cuda')
    assert second.record['staged']==['transformer'] and second.record['reused']==[]
    assert manager.moss_image_components['transformer'].value.device==torch.device('cuda:0')
    second.finish(False);assert not shared.resident_components(manager)


@pytest.mark.parametrize('profile',['gated','parent','hybrid','parent_hybrid','packed'])
def test_equipped_native_models_retain_without_changing_generation(tmp_path,simulated_cuda,profile):
    from moss_image_generation_offload_test import install
    owner=install(tmp_path,profile);owner.device='cpu'
    cold=owner.generate_txt2img(request('txt',width=64,keep_models_hot=False))[0][0].tobytes()
    first=request('txt',width=64);assert owner.generate_txt2img(first)[0][0].tobytes()==cold
    second=request('txt',width=64);assert owner.generate_txt2img(second)[0][0].tobytes()==cold
    assert set(second['moss_image_actual']['keep_hot']['reused'])==set(module.NAMES)
    owner.generate_txt2img(request('txt',width=64,keep_models_hot=False))
    assert not shared.resident_components(owner)


@pytest.mark.parametrize('phase',['prepare','reconcile','cancel_after_decode'])
def test_outpaint_preparation_and_postdecode_failures_release_residents(manager,simulated_cuda,monkeypatch,phase):
    from core.models.moss_image import outpaint_reconciliation
    expected=manager.generate_txt2img(request('txt'))[0][0].tobytes()
    values=request('out')
    if phase=='prepare':values['outpaint_commit_strength']=-1.
    else:
        def fail(*args,**kwargs):
            if phase=='cancel_after_decode':
                manager.cancel_requested=True;kwargs['cancel']()
            raise RuntimeError('injected post-decode failure')
        monkeypatch.setattr(outpaint_reconciliation,'finish',fail)
    with pytest.raises(Exception):generate(manager,'out',values)
    assert not shared.resident_components(manager) and not manager._moss_hot_components
    manager.cancel_requested=False;monkeypatch.undo()
    assert manager.generate_txt2img(request('txt',keep_models_hot=False))[0][0].tobytes()==expected
