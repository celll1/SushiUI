"""Request compile ownership, real CPU AOT graphs, API results and rollback."""
from copy import deepcopy
from pathlib import Path
import inspect
import json
import numpy as np
import pytest
import torch
from PIL import Image
from api import routes
from api.param_defaults import GENERATION_DEFAULTS as D,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from api.error_handlers import ValidationError
from core.models.moss_image import generation_compile as policy
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def fake_compiler(monkeypatch,failure=None):
    calls=[]
    def compile(fn,**kwargs):
        assert kwargs['options']['triton.cudagraphs'] is False
        assert kwargs['options']['freezing'] is False
        assert kwargs['dynamic'] is None
        if failure=='setup':raise RuntimeError('setup refused')
        def compiled(*a,**k):
            calls.append(1)
            if failure=='forward':raise RuntimeError('forward refused')
            return fn(*a,**k)
        return compiled
    monkeypatch.setattr(torch,'compile',compile)
    return calls


def snapshot(model):
    return [(m,'forward' in m.__dict__,m.__dict__.get('forward')) for m in model.modules()]


def assert_restored(before):
    for m,owned,fn in before:
        assert ('forward' in m.__dict__)==owned
        assert m.__dict__.get('forward') is fn


@pytest.mark.parametrize('bad',[None,0,1,'true',[],{}])
def test_invalid_flag_before_codec(manager,monkeypatch,bad):
    monkeypatch.setattr(manager.moss_image_components['vae'],'encode',lambda *a,**k:pytest.fail('codec touched'))
    with pytest.raises(ValidationError,match='use_torch_compile'):
        manager.generate_img2img(params(IMG2IMG_DEFAULTS,use_torch_compile=bad),Image.new('RGB',(48,32)))


def test_default_disabled_and_passthrough_never_compile(manager,monkeypatch):
    monkeypatch.setattr(torch,'compile',lambda *a,**k:pytest.fail('compile called'))
    values=params();manager.generate_txt2img(values)
    assert values['moss_image_actual']['torch_compile']==policy.describe(False)
    values=params(IMG2IMG_DEFAULTS,use_torch_compile=True,denoising_strength=0)
    manager.generate_img2img(values,Image.new('RGB',(48,32)))
    assert values['moss_image_actual']['torch_compile']==policy.describe(True)


@pytest.mark.parametrize('operation',['txt','img','mask','out'])
@pytest.mark.parametrize('failure',[None,'setup','forward'])
def test_generation_compile_matches_eager_restores_and_reports(manager,monkeypatch,operation,failure):
    from moss_image_generation_offload_test import generate,request
    base_request=request
    def request(*args,**kwargs):
        values=base_request(*args,**kwargs)
        values['moss_image_options']['slg_layers']=[1]
        return values
    model=manager.moss_image_components['transformer'];before=snapshot(model)
    weights={k:v.clone() for k,v in model.state_dict().items()}
    extra=dict(ancestral_seed=71)
    expected=generate(manager,operation,request(operation,extra,enabled=False,pinned=False))
    calls=fake_compiler(monkeypatch,failure)
    values=request(operation,dict(extra,use_torch_compile=True),enabled=False,pinned=False)
    actual=generate(manager,operation,values)
    assert [p.tobytes() for p in actual]==[p.tobytes() for p in expected]
    assert_restored(before)
    assert all(torch.equal(weights[k],v) for k,v in model.state_dict().items())
    receipt=values['moss_image_actual']['torch_compile'];assert receipt['restored']
    assert receipt['applied']==(failure is None)
    assert len(receipt['blocks'])==4
    assert all(e['status']==('executed' if failure is None else failure+'-fallback') for e in receipt['blocks'].values())
    assert bool(calls)==(failure!='setup')
    if failure=='forward':assert len(calls)==4
    monkeypatch.setattr(torch,'compile',lambda *a,**k:pytest.fail('disabled request compiled'))
    again=generate(manager,operation,request(operation,extra,enabled=False,pinned=False))
    assert [p.tobytes() for p in again]==[p.tobytes() for p in expected]


@pytest.mark.parametrize('failure',['cancel','callback'])
def test_callback_failure_releases_compiler_and_next_request(manager,monkeypatch,failure):
    fake_compiler(monkeypatch);before=snapshot(manager.moss_image_components['transformer'])
    def progress(*event):
        if failure=='cancel':manager.cancel_requested=True
        else:raise RuntimeError('callback failed')
    values=params(use_torch_compile=True,steps=3)
    with pytest.raises(RuntimeError):manager.generate_txt2img(values,progress_callback=progress)
    assert_restored(before);assert values['moss_image_actual']['torch_compile']['restored']
    assert values['moss_image_actual']['torch_compile']['applied']
    manager.cancel_requested=False
    manager.generate_txt2img(params(use_torch_compile=True))
    assert_restored(before)


def test_executed_then_forward_fallback_keeps_actual_application(monkeypatch):
    from core.models.moss_image.model import MOSSImageTransformer
    from moss_image_native_test import CONFIG,inputs
    model=MOSSImageTransformer(**CONFIG).eval();before=snapshot(model);warn=[]
    def compile(fn,**kwargs):
        calls=0
        def forward(*a,**k):
            nonlocal calls
            calls+=1
            if calls>1:raise RuntimeError('later shape failed')
            return fn(*a,**k)
        return forward
    monkeypatch.setattr(torch,'compile',compile)
    receipt=policy.describe(True);session=policy.GenerationCompile(model,receipt,lambda *args:warn.append(args))
    with torch.no_grad():
        expected=model(*inputs()).sample
        actual=model(*inputs()).sample
    session.close();session.close()
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert receipt['applied'] and receipt['restored']
    assert all(e['executed_calls']==1 and e['status']=='forward-fallback' for e in receipt['blocks'].values())
    assert len(warn)==4;assert_restored(before)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_aot_ragged_shapes_match_and_preserve_state(monkeypatch,dtype):
    from moss_image_compile_test import backend
    from core.models.moss_image.model import MOSSImageTransformer
    from moss_image_native_test import CONFIG
    graphs,calls=backend(monkeypatch)
    model=MOSSImageTransformer(**CONFIG).to(dtype).eval();reference=deepcopy(model)
    before=snapshot(model);keys=set(model.state_dict());rng=torch.get_rng_state().clone()
    receipt=policy.describe(True);session=policy.GenerationCompile(model,receipt,lambda *a:pytest.fail(str(a)))
    with torch.no_grad():
        for h,w,tokens in [(2,3,5),(3,4,3)]:
            gen=torch.Generator().manual_seed(91)
            states=torch.randn(2,8,h,w,generator=gen,dtype=dtype)
            text=torch.randn(2,tokens,16,generator=gen,dtype=dtype)
            mask=torch.ones(2,tokens,dtype=torch.bool);mask[0,-1]=False
            args=(states,torch.tensor([100.,700.]),text,mask)
            torch.testing.assert_close(model(*args).sample,reference(*args).sample,atol=1e-6,rtol=1e-6)
    session.close();assert graphs and len(calls)==4
    assert receipt['applied'] and all(e['executed_calls']>0 for e in receipt['blocks'].values())
    assert_restored(before);assert keys==set(model.state_dict())
    assert torch.equal(rng,torch.get_rng_state());assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid','packed'])
@pytest.mark.parametrize('operation',['txt','mask','out'])
def test_streamed_lora_control_windows_match_eager(tmp_path,monkeypatch,profile,operation,use_aot=False):
    from moss_image_generation_offload_test import cpu_transfers,install,adapters,generate,request,assert_restored as restored
    cpu_transfers(monkeypatch);torch.manual_seed(71);owner=install(tmp_path,profile)
    model=owner.moss_image_components['transformer'];extra=adapters(tmp_path,model);extra.update(ancestral_seed=71,steps=4)
    extra['loras'][0]['step_range']=[0,250]
    extra['controlnets'][0]['end_step']=250
    extra['controlnet_images'][0]['end_step']=250
    before=snapshot(model);weights={k:v.cpu().clone() for k,v in model.state_dict().items()}
    hooks=[(len(m._forward_pre_hooks),len(m._forward_hooks)) for m in model.layers]
    expected=generate(owner,operation,request(operation,extra,enabled=False,pinned=False))
    if use_aot:
        from moss_image_compile_test import backend
        graphs,calls=backend(monkeypatch)
    else:calls=fake_compiler(monkeypatch)
    values=request(operation,dict(extra,use_torch_compile=True),enabled=True,pinned=False)
    actual=generate(owner,operation,values)
    assert calls and values['moss_image_actual']['torch_compile']['applied']
    if use_aot:
        assert graphs
        assert all(e['status']=='executed' for e in values['moss_image_actual']['torch_compile']['blocks'].values())
    assert values['moss_image_actual']['block_swap']['transfers']['h2d_bytes']>0
    for a,b in zip(actual,expected):assert np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).max()<=1
    assert_restored(before);restored(owner,weights,hooks);assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_http_png_and_db_include_effective_compile(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings
    from database.models import GeneratedImage
    fake_compiler(monkeypatch)
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(use_torch_compile=True))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:
            actual=json.loads(image.text['sushi_parameters'])['moss_image_actual']['torch_compile']
        assert actual['enabled'] and actual['applied'] and actual['restored']
        assert row.to_dict()['parameters']['moss_image_actual']['torch_compile']==actual


def test_capability_forms_and_openapi_use_ssot():
    import yaml
    from api.arch_capabilities import arch_supports_feature
    assert arch_supports_feature('moss_image','use_torch_compile')
    for fn in [routes.generate_txt2img,routes.generate_img2img,routes.generate_inpaint,routes.generate_outpaint]:
        assert inspect.signature(fn).parameters['use_torch_compile'].default.default==D['use_torch_compile']
    doc=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    field=doc['components']['schemas']['GenerationParams']['properties']['use_torch_compile']
    assert field['default']==D['use_torch_compile'] and 'moss_image_actual.torch_compile' in field['description']


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_real_aot_streamed_adapters_and_control(tmp_path,monkeypatch,profile):
    test_streamed_lora_control_windows_match_eager(tmp_path,monkeypatch,profile,'mask',use_aot=True)


@pytest.mark.skipif(__import__('os').environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='opt-in installed CPU C++ toolchain')
def test_physical_cpu_inductor_forward_and_restore(monkeypatch):
    from moss_image_compile_adapters_inductor_test import setup,report
    from core.models.moss_image.model import MOSSImageTransformer
    from moss_image_native_test import CONFIG,inputs
    metrics,counters=setup(monkeypatch)
    torch.manual_seed(31);model=MOSSImageTransformer(**CONFIG).eval();reference=deepcopy(model)
    before=snapshot(model);receipt=policy.describe(True)
    session=policy.GenerationCompile(model,receipt,lambda *a:pytest.fail(str(a)))
    try:
        with torch.no_grad():
            for _ in range(2):
                torch.testing.assert_close(model(*inputs()).sample,reference(*inputs()).sample,atol=2e-6,rtol=2e-6)
    finally:session.close()
    assert_restored(before)
    assert receipt['applied'] and receipt['restored']
    assert all(e['status']=='executed' and e['executed_calls']==2 for e in receipt['blocks'].values())
    report(metrics,counters,'request-generation-blocks')
