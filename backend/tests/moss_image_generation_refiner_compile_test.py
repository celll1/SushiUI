"""Request-scoped compilation of native local-refiner convolution math."""
from copy import deepcopy
import json
import pytest
import torch
from core.models.components.local_refiner import LocalBlock
from core.models.moss_image.generation_compile import GenerationCompile,describe
from moss_image_refiner_cache_test import equipped
from moss_image_compile_test import backend
from moss_image_generation_compile_test import snapshot,assert_restored,fake_compiler
from moss_image_generation_backend_test import manager
from moss_image_results_test import store


@pytest.mark.parametrize('kind',['native','gated','parent_hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_aot_refiner_blocks_ragged_calls_preserve_state_and_forwards(monkeypatch,kind,dtype):
    model=equipped(kind,dtype);weights=deepcopy(model.state_dict());forwards=snapshot(model)
    gen=torch.Generator().manual_seed(833);cases=[]
    for h,w,tokens in [(4,6,5),(4,8,7)]:
        cases.append((torch.randn(2,8,h,w,generator=gen,dtype=dtype),torch.tensor([230.,690.]),
            torch.randn(2,tokens,16,generator=gen,dtype=dtype),torch.arange(tokens)[None]<torch.tensor([[tokens-2],[tokens]])))
    with torch.no_grad():expected=[model(*args).sample for args in cases]
    graphs,calls=backend(monkeypatch);record=describe(True);warnings=[]
    compiler=GenerationCompile(model,record,lambda *event:warnings.append(event))
    try:
        with torch.no_grad():
            for args,wanted in zip(cases,expected):torch.testing.assert_close(model(*args).sample,wanted,rtol=1e-6,atol=1e-6)
    finally:compiler.close()
    names=[path for path,module in model.named_modules() if type(module) is LocalBlock]
    assert len(names)==len(model.latent_detail_refiner.blocks) and names
    assert graphs and len(calls)==len(record['blocks']) and not warnings
    assert record['scope']=='caption-joint-and-local-refiner-blocks' and record['restored'] and record['applied']
    for name in names:
        entry=record['blocks'][name]
        assert entry['status']=='executed' and entry['executed_calls']==2
        assert not entry['effective_options']['triton.cudagraphs'] and not entry['effective_options']['freezing']
    assert_restored(forwards)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in weights.items())


@pytest.mark.parametrize('failure',['setup','forward'])
@pytest.mark.parametrize('owned_forward',[False,True])
def test_refiner_only_compile_failure_keeps_other_blocks_and_restores_forward(monkeypatch,failure,owned_forward):
    model=equipped();target=model.latent_detail_refiner.blocks[1]
    if owned_forward:
        original=target.forward
        target.forward=lambda *args,**kwargs:original(*args,**kwargs)
    target_forward=target.forward;forwards=snapshot(model)
    states=torch.randn(1,8,4,6);time=torch.tensor([350.]);text=torch.randn(1,5,16)
    with torch.no_grad():wanted=model(states,time,text).sample
    def compile(fn,**options):
        chosen=fn==target_forward
        if chosen and failure=='setup':raise RuntimeError('refiner compile setup fixture')
        def execute(*args,**kwargs):
            if chosen and failure=='forward':raise RuntimeError('refiner compile execution fixture')
            return fn(*args,**kwargs)
        return execute
    monkeypatch.setattr(torch,'compile',compile);record=describe(True);warnings=[]
    compiler=GenerationCompile(model,record,lambda *event:warnings.append(event))
    try:
        with torch.no_grad():
            for _ in range(2):torch.testing.assert_close(model(states,time,text).sample,wanted,rtol=0,atol=0)
    finally:compiler.close();compiler.close()
    assert len(warnings)==1
    assert record['blocks']['latent_detail_refiner.blocks.1']['status']==failure+'-fallback'
    assert all(value['status']=='executed' for name,value in record['blocks'].items() if name!='latent_detail_refiner.blocks.1')
    assert record['applied'] and record['restored'];assert_restored(forwards)


def test_disabled_refiner_generation_and_passthrough_do_not_compile(manager,monkeypatch):
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from moss_image_local_refiner_grid_test import equip
    from moss_image_generation_backend_test import params
    from api.param_defaults import IMG2IMG_DEFAULTS
    from PIL import Image
    model=manager.moss_image_components['transformer']
    equip(model,read_vae_declaration(native_metadata(manager.moss_image_components['vae'])));model.eval()
    monkeypatch.setattr(torch,'compile',lambda *a,**k:pytest.fail('disabled/passthrough compiled'))
    values=params();manager.generate_txt2img(values)
    assert values['moss_image_actual']['torch_compile']==describe(False)
    values=params(IMG2IMG_DEFAULTS,use_torch_compile=True,denoising_strength=0.)
    manager.generate_img2img(values,Image.new('RGB',(48,32)))
    assert values['moss_image_actual']['torch_compile']==describe(True)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_public_refiner_compile_per_block_png_db_receipts(manager,store,monkeypatch,mode):
    from pathlib import Path
    from PIL import Image
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from moss_image_local_refiner_grid_test import equip
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    model=manager.moss_image_components['transformer']
    branch=equip(model,read_vae_declaration(native_metadata(manager.moss_image_components['vae'])))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    model.eval();forwards=snapshot(model);calls=fake_compiler(monkeypatch)
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(use_torch_compile=True))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:record=json.loads(image.text['sushi_parameters'])['moss_image_actual']['torch_compile']
        assert record['scope']=='caption-joint-and-local-refiner-blocks' and record['restored'] and record['applied']
        names=[key for key in record['blocks'] if key.startswith('latent_detail_refiner.blocks.')]
        assert len(names)==len(branch.blocks) and all(record['blocks'][key]['executed_calls']>0 for key in names)
    assert calls;assert_restored(forwards)

@pytest.mark.skipif(__import__('os').environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='opt-in installed CPU C++ toolchain')
def test_physical_cpu_inductor_refiner_convolutions_and_model_restore(monkeypatch):
    from moss_image_compile_adapters_inductor_test import setup,report
    metrics,counters=setup(monkeypatch);model=equipped();reference=deepcopy(model);forwards=snapshot(model)
    weights=deepcopy(model.state_dict());record=describe(True);warnings=[]
    compiler=GenerationCompile(model,record,lambda *event:warnings.append(event))
    try:
        with torch.no_grad():
            value=torch.randn(1,6,8,12);embedding=torch.randn(1,6);mask=torch.ones(1,1,8,12)
            wanted=reference.latent_detail_refiner.blocks[0](value,embedding,mask)
            actual=model.latent_detail_refiner.blocks[0](value,embedding,mask)
            torch.testing.assert_close(actual,wanted,atol=2e-6,rtol=2e-6)
            assert metrics.generated_kernel_count>0 and counters['stats']['unique_graphs']>0
            args=(torch.randn(1,8,4,6),torch.tensor([350.]),torch.randn(1,5,16))
            for _ in range(2):torch.testing.assert_close(model(*args).sample,reference(*args).sample,atol=2e-6,rtol=2e-6)
    finally:compiler.close()
    assert not warnings and record['applied'] and record['restored']
    names=[name for name in record['blocks'] if name.startswith('latent_detail_refiner.blocks.')]
    assert names and all(record['blocks'][name]['status']=='executed' and record['blocks'][name]['executed_calls']>=2 for name in names)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in weights.items())
    assert_restored(forwards);report(metrics,counters,'generation-local-refiner-blocks')
