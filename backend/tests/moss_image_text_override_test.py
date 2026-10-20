"""Actual Qwen replacement, generation and HTTP restoration without CUDA."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from api import generation_overrides as go
from api.error_handlers import ValidationError
from api.param_defaults import GENERATION_DEFAULTS,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from core.pipeline import DiffusionPipelineManager
from core.models.moss_image.conditioning import encode_prompts
from core.models.moss_image.text import load_text_encoder
from moss_image_loader_test import saved_components
from moss_image_generation_backend_test import params
from moss_image_results_test import store


@pytest.fixture
def environment(tmp_path):
    torch.manual_seed(113);components=saved_components(tmp_path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    original=components['text_encoder'];a=deepcopy(original);b=deepcopy(original)
    with torch.no_grad():
        a.language_model.embed_tokens.weight[:,0].add_(.5)
        b.language_model.embed_tokens.weight[:,0].sub_(.7)
    directory=tmp_path/'candidate';a.save_pretrained(directory)
    file=directory/'selected-b.safetensors';save_file(b.state_dict(),str(file))
    index=directory/'selected-b.safetensors.index.json'
    index.write_text(json.dumps(dict(weight_map={k:file.name for k in b.state_dict()})))
    return manager,original,a,b,directory,file,index


@pytest.mark.parametrize('kind',['directory','file','index'])
def test_exact_selection_idempotence_restore_and_conditioning(environment,kind):
    from api.arch_capabilities import arch_supports_feature
    manager,original,a,b,directory,file,index=environment
    assert arch_supports_feature('moss_image','te_override')
    path=dict(directory=directory,file=file,index=index)[kind];chosen=a if kind=='directory' else b
    tokenizer=manager.moss_image_components['tokenizer']
    before=encode_prompts(original,tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    plan=go.plan_overrides(manager,None,str(path));rng=torch.get_rng_state().clone()
    go.apply_overrides(manager,plan);actual=manager.moss_image_components['text_encoder']
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(v,actual.state_dict()[k]) for k,v in chosen.state_dict().items())
    assert all(p.device.type=='cpu' and not p.requires_grad for p in actual.parameters())
    output=encode_prompts(actual,tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    expected=encode_prompts(chosen,tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    torch.testing.assert_close(output,expected,atol=1e-5,rtol=1e-5)
    assert not torch.equal(output,before)
    go.apply_overrides(manager,plan);assert manager.moss_image_components['text_encoder'] is actual
    go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    assert manager.moss_image_components['text_encoder'] is original
    assert manager.moss_image_components['tokenizer'] is tokenizer


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('kind',['directory','file','index'])
def test_actual_generation_matches_direct_encoder(environment,operation,kind):
    manager,original,a,b,directory,file,index=environment;path=dict(directory=directory,file=file,index=index)[kind]
    oracle=DiffusionPipelineManager();oracle.device='cpu';parts=deepcopy(manager.moss_image_components)
    parts['text_encoder']=load_text_encoder(directory,dtype=torch.float32,weight_path=directory/'model.safetensors' if kind=='directory' else path).requires_grad_(False)
    oracle._install_moss_image(parts,model_id='oracle',source_type='diffusers',source=str(directory))
    image=Image.new('RGB',(48,32),(20,90,160));mask=Image.new('L',image.size,255)
    defaults=dict(txt2img=GENERATION_DEFAULTS,img2img=IMG2IMG_DEFAULTS,inpaint=INPAINT_DEFAULTS,outpaint=OUTPAINT_DEFAULTS)[operation]
    def values(selected=None):
        extra=dict(text_encoder_path=None if selected is None else str(selected))
        if operation=='outpaint':extra.update(canvas_width=64,canvas_height=32,place_x=8,place_y=0,place_width=48,place_height=32,outpaint_paste_feather_px=0)
        return params(defaults,**extra)
    def render(owner,v):
        if operation=='txt2img':return owner.generate_txt2img(v)[0][0]
        if operation=='img2img':return owner.generate_img2img(v,image)[0][0]
        if operation=='inpaint':return owner.generate_inpaint(v,image,mask)[0][0]
        return owner.generate_outpaint(v,image)[0][0]
    baseline=render(manager,values());expected=render(oracle,values())
    go.apply_overrides(manager,go.plan_overrides(manager,None,str(path)));request=values(path);actual=render(manager,request)
    delta=np.abs(np.asarray(actual).astype(np.int16)-np.asarray(expected).astype(np.int16))
    assert delta.max()<=1 and actual.tobytes()!=baseline.tobytes()
    receipt=request['moss_image_actual']['text_encoder_override']
    assert receipt['applied'] and Path(receipt['active_path'])==path.resolve() and not receipt['tokenizer_replaced']
    go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    assert render(manager,values()).tobytes()==baseline.tobytes()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',['hidden','vocab','vision','special','class','tokenizer','added_tokens','chat_template'])
def test_incompatible_request_refuses_before_loading(environment,kind,monkeypatch):
    from core.models.moss_image import text
    manager,original,a,b,directory,file,index=environment
    p=directory/'config.json';config=json.loads(p.read_text())
    if kind=='hidden':config['text_config']['hidden_size']=128
    elif kind=='vocab':config['text_config']['vocab_size']+=1
    elif kind=='vision':config['vision_config']['patch_size']+=1
    elif kind=='special':config['image_token_id']+=1
    elif kind=='class':config['model_type']='qwen3_vl'
    elif kind=='added_tokens':(directory/'added_tokens.json').write_text('{"custom": 64}')
    elif kind=='chat_template':(directory/'chat_template.jinja').write_text('different prompt')
    else:(directory/'tokenizer.json').write_text('{}')
    p.write_text(json.dumps(config))
    monkeypatch.setattr(text,'load_text_encoder',lambda *a,**k:pytest.fail('Loaded an incompatible candidate'))
    with pytest.raises(ValidationError):go.plan_overrides(manager,None,str(file))
    assert manager.moss_image_components['text_encoder'] is original


@pytest.mark.parametrize('kind',['missing','state','nonfinite'])
def test_failed_replacement_restores_original_and_warns(environment,kind):
    manager,original,a,b,directory,file,index=environment
    go.apply_overrides(manager,go.plan_overrides(manager,None,str(directory)))
    bad=directory/'bad.safetensors'
    if kind=='state':save_file({'wrong.weight':torch.ones(2)},str(bad))
    elif kind=='nonfinite':
        state=b.state_dict();state['language_model.embed_tokens.weight'].fill_(float('nan'));save_file(state,str(bad))
    warnings=[]
    with go._capture_warnings(warnings):go.apply_overrides(manager,dict(vae=None,te=str(bad)))
    assert any(w['code']=='te_override_error' for w in warnings)
    assert manager.moss_image_components['text_encoder'] is original and manager._override_te_path is None
    request=params(text_encoder_path=str(bad));manager.generate_txt2img(request)
    assert request['moss_image_actual']['text_encoder_override']['applied'] is False


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_http_png_db_keep_effective_selection(environment,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    manager,original,a,b,directory,file,index=environment
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override={'text_encoder_path':str(file)})
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            receipt=json.loads(picture.text['sushi_parameters'])['moss_image_actual']['text_encoder_override']
        record=json.loads(row.parameters) if isinstance(row.parameters,str) else row.parameters
        actual=record['moss_image_actual']['text_encoder_override']
        assert receipt['applied'] and receipt['active_path']==file.name and not receipt['tokenizer_replaced']
        assert actual['applied'] and Path(actual['active_path'])==file.resolve()
        assert not any(w.get('code')=='unsupported_feature' for w in record.get('warnings',[]))


def test_successive_replacements_restore_first_original(environment):
    manager,original,a,b,directory,file,index=environment
    for path in (directory,file,index):go.apply_overrides(manager,go.plan_overrides(manager,None,str(path)))
    assert manager._original_te[0]['text_encoder'] is original
    go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    assert manager.moss_image_components['text_encoder'] is original


def test_packed_qwen_override_uses_existing_convrot_loader(environment,tmp_path):
    from core.models.moss_image.conversion import convert_shard
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    manager,original,a,b,directory,file,index=environment
    target=directory/'packed.safetensors'
    convert_shard(file,target,b.config.to_dict(),expected_keys=b.state_dict(),provenance={'test':True},component='text_encoder')
    reference=load_text_encoder(directory,dtype=torch.float32,weight_path=target)
    go.apply_overrides(manager,go.plan_overrides(manager,None,str(target)))
    active=manager.moss_image_components['text_encoder'];assert any(isinstance(layer,ConvRotInt8Linear) for layer in active.modules())
    tokenizer=manager.moss_image_components['tokenizer']
    expected=encode_prompts(reference,tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    actual=encode_prompts(active,tokenizer,['a cat'],device='cpu',max_sequence_length=32)[0]
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    manager.generate_txt2img(params(text_encoder_path=str(target)))


def test_supplied_matching_tokenizer_is_retained(environment):
    import shutil
    manager,original,a,b,directory,file,index=environment
    source=Path(manager.moss_image_components['component_paths']['tokenizer'])
    for item in source.iterdir():
        if item.is_file():shutil.copy2(item,directory/item.name)
    tokenizer=manager.moss_image_components['tokenizer']
    go.apply_overrides(manager,go.plan_overrides(manager,None,str(file)))
    assert manager.moss_image_components['tokenizer'] is tokenizer
    assert manager._override_te_path==str(file.resolve())


def test_cancelled_override_generation_cleans_up_and_next_request_restores(environment):
    manager,original,a,b,directory,file,index=environment
    baseline=manager.generate_txt2img(params())[0][0].tobytes()
    go.apply_overrides(manager,go.plan_overrides(manager,None,str(file)))
    def cancel(*event):manager.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_txt2img(params(),progress_callback=cancel)
    assert all(p.device.type=='cpu' for key in ('transformer','text_encoder','vae') for p in manager.moss_image_components[key].parameters())
    manager.cancel_requested=False;go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    assert manager.moss_image_components['text_encoder'] is original
    assert manager.generate_txt2img(params())[0][0].tobytes()==baseline


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_native_references_use_selected_qwen_and_existing_processor(tmp_path,monkeypatch,operation):
    from moss_image_reference_generation_test import equipped,manager_for
    from moss_image_vision_conditioning_test import images
    from core.models.moss_image.reference_processor import load
    import core.models.moss_image.conditioning_timeline as timeline
    parts,_,_,_=equipped(tmp_path);manager=manager_for(parts,tmp_path)
    original=parts['text_encoder'];tokenizer=parts['tokenizer'];candidate=deepcopy(original)
    with torch.no_grad():candidate.language_model.embed_tokens.weight[:,0].add_(.5)
    folder=tmp_path/'override';candidate.save_pretrained(folder)
    go.apply_overrides(manager,go.plan_overrides(manager,None,str(folder)))
    selected=parts['text_encoder'];calls=[];encode=timeline.encode_prompts
    def observe(owner,*args,**kwargs):
        value=encode(owner,*args,**kwargs)
        if kwargs.get('reference_images'):calls.append((owner,value[0].detach().clone()))
        return value
    monkeypatch.setattr(timeline,'encode_prompts',observe)
    refs=images();values=params(ref_images=refs,moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    image=Image.new('RGB',(48,32),(50,80,100))
    if operation=='txt2img':result=manager.generate_txt2img(values)
    elif operation=='img2img':values={**IMG2IMG_DEFAULTS,**values};result=manager.generate_img2img(values,image)
    elif operation=='inpaint':values={**INPAINT_DEFAULTS,**values};result=manager.generate_inpaint(values,image,Image.new('L',image.size,255))
    else:values={**OUTPAINT_DEFAULTS,**values,'expand_left':16};result=manager.generate_outpaint(values,image)
    assert result[0] and calls and all(owner is selected for owner,_ in calls)
    processor,_=load(parts)
    expected=encode_prompts(selected,tokenizer,[values['prompt']],device='cpu',max_sequence_length=64,reference_images=[refs],processor=processor)[0]
    torch.testing.assert_close(calls[0][1],expected,atol=0,rtol=0)
    assert values['moss_image_actual']['text_encoder_override']['applied']
    assert selected.rope_deltas is None and parts['tokenizer'] is tokenizer
    go.apply_overrides(manager,go.plan_overrides(manager,None,None));assert parts['text_encoder'] is original


def test_http_hidden_mismatch_is_400_and_keeps_original(environment,store,monkeypatch):
    import asyncio,httpx
    from fastapi import FastAPI
    from api import routes
    from api.error_handlers import register_error_handlers
    from database.models import GeneratedImage
    manager,original,a,b,directory,file,index=environment
    config=json.loads((directory/'config.json').read_text());config['text_config']['hidden_size']=128
    (directory/'config.json').write_text(json.dumps(config))
    monkeypatch.setattr(routes,'pipeline_manager',manager)
    app=FastAPI();register_error_handlers(app);app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_gallery_db]=lambda:store
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/generate/txt2img',data=dict(prompt='a cat',width=48,height=32,steps=2,text_encoder_path=str(file)))
    result=asyncio.run(request());assert result.status_code==400,result.text
    assert store.query(GeneratedImage).count()==0 and manager.moss_image_components['text_encoder'] is original


@pytest.mark.parametrize('kind',['directory','file','index'])
def test_candidate_classification_reports_actual_qwen_config(environment,kind):
    manager,original,a,b,directory,file,index=environment
    path=dict(directory=directory,file=file,index=index)[kind]
    descriptor=go.classify_te_candidate(str(path))
    assert descriptor['arch']=='moss_image' and descriptor['te_type']=='qwen3_5'
    assert descriptor['out_dim']==original.config.text_config.hidden_size
    assert descriptor['path']==str(path)


def test_candidate_scan_reaches_shared_directory_and_indexes(environment,tmp_path,monkeypatch,store):
    from api import routes
    manager,original,a,b,directory,file,index=environment
    monkeypatch.setattr(routes,'_override_scan_dirs',lambda db:[str(tmp_path)])
    import asyncio,httpx
    from fastapi import FastAPI
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_gallery_db]=lambda:store
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            result=await client.get('/api/v1/models/text_encoders')
            assert result.status_code==200,result.text
            return result.json()['text_encoders']
    results=asyncio.run(request())
    observed={Path(item['path']).resolve():item for item in results}
    for path in (directory,file,index,Path(manager.moss_image_components['component_paths']['text_encoder'])):
        assert path.resolve() in observed
        assert observed[path.resolve()]['arch']=='moss_image'


def test_shard_parts_are_not_advertised_as_complete_encoders(environment):
    manager,original,a,b,directory,file,index=environment
    state=b.state_dict();keys=list(state);split=len(keys)//2
    left=directory/'part-a.safetensors';right=directory/'part-b.safetensors'
    save_file({k:state[k] for k in keys[:split]},str(left));save_file({k:state[k] for k in keys[split:]},str(right))
    sharded=directory/'two.safetensors.index.json';sharded.write_text(json.dumps(dict(weight_map={k:left.name if i<split else right.name for i,k in enumerate(keys)})))
    assert go.classify_te_candidate(str(left)) is None and go.classify_te_candidate(str(right)) is None
    assert go.classify_te_candidate(str(sharded))['te_type']=='qwen3_5'
    go.apply_overrides(manager,go.plan_overrides(manager,None,str(sharded)))
    actual=manager.moss_image_components['text_encoder']
    assert all(torch.equal(v,actual.state_dict()[k]) for k,v in state.items())
