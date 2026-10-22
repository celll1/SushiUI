"""Recorded image-prefix adapter budgets through real Iris generation."""
import json

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from iris_3b_reference_adapter_artifacts_test import owner as trainer_owner,step,refs
from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_encoder_override_test import owner
from iris_3b_control_job_api_test import client,png
from core.models.iris_3b.loader import save_model,load_components
from core.models.iris_3b.reference_adapters import generation_budget,METADATA_KEY
from core.models.iris_3b.generation_references import ensure_reference_encoder
from core.models.iris_3b.runtime import IrisCancelled
from core.models.iris_3b.encoder_override import select_encoder
from api.param_defaults import IRIS_REFERENCE_DEFAULTS
from database.models import GeneratedImage


def artifact(tmp_path,*,budget=8,bundle=False):
    model,cfg,encoder=fixture(tmp_path)
    encoder.max_reference_tokens=budget
    root=save_model(model,cfg,tmp_path/'base.safetensors',reference_encoder=encoder if bundle else None)
    trainer=trainer_owner(model,cfg,encoder)
    optim=torch.optim.AdamW(trainer.adapter.arch_param_groups(trainer.lora_layers))
    step(trainer,optim)
    encoder.decoder.eval();model.eval()
    path=tmp_path/'adapter.safetensors'
    trainer.adapter.save_checkpoint(trainer.lora_layers,1,1,path)
    return model,cfg,encoder,root,path


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('bundle',[False,True])
def test_recorded_budget_real_multipart_prefix_and_gallery(tmp_path,client,operation,bundle):
    connection,sessions,pipeline,_=client
    model,cfg,encoder,root,path=artifact(tmp_path,bundle=bundle)
    pipeline.iris_3b_components=load_components(root,dtype=torch.float32)
    original=pipeline.iris_3b_components['text_encoder'].decoder
    calls=[]
    from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
    real=IrisReferenceTextEncoder.encode
    def record(self,prompts,rows=None,**kwargs):
        result=real(self,prompts,rows,**kwargs)
        if rows is not None:calls.append((self.max_reference_tokens,result.embeddings.clone()))
        return result
    from unittest.mock import patch
    data=dict(prompt='red fox',negative_prompt='blue dog',width=32,height=32,steps=2,seed=14,
              cfg_scale=3.,attention_type='native',preview_enabled='false',mask_blur=0,
              loras=json.dumps([dict(path=str(path),strength=1.)]))
    files=[('ref_images',(str(index)+'.png',png(image),'image/png')) for index,image in enumerate(refs())]
    if operation!='txt2img':files.append(('image',('source.png',png(Image.new('RGB',(32,32),'green')),'image/png')))
    if operation=='inpaint':files.append(('mask',('mask.png',png(Image.new('L',(32,32),128)),'image/png')))
    if operation=='outpaint':data.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,
        place_width=32,place_height=32,denoising_strength=1.,outpaint_paste_feather_px=0)
    with patch.object(IrisReferenceTextEncoder,'encode',record):
        response=connection.request('POST',f'/api/v1/generate/{operation}',data=data,files=files)
    assert response.status_code==200,response.text
    assert calls and all(budget==8 for budget,_ in calls)
    torch.testing.assert_close(calls[0][1],encoder.encode(['red fox'],[refs()]).embeddings,rtol=2e-5,atol=2e-6)
    restored=pipeline.iris_3b_components['text_encoder']
    assert restored.decoder is original
    assert restored.reference_model.language_model is original
    with sessions() as db:assert db.query(GeneratedImage).count()==1
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('selection',[None,'fp8_e4m3fn','fp8_e5m2'])
def test_promoted_native_budget_views_reuse_vision_decoder_and_auto_reset(tmp_path,selection):
    model,cfg,encoder,root,path=artifact(tmp_path)
    instance=owner();instance.iris_3b_components=load_components(root,dtype=torch.float32)
    if selection:
        from core.models.iris_3b.generation_quantization import apply_runtime
        apply_runtime(instance.iris_3b_components['text_encoder'].decoder,selection,component='text_encoder',
                      cancelled=lambda:False,warn=lambda *a:None)
    original=instance.iris_3b_components['text_encoder'].decoder
    promoted=ensure_reference_encoder(instance)
    vision=promoted.vision
    snapshot={key:value.view(torch.uint8).clone() for key,value in original.state_dict().items()}
    rng=torch.get_rng_state().clone()
    narrow=ensure_reference_encoder(instance,max_reference_tokens=generation_budget([dict(path=str(path))],resolve_path=lambda p:p))
    assert narrow.max_reference_tokens==8 and promoted.max_reference_tokens==IRIS_REFERENCE_DEFAULTS['max_reference_tokens']
    assert narrow.vision is vision and narrow.decoder is original
    wide=ensure_reference_encoder(instance,max_reference_tokens=12)
    assert wide.max_reference_tokens==12 and narrow.max_reference_tokens==8
    automatic=ensure_reference_encoder(instance)
    assert automatic.max_reference_tokens==IRIS_REFERENCE_DEFAULTS['max_reference_tokens']
    assert automatic.vision is vision and automatic.decoder is original
    assert instance.iris_3b_components['reference_recipe']==automatic.conditioning_recipe()
    assert torch.equal(rng,torch.get_rng_state())
    for key,value in original.state_dict().items():assert torch.equal(value.view(torch.uint8),snapshot[key])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',['conflict','bundle','context','cancel'])
def test_budget_refusal_precedes_owner_mutation(tmp_path,failure):
    model,cfg,encoder,root,path=artifact(tmp_path,bundle=failure=='bundle')
    instance=owner();instance.iris_3b_components=load_components(root,dtype=torch.float32)
    before=instance.iris_3b_components['text_encoder']
    rng=torch.get_rng_state().clone()
    if failure=='conflict':
        with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
        record=json.loads(metadata[METADATA_KEY]);record['recipe']['max_reference_tokens']=12
        metadata[METADATA_KEY]=json.dumps(record)
        other=tmp_path/'other.safetensors';save_file(load_file(path),str(other),metadata=metadata)
        with pytest.raises(ValueError,match='one compatible'):
            generation_budget([dict(path=str(path)),dict(path=str(other))],resolve_path=lambda p:p)
    else:
        with pytest.raises(IrisCancelled if failure=='cancel' else ValueError):
            ensure_reference_encoder(instance,max_reference_tokens=9 if failure=='bundle' else 10000000,
                                     cancelled=(lambda:True) if failure=='cancel' else None)
    assert instance.iris_3b_components['text_encoder'] is before
    assert torch.equal(rng,torch.get_rng_state())


def test_disabled_legacy_and_missing_headers_do_not_select_budget(tmp_path):
    _,_,_,_,path=artifact(tmp_path)
    assert generation_budget([dict(path=str(path),apply_to_unet=False,apply_to_text_encoder=False)],resolve_path=lambda p:p) is None
    assert generation_budget([dict(path='missing')],resolve_path=lambda p:None) is None
    with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
    metadata.pop(METADATA_KEY)
    legacy=tmp_path/'legacy.safetensors';save_file(load_file(path),str(legacy),metadata=metadata)
    assert generation_budget([dict(path=str(legacy))],resolve_path=lambda p:p) is None


def test_native_budget_provenance_survives_compatible_te_override(tmp_path):
    _,cfg,_,root,_=artifact(tmp_path)
    instance=owner();instance.iris_3b_components=load_components(root,dtype=torch.float32)
    ensure_reference_encoder(instance,max_reference_tokens=8)
    select_encoder(instance,cfg.text_encoder.pretrained)
    narrow=instance.iris_3b_components['text_encoder']
    assert narrow._iris_native_reference_source and narrow.max_reference_tokens==8
    automatic=ensure_reference_encoder(instance)
    assert automatic.max_reference_tokens==IRIS_REFERENCE_DEFAULTS['max_reference_tokens']
    assert automatic.vision is narrow.vision and automatic.decoder is narrow.decoder
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('failure',['conflict','bundle','corrupt'])
def test_public_budget_refusal_has_no_gallery_or_owner_promotion(tmp_path,client,failure):
    connection,sessions,pipeline,_=client
    _,_,_,root,path=artifact(tmp_path,bundle=failure=='bundle')
    pipeline.iris_3b_components=load_components(root,dtype=torch.float32)
    before=pipeline.iris_3b_components['text_encoder']
    with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
    record=json.loads(metadata[METADATA_KEY]);record['recipe']['max_reference_tokens']=12
    metadata[METADATA_KEY]=json.dumps(record)
    other=tmp_path/'other.safetensors'
    if failure=='corrupt':other.write_bytes(b'invalid header')
    else:save_file(load_file(path),str(other),metadata=metadata)
    selected=[dict(path=str(other))]
    if failure=='conflict':selected.insert(0,dict(path=str(path)))
    response=connection.request('POST','/api/v1/generate/txt2img',data=dict(prompt='red fox',width=32,height=32,
        steps=2,seed=14,preview_enabled='false',loras=json.dumps(selected)),
        files=[('ref_images',('ref.png',png(refs()[0]),'image/png'))])
    assert response.status_code==(400 if failure=='corrupt' else 422),response.text
    assert response.json()['code']==('lora_load_failed' if failure=='corrupt' else 'iris_reference_invalid')
    assert pipeline.iris_3b_components['text_encoder'] is before
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    assert not torch.cuda.is_initialized()


def test_budget_negotiation_reads_metadata_without_tensor_materialization(tmp_path,monkeypatch):
    _,_,_,_,path=artifact(tmp_path)
    with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
    class Header:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def metadata(self):return metadata
        def get_tensor(self,*args):pytest.fail('budget negotiation materialized adapter tensors')
    monkeypatch.setattr('safetensors.safe_open',lambda *a,**k:Header())
    assert generation_budget([dict(path=str(path))],resolve_path=lambda p:p)==8

@pytest.mark.parametrize('with_prefix',[False,True])
def test_bundle_budget_matters_only_when_request_uses_prefix_images(tmp_path,client,with_prefix):
    connection,sessions,pipeline,_=client
    _,cfg,trained,root,path=artifact(tmp_path,bundle=False)
    parts=load_components(root,dtype=torch.float32)
    from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
    reference=IrisReferenceTextEncoder(cfg.text_encoder,max_reference_tokens=12)
    changed=save_model(parts['transformer'],parts['config'],tmp_path/'budget-12.safetensors',
                       reference_encoder=reference)
    pipeline.iris_3b_components=load_components(changed,dtype=torch.float32)
    original=pipeline.iris_3b_components['text_encoder']
    calls=[]
    from unittest.mock import patch
    real=type(original).encode
    def record(self,prompts,rows=None,**kwargs):
        result=real(self,prompts,rows,**kwargs)
        if prompts==['red fox']:calls.append((rows,result.embeddings.clone()))
        return result
    files=[('ref_images',('ref.png',png(refs()[0]),'image/png'))] if with_prefix else []
    with patch.object(type(original),'encode',record):
        response=connection.request('POST','/api/v1/generate/txt2img',data=dict(prompt='red fox',width=32,height=32,
            steps=2,seed=14,preview_enabled='false',loras=json.dumps([dict(path=str(path))])),files=files)
    assert response.status_code==(422 if with_prefix else 200),response.text
    assert pipeline.iris_3b_components['text_encoder'] is original and original.max_reference_tokens==12
    if with_prefix:assert not calls
    else:
        assert calls and calls[0][0] is None
        torch.testing.assert_close(calls[0][1],trained.encode(['red fox']).embeddings,rtol=2e-5,atol=2e-6)
    with sessions() as db:assert db.query(GeneratedImage).count()==(0 if with_prefix else 1)
    assert not torch.cuda.is_initialized()


def test_control_and_adapter_budgets_share_contract_and_skip_builtin_controls(tmp_path):
    _,_,_,_,path=artifact(tmp_path)
    with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
    declaration=json.loads(metadata[METADATA_KEY]);declaration['recipe']['max_reference_tokens']=12
    metadata[METADATA_KEY]=json.dumps(declaration)
    other=tmp_path/'other.safetensors';save_file(load_file(path),str(other),metadata=metadata)
    adapter=[dict(path=str(path))]
    controls=[dict(model_path=str(path))]
    assert generation_budget(adapter,resolve_path=lambda p:p,controls=controls,resolve_control_path=lambda p:p)==8
    with pytest.raises(ValueError,match='one compatible'):
        generation_budget(adapter,resolve_path=lambda p:p,controls=[dict(model_path=str(other))],resolve_control_path=lambda p:p)
    visited=[]
    assert generation_budget(None,resolve_path=lambda p:p,controls=[dict(model_path='missing',is_reference_guide=True),dict(model_path='missing',is_style_transfer=True)],resolve_control_path=lambda p:visited.append(p)) is None
    assert not visited
