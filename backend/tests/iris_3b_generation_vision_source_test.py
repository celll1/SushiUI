"""Request-scoped alternate Vision sources through native generation and adapters."""
import json
import shutil
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file,save_file
from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_job_api_test import client,png
from iris_3b_generation_test import request
from iris_3b_encoder_override_test import owner
from iris_3b_full_vision_training_test import reference_package
from core.models.iris_3b.loader import save_model,load_components,inspect_package
from core.models.iris_3b.text_artifacts import decoder_artifact
from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
from core.models.iris_3b.generation_references import request_vision_source
from core.models.iris_3b.runtime import IrisCancelled


def copy_source(directory,path):
    shutil.copytree(directory,path)
    weights=load_file(str(path/'model.safetensors'))
    for key,value in weights.items():
        value.add_(.005 if key.startswith('model.visual.') else .4)
    save_file(weights,str(path/'model.safetensors'))
    return weights


def setup(tmp_path,kind='native'):
    model,cfg,encoder=fixture(tmp_path)
    with torch.no_grad():
        encoder.decoder.embed_tokens.weight.add_(.1)
        if kind=='bundle':
            for parameter in encoder.vision.parameters():parameter.add_(.002)
    source=tmp_path/'selected_qwen'
    weights=copy_source(cfg.text_encoder.pretrained,source)
    base=save_model(model,cfg,tmp_path/'source.safetensors',
        reference_encoder=encoder if kind=='bundle' else None,
        text_decoder=decoder_artifact(encoder.decoder) if kind=='native' else None)
    return base,source,weights


@pytest.mark.parametrize('kind',['native','bundle'])
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_public_source_four_operations_retains_decoder_and_restores_owner(tmp_path,client,monkeypatch,kind,operation):
    connection,sessions,pipeline,_=client
    base,source,weights=setup(tmp_path,kind)
    pipeline.iris_3b_components=load_components(base,dtype=torch.float32)
    before=pipeline.iris_3b_components['text_encoder']
    decoder=deepcopy(before.decoder.state_dict())
    recipe=pipeline.iris_3b_components.get('reference_recipe')
    cfg=pipeline.iris_3b_components['config'].text_encoder
    pipeline.load_vision_encoder=lambda *a,**k:pytest.fail('Iris source reached SigLIP2 loader')
    actual=IrisReferenceTextEncoder.encode;calls=[]
    def observe(self,prompts,rows=None,**kwargs):
        if rows:
            for key,value in self.vision.state_dict().items():assert torch.equal(value,weights['model.visual.'+key])
            assert self.decoder is before.decoder and self.tokenizer is before.tokenizer
            calls.append(True)
        return actual(self,prompts,rows,**kwargs)
    monkeypatch.setattr(IrisReferenceTextEncoder,'encode',observe)
    data=dict(prompt='red fox',negative_prompt='blue dog',cfg_scale=3.,width=32,height=32,steps=2,
        seed=14,attention_type='native',preview_enabled='false',mask_blur=0,vision_encoder_path=str(source))
    files=[('ref_images',('reference.png',png(Image.new('RGB',(8,8),'red')),'image/png'))]
    if operation!='txt2img':files.append(('image',('input.png',png(Image.new('RGB',(32,32),'green')),'image/png')))
    if operation=='inpaint':files.append(('mask',('mask.png',png(Image.new('L',(32,32),128)),'image/png')))
    if operation=='outpaint':data.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,
        place_width=32,place_height=32,denoising_strength=1.,outpaint_paste_feather_px=0)
    response=connection.request('POST',f'/api/v1/generate/{operation}',data=data,files=files)
    assert response.status_code==200,response.text
    assert calls and response.json()['image']['parameters']['vision_encoder_path']==str(source)
    components=pipeline.iris_3b_components
    assert components['text_encoder'] is before and components['config'].text_encoder is cfg
    assert components.get('reference_recipe')==recipe
    for key,value in decoder.items():assert torch.equal(value,before.decoder.state_dict()[key])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('outcome',['success','sampling_failure','preparation_failure','cancel'])
def test_scoped_owner_restores_on_every_exit(tmp_path,monkeypatch,outcome):
    base,source,_=setup(tmp_path)
    instance=owner();instance.iris_3b_components=load_components(base,dtype=torch.float32)
    original=instance.iris_3b_components.copy();cfg=original['config'].text_encoder
    if outcome=='preparation_failure':(source/'config.json').write_text('{}',encoding='utf-8')
    if outcome=='cancel':
        from core.models.iris_3b import reference_loading
        select=reference_loading.select_training_vision
        def cancel_after_selection(*a,**k):
            selected=select(*a,**k);instance.cancel_requested=True;return selected
        monkeypatch.setattr(reference_loading,'select_training_vision',cancel_after_selection)
    from api.error_handlers import APIError
    expected=APIError if outcome=='preparation_failure' else IrisCancelled if outcome=='cancel' else RuntimeError
    def operation():
        with request_vision_source(instance,str(source),max_reference_tokens=8,cancelled=lambda:instance.cancel_requested):
            assert instance.iris_3b_components['text_encoder'].decoder is original['text_encoder'].decoder
            if outcome=='sampling_failure':raise RuntimeError('sampling failed')
    if outcome=='success':operation()
    else:
        with pytest.raises(expected):operation()
    assert instance.iris_3b_components['text_encoder'] is original['text_encoder']
    assert instance.iris_3b_components['tokenizer'] is original['tokenizer']
    assert instance.iris_3b_components['config'].text_encoder is cfg
    assert 'reference_recipe' not in instance.iris_3b_components
    assert not torch.cuda.is_initialized()


def test_public_trained_reference_lora_uses_selected_vision_and_plain_base(reference_package,tmp_path,client,monkeypatch):
    from iris_3b_reference_lora_training_test import construct,train
    root,data=reference_package
    cfg=inspect_package(root)[0]
    source=tmp_path/'adapter_qwen';copy_source(cfg.text_encoder.pretrained,source)
    trainer=construct(root,tmp_path/'run',vision_encoder_path=str(source),cfg_uncond_drop_rate=0.)
    try:train(trainer,data,2)
    finally:trainer.cleanup()
    checkpoint=tmp_path/'run/run_step_000002.safetensors'
    connection,_,pipeline,_=client
    pipeline.iris_3b_components=load_components(root,dtype=torch.float32)
    before=pipeline.iris_3b_components['text_encoder']
    tensors=load_file(str(checkpoint))
    assert any(torch.count_nonzero(value) for key,value in tensors.items() if key.startswith('lora_unet_') and 'lora_up' in key)
    from core.adapters import is_adapter_covered
    model=pipeline.iris_3b_components['transformer'];forward=model.forward;active=[]
    def observe(*a,**kw):
        active.append(any(is_adapter_covered(module) for module in model.modules()))
        return forward(*a,**kw)
    monkeypatch.setattr(model,'forward',observe)
    payload=dict(prompt='red fox',negative_prompt='blue dog',cfg_scale=3.,width=32,height=32,steps=2,
        seed=14,attention_type='native',preview_enabled='false',vision_encoder_path=str(source),
        loras=json.dumps([dict(path=str(checkpoint),strength=1.)]))
    response=connection.request('POST','/api/v1/generate/txt2img',data=payload,
        files=[('ref_images',('reference.png',png(Image.new('RGB',(8,8),'red')),'image/png'))])
    assert response.status_code==200,response.text
    assert active and all(active)
    assert pipeline.iris_3b_components['text_encoder'] is before
    payload['vision_encoder_path']=cfg.text_encoder.pretrained
    wrong=connection.request('POST','/api/v1/generate/txt2img',data=payload,
        files=[('ref_images',('reference.png',png(Image.new('RGB',(8,8),'red')),'image/png'))])
    assert wrong.status_code in (400,422),wrong.text
    assert 'frozen Vision identity disagrees' in wrong.text
    assert pipeline.iris_3b_components['text_encoder'] is before
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',['native','bundle'])
def test_clear_source_uses_original_vision_on_next_request(tmp_path,client,monkeypatch,kind):
    connection,_,pipeline,_=client
    base,source,weights=setup(tmp_path,kind)
    pipeline.iris_3b_components=load_components(base,dtype=torch.float32)
    original=({'model.visual.'+key:value.clone() for key,value in pipeline.iris_3b_components['text_encoder'].vision.state_dict().items()}
        if kind=='bundle' else load_file(str(Path(inspect_package(base)[0].text_encoder.pretrained)/'model.safetensors')))
    active={'selected':True};actual=IrisReferenceTextEncoder.encode;calls=[]
    def observe(self,prompts,rows=None,**kwargs):
        if rows:
            expected=weights if active['selected'] else original
            for key,value in self.vision.state_dict().items():assert torch.equal(value,expected['model.visual.'+key])
            calls.append(active['selected'])
        return actual(self,prompts,rows,**kwargs)
    monkeypatch.setattr(IrisReferenceTextEncoder,'encode',observe)
    data=dict(prompt='red fox',negative_prompt='blue dog',cfg_scale=3.,width=32,height=32,steps=2,
        seed=14,attention_type='native',preview_enabled='false',vision_encoder_path=str(source))
    files=[('ref_images',('reference.png',png(Image.new('RGB',(8,8),'red')),'image/png'))]
    first=connection.request('POST','/api/v1/generate/txt2img',data=data,files=files)
    assert first.status_code==200,first.text
    active['selected']=False;data.pop('vision_encoder_path')
    second=connection.request('POST','/api/v1/generate/txt2img',data=data,files=files)
    assert second.status_code==200,second.text
    assert True in calls and False in calls


@pytest.mark.parametrize('outcome',['failure','cancel'])
def test_actual_sampling_exit_restores_selected_encoder(tmp_path,monkeypatch,outcome):
    base,source,_=setup(tmp_path)
    instance=owner();instance.iris_3b_components=load_components(base,dtype=torch.float32)
    before=instance.iris_3b_components['text_encoder'];cfg=before.cfg
    def fail(*a,**kw):
        if outcome=='cancel':
            instance.cancel_requested=True
            raise IrisCancelled('stopped at sampler')
        raise RuntimeError('sampler failed')
    monkeypatch.setattr('core.pipeline_backends.iris_3b.sample',fail)
    with pytest.raises(IrisCancelled if outcome=='cancel' else RuntimeError):
        instance._generate_txt2img_iris_3b(request()|dict(width=32,height=32,steps=2,
            vision_encoder_path=str(source),ref_images=[Image.new('RGB',(8,8),'red')]))
    assert instance.iris_3b_components['text_encoder'] is before
    assert instance.iris_3b_components['config'].text_encoder is cfg
    assert 'reference_recipe' not in instance.iris_3b_components
    assert next(before.decoder.parameters()).device.type=='cpu'


def test_all_form_defaults_and_descriptions_match_spec():
    import inspect,yaml
    from api import routes
    from api.param_defaults import GENERATION_DEFAULTS,OUTPAINT_DEFAULTS
    schema=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['GenerationParams']['properties']['vision_encoder_path']
    for operation in ['txt2img','img2img','inpaint','outpaint']:
        field=inspect.signature(getattr(routes,'generate_'+operation)).parameters['vision_encoder_path'].default
        assert field.description==schema['description']
        assert field.default==schema['default']==(OUTPAINT_DEFAULTS if operation=='outpaint' else GENERATION_DEFAULTS)['vision_encoder_path']
