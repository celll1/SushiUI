"""Actual ordered multipart Iris prefixes through generation, PNG and gallery."""
import json
from pathlib import Path
import pytest
import torch
from PIL import Image

from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_job_api_test import client,png
from iris_3b_generation_test import request
from iris_3b_encoder_override_test import owner
from core.models.iris_3b.loader import save_model,load_components
from core.models.iris_3b.text_artifacts import decoder_artifact
from core.models.iris_3b.generation_references import ensure_reference_encoder
from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
from core.models.iris_3b.runtime import IrisCancelled
from database.models import GeneratedImage


@pytest.mark.parametrize('kind',['native','bundle'])
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_ordered_real_prefix_http_png_gallery_and_text_only_negative(tmp_path,client,monkeypatch,kind,operation):
    connection,sessions,pipeline,_=client
    model,cfg,encoder=fixture(tmp_path)
    with torch.no_grad():encoder.decoder.embed_tokens.weight.add_(.1)
    path=save_model(model,cfg,tmp_path/'source.safetensors',
        reference_encoder=encoder if kind=='bundle' else None,
        text_decoder=decoder_artifact(encoder.decoder) if kind=='native' else None)
    pipeline.iris_3b_components=load_components(path,dtype=torch.float32)
    images=[Image.new('RGBA',(8,8),(220,30,10,90)),Image.new('RGB',(8,8),(10,40,210))]
    calls=[];real=IrisReferenceTextEncoder.encode
    def record(self,prompts,rows=None,**kwargs):
        result=real(self,prompts,rows,**kwargs)
        calls.append((list(prompts),rows,result.embeddings.clone()))
        return result
    monkeypatch.setattr(IrisReferenceTextEncoder,'encode',record)
    data=dict(prompt='red fox',negative_prompt='blue dog',cfg_scale=3.,width=32,height=32,steps=2,seed=14,
        attention_type='native',preview_enabled='false',mask_blur=0)
    files=[]
    if operation!='txt2img':files.append(('image',('input.png',png(Image.new('RGB',(32,32),'green')),'image/png')))
    if operation=='inpaint':files.append(('mask',('mask.png',png(Image.new('L',(32,32),128)),'image/png')))
    if operation=='outpaint':data.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,
        place_width=32,place_height=32,denoising_strength=1.,outpaint_paste_feather_px=0)
    files += [('ref_images',(f'reference-{i}.png',png(image),'image/png')) for i,image in enumerate(images)]
    response=connection.request('POST',f'/api/v1/generate/{operation}',data=data,files=files)
    assert response.status_code==200,response.text
    prefixes=[row for prompt,row,_ in calls if row is not None]
    assert prefixes and all(len(row[0])==2 for row in prefixes)
    assert any(prompt==['blue dog'] and row is None for prompt,row,_ in calls)
    # The conditioning owns converted copies; the API's image objects remain its own.
    for row in prefixes:
        for image in row[0]:
            with pytest.raises(ValueError):image.getpixel((0,0))
    loaded=pipeline.iris_3b_components['text_encoder']
    assert isinstance(loaded,IrisReferenceTextEncoder)
    assert torch.equal(loaded.decoder.embed_tokens.weight,encoder.decoder.embed_tokens.weight)
    assert next(loaded.vision.parameters()).device.type=='cpu'
    record=response.json()['image'];hashes=record['parameters']['ref_images']
    from utils.image_utils import calculate_image_hash
    assert hashes==[calculate_image_hash(image) for image in images]
    with sessions() as db:assert db.query(GeneratedImage).count()==1
    from config.settings import settings
    with Image.open(Path(settings.outputs_dir)/record['filename']) as saved:
        assert json.loads(saved.info['sushi_parameters'])['ref_images']==hashes
    with torch.no_grad():
        first=loaded.encode(['red fox'],[[image.convert('RGB') for image in images]]).embeddings
        reverse=loaded.encode(['red fox'],[[image.convert('RGB') for image in reversed(images)]]).embeddings
    assert not torch.equal(first,reverse)
    assert not torch.cuda.is_initialized()


def test_bundle_budget_refuses_before_gallery_publication(tmp_path,client):
    connection,sessions,pipeline,_=client
    model,cfg,encoder=fixture(tmp_path)
    path=save_model(model,cfg,tmp_path/'source.safetensors',reference_encoder=encoder)
    pipeline.iris_3b_components=load_components(path,dtype=torch.float32)
    response=connection.request('POST','/api/v1/generate/txt2img',data=dict(prompt='red fox',width=32,height=32,
        steps=2,seed=14,preview_enabled='false'),files=[('ref_images',(str(i)+'.png',png(Image.new('RGB',(8,8),'red')),'image/png')) for i in range(3)])
    assert response.status_code==422 and response.json()['code']=='iris_reference_invalid'
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    loaded=pipeline.iris_3b_components['text_encoder']
    assert next(loaded.vision.parameters()).device.type=='cpu'


@pytest.mark.parametrize('packed',[False,True])
def test_promotion_reuses_learned_or_runtime_packed_decoder_and_native_text(tmp_path,packed):
    model,cfg,encoder=fixture(tmp_path)
    with torch.no_grad():encoder.decoder.embed_tokens.weight.add_(.2)
    path=save_model(model,cfg,tmp_path/'source.safetensors',text_decoder=decoder_artifact(encoder.decoder))
    instance=owner();instance.iris_3b_components=load_components(path,dtype=torch.float32)
    source=instance.iris_3b_components['text_encoder']
    if packed:
        from core.models.iris_3b.generation_quantization import apply_runtime
        apply_runtime(source.decoder,'fp8_e4m3fn',component='text_encoder',cancelled=lambda:False,warn=lambda *a:None)
    before=source.encode(['red fox']);parameters=[id(p) for p in source.decoder.parameters()]
    loaded=ensure_reference_encoder(instance)
    assert loaded.decoder is source.decoder and loaded.reference_model.language_model is source.decoder
    assert [id(p) for p in loaded.decoder.parameters()]==parameters
    torch.testing.assert_close(loaded.encode(['red fox']).embeddings,before.embeddings,rtol=0,atol=0)
    assert loaded._iris_decoder_checkpoint_identity==source._iris_decoder_checkpoint_identity
    if packed:assert loaded.decoder._iris_runtime_quantization['selection']=='fp8_e4m3fn'
    assert ensure_reference_encoder(instance) is loaded
    image=Image.new('RGB',(8,8),'red')
    result=instance._generate_txt2img_iris_3b(request()|dict(ref_images=[image]))
    assert result[0].size==(8,12) and image.getpixel((0,0))==(255,0,0)


def test_cancelled_promotion_preserves_live_owner_and_decoder(tmp_path,monkeypatch):
    model,cfg,encoder=fixture(tmp_path)
    path=save_model(model,cfg,tmp_path/'source.safetensors')
    instance=owner();instance.iris_3b_components=load_components(path,dtype=torch.float32)
    before=dict(instance.iris_3b_components);text_cfg=before['config'].text_encoder
    from core.models.iris_3b import reference_source
    original=reference_source.load_vision;cancel=[False]
    def construct(*args,**kwargs):
        result=original(*args,**kwargs);cancel[0]=True;return result
    monkeypatch.setattr(reference_source,'load_vision',construct)
    with pytest.raises(IrisCancelled):ensure_reference_encoder(instance,cancelled=lambda:cancel[0])
    assert all(instance.iris_3b_components[key] is value for key,value in before.items())
    assert before['config'].text_encoder is text_cfg


def test_public_ref_upload_defaults_and_schema_are_shared():
    import inspect,yaml
    from api import routes
    from api.param_defaults import GENERATION_DEFAULTS
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    assert spec['components']['schemas']['GenerationParams']['properties']['ref_images']['default']==GENERATION_DEFAULTS['ref_images']==[]
    for operation in ['txt2img','img2img','inpaint','outpaint']:
        assert inspect.signature(getattr(routes,'generate_'+operation)).parameters['ref_images'].default.default==GENERATION_DEFAULTS['ref_images']
