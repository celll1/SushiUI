"""Public ordered sample upload/API/YAML ownership and real Full previews."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from PIL import Image
from api.training_media import _params_from_xmp as sample_metadata
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import yaml

from iris_3b_full_vision_training_test import reference_package, cpu_threads
from api.training_sample_images import resolve_training_sample_images, validate_sample_prompts


@pytest.mark.parametrize('bad', ['one.png', [1], [True], [None], [''], [' '], {}, 1])
def test_ordered_paths_require_actual_nonempty_string_array(bad):
    from api.routes import TrainingLiveSampleConfigUpdate
    with pytest.raises(ValueError, match='reference_image_paths'):
        TrainingLiveSampleConfigUpdate(expected_revision=0, sample_every=1,
            prompts=[dict(positive='fox', reference_image_paths=bad)], width=32, height=32,
            sample_steps=2, guidance_scale=3., seed=17)


@pytest.mark.parametrize('key,value', [('positive', []), ('negative', 1), ('reference_image_path', []), ('extra', {})])
def test_other_prompt_fields_remain_string_typed(key,value):
    with pytest.raises(ValueError, match='fields require strings'):
        validate_sample_prompts([dict(positive='fox', **{key:value})] if key != 'positive' else [{key:value}])


def test_ordered_uploads_deduplicate_keep_order_and_refuse_missing(tmp_path):
    temp = tmp_path/'temp';temp.mkdir()
    for name, color in [('a.png','red'),('b.png','blue')]:Image.new('RGB',(8,8),color).save(temp/name)
    original = [dict(positive='fox', reference_image_path='temp_img://a.png',
        reference_image_paths=['temp_img://b.png','temp_img://a.png','temp_img://b.png','external.png'])]
    result = resolve_training_sample_images(original,temp,tmp_path/'run')[0]
    paths = result['reference_image_paths']
    assert paths[0] == paths[2] and paths[1] == result['reference_image_path']
    assert paths[3] == 'external.png'
    assert original[0]['reference_image_paths'][0] == 'temp_img://b.png'
    assert len(list((tmp_path/'run/sample_inputs').iterdir())) == 2
    for source in temp.iterdir():source.unlink()
    assert all(Path(path).is_file() for path in paths[:3])
    with pytest.raises(ValueError, match='Invalid ordered sample reference'):
        resolve_training_sample_images([dict(reference_image_paths=['temp_img://missing.png'])],temp,tmp_path/'run')
    assert not list((tmp_path/'run/sample_inputs').glob('.upload-*'))


def test_nullable_or_empty_prefix_inputs_preserve_native_prompt_shapes():
    from api.routes import TrainingLiveSampleConfigUpdate
    for paths in [None, []]:
        request = TrainingLiveSampleConfigUpdate(expected_revision=0, sample_every=1,
            prompts=[dict(positive='fox', reference_image_paths=paths)], width=32,height=32,
            sample_steps=2,guidance_scale=3.,seed=17)
        assert request.prompts[0]['reference_image_paths'] == paths


def test_openapi_declares_ordered_prefix_separate_from_diagnostic():
    schema = yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']
    for name in ['TrainingSamplePrompt','TrainingLiveSamplePrompt']:
        prop = schema[name]['properties']['reference_image_paths']
        assert prop['type'] == 'array' and prop['nullable']
        assert prop['items'] == dict(type='string',minLength=1)
        assert schema[name]['properties']['reference_image_path']['type'] == 'string'
    assert schema['TrainingRunCreateRequest']['properties']['sample_prompts']['items']['$ref'].endswith('/TrainingSamplePrompt')


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_real_create_edit_live_upload_ownership_and_internal_preview(reference_package,tmp_path,monkeypatch,method):
    from api import routes
    from database import get_training_db,get_datasets_db
    from database.models import TrainingBase,DatasetBase,Dataset,TrainingRun
    from core.training import training_utils,training_sample_rpc
    from core.training.full_parameter_trainer import FullParameterTrainer
    root,data = reference_package
    temp=tmp_path/'uploads';temp.mkdir()
    for name,color in [('a.png','red'),('b.png','blue')]:Image.new('RGB',(8,8),color).save(temp/name)
    monkeypatch.setattr(routes,'TEMP_DIR',str(temp))
    monkeypatch.setattr(training_utils,'get_training_base_dir',lambda:str(tmp_path/'runs'))
    engine=create_engine('sqlite://',poolclass=StaticPool,connect_args={'check_same_thread':False})
    TrainingBase.metadata.create_all(engine);DatasetBase.metadata.create_all(engine)
    sessions=sessionmaker(bind=engine)
    with sessions() as db:db.add(Dataset(id=1,name='test',path=str(tmp_path)));db.commit()
    def session():
        with sessions() as db:yield db
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[get_training_db]=session;app.dependency_overrides[get_datasets_db]=session
    def request(verb,path,values=None):
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                return await client.request(verb,'/api/v1'+path,json=values)
        return asyncio.run(send())
    values=dict(run_name='prefix',base_model_path=root,training_method=method,
        dataset_configs=[dict(dataset_id=1)],total_steps=2,use_reference_images=True,train_vision_encoder=method=='full_finetune',
        iris_reference_max_tokens=8,sample_prompts=[dict(positive='red fox',negative='blue dog',
        reference_image_paths=['temp_img://a.png','temp_img://b.png'])])
    owner=None
    try:
        created=request('POST','/training/runs',values);assert created.status_code==201,created.text
        record=created.json();run_id=record['id'];output=Path(record['output_dir'])
        restored=request('GET',f'/training/runs/{run_id}/params');assert restored.status_code==200,restored.text
        prompt=restored.json()['sample_prompts'][0];paths=prompt['reference_image_paths']
        assert len(paths)==2 and paths[0]!=paths[1]
        assert all(Path(path).is_file() and Path(path).parent==output/'sample_inputs' for path in paths)
        for path in temp.iterdir():path.unlink()
        values['sample_prompts'][0]['reference_image_paths']=paths[::-1]
        updated=request('PUT',f'/training/runs/{run_id}',values);assert updated.status_code==200,updated.text
        disk=output/'prefix_config.yaml';previous=disk.read_text(encoding='utf-8')
        assert yaml.safe_load(previous)['config']['process'][0]['sample']['prompts'][0]['reference_image_paths']==paths[::-1]
        values['sample_prompts'][0]['reference_image_paths']=['temp_img://missing.png']
        denied=request('PUT',f'/training/runs/{run_id}',values);assert denied.status_code==400,denied.text
        assert disk.read_text(encoding='utf-8')==previous
        with sessions() as db:
            run=db.get(TrainingRun,run_id);run.status='running';db.commit()
        monkeypatch.setattr(routes.training_process_manager,'processes',{run_id:SimpleNamespace(is_running=True)})
        live_source=temp/'live.png';Image.new('RGB',(8,8),'green').save(live_source)
        live=dict(expected_revision=0,sample_every=2,prompts=[dict(positive='red fox',negative='blue dog',
            reference_image_paths=['temp_img://live.png',paths[1]])],width=32,height=32,sample_steps=2,guidance_scale=3.,seed=17)
        # Real live endpoint/RPC transport; no trainer subprocess is spawned.
        changed=request('PUT',f'/training/runs/{run_id}/sample-config',live)
        assert changed.status_code==200,changed.text
        assert changed.json()['reference_images_supported'] is True
        paths=training_sample_rpc.read_live_config(output,run_id)['config']['prompts'][0]['reference_image_paths']
        assert Path(paths[0]).is_file() and Path(paths[0]).parent==output/'sample_inputs'
        live_source.unlink()
        live['prompts'][0]['reference_image_paths']=paths
        assert yaml.safe_load(disk.read_text(encoding='utf-8'))['config']['process'][0]['sample']['prompts'][0]['reference_image_paths']==paths
        stable=disk.read_text(encoding='utf-8')
        invalid=dict(live,expected_revision=1,prompts=[dict(positive='fox',reference_image_paths=['temp_img://missing-live.png'])])
        failed=request('PUT',f'/training/runs/{run_id}/sample-config',invalid)
        assert failed.status_code==400,failed.text
        assert disk.read_text(encoding='utf-8')==stable
        assert training_sample_rpc.read_live_config(output,run_id)['revision']==1
        from core.training.lora_trainer import LoRATrainer
        from core.training.relora_trainer import ReLoRATrainer
        from core.training.iris_3b_control_trainer import Iris3BControlTrainer
        klass={'full_finetune':FullParameterTrainer,'lora':LoRATrainer,'relora':ReLoRATrainer,'controlnet':Iris3BControlTrainer}[method]
        owner=klass(model_path=root,output_dir=str(tmp_path/'actual-preview'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',**({} if method=='controlnet' else dict(train_unet=method!='full_finetune')),
            train_config=dict(use_reference_images=True,train_vision_encoder=method=='full_finetune',iris_reference_max_tokens=8,seed=17))
        owner.train([data],num_epochs=2,total_steps=2,batch_size=2,optimizer_type='adamw',save_every_n_steps=2,
            sample_every_n_steps=2,sample_prompts=live['prompts'],sample_width=32,sample_height=32,
            sample_steps=2,sample_guidance_scale=3.,sample_seed=17,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu',use_reference_images=True,train_vision_encoder=method=='full_finetune')
        outputs=list((owner.output_dir/'samples').glob('*.webp'));assert len(outputs)>=2
        for path in outputs:
            with Image.open(path) as image:assert json.loads(sample_metadata(image.info.get("xmp"))['reference_image_paths'])==paths
    finally:
        if owner is not None:owner.cleanup()
        engine.dispose()


@pytest.mark.parametrize('method,enabled', [('relora',False),('controlnet',False),('full_finetune',False),('lora',False)])
def test_ordered_create_prefix_requires_reference_full_selection(reference_package,method,enabled):
    from api.routes import TrainingRunCreateRequest
    root,_=reference_package
    with pytest.raises(ValueError,match='require Iris reference-conditioned full_finetune'):
        TrainingRunCreateRequest(base_model_path=root,training_method=method,use_reference_images=enabled,
            sample_prompts=[dict(positive='fox',reference_image_paths=['one.png'])])
