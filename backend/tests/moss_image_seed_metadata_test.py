"""MOSS stochastic seed parity across PNG chunks, JSON, DB and replay."""
import json
from pathlib import Path
import pytest
import torch
from PIL import Image
from api import moss_image_results as persistence
from config.settings import settings
from database.models import GeneratedImage
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


@pytest.mark.parametrize('sampler',['euler_a','dpm2_a','dpmpp_sde','ddpm'])
@pytest.mark.parametrize('batch',[1,2])
def test_stochastic_png_flat_json_db_seeds_and_replay(manager,store,sampler,batch):
    values=params(sampler=sampler,steps=4,batch_size=batch,seed=0,ancestral_seed=0)
    rng=torch.get_rng_state().clone()
    images,seed,ancestral=manager.generate_txt2img(values)
    values.update(seed=seed,ancestral_seed=ancestral)
    persistence.finish_moss_generation(images,db=store,params=values,generation_type='txt2img',generation_id=None,
        model_info=manager.current_model_info,lora_configs=[],skip_gallery=False)
    rows=store.query(GeneratedImage).order_by(GeneratedImage.id).all();assert len(rows)==batch
    for index,row in enumerate(rows):
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            text=dict(picture.text);assert picture.tobytes()==images[index].tobytes()
        structured=json.loads(text['sushi_parameters'])
        assert row.seed==int(text['seed'])==structured['seed']==index
        assert row.ancestral_seed==int(text['ancestral_seed'])==structured['ancestral_seed']==index
        assert structured['batch_size']==1 and structured['moss_image_actual']['batch_index']==index
        flat=params(sampler=text['sampler'],steps=int(text['steps']),seed=int(text['seed']),
            ancestral_seed=int(text['ancestral_seed']),batch_size=1,moss_image_options=json.loads(text['moss_image_options']))
        replay,_,_=manager.generate_txt2img(structured)
        legacy,_,_=manager.generate_txt2img(flat)
        assert replay[0].tobytes()==legacy[0].tobytes()
        if batch==1:assert replay[0].tobytes()==images[index].tobytes()
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['moss_model','moss_receipt','sdxl','unknown'])
@pytest.mark.parametrize('sampler',['euler','euler_a','dpmpp_sde','ddpm'])
def test_flat_ancestral_seed_is_architecture_scoped(tmp_path,monkeypatch,profile,sampler):
    from utils import image_utils
    monkeypatch.setattr(settings,'outputs_dir',str(tmp_path))
    values=dict(seed=0,ancestral_seed=0,sampler=sampler)
    if profile=='moss_receipt':values['moss_image_actual']={}
    info={'type':'moss_image'} if profile=='moss_model' else {'type':'sdxl'} if profile=='sdxl' else None
    filename=image_utils.save_image_with_metadata(Image.new('RGB',(2,2)),values,model_info=info,output_filename='seed.png')
    with Image.open(tmp_path/filename) as picture:text=picture.text
    expected=sampler=='euler_a' or profile.startswith('moss_') and sampler in ('dpmpp_sde','ddpm')
    assert ('ancestral_seed' in text)==expected
    assert json.loads(text['sushi_parameters'])['ancestral_seed']==0
