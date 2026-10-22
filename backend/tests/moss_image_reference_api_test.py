"""Real HTTP uploads preserve MOSS native image conditioning and PNG receipts."""
import json
from pathlib import Path
import httpx
import pytest
from PIL import Image
from config.settings import settings
from moss_image_results_test import store,png
from moss_image_reference_generation_test import equipped,manager_for


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('skip',[False,True])
def test_public_upload_to_native_conditioning_and_png(tmp_path,store,monkeypatch,mode,skip):
    from moss_image_results_test import test_real_routes_save_every_image
    parts,_,_,record=equipped(tmp_path/'model');manager=manager_for(parts,tmp_path/'model')
    image=Image.new('RGB',(8,8),(90,120,180))
    original=httpx.AsyncClient.post
    async def post(client,url,**kwargs):
        kwargs['files']={**kwargs.get('files',{}),'ref_images':('reference.png',png(image),'image/png')}
        return await original(client,url,**kwargs)
    monkeypatch.setattr(httpx.AsyncClient,'post',post)
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,skip)
    seen=0
    for file in Path(settings.outputs_dir).rglob('*.png'):
        with Image.open(file) as saved:
            if 'sushi_parameters' not in saved.info:continue
            metadata=json.loads(saved.info['sushi_parameters'])
        receipt=metadata['moss_image_actual']['native_references']
        assert receipt['branches']==['positive'] and len(receipt['images'])==1
        assert receipt['processor']['processor_sha256']==record['processor_sha256']
        assert len(metadata['ref_images'])==1 and isinstance(metadata['ref_images'][0],str)
        seen+=1
    assert seen==(2 if mode=='txt2img' else 1)
