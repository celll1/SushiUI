"""Actual four-operation HTTP generation with reference-trained native Control."""
import base64,json
from unittest.mock import patch

import pytest
import torch
from PIL import Image

from iris_3b_full_vision_training_test import reference_package,cpu_threads
from iris_3b_control_job_api_test import client,png
from iris_3b_reference_control_training_test import construct,train
from iris_3b_reference_adapter_artifacts_test import refs
from core.models.iris_3b.loader import load_components
from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
from database.models import GeneratedImage


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('kind',['lllite','standard'])
def test_reference_control_budget_companion_real_http_and_gallery(reference_package,tmp_path,client,operation,kind):
    root,data=reference_package
    connection,sessions,pipeline,manager=client
    owner=construct(root,tmp_path/'run',kind,decoder=True)
    try:
        train(owner,data,2)
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        pipeline.iris_3b_components=load_components(root,dtype=torch.float32)
        original=pipeline.iris_3b_components['text_encoder'].decoder
        before={name:value.clone() for name,value in original.state_dict().items()}
        calls=[];real=IrisReferenceTextEncoder.encode
        def record(self,prompts,rows=None,**kwargs):
            result=real(self,prompts,rows,**kwargs)
            if rows is not None:calls.append((self.max_reference_tokens,result.embeddings.clone()))
            return result
        condition=Image.new('RGB',(32,32),'green')
        control=dict(model_path=str(checkpoint),strength=1.,enable_preprocessor=False,start_step=0,end_step=1000,
                     image_base64=base64.b64encode(png(condition)).decode('ascii'))
        values=dict(prompt='red fox',negative_prompt='blue dog',width=32,height=32,steps=2,seed=14,
                    cfg_scale=3.,attention_type='native',preview_enabled='false',mask_blur=0,controlnets=json.dumps([control]))
        files=[('ref_images',(str(index)+'.png',png(image),'image/png')) for index,image in enumerate(refs())]
        if operation!='txt2img':files.append(('image',('source.png',png(condition),'image/png')))
        if operation=='inpaint':files.append(('mask',('mask.png',png(Image.new('L',(32,32),128)),'image/png')))
        if operation=='outpaint':values.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,
            place_width=32,place_height=32,denoising_strength=1.,outpaint_paste_feather_px=0)
        with patch.object(IrisReferenceTextEncoder,'encode',record):
            response=connection.request('POST',f'/api/v1/generate/{operation}',data=values,files=files)
        assert response.status_code==200,response.text
        assert calls and all(budget==8 for budget,_ in calls)
        torch.testing.assert_close(calls[0][1],owner.iris_3b_encoder.encode(['red fox'],[refs()]).embeddings,rtol=2e-5,atol=2e-6)
        restored=pipeline.iris_3b_components['text_encoder']
        assert restored.decoder is original and restored.reference_model.language_model is original
        assert all(torch.equal(value,original.state_dict()[name]) for name,value in before.items())
        with sessions() as db:assert db.query(GeneratedImage).count()==1
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()
