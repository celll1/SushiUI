"""Architecture-independent decoding, source reuse, preprocessing and cleanup."""
from io import BytesIO
import base64
from types import SimpleNamespace

import pytest
from PIL import Image

from api.controlnet_inputs import resolve_controlnet_item
from api.generation_utils import process_controlnet_configs
from api.error_handlers import APIError
from core.inference.image_conditions import prepare_conditions,image_condition_request


def encoded():
    stream=BytesIO();Image.new('RGB',(4,4),'white').save(stream,format='PNG')
    return base64.b64encode(stream.getvalue()).decode()


@pytest.mark.parametrize('mode',['control','reference','style'])
@pytest.mark.parametrize('payload',[None,'broken'])
def test_malformed_selected_condition_never_disappears(mode,payload):
    config=dict(model_path='synthetic',image_base64=payload,
        is_style_transfer=mode=='style',is_reference_guide=mode=='reference')
    with pytest.raises(APIError):process_controlnet_configs([config])


@pytest.mark.parametrize('values',[dict(strength=float('nan')),dict(start_step=100,end_step=2),
    dict(is_lllite='false'),dict(is_reference_guide=True,is_style_transfer=True),dict(layer_weights={'x':float('inf')})])
def test_common_validation_applies_without_an_architecture_opt_in(values):
    with pytest.raises(ValueError):resolve_controlnet_item(dict(model_path='synthetic',**values))


def test_decode_preserves_order_and_extracts_styles_without_losing_guides():
    configs=[dict(model_path='control',image_base64=encoded()),
        dict(model_path='guide',image_base64=encoded(),is_reference_guide=True),
        dict(model_path='style',image_base64=encoded(),is_style_transfer=True)]
    images,first,styles,_=process_controlnet_configs(configs)
    assert [v['model_path'] for v in images]==['control','guide'] and len(styles)==1 and first is styles[0]
    assert all(v['image'].size==(4,4) for v in images+styles)


@pytest.mark.parametrize('arch',['sd15','sdxl','zimage','flux2','anima','lens','ideogram4','minit2i','krea2',
    'qwen_image_21','ming_image_01','moss_image','sensenova','sensenova_sdxl_chimera'])
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint'])
def test_common_operation_boundary_preserves_adapters_and_condition_identity_on_failure(arch,operation):
    class Manager:
        is_iris_3b_model=False
        current_model_info={'type':arch}
        @image_condition_request
        def generate(self,params,init_image=None):
            assert params['loras'] is adapters
            assert params['style_transfers'] is styles
            assert params['controlnet_images'][0]['image'].getpixel((0,0))==(0,0,0,90)
            assert params['controlnet_images'][1]['image'] is reference
            raise RuntimeError('synthetic interruption')
    source=Image.new('RGBA',(4,4),(255,255,255,90));reference=Image.new('RGB',(4,4),'blue')
    entries=[dict(model_path='control',image=source,enable_preprocessor=True,preprocessor='invert',
        use_input_image=operation!='txt2img'),dict(model_path='guide',image=reference,is_reference_guide=True)]
    adapters=[dict(path='synthetic',strength=.5)];styles=[dict(image=reference)]
    params=dict(controlnet_images=entries,loras=adapters,style_transfers=styles)
    with pytest.raises(RuntimeError,match='synthetic interruption'):
        Manager().generate(params,source if operation!='txt2img' else None)
    assert params['controlnet_images'] is entries and source.getpixel((0,0))==(255,255,255,90)


def test_missing_reused_input_fails_before_model_dispatch_and_does_not_mutate_settings():
    entries=[dict(model_path='control',use_input_image=True)]
    with pytest.raises(ValueError,match='requires an input image'):prepare_conditions(entries)
    assert entries==[dict(model_path='control',use_input_image=True)]
