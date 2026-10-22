"""Schema skip defaults follow converted depth; explicit overrides stay strict."""
from copy import deepcopy
import pytest
from api.param_defaults import MOSS_IMAGE_OPTIONS
from core.models.moss_image.options import normalize_options
from moss_image_generation_backend_test import manager, params
from api.param_defaults import GENERATION_DEFAULTS, IMG2IMG_DEFAULTS, INPAINT_DEFAULTS, OUTPAINT_DEFAULTS
from api.error_handlers import ValidationError
from PIL import Image
from moss_image_results_test import store, test_real_routes_save_every_image as route_workflow



@pytest.mark.parametrize('value',[None,{}, {'shift':7.0},deepcopy(MOSS_IMAGE_OPTIONS)])
def test_schema_skip_defaults_clip_to_actual_depth_without_mutation(value):
    before=deepcopy(MOSS_IMAGE_OPTIONS);original=deepcopy(value)
    result=normalize_options(value,depth=8)
    assert result['uncond_skip_layers']==[]
    assert result['shift']==(7.0 if value and value.get('shift')==7.0 else before['shift'])
    assert MOSS_IMAGE_OPTIONS==before and value==original


@pytest.mark.parametrize('value',[{'uncond_skip_layers':[8]}, {'uncond_skip_layers':[0,22]}, {'slg_layers':[22]}, {'uncond_skip_layers':[22.0]}, {'uncond_skip_layers':[True]}])
def test_nondefault_out_of_range_override_remains_an_error(value):
    with pytest.raises(ValueError):normalize_options(value,depth=8)




@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_real_short_model_generation_uses_depth_safe_defaults_and_reports_effective_settings(manager,operation):
    defaults={'txt2img':GENERATION_DEFAULTS,'img2img':IMG2IMG_DEFAULTS,'inpaint':INPAINT_DEFAULTS,'outpaint':OUTPAINT_DEFAULTS}[operation]
    values=params(defaults,moss_image_options=deepcopy(MOSS_IMAGE_OPTIONS),mask_blur=0)
    source=Image.new('RGB',(48,32),(10,80,200))
    if operation=='txt2img':images,_,_=manager.generate_txt2img(values)
    elif operation=='img2img':images,_,_=manager.generate_img2img(values,source)
    elif operation=='inpaint':images,_,_=manager.generate_inpaint(values,source,Image.new('L',source.size,255))
    else:
        values.update(canvas_width=48,canvas_height=32,place_x=16,place_y=0,place_width=16,place_height=16,
            outpaint_paste_feather_px=0)
        images,_,_=manager.generate_outpaint(values,source.resize((16,16)))
    assert images[0].size==(48,32)
    assert values['moss_image_actual']['options']['uncond_skip_layers']==[]
    assert values['moss_image_options']['uncond_skip_layers']==MOSS_IMAGE_OPTIONS['uncond_skip_layers']


def test_nondefault_invalid_depth_is_a_client_validation_error(manager):
    with pytest.raises(ValidationError,match='block indices'):
        manager.generate_txt2img(params(moss_image_options={'uncond_skip_layers':[999]}))




@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_public_post_omitted_options_save_effective_depth_safe_metadata(manager,store,monkeypatch,operation):
    route_workflow(manager,store,monkeypatch,operation,False,moss_options_omitted=True)
