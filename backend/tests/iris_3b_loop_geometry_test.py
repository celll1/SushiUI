"""Actual loaded stride and resized RGB loop requests across native/rewired models."""
import math
from pathlib import Path
from PIL import Image
import pytest
import torch
from core.models.iris_3b.residual_unet import generation_model_info,restore_topology,stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from iris_3b_control_job_api_test import client
from core.inference import latent_cache


@pytest.mark.parametrize("topology,patch",[("native",4),("residual",4),("hybrid",4),("native",16)])
def test_loaded_geometry_api_and_three_scaled_cache_steps_publish_only_final_image(client,topology,patch):
    connection,sessions,pipeline,_=client
    if patch==16:
        from iris_3b_native_test import tiny_config,IrisDiT
        cfg=tiny_config();cfg.model.patch_size=16
        model=IrisDiT(cfg.model)
        torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    else:
        from iris_3b_rewiring_test import fixture
        model,cfg,spec=fixture()
        if topology!="native":
            if topology=="hybrid":spec=default_hybrid_spec(spec,stream_widths(cfg.model))
            restore_topology(model,spec)
    pipeline.iris_3b_components.update(transformer=model,config=cfg)
    pipeline.current_model_info.update(generation_model_info(model))
    response=connection.request("GET","/api/v1/models/current")
    assert response.status_code==200,response.text
    info=response.json()["model_info"]
    assert info["type"]=="iris_3b" and info["dit_rewiring_token_stride"]==patch
    multiples=info["generation_dimension_multiples"]
    assert multiples==dict(width=patch if topology=="native" else patch*2,height=patch if topology=="native" else patch*2)
    data=dict(prompt="fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",loop_decode="none")
    first=connection.request("POST","/api/v1/generate/txt2img",data=data)
    assert first.status_code==200,first.text
    identity=first.json()["latent_id"];width=height=32
    from config.settings import settings
    from database.models import GeneratedImage
    try:
        for index in range(3):
            width=max(multiples["width"],math.floor(width*1.4/multiples["width"]+.5)*multiples["width"])
            height=max(multiples["height"],math.floor(height*1.3/multiples["height"]+.5)*multiples["height"])
            result=connection.request("POST","/api/v1/generate/img2img",data=data|dict(width=width,height=height,input_latent_id=identity,denoising_strength=.5,loop_decode="full" if index==2 else "none"))
            assert result.status_code==200,result.text
            assert width%patch==height%patch==0
            if index<2:
                identity=result.json()["latent_id"]
                cached,_=latent_cache.get_latent(identity)
                assert cached.shape==(1,3,height,width)
                assert not list(Path(settings.outputs_dir).iterdir())
                with sessions() as db:assert db.query(GeneratedImage).count()==0
            else:
                record=result.json()["image"]
                assert record["parameters"]["width"]==width and record["parameters"]["height"]==height
                with Image.open(Path(settings.outputs_dir)/record["filename"]) as image:assert image.size==(width,height)
                with sessions() as db:assert db.query(GeneratedImage).count()==1
    finally:latent_cache.clear()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("hybrid",[False,True])
def test_nested_axis_multiples_match_independent_preview_and_invalid_api_refuses_before_encoding(client,hybrid):
    from dataclasses import asdict,replace
    from core.models.iris_3b.residual_unet import generation_dimension_multiples,streams
    from core.rewiring.spec import build_spec,OPERATORS,preview_plan
    from iris_3b_native_test import tiny_config,IrisDiT
    connection,sessions,pipeline,_=client
    cfg=tiny_config();cfg.model.depth=6;cfg.model.pixel=replace(cfg.model.pixel,depth=3)
    model=IrisDiT(cfg.model)
    regions=[dict(id="outer",stream="main",parent=None,start_block=1,end_block=5,down_factor=[2,1],**OPERATORS),
        dict(id="inner",stream="main",parent="outer",start_block=2,end_block=4,down_factor=[4,2],**OPERATORS),
        dict(id="pixel",stream="pixel",parent=None,start_block=1,end_block=2,down_factor=[1,4],**OPERATORS)]
    spec=build_spec("iris_3b",streams(cfg.model),regions,asdict(cfg.model))
    if hybrid:
        for region in regions:region["down_factor"]=[2,2]
        spec=default_hybrid_spec(build_spec("iris_3b",streams(cfg.model),regions,asdict(cfg.model)),stream_widths(cfg.model))
    restore_topology(model,spec)
    width,height=(16,16) if hybrid else (16,32)
    assert generation_dimension_multiples(model)==dict(width=width,height=height)
    preview_plan(spec,height//4,width//4)
    with pytest.raises(ValueError):preview_plan(spec,height//8,width//4)
    with pytest.raises(ValueError):preview_plan(spec,height//4,width//8)
    pipeline.iris_3b_components.update(transformer=model,config=cfg)
    for invalid_width,invalid_height in [(width,height//2),(width//2,height)]:
        response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=invalid_width,height=invalid_height,steps=2,seed=14,attention_type="native",preview_enabled="false"))
        assert response.status_code==422 and response.json()["code"]=="iris_geometry_invalid",response.text
    assert pipeline.iris_3b_components["text_encoder"].moves==[]
    from database.models import GeneratedImage
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=width,height=height,steps=2,seed=14,attention_type="native",preview_enabled="false"))
    assert response.status_code==200,response.text
    from config.settings import settings
    with Image.open(Path(settings.outputs_dir)/response.json()["image"]["filename"]) as image:assert image.size==(width,height)
    with sessions() as db:assert db.query(GeneratedImage).count()==1
    assert not torch.cuda.is_initialized()
