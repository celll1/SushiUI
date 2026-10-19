"""MOSS depth conversion across clean/Parent/refiner provenance and real CPU jobs."""
from copy import deepcopy
import asyncio
import hashlib
import json
from pathlib import Path
import time
import pytest
import torch
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.conversion import construct
from core.models.moss_image.loader import load_components
from moss_image_training_public_test import package
from moss_image_clean_io_parent_spatial_checkpoint_test import converted


@pytest.mark.parametrize('refiner',[False,True])
def test_parent_clean_depth_edits_retain_history_refiner_and_roundtrip(tmp_path,refiner):
    from core.training.full_parameter_trainer import FullParameterTrainer
    _,path,_=converted(tmp_path,2,'hybrid')
    if refiner:
        owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'refiner'),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=321,bundle_vae=True,latent_refiner='attach',latent_refiner_width=6))
        owner.transformer.eval();owner.transformer.zero_grad(set_to_none=True)
        path=owner.adapter.write_checkpoint(0,0,tmp_path/'refiner.safetensors')
    parts=load_components(path,torch_dtype=torch.float32);record=deepcopy(parts['provenance']['clean_codec_io'])
    original_port=deepcopy(parts['transformer'].vae_latent_bridge.state_dict())
    for count in (5,6):
        description=describe_source(path,'moss_image');teacher=load_exact(parts['transformer'],'moss_image',description)
        student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=count-1,donor=count-2,count=1)]))
        result=publish(student,teacher,description,plan,f'depth{count}.safetensors');path=Path(result['model_path'])
        parts=load_components(path,torch_dtype=torch.float32)
        assert parts['provenance']['clean_codec_io']==record
        assert parts['provenance']['depth_conversion']['target_count']==count
        assert parts['provenance']['depth_conversion']['measurement_stage']=='conversion_initialization'
        assert parts['provenance']['depth_conversion']['quality_acceptance']=='not-established'
        for name,value in original_port.items():torch.testing.assert_close(parts['transformer'].vae_latent_bridge.state_dict()[name],value,rtol=0,atol=0)
        if refiner:assert 'moss_source_refiner' in parts['transformer']._depth_conversion
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='depth-clean',source_type='checkpoint',source=str(path))
    request=params(width=128,height=128,cfg_scale=1.,steps=2)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(128,128)
    assert request['moss_image_actual']['provenance']['depth_conversion']['target_count']==6


def test_real_public_depth_cpu_job_restores_source_rng_and_lifecycle(tmp_path,monkeypatch):
    from core.pipeline import DiffusionPipelineManager
    from api import depth_job,routes
    from depth_api_test import request
    package(tmp_path);source=tmp_path/'base';parts=load_components(source,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='depth-source',source_type='directory',source=str(source))
    monkeypatch.setattr('core.pipeline.pipeline_manager',manager)
    monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    inventory=depth_job._inventory()
    monkeypatch.setattr(inventory,'ledger_path',lambda:tmp_path/'inventory.json')
    monkeypatch.setattr(depth_job,'_inventory',lambda:inventory)
    original=manager.moss_image_components['transformer'];before=deepcopy(original.state_dict());rng=torch.get_rng_state().clone()
    body=dict(model_path=str(source),output_name='public.safetensors',output_directory=str(tmp_path),remove=[],insert=[dict(before=4,donor=3,count=1)],
        prompts=['a cat','a dog'],holdout_prompts=1,width=64,height=64,teacher_steps=4,examples_per_prompt=3,
        local_updates=0,global_updates=0,precision='fp32',max_relative_rms=.0001,student_rollouts=False)
    preview=request('POST','/models/depth/preview',json={key:body[key] for key in ('model_path','remove','insert')})
    assert preview.status_code==200,preview.text
    started=request('POST','/models/depth/convert',json=body)
    assert started.status_code==202,started.text
    deadline=time.monotonic()+60
    while time.monotonic()<deadline:
        state=request('GET','/models/depth/convert').json()
        worker=depth_job._thread
        if worker is not None and not worker.is_alive():break
        time.sleep(.02)
    else:raise AssertionError('CPU depth worker did not exit')
    state=request('GET','/models/depth/convert').json()
    assert state['state']=='completed',state.get('error') or state
    assert manager.moss_image_components['transformer'] is original
    for name,value in before.items():torch.testing.assert_close(original.state_dict()[name],value,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),rng)
    assert not torch.cuda.is_initialized()
    restored=load_components(state['result']['model_path'],torch_dtype=torch.float32)
    assert len(restored['transformer'].layers)==5
