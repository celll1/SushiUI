"""Depth candidates start new runs that retain strict normal continuation."""
import pytest
from pathlib import Path
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.conversion import construct
from core.models.moss_image.loader import load_components
import torch
from moss_image_clean_io_parent_spatial_checkpoint_test import converted


def deeper(root):
    _,path,report=converted(root,2,'hybrid')
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=4,donor=3,count=1)]))
    result=publish(student,teacher,description,plan,'deeper.safetensors')
    return path,Path(result['model_path']),report


def test_depth_candidate_new_full_run_keeps_pending_gradient_continuation(tmp_path,monkeypatch):
    import moss_image_clean_io_checkpoint_test as acceptance
    monkeypatch.setattr(acceptance,'converted',deeper)
    acceptance.test_real_clean_checkpoint_restore_generation_metadata_and_full_resume(tmp_path,monkeypatch)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_depth_candidate_new_adapters_keep_pending_resume_and_generation(tmp_path,method):
    from moss_image_clean_io_adapters_test import test_clean_adapters_control_pending_resume_reload_unload_and_generation as acceptance
    _,path,_=deeper(tmp_path)
    acceptance((tmp_path,path),tmp_path,method,'lora',False)


def test_depth_candidate_actual_int8_convrot_export_and_generation(tmp_path,monkeypatch):
    import moss_image_clean_io_parent_spatial_adapters_test as acceptance
    monkeypatch.setattr(acceptance,'converted',deeper)
    acceptance.test_parent_spatial_actual_convrot_retains_port_and_generates(tmp_path,monkeypatch)
