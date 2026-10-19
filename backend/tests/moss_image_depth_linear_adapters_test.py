"""Folded clean candidates retain adapter/Control continuation and actual INT8 export."""
from pathlib import Path
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.conversion import construct
from core.depth.fitting import fit
from moss_image_depth_linear_test import examples,settings,call


def folded(root,scale=2,layout='flat'):
    from moss_image_clean_io_parent_spatial_checkpoint_test import converted
    source,path,report=converted(root,scale,layout)
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    student,plan=construct(teacher,'moss_image',dict(remove=[1],insert=[]));training,holdout=examples(teacher,size=16)
    fit(teacher,student,plan,training,holdout,settings(),call)
    output=publish(student,teacher,description,plan,'folded.safetensors')['model_path']
    return source,Path(output),report


@pytest.mark.parametrize('method,algorithm,dora',[('lora','lora',False),('relora','lora',False),('controlnet','lora',False),
    ('lora','loha',False),('lora','lokr',False),('lora','lora',True)])
def test_folded_parent_hybrid_adapters_pending_resume_and_generation(tmp_path,method,algorithm,dora):
    from moss_image_clean_io_adapters_test import test_clean_adapters_control_pending_resume_reload_unload_and_generation as acceptance
    _,path,_=folded(tmp_path,2,'hybrid')
    acceptance((tmp_path,path),tmp_path,method,algorithm,dora)
    assert not torch.cuda.is_initialized()


def test_folded_actual_convrot_export_preserves_parent_port_and_generates(tmp_path,monkeypatch):
    import moss_image_clean_io_parent_spatial_adapters_test as acceptance
    monkeypatch.setattr(acceptance,'converted',folded)
    acceptance.test_parent_spatial_actual_convrot_retains_port_and_generates(tmp_path,monkeypatch)
    assert not torch.cuda.is_initialized()
