"""Explicitly authorized idle-GPU native depth acceptance in a separate process."""
from copy import deepcopy
import os

import pytest
import torch

from core.depth.conversion import construct
from core.depth.examples import capture,prediction
from core.depth.fitting import fit
from core.depth.ports import port_for
from depth_test_models import case


@pytest.mark.skipif(os.environ.get('SUSHI_DEPTH_GPU_SMOKE')!='1',reason='Explicit idle-GPU acceptance only')
@pytest.mark.parametrize('architecture',['anima','qwen_image_21','ming_image_01','zimage','krea2'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_cuda_native_add_remove_fit_and_reload(tmp_path,architecture,dtype):
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    assert torch.cuda.is_available()
    torch.manual_seed(113)
    source,forward=case(architecture,'cuda',dtype)
    source.eval()
    original={n:v.detach().cpu().clone() for n,v in source.state_dict().items()}
    added,plan=construct(source,architecture,dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    with torch.no_grad():
        expected,actual=prediction(forward(source)),prediction(forward(added))
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    prediction(forward(added)).float().square().mean().backward()
    port=port_for(architecture)
    block=getattr(added,port.blocks)[3]
    assert any(block.get_submodule(path).weight.grad is not None and
               torch.isfinite(block.get_submodule(path).weight.grad).all() and
               block.get_submodule(path).weight.grad.abs().sum()>0 for path in port.zero_outputs)
    added.zero_grad(set_to_none=True)
    path=tmp_path/'added.pt'
    torch.save(added.state_dict(),path)
    clone=deepcopy(added)
    clone.load_state_dict(torch.load(path,map_location='cuda',weights_only=True),strict=True)
    with torch.no_grad():torch.testing.assert_close(prediction(forward(clone)),actual,atol=0,rtol=0)
    del clone,added
    with capture(source,limit=4,max_bytes=10000000,seed=4) as training:
        with torch.no_grad():forward(source)
    with capture(source,limit=4,max_bytes=10000000,seed=5) as held:
        with torch.no_grad():forward(source)
    for row in training:row['prompt']=0
    for row in held:row['prompt']=1
    student,plan=construct(source,architecture,dict(remove=[2],insert=[]))
    options=dict(deepcopy(DEPTH_CONVERSION_DEFAULTS),local_updates=2,global_updates=3,
                 learning_rate=1e-4,max_relative_rms=1.,student_rollouts=False)
    fit(source,student,plan,training,held,options,lambda m,a,k:m(*a,**k))
    assert len(getattr(student,port.blocks))==5
    assert all(torch.equal(value,source.state_dict()[name].cpu()) for name,value in original.items())
    assert plan['fitted_parameters'] and plan['metrics']['after']['all']['relative_rms']<=1
    assert not any('teacher' in name or 'depth_gate' in name for name in student.state_dict())
    del source,student
    torch.cuda.empty_cache()
