"""Explicit MOSS rotary token axes preserve square head dimensions."""
import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from moss_image_native_test import CONFIG
from moss_image_parent_grid_test import parent_spec


@pytest.mark.parametrize('height,width,prefix',[(2,6,4),(3,3,7)])
def test_parent_forward_when_joint_tokens_equal_rotary_width(height,width,prefix):
    torch.manual_seed(31)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).eval()
    x=torch.randn(1,8,height,width);text=torch.randn(1,prefix,16);time=torch.tensor([400.])
    with torch.no_grad():
        expected=model(x,time,text).sample
        restore_topology(model,parent_spec(model))
        actual=model(x,time,text).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)


def test_square_rotary_context_keeps_head_axis_and_default_score_masks():
    from core.rewiring.parent_grid import transport_context
    value=torch.arange(256,dtype=torch.float32).view(1,16,16)
    rope=transport_context(value,2,6,4,4,12,16,image_first=True,sequence_axis=1)
    assert rope.shape==(1,64,16)
    image=torch.arange(12).reshape(2,6).repeat_interleave(2,0).repeat_interleave(2,1).flatten()
    indices=torch.cat((image,torch.arange(4).repeat_interleave(4)+12))
    assert torch.equal(rope,value.index_select(1,indices))
    for score in (value,value>100):
        actual=transport_context(score,2,6,4,4,12,16,image_first=True)
        assert torch.equal(actual,score.index_select(1,indices).index_select(2,indices))
