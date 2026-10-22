"""Global-coordinate Iris region forward, independent of future tile loss loops."""
from copy import deepcopy
from types import MethodType
import pytest
import torch
from iris_3b_rewiring_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.partition import IrisPartitionInput,IrisPartitionAdapter,region_rope,validate_input
from core.training.partition import PartitionBox
from core.models.iris_3b.residual_unet import restore_topology,stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec


@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('crop',[False,True])
def test_region_forward_and_gradients_against_explicit_tables(profile,checkpoint,crop):
    model,cfg,spec=fixture()
    if profile!='native':restore_topology(model,default_hybrid_spec(spec,stream_widths(cfg.model)) if profile=='hybrid' else spec)
    model.activation_checkpointing='full' if checkpoint else 'none'
    reference=deepcopy(model)
    full=(8,12) if crop else (4,6)
    box=PartitionBox(2,4,6,10) if crop else PartitionBox(0,0,4,6)
    geometry=IrisPartitionInput(*full,box)
    if crop:
        # Explicit full/coarse tables are independent of the region helper.
        for name in ('_fetch_rope_img','_fetch_rope_pix'):
            original=getattr(reference,name)
            tables={(4,6):original((8,12),torch.device('cpu')).reshape(8,12,-1)[2:6,4:10].reshape(24,-1),
                    (2,3):original((4,6),torch.device('cpu')).reshape(4,6,-1)[1:3,2:5].reshape(6,-1)}
            def fetch(_,grid,device,tables=tables):return tables[tuple(grid)].to(device)
            setattr(reference,name,MethodType(fetch,reference))
    source=torch.randn(1,3,16,24,requires_grad=True);other=source.detach().clone().requires_grad_()
    time=torch.tensor([400.]);text=torch.randn(1,8,2,32);mask=torch.tensor([[1]*6+[0]*2])
    actual=model(source,time,text,y_mask=mask,partition_input=geometry,capture=(2,)).x
    expected=reference(other,time,text,y_mask=mask,capture=(2,)).x
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    actual.square().mean().backward();expected.square().mean().backward()
    assert source.grad is not None and torch.isfinite(source.grad).all()
    torch.testing.assert_close(source.grad,other.grad,rtol=1e-5,atol=1e-7)
    for (name,a),(ref_name,b) in zip(model.named_parameters(),reference.named_parameters()):
        assert name==ref_name and (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-7)
    assert not hasattr(model,'_iris_partition_input')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('stream',['main','pixel'])
@pytest.mark.parametrize('grid',[(4,6),(2,3)])
def test_rotary_table_uses_full_aspect_center_and_coarse_origin(stream,grid):
    model,_,_=fixture();value=IrisPartitionInput(8,12,PartitionBox(2,4,6,10))
    fetch=model._fetch_rope_img if stream=='main' else model._fetch_rope_pix
    expected=fetch((8,12) if grid==(4,6) else (4,6),torch.device('cpu'))
    expected=expected.reshape(8,12,-1)[2:6,4:10].reshape(24,-1) if grid==(4,6) else expected.reshape(4,6,-1)[1:3,2:5].reshape(6,-1)
    actual=region_rope(model,grid,torch.device('cpu'),stream,value)
    assert torch.equal(actual,expected)
    assert not torch.equal(actual,fetch(grid,torch.device('cpu')))


@pytest.mark.parametrize('box',[PartitionBox(-1,0,2,2),PartitionBox(0,0,9,2),PartitionBox(0,0,0,2),PartitionBox(0,False,2,2)])
def test_invalid_patch_canvas_geometry_refuses(box):
    with pytest.raises(ValueError,match='Iris partition'):
        validate_input(IrisPartitionInput(8,12,box))


def test_unaligned_coarse_origin_and_input_shape_refuse():
    model,_,_=fixture();geometry=IrisPartitionInput(8,12,PartitionBox(1,4,5,10))
    with pytest.raises(ValueError,match='U-Net factors'):region_rope(model,(2,3),torch.device('cpu'),'main',geometry)
    with pytest.raises(ValueError,match='pixels disagree'):validate_input(geometry,(4,4))


def test_adapter_preserves_prefix_attention_and_exact_core_coverage():
    adapter=IrisPartitionAdapter()
    assert adapter.topology.prefix_attends_target and adapter.topology.global_position_ids
    plan=adapter.build_fixed_plan(8,12,count=4,halo=2,seed=17,epoch=2,occurrence=4,
        split_ratio_min=.35,split_ratio_max=.65)
    owners=torch.zeros(8,12,dtype=torch.int32)
    for region in plan.regions:
        box=region.core;owners[box.top:box.bottom,box.left:box.right]+=1
        actual=adapter.position_ids(8,12,region.input)
        rows=[(y,x) for y in range(region.input.top,region.input.bottom) for x in range(region.input.left,region.input.right)]
        assert torch.equal(actual,torch.tensor(rows))
    assert torch.equal(owners,torch.ones_like(owners))
