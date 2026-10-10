"""Independent global RGB conditioning geometry and strict LLLite image ownership."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.control_conditioning import IrisControlField,IrisControlEncoder,IrisLLLiteResidual
from core.training.partition import PartitionBox
from core.models.iris_3b.vendor.nn.embeddings import PixelEmbedder


def pool_oracle(v,h,w):
    b,c,height,width=v.shape
    assert height%h==width%w==0
    rows=[]
    for y in range(h):
        rows.append(torch.stack([v[...,y*(height//h):(y+1)*(height//h),x*(width//w):(x+1)*(width//w)].mean((-2,-1)) for x in range(w)],dim=-1))
    return torch.stack(rows,dim=-2)


@pytest.mark.parametrize("height,width,p",[(24,32,4),(12,16,2)])
@pytest.mark.parametrize("cropped",[False,True])
@pytest.mark.parametrize("factor",[1,2])
def test_global_and_coarse_main_pit_coordinates_and_gradients(height,width,p,cropped,factor):
    values=torch.arange(2*3*height*width,dtype=torch.float32).reshape(2,3,height,width).requires_grad_()
    reference=values.detach().clone().requires_grad_();field=IrisControlField(values,p)
    box=PartitionBox(2,2,6,8) if cropped else PartitionBox(0,0,6,8)
    h,w=box.height//factor,box.width//factor
    region=reference[...,p*box.top:p*box.bottom,p*box.left:p*box.right]
    main=field.main_tokens(box,(h,w));pixel=field.pixel_tokens(box,(h,w))
    expected_main=pool_oracle(region,h,w).flatten(2).transpose(1,2)
    tokens=[]
    for batch in range(2):
        for y in range(h):
            for x in range(w):
                tokens.append(torch.stack([torch.stack([
                    region[batch,:,y*factor*p+dy*p+py,x*factor*p+dx*p+px]
                    for dy in range(factor) for dx in range(factor)]).mean(0)
                    for py in range(p) for px in range(p)]))
    expected_pixel=torch.stack(tokens)
    torch.testing.assert_close(main,expected_main,rtol=0,atol=0)
    torch.testing.assert_close(pixel,expected_pixel,rtol=0,atol=0)
    (main.square().mean()+pixel.square().mean()).backward()
    (expected_main.square().mean()+expected_pixel.square().mean()).backward()
    torch.testing.assert_close(values.grad,reference.grad,rtol=1e-6,atol=1e-7)


@pytest.mark.parametrize("channels",[3,4])
def test_encoder_normalizes_only_rgb_without_mutating_soft_known_mask(channels):
    encoder=IrisControlEncoder(input_channels=channels,conditioning_channels=5,patch_size=4)
    images=torch.rand(2,channels,16,24,requires_grad=True);snapshot=images.detach().clone()
    seen=[]
    handle=encoder.layers[0].register_forward_pre_hook(lambda module,args:seen.append(args[0].detach().clone()))
    try:field=encoder(images)
    finally:handle.remove()
    assert torch.equal(seen[0][:,:3],2*images[:,:3]-1)
    if channels==4:assert torch.equal(seen[0][:,3:4],images[:,3:4])
    assert torch.equal(images,snapshot)
    assert field.values.shape==(2,5,16,24)
    field.pixel_tokens().sum().backward()
    assert images.grad is not None and torch.isfinite(images.grad).all()


def test_full_canvas_encoding_preserves_neighbors_at_partition_boundary():
    torch.manual_seed(39)
    encoder=IrisControlEncoder(input_channels=3,conditioning_channels=5,patch_size=4)
    images=torch.rand(1,3,16,24)
    field=encoder(images);box=PartitionBox(1,1,4,6)
    actual=field.main_tokens(box)
    expected=pool_oracle(field.values[...,4:16,4:24],3,5).flatten(2).transpose(1,2)
    assert torch.equal(actual,expected)
    independently_encoded=encoder(images[...,4:16,4:24]).main_tokens()
    assert not torch.equal(actual,independently_encoded)


@pytest.mark.parametrize("p",[2,4])
def test_pit_field_order_matches_real_native_pixel_embedder(p):
    image=torch.randn(2,3,4*p,6*p)
    native=PixelEmbedder(3,3,p,abs_pos_embed=False)
    with torch.no_grad():native.proj.weight.copy_(torch.eye(3));native.proj.bias.zero_()
    assert torch.equal(IrisControlField(image,p).pixel_tokens(),native(image))


@pytest.mark.parametrize("prefix",[0,3,8])
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_lllite_shared_linear_formula_zero_initialization_prefix_and_gradients(prefix,dtype):
    torch.manual_seed(8)
    module=IrisLLLiteResidual(hidden_dim=12,conditioning_channels=5,rank=3).to(dtype)
    hidden=torch.randn(2,prefix+6,12,dtype=dtype,requires_grad=True)
    condition=torch.randn(2,6,5,dtype=dtype,requires_grad=True)
    assert torch.equal(module(hidden,condition,prefix_tokens=prefix),torch.zeros_like(hidden))
    module(hidden,condition,prefix_tokens=prefix).sum().backward()
    assert module.up.weight.grad.abs().sum()>0
    module.zero_grad();hidden.grad=None;condition.grad=None
    with torch.no_grad():module.up.weight.normal_(std=.03);module.up.bias.fill_(.01)
    reference=deepcopy(module)
    x=hidden.detach().clone().requires_grad_();c=condition.detach().clone().requires_grad_()
    image=x[:,prefix:]
    down=(image.float()@reference.down.weight.float().T+reference.down.bias.float()).to(dtype)
    mid=(torch.cat((c,down),dim=-1).float()@reference.mid.weight.float().T+reference.mid.bias.float()).to(dtype)
    residual=(mid.float()@reference.up.weight.float().T+reference.up.bias.float()).to(dtype)
    expected=torch.cat((torch.zeros_like(x[:,:prefix]),residual),dim=1)
    actual=module(hidden,condition,prefix_tokens=prefix)
    # BF16 affine kernels round differently for strided prefix slices.
    torch.testing.assert_close(actual,expected,rtol=.03 if dtype==torch.bfloat16 else 0,atol=.0005 if dtype==torch.bfloat16 else 0)
    actual.float().square().mean().backward();expected.float().square().mean().backward()
    tolerance=1e-7 if dtype==torch.float32 else .0003
    torch.testing.assert_close(hidden.grad,x.grad,rtol=.02 if dtype==torch.bfloat16 else 1e-6,atol=tolerance)
    torch.testing.assert_close(condition.grad,c.grad,rtol=.02 if dtype==torch.bfloat16 else 1e-6,atol=tolerance)
    assert not hidden.grad[:,:prefix].count_nonzero()
    for (name,a),(_,b) in zip(module.named_parameters(),reference.named_parameters()):
        torch.testing.assert_close(a.grad,b.grad,rtol=.02 if dtype==torch.bfloat16 else 1e-6,atol=tolerance,msg=name)


@pytest.mark.parametrize("bad",[0,-1,True,1.5])
def test_dimensions_refuse_nonpositive_or_noninteger_values(bad):
    with pytest.raises(ValueError):IrisLLLiteResidual(hidden_dim=12,conditioning_channels=5,rank=bad)
    with pytest.raises(ValueError):IrisControlEncoder(input_channels=3,conditioning_channels=bad,patch_size=4)
    with pytest.raises(ValueError):IrisControlField(torch.zeros(1,3,8,12),bad)


@pytest.mark.parametrize("bad",[torch.ones(1,3,7,12),torch.ones(1,4,8,12),torch.ones(1,3,8,12)*1.1,
    torch.ones(1,3,8,12)*-.1,torch.full((1,3,8,12),float("nan")),torch.ones(1,3,8,12,dtype=torch.long)])
def test_bad_condition_images_refuse(bad):
    module=IrisControlEncoder(input_channels=3,conditioning_channels=5,patch_size=4)
    with pytest.raises(ValueError):module(bad)


@pytest.mark.parametrize("box,grid",[(PartitionBox(-1,0,3,4),None),(PartitionBox(0,0,5,6),None),
    (None,(3,6)),(None,(8,6)),(None,(True,6)),(None,(0,6)),(None,(2,))])
def test_invalid_global_geometry_refuses(box,grid):
    field=IrisControlField(torch.zeros(2,3,16,24),4)
    with pytest.raises(ValueError):field.main_tokens(box,grid)
    with pytest.raises(ValueError):field.pixel_tokens(box,grid)


def test_batch_selection_is_explicit_and_preserves_order_and_feature_gradient():
    values=torch.randn(3,5,16,24,requires_grad=True);field=IrisControlField(values,4)
    chosen=field.select(torch.tensor([2,0]));assert torch.equal(chosen.values,values[[2,0]])
    chosen.values.sum().backward()
    assert torch.equal(values.grad[1],torch.zeros_like(values.grad[1]))
    assert torch.equal(values.grad[0],torch.ones_like(values.grad[0]))
    for indices in (torch.tensor([],dtype=torch.long),torch.tensor([-1]),torch.tensor([3]),torch.tensor([1.]),torch.tensor([[1]])):
        with pytest.raises(ValueError):field.select(indices)


def test_lllite_refuses_implicit_batch_repeat_prefix_guess_and_sequence_interpolation():
    module=IrisLLLiteResidual(hidden_dim=12,conditioning_channels=5,rank=3)
    for hidden,condition,prefix in [(torch.zeros(2,6,12),torch.zeros(1,6,5),0),
        (torch.zeros(2,9,12),torch.zeros(2,6,5),0),(torch.zeros(2,6,12),torch.zeros(2,3,5),0),
        (torch.zeros(2,6,11),torch.zeros(2,6,5),0),(torch.zeros(2,6,12),torch.zeros(2,6,4),0),
        (torch.zeros(2,6,12),torch.zeros(2,6,5),True)]:
        with pytest.raises(ValueError):module(hidden,condition,prefix_tokens=prefix)


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("stream",["main","pixel"])
def test_private_control_field_drives_real_frozen_trunk_and_pit_without_base_mutation(profile,stream):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model,cfg,spec=fixture()
    if profile!="native":restore_topology(model,spec if profile=="residual" else default_hybrid_spec(spec,stream_widths(cfg.model)))
    model.requires_grad_(False)
    pixels=torch.randn(2,3,16,24);time=torch.tensor([200.,700.]);text=torch.randn(2,8,2,32);mask=torch.ones(2,8,dtype=torch.long)
    condition=torch.rand(2,4,16,24)
    encoder=IrisControlEncoder(input_channels=4,conditioning_channels=5,patch_size=cfg.model.patch_size)
    width=cfg.model.hidden_size if stream=="main" else cfg.model.pixel.hidden_size
    module=IrisLLLiteResidual(hidden_dim=width,conditioning_channels=5,rank=3)
    baseline=model(pixels,time,text,y_mask=mask).x.detach();snapshot=deepcopy(model.state_dict())
    field=encoder(condition)
    def inject(layer,args,output):
        tokens=field.main_tokens() if stream=="main" else field.pixel_tokens()
        return output+module(output,tokens)
    target=model.s_embedder if stream=="main" else model.pixel_embedder
    handle=target.register_forward_hook(inject)
    optimizer=torch.optim.AdamW([*encoder.parameters(),*module.parameters()],lr=.01)
    try:
        assert torch.equal(model(pixels,time,text,y_mask=mask).x,baseline)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True);field=encoder(condition)
            prediction=model(pixels,time,text,y_mask=mask).x
            prediction.square().mean().backward();optimizer.step()
        assert module.up.weight.abs().sum()>0
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in encoder.parameters())
        field=encoder(condition)
        assert not torch.equal(model(pixels,time,text,y_mask=mask).x,baseline)
    finally:handle.remove()
    assert torch.equal(model(pixels,time,text,y_mask=mask).x,baseline)
    assert not target._forward_hooks
    assert all(p.grad is None for p in model.parameters())
    for key,value in snapshot.items():assert torch.equal(value,model.state_dict()[key])


@pytest.mark.parametrize("p",[2,4])
def test_coarse_pit_matches_native_rewiring_patch_grid_pooling_not_image_resize(p):
    import torch.nn.functional as F
    values=torch.randn(2,3,4*p,6*p)
    embedder=PixelEmbedder(3,3,p,abs_pos_embed=False)
    with torch.no_grad():embedder.proj.weight.copy_(torch.eye(3));embedder.proj.bias.zero_()
    grouped=embedder(values).reshape(2,24,p*p*3)
    native=F.avg_pool2d(grouped.transpose(1,2).reshape(2,p*p*3,4,6),2).flatten(2).transpose(1,2).reshape(2*2*3,p*p,3)
    actual=IrisControlField(values,p).pixel_tokens(grid=(2,3))
    assert torch.equal(actual,native)
    resized=F.adaptive_avg_pool2d(values,(2*p,3*p))
    assert not torch.equal(actual,embedder(resized))
