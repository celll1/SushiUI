"""Native Control: image-only spatial residuals, packed gradients and strict artifacts."""
import pytest
import torch
from core.models.moss_image.control import MossImageControl
from core.models.moss_image.model import MOSSImageTransformer,MOSSImageScheduler
from core.models.moss_image.runtime import sample_latents
from moss_image_native_test import CONFIG

@pytest.mark.parametrize('checkpoint',[False,True])
def test_native_control_training_and_reload(tmp_path,checkpoint):
    torch.manual_seed(7)
    model=MOSSImageTransformer(**CONFIG).to(torch.get_default_device()).requires_grad_(False).train()
    model.gradient_checkpointing=checkpoint
    control=MossImageControl(model.config,rank=2,conditioning_channels=4)
    inputs=(torch.randn(2,8,2,3),torch.tensor([400.,600.]),torch.randn(2,5,16))
    images=torch.rand(2,3,32,48)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]])
    baseline=model(*inputs,encoder_attention_mask=mask).sample.detach()
    initial={key:value.clone() for key,value in model.state_dict().items()}
    result=model(*inputs,encoder_attention_mask=mask,control=control,control_images=images).sample
    torch.testing.assert_close(result,baseline,atol=0,rtol=0)
    optimizer=torch.optim.AdamW(control.parameters(),lr=.01)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        result=model(*inputs,encoder_attention_mask=mask,control=control,control_images=images).sample
        result.square().mean().backward()
        assert any(value.grad is not None and torch.count_nonzero(value.grad) for value in control.parameters())
        assert all(value.grad is None for value in model.parameters())
        optimizer.step()
    changed=model(*inputs,encoder_attention_mask=mask,control=control,control_images=images).sample
    assert not torch.equal(changed,baseline)
    different=model(*inputs,encoder_attention_mask=mask,control=control,control_images=1-images).sample
    assert not torch.equal(changed,different)
    assert all(torch.equal(initial[key],value) for key,value in model.state_dict().items())
    path=tmp_path/'control.safetensors';control.save(path,step=3)
    loaded=MossImageControl.load(path,model.config,device=next(model.parameters()).device)
    torch.testing.assert_close(model(*inputs,encoder_attention_mask=mask,control=loaded,control_images=images).sample,changed,atol=0,rtol=0)
    wrong=dict(CONFIG,num_layers=3)
    with pytest.raises(ValueError,match='identity'):MossImageControl.load(path,wrong)
    tokens=torch.randn(1,11,32);features=control.encode(images[:1],batch=1,height=2,width=3)
    controlled=control.apply_block(tokens,features,0,2,3,1.)
    assert torch.equal(controlled[:,6:],tokens[:,6:])
    with pytest.raises(ValueError,match='aligned RGB'):model(*inputs,control=control,control_images=images[:,:,:,:32])
    with pytest.raises(ValueError,match='finite'):model(*inputs,control=control,control_images=images*float('nan'))
    model._residual_unet_spec={}
    with pytest.raises(ValueError,match='U-Net'):model(*inputs,control=control,control_images=images)


def test_native_control_refuses_sd_and_nonfinite_artifacts(tmp_path):
    from safetensors.torch import save_file
    path=tmp_path/'sd.safetensors'
    save_file({'weight':torch.ones(1).cpu()},str(path),metadata={'format':'sd-lllite'})
    with pytest.raises(ValueError,match='identity'):MossImageControl.load(path,CONFIG)
    control=MossImageControl(CONFIG,rank=2,conditioning_channels=4)
    with torch.no_grad():next(control.parameters()).fill_(float('nan'))
    with pytest.raises(ValueError,match='finite'):control.save(path)


def test_native_control_euler_cfg_and_cancellation():
    torch.manual_seed(7)
    model=MOSSImageTransformer(**CONFIG).to(torch.get_default_device()).requires_grad_(False).eval()
    control=MossImageControl(model.config,rank=2,conditioning_channels=4)
    for block in control.blocks:
        torch.nn.init.normal_(block.up.weight,std=.02)
    positive=torch.randn(1,5,16);mask=torch.ones(1,5,dtype=torch.bool)
    kwargs=dict(negative=positive*.5,negative_mask=mask,height=32,width=48,steps=3,cfg=3,
        uncond_skip_layers=(1,),slg_layers=(0,),slg_scale=.2,slg_start=0,slg_stop=1,cancel_check=lambda:None)
    def generate(**extra):
        return sample_latents(model,MOSSImageScheduler(),positive,mask,
            generator=torch.Generator().manual_seed(31),**dict(kwargs,**extra))
    native=generate()
    zero=generate(control=control,control_images=torch.rand(1,3,32,48),control_strength=0.)
    assert torch.equal(native,zero)
    controlled=generate(control=control,control_images=torch.rand(1,3,32,48))
    assert torch.isfinite(controlled).all() and not torch.equal(native,controlled)
    def cancel():raise RuntimeError('cancel')
    with pytest.raises(RuntimeError,match='cancel'):
        generate(control=control,control_images=torch.rand(1,3,32,48),cancel_check=cancel)
    assert torch.equal(generate(),native)

def test_native_control_backward_through_packed_frozen_dit(tmp_path):
    from moss_image_adapter_test import base
    from core.models.common.quantized_frozen_training import enable_frozen_training_fused
    device=torch.get_default_device()
    with torch.device('cpu'):model=base(tmp_path,True)
    model=model.to(device).requires_grad_(False).train()
    model.enable_gradient_checkpointing()
    enable_frozen_training_fused(model,label='MOSS native Control probe')
    control=MossImageControl(model.config,rank=2,conditioning_channels=4).to(next(model.parameters()).device)
    before={key:value.clone() for key,value in model.state_dict().items()}
    images=torch.rand(1,3,32,48);latents=torch.randn(1,8,2,3);text=torch.randn(1,5,16)
    optimizer=torch.optim.AdamW(control.parameters(),lr=.01)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        result=model(latents,torch.tensor([400.]),text,control=control,control_images=images).sample
        result.square().mean().backward()
        assert any(value.grad is not None and torch.count_nonzero(value.grad) for value in control.parameters())
        optimizer.step()
    assert all(torch.equal(before[key],value) for key,value in model.state_dict().items())
    assert all(value.grad is None for value in model.parameters())

def test_control_stack_ranges_weights_and_fp32_compute():
    from core.models.moss_image.control import MossControlStack
    torch.manual_seed(7)
    control=MossImageControl(CONFIG,rank=2,conditioning_channels=4)
    for block in control.blocks:torch.nn.init.normal_(block.up.weight,std=.05)
    images=torch.rand(1,3,16,32);tokens=torch.randn(1,7,32)
    with torch.autocast(device_type=next(control.parameters()).device.type,dtype=torch.bfloat16):
        features=control.encode(images,batch=1,height=1,width=2)
        residual=control.image_residual(tokens[:,:2].bfloat16(),features,0)
    assert features.dtype==residual.dtype==torch.float32
    entries=[dict(control=control,strength=.5,start=500,end=1000,weights={1:0.}) for _ in range(2)]
    stack=MossControlStack(entries)
    features=stack.encode([images,images],batch=1,height=1,width=2)
    assert torch.equal(stack.apply_block(tokens,features,0,1,2,1.),tokens)
    stack.set_step(1,2)
    features=stack.encode([images,images],batch=1,height=1,width=2)
    result=stack.apply_block(tokens,features,0,1,2,1.)
    native=control.apply_block(tokens,features[0],0,1,2,1.)
    torch.testing.assert_close(result,native,atol=1e-6,rtol=1e-6)
    assert torch.equal(result[:,2:],tokens[:,2:]) and not torch.equal(result,tokens)
    assert torch.equal(stack.apply_block(tokens,features,1,1,2,1.),tokens)
