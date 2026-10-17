"""Equipped residual U-Net Control: variable grids, frozen ownership and artifacts."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.control import MossImageControl,MossControlStack
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from moss_image_native_test import CONFIG
from moss_image_training_public_test import topology


@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('parent,gate',[(False,0.),(False,.6),(True,0.)])
def test_unet_control_grid_replay_and_artifact(tmp_path,checkpoint,parent,gate):
    torch.manual_seed(7)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(torch.get_default_device())
    from moss_image_parent_grid_test import parent_spec
    spec=parent_spec(model) if parent else topology(model)
    restore_topology(model,spec)
    with torch.no_grad():
        if parent:model.parent_token_io.features.fine_input.weight.normal_(std=.01)
        else:model.rewiring_preservation.regions['middle'].gate.fill_(gate)
    model.requires_grad_(False).train();model.gradient_checkpointing=checkpoint
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=spec)
    seen=[];apply=control.apply_block
    def track(tokens,features,index,height,width,strength):
        seen.append((index,height,width,tokens.shape[1]-height*width))
        return apply(tokens,features,index,height,width,strength)
    control.apply_block=track
    inputs=(torch.randn(2,8,4,6),torch.tensor([400.,600.]),torch.randn(2,5,16))
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]])
    images=torch.rand(2,3,64,96)
    before={key:value.clone() for key,value in model.state_dict().items()}
    baseline=model(*inputs,encoder_attention_mask=mask).sample.detach()
    def forward(**extra):
        return model(*inputs,encoder_attention_mask=mask,control=control,control_images=images,**extra).sample
    assert torch.equal(forward(),baseline)
    assert (0,8,12,8) in seen and (1,4,6,2) in seen if parent else (0,4,6,2) in seen and (1,2,3,2) in seen
    optimizer=torch.optim.AdamW(control.parameters(),lr=.01)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        forward().square().mean().backward()
        assert all(value.grad is None for value in model.parameters())
        assert any(value.grad is not None and torch.count_nonzero(value.grad) for value in control.parameters())
        optimizer.step()
    changed=forward().detach()
    assert not torch.equal(changed,baseline)
    assert not torch.equal(changed,model(*inputs,encoder_attention_mask=mask,control=control,control_images=1-images).sample)
    assert torch.equal(forward(control_strength=0),baseline)
    separate=torch.cat([model(inputs[0][i:i+1],inputs[1][i:i+1],inputs[2][i:i+1],mask[i:i+1],
        control=control,control_images=images[i:i+1]).sample for i in range(2)])
    torch.testing.assert_close(changed,separate,atol=3e-6,rtol=3e-5)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    path=tmp_path/'unet_control.safetensors';control.save(path)
    loaded=MossImageControl.load(path,model.config,device=next(model.parameters()).device,topology=spec)
    assert torch.equal(model(*inputs,encoder_attention_mask=mask,control=loaded,control_images=images).sample,changed)
    with pytest.raises(ValueError,match='topology'):MossImageControl.load(path,model.config)
    wrong=deepcopy(spec);wrong['regions'][0]['up']='bilinear' if parent else 'nearest'
    with pytest.raises(ValueError,match='topology'):MossImageControl.load(path,model.config,topology=wrong)
    stack=MossControlStack([dict(control=loaded,strength=1.,start=0,end=1000,weights={})])
    assert torch.equal(model(*inputs,encoder_attention_mask=mask,control=stack,control_images=[images]).sample,changed)
    skipped=model(*inputs,encoder_attention_mask=mask,skip_layers=(1,),control=control,control_images=images).sample
    assert torch.isfinite(skipped).all()


@pytest.mark.parametrize('parent',[False,True])
def test_unet_control_generation_prepare_binds_topology(tmp_path,monkeypatch,parent):
    from PIL import Image
    from core.models.moss_image.control_generation import prepare
    from core.extensions.controlnet_manager import controlnet_manager
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4))
    from moss_image_parent_grid_test import parent_spec
    spec=parent_spec(model) if parent else topology(model)
    restore_topology(model,spec)
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=spec)
    path=tmp_path/'unet_control.safetensors';control.save(path)
    monkeypatch.setattr(controlnet_manager,'_resolve_controlnet_path',lambda value:path)
    record=dict(model_path=str(path),image=Image.new('RGB',(96,64)))
    stack,images,metadata=prepare(model,[record],[{}],height=64,width=96,batch=2)
    assert stack.topology==metadata[0]['topology']==spec and images[0].shape==(2,3,64,96)
    assert metadata[0]['format']=='moss-image-control-unet-v1'
    assert controlnet_manager._is_valid_controlnet_file(path) and controlnet_manager.is_lllite_model(str(path))
    assert controlnet_manager.get_controlnet_layers(str(path))==['MMB00','MMB01','MMB02','MMB03']
    restore_topology(model,None)
    with pytest.raises(ValueError,match='topology'):prepare(model,[record],[{}],height=64,width=96,batch=2)


def test_legacy_native_control_without_topology_metadata(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    control=MossImageControl(CONFIG,rank=2,conditioning_channels=4)
    path=tmp_path/'old_native.safetensors';control.save(path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    metadata.pop('moss_control_topology')
    values=load_file(str(path));save_file(values,str(path),metadata=metadata)
    loaded=MossImageControl.load(path,CONFIG)
    assert loaded.topology is None
    assert all(torch.equal(value.cpu(),loaded.state_dict()[key].cpu()) for key,value in control.state_dict().items())
