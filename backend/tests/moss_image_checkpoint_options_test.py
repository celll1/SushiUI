"""Selective native-block checkpointing preserves all grids and gradients."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from moss_image_native_test import CONFIG


def model(profile):
    result=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(torch.get_default_device()).train()
    if profile=='residual':
        from moss_image_training_public_test import topology
        restore_topology(result,topology(result))
        with torch.no_grad():result.rewiring_preservation.regions['middle'].gate.fill_(.6)
    elif profile=='parent':
        from moss_image_parent_grid_test import parent_spec
        restore_topology(result,parent_spec(result))
        with torch.no_grad():result.parent_token_io.features.fine_input.weight.normal_(std=.01)
    return result


@pytest.mark.parametrize('policy',['prefix','token_grid'])
@pytest.mark.parametrize('profile',['native','residual','parent'])
@pytest.mark.parametrize('limit',[None,0,2,4])
@pytest.mark.parametrize('enabled',[False,True])
def test_selective_checkpoint_gradients_and_replay(profile,limit,enabled,policy,monkeypatch):
    import torch.utils.checkpoint as checkpoint
    torch.manual_seed(47)
    actual=model(profile);expected=model(profile)
    expected.load_state_dict(actual.state_dict())
    if enabled:actual.enable_gradient_checkpointing()
    actual._training_gradient_checkpointing_blocks=4 if limit is None else limit
    actual._training_gradient_checkpointing_policy=policy
    calls=[];original=checkpoint.checkpoint
    indices={id(layer):index for index,layer in enumerate(actual.layers)}
    def record(function,*args,**kwargs):
        assert kwargs['use_reentrant'] is False
        calls.append(indices[id(function)])
        return original(function,*args,**kwargs)
    monkeypatch.setattr(checkpoint,'checkpoint',record)
    x=torch.randn(2,8,4,6);time=torch.tensor([300.,700.]);text=torch.randn(2,5,16)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]])
    baseline=expected(x,time,text,mask).sample
    output=actual(x,time,text,mask).sample
    torch.testing.assert_close(output,baseline,atol=0,rtol=0)
    count=4 if limit is None else limit
    from core.rewiring.checkpoint_policy import checkpoint_indices
    selected=checkpoint_indices(4,count,getattr(actual,'_residual_unet_spec',None),policy=policy)
    if profile=='residual' and count==2 and policy=='token_grid':assert selected==(0,3)
    wanted=(list(selected)+[index for index in (1,2) if index in selected] if profile=='residual' else list(selected)) if enabled else []
    assert sorted(calls)==sorted(wanted*2)
    baseline.square().mean().backward();output.square().mean().backward()
    for (name,a),(other,b) in zip(actual.named_parameters(),expected.named_parameters()):
        assert name==other
        if b.grad is None:assert a.grad is None
        else:torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-5)
    actual.eval();assert not actual._should_checkpoint_block(0)
    actual.train();actual.disable_gradient_checkpointing();assert not actual._should_checkpoint_block(0)


@pytest.mark.parametrize('value',[True,False,1.5,-1,5])
def test_checkpoint_limit_rejects_invalid_raw_values(value):
    from core.models.moss_image.training_options import checkpoint_block_count
    with pytest.raises(ValueError,match='dit_gradient_checkpointing_blocks'):
        checkpoint_block_count({'dit_gradient_checkpointing_blocks':value},4)


def test_checkpoint_limit_validates_artifact_depth_before_load(tmp_path):
    from moss_image_training_public_test import package
    from core.models.moss_image.training_options import preflight_training
    package(tmp_path)
    with pytest.raises(ValueError,match='dit_gradient_checkpointing_blocks'):
        preflight_training(dict(model_path=str(tmp_path/'base'),dit_gradient_checkpointing_blocks=5),method='lora')


def test_selective_checkpoint_shared_parent_lora(tmp_path):
    from moss_image_parent_lora_test import test_parent_lora_updates_previews_generation_and_base_identity
    test_parent_lora_updates_previews_generation_and_base_identity(tmp_path,True,checkpoint_blocks=2)


def test_selective_checkpoint_public_http_and_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',unet=True,parent=True,checkpoint_blocks=2)
