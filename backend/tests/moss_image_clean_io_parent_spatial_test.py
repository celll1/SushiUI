"""Exact legacy Parent spatial/noise folding and transactional clean fitting."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.clean_io_legacy import target_input
from core.models.moss_image.native_io_calibration import prediction
from core.models.moss_image.clean_io_conversion import calibrate
from moss_image_clean_io_legacy_test import model
from moss_image_native_io_parent_test import parent
from moss_image_native_io_structure_test import cases


@pytest.mark.parametrize('old,new,gaussian',[(3,5,False),(5,3,False),(4,4,False),(3,5,True),(4,4,True)])
@pytest.mark.parametrize('factor',[2,3])
def test_full_parent_fold_preserves_outputs_state_gradients_and_rng(old,new,gaussian,factor):
    torch.manual_seed(221)
    value=parent(model(old,new,gaussian,summary=True,bias=True),factor,hybrid=True).eval()
    item=cases(value,222)[0];item['timestep']=torch.tensor([0.])
    old_phase=value.parent_token_io.features.phase
    old_weights={name:parameter.clone() for name,parameter in value.named_parameters() if name.startswith(('layers.','rewiring_'))}
    before=[]
    for sigma in (0.,.37,1.):
        state=item['state'].detach().clone().requires_grad_(True)
        sample=prediction(value,dict(item,state=state,timestep=torch.tensor([sigma*1000])))
        grad=torch.autograd.grad(sample.square().mean(),state)[0]
        before.append((sample.detach(),grad))
    rng=torch.get_rng_state().clone()
    with target_input(value) as receipt:
        assert receipt['parent_input']=='spatial_v1'
        assert value.parent_token_io.features.phase is old_phase
        for sigma,(expected,gradient) in zip((0.,.37,1.),before):
            state=item['state'].detach().clone().requires_grad_(True)
            sample=prediction(value,dict(item,state=state,timestep=torch.tensor([sigma*1000])))
            grad=torch.autograd.grad(sample.square().mean(),state)[0]
            torch.testing.assert_close(sample,expected,rtol=8e-5,atol=8e-5)
            torch.testing.assert_close(grad,gradient,rtol=2e-4,atol=2e-4)
    assert torch.equal(torch.get_rng_state(),rng)
    for name,weight in old_weights.items():torch.testing.assert_close(dict(value.named_parameters())[name],weight,rtol=0,atol=0)


@pytest.mark.parametrize('phase',['teacher_capture','readout_fit','validation_fitted'])
def test_parent_cancel_restores_original_modules_hooks_and_predictions(phase):
    torch.manual_seed(223);value=parent(model(4,4,True),2,hybrid=True).eval()
    training=cases(value,224);validation=cases(value,225)
    original=dict(value.named_parameters());weights=deepcopy(value.state_dict());spec=value._residual_unet_spec
    with torch.no_grad():expected=prediction(value,validation[0])
    def progress(event):
        if event['phase']==phase:raise RuntimeError('cancel-spatial-parent')
    with pytest.raises(RuntimeError,match='cancel-spatial-parent'):calibrate(value,training,validation,ridge=.01,progress=progress)
    assert value._residual_unet_spec is spec
    assert all(dict(value.named_parameters())[name] is parameter for name,parameter in original.items())
    assert all(torch.equal(value.state_dict()[name],weight) for name,weight in weights.items())
    with torch.no_grad():torch.testing.assert_close(prediction(value,validation[0]),expected,rtol=0,atol=0)
    assert len(value._parent_grid_hooks)==5
