"""Native readout calibration follows codec geometry and prediction convention."""
import pytest
import torch

from core.models.components.native_io_calibration import (
    CleanReadoutCalibration, NativeImageReadout, RidgeProjection,
    clean_from_prediction, output_features,
)
from backend.tests.latent_adapter_contract_test import declaration


@pytest.mark.parametrize('channels,scale,patch,order,pack',[
    (3,3,1,'inner',1),(4,8,2,'outer',1),(16,8,3,'inner',1),
    (64,16,2,'inner',1),(96,32,2,'outer',2),
])
def test_native_geometry_and_exact_phase_order(channels,scale,patch,order,pack):
    record=declaration(16,channels,scale)
    if pack==2:record.update(norm='batchnorm',norm_pack=2)
    layout=NativeImageReadout.from_alignment(record,patch=patch,channel_order=order)
    height,width=scale*patch*4,scale*patch*6
    shape=layout.state_shape(height,width,batch=2)
    assert shape==(2,channels,1,patch*4,patch*6)
    state=torch.arange(torch.tensor(shape).prod()).reshape(shape)
    actual=layout.pack(state)
    expected=[]
    for image in state[:,:,0]:
        for y in range(0,patch*4,patch):
            for x in range(0,patch*6,patch):
                tile=image[:,y:y+patch,x:x+patch]
                expected.append((tile.permute(1,2,0) if order=='inner' else tile).reshape(-1))
    assert torch.equal(actual,torch.stack(expected))
    assert torch.equal(actual,layout.pack(state[:,:,0]))
    assert actual.shape[-1]==layout.features==patch*patch*channels
    with pytest.raises(ValueError,match='channels'):
        layout.pack(torch.zeros(1,channels+1,8,12))
    with pytest.raises(ValueError,match='compression'):
        layout.state_shape(height+1,width)


@pytest.mark.parametrize('kind',['sample','x0','epsilon','v','eps_minus_x0','x0_minus_eps'])
@pytest.mark.parametrize('frame_axis',[False,True])
def test_clean_targets_from_actual_source_prediction_convention(kind,frame_axis):
    torch.manual_seed(11)
    clean,noise=torch.randn(2,7,4,6),torch.randn(2,7,4,6)
    if frame_axis:clean,noise=clean[:,:,None],noise[:,:,None]
    sigma=torch.tensor([.25,.75])
    alpha=torch.sqrt(1-sigma.square()) if kind=='v' else 1-sigma
    s=sigma.reshape(-1,*([1]*(clean.ndim-1)))
    a=alpha.reshape(-1,*([1]*(clean.ndim-1)))
    state=a*clean+s*noise
    prediction={'sample':clean,'x0':clean,'epsilon':noise,'v':a*noise-s*clean,
        'eps_minus_x0':noise-clean,'x0_minus_eps':clean-noise}[kind]
    actual=clean_from_prediction(state,prediction,sigma,kind=kind,alpha=alpha)
    torch.testing.assert_close(actual,clean,atol=8e-7,rtol=1e-6)


def test_clean_calibration_matches_original_normal_equations_exactly():
    torch.manual_seed(171)
    layout=NativeImageReadout(7,16,2,'inner')
    hidden=torch.randn(2,1,4,6,8)
    state,prediction=torch.randn(2,7,1,8,12),torch.randn(2,7,1,8,12)
    sigma=.25
    fit=CleanReadoutCalibration(layout)
    fit.add(hidden,state,prediction,sigma,kind='eps_minus_x0')
    actual=fit.finish(.01)
    features=torch.cat((hidden,sigma*hidden),-1).reshape(-1,16).double()
    target=output_features(state-sigma*prediction).double()
    gram=features.T@features
    expected=torch.linalg.solve(gram+torch.eye(16,dtype=torch.float64)*(.01*gram.diag().mean()),features.T@target).T
    assert torch.equal(actual,expected)


def test_clean_calibration_accepts_batched_sigma_and_declared_output_order():
    torch.manual_seed(19)
    layout=NativeImageReadout(3,8,1,'outer')
    fit=CleanReadoutCalibration(layout)
    for sigma in (torch.tensor([0.,.5]),torch.tensor([.25,1.])):
        hidden=torch.randn(2,4,6,5)
        state,prediction=torch.randn(2,3,4,6),torch.randn(2,3,4,6)
        fit.add(hidden,state,prediction,sigma,kind='sample')
    weight=fit.finish(.01)
    assert weight.shape==(3,10) and torch.isfinite(weight).all()


@pytest.mark.parametrize('kind,alpha,sigma,message',[
    ('epsilon',None,.5,'actual alpha'),('epsilon',0.,1.,'undefined'),
    ('v',0.,0.,'nonzero'),('eps_minus_x0',.8,.5,'alpha=1-sigma'),
    ('unknown',1.,.5,'Unknown'),('sample',None,-1.,'negative'),
])
def test_undefined_conversions_are_rejected(kind,alpha,sigma,message):
    state=torch.randn(2,3,4,6)
    with pytest.raises(ValueError,match=message):
        clean_from_prediction(state,state,sigma,kind=kind,alpha=alpha)


def test_calibration_rejects_changed_width_nonfinite_and_misaligned_states():
    fit=RidgeProjection()
    fit.add(torch.ones(2,3),torch.ones(2,4))
    with pytest.raises(ValueError,match='dimensions changed'):
        fit.add(torch.ones(2,5),torch.ones(2,4))
    with pytest.raises(ValueError,match='Invalid'):
        fit.add(torch.full((2,3),float('nan')),torch.ones(2,4))
    with pytest.raises(ValueError,match='patch-aligned'):
        output_features(torch.zeros(1,3,1,5,6),2)
    with pytest.raises(ValueError,match='independent image'):
        output_features(torch.zeros(1,3,2,4,6),2)
