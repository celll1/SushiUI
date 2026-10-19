"""Equivalent explicit spatial dimensionality is accepted by codec conversion."""
import pytest
import torch
from moss_image_native_io_hidden_grid_test import direct
from core.models.moss_image.native_io_conversion import convert


@pytest.mark.parametrize('explicit',['alignment','topology','both'])
def test_hidden_grid_explicit_two_dimensions_is_canonical(explicit):
    model=direct()
    if explicit in ('alignment','both'):model.vae_latent_bridge.declaration['hidden_grid']['dimensions']=2
    if explicit in ('topology','both'):
        model._residual_unet_spec=dict(model._residual_unet_spec,parent_grid=dict(model._residual_unet_spec['parent_grid'],dimensions=2))
    report=convert(model)
    assert report['structure']['parent_io']['alignment']['hidden_grid']['target_stride']==32
    assert torch.isfinite(model(torch.randn(1,20,4,6),torch.tensor([400.]),torch.randn(1,5,16)).sample).all()
    assert not torch.cuda.is_initialized()
