"""Expanded MOSS readout directions are trainable without a narrow output branch."""
import pytest
import torch
from core.models.moss_image.target_channel_io import fuse
from core.models.components.vae_registry import _pack_2x2
from moss_image_target_channel_io_test import make_model


@pytest.mark.parametrize('gaussian',[False,True])
def test_source_output_complement_receives_gradient_and_updates(gaussian):
    torch.manual_seed(140)
    old,new=3,7
    model,_,_=make_model(old,new,gaussian)
    with torch.no_grad():
        model.video_embedder.weight[:,old*4:].zero_()
        model.final_linear_video.weight[old*4:].zero_()
    source_map=model.vae_latent_bridge.output.projection.weight.detach().double()[:,:old,1,1]
    u,s,_=torch.linalg.svd(source_map,full_matrices=True)
    assert (s>1e-8).all()
    complement=u[:,old:]
    fuse(model,model.vae_latent_bridge)
    head=model.final_linear_video.weight
    project=lambda value:torch.einsum('cn,cpd->npd',complement,value.double().reshape(new,4,-1))
    torch.testing.assert_close(project(head.detach()),torch.zeros(4,4,model.config.dim,dtype=torch.float64),rtol=0,atol=2e-8)
    x=_pack_2x2(torch.randn(2,new,8,12))
    prediction=model(x,torch.tensor([230.,710.]),torch.randn(2,5,16)).sample
    desired=torch.randn_like(prediction)
    (prediction-desired).square().mean().backward()
    gradient=project(head.grad)
    assert torch.isfinite(gradient).all() and (gradient.square().sum((1,2))>1e-10).all()
    before=head.detach().clone()
    with torch.no_grad():head.add_(head.grad,alpha=-.01)
    torch.testing.assert_close(project(head.detach()-before),-.01*gradient,rtol=2e-3,atol=2e-8)
    assert (project(head.detach()).square().sum((1,2))>1e-14).all()
