"""Fresh target-channel swaps cannot publish an uncalibrated or R-bearing head."""
import weakref

import pytest
import torch


@pytest.mark.parametrize('gaussian', [False, True])
@pytest.mark.parametrize('lifted', [False, True])
def test_fresh_clean_fit_in_place_no_R_and_normal_reload(gaussian, lifted):
    from core.models.anima.anima_models import Anima
    from core.models.components.latent_io import resize_latent_io
    from core.models.components.wiring import ANIMA_LATENT_IO
    from core.models.components.spatial_swap import install, artifact_metadata
    from core.models.components.vae_alignment import SpatialLatentBridge
    from backend.tests.latent_adapter_contract_test import declaration
    from core.models.anima.fresh_clean_io import fit_readout
    model = Anima(max_img_h=64,max_img_w=64,max_frames=8,in_channels=3,out_channels=3,
        model_channels=64,num_blocks=3,num_heads=4,crossattn_emb_channels=16,
        use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False).eval()
    e, l = model.x_embedder.proj[1].weight.detach().clone(), model.final_layer.linear.weight.detach().clone()
    value = dict(declaration(3,7), channel_io='target_channels_v1', output_prediction='sample_v1')
    if gaussian:
        from core.models.components.gaussian_alignment import POLICY
        from core.models.components.latent_adapter import NOISE_ESTIMATE, NOISE_OUTPUT_ESTIMATE
        value.update(version=2, noise_policy=POLICY, noise_estimate=NOISE_ESTIMATE,
                     noise_output=NOISE_OUTPUT_ESTIMATE, output_noise_disabled=True)
    resize_latent_io(model, ANIMA_LATENT_IO, 7)
    install(model, value)
    pair = model.vae_latent_bridge
    pair._pending_clean_initialization = True
    pair._source_weights, pair._model_ref = (e,l), weakref.ref(model)
    incoming, outgoing = SpatialLatentBridge(7,3), SpatialLatentBridge(3,7)
    for bridge in (incoming,outgoing):
        bridge.initialize(torch.randn(bridge.source_channels*9,bridge.target_channels)*.02,
                          torch.zeros(bridge.target_channels))
    pair.initialize_from_pair(incoming,outgoing)
    if gaussian:
        pair.noise_prior.capture([torch.randn(1,7,8,12) for _ in range(2)])
    if lifted:
        from core.models.anima.token_lift import ParentTokenLift
        model.token_lift_io = ParentTokenLift(7,64)
    ids = {id(p) for p in model.parameters()}
    assert not pair.ready and not hasattr(pair,'output_noise')
    with pytest.raises(ValueError, match='uncalibrated'):
        artifact_metadata(model)
    x, c = torch.randn(1,7,1,8,12), torch.randn(1,3,16)
    examples = [(x,torch.tensor([s]),c) for s in (.05,.25,.5,.75,1.)]
    def forward(network,state,sigma,condition):
        return network(state,sigma,condition,padding_mask=state.new_zeros(1,1,8,12))
    report = fit_readout(model,examples,forward,ridge=.01)
    assert report['output_R'] is False and pair.ready
    assert {id(p) for p in model.parameters()} == ids
    assert not hasattr(pair,'_clean_source_residual') and not hasattr(pair,'output_noise')
    q = model(x,torch.tensor([0.]),c,padding_mask=x.new_zeros(1,1,8,12),return_clean_prediction=True)
    assert q.shape == x.shape and torch.isfinite(q).all()
    q.square().mean().backward()
    assert model.final_layer.linear.weight.grad.abs().sum() > 0
    metadata = artifact_metadata(model)
    assert 'sample_v1' in metadata['component.vae.alignment']
    restored = type(pair)(pair.declaration,64,2)
    restored.load_state_dict(pair.state_dict(),strict=True)
    assert restored.ready and not hasattr(restored,'output_noise')
