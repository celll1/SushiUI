"""The scratch control inherits text conditioning, never pretrained image weights."""
import torch
from examples.anima_random_native_control import initialize
from core.models.anima.anima_models import Anima


def source():
    return Anima(max_img_h=64,max_img_w=64,max_frames=1,in_channels=3,out_channels=3,
        model_channels=32,num_blocks=2,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=16,
        adaln_lora_dim=8,use_llm_adapter=False)


def test_seeded_native_initialization_excludes_source_image_weights():
    old=source()
    old.use_llm_adapter=True
    old.llm_adapter=torch.nn.Linear(16,16)
    old.vae_latent_bridge=torch.nn.Linear(3,7)
    before=old.llm_adapter.weight.detach().clone()
    rng=torch.get_rng_state()
    a=initialize(old,7,123);b=initialize(old,7,123);c=initialize(old,7,124)
    assert torch.equal(rng,torch.get_rng_state())
    assert a.in_channels==a.out_channels==7
    assert a.x_embedder.proj[1].in_features==32 and a.final_layer.linear.out_features==28
    assert not hasattr(a,'vae_latent_bridge') and not hasattr(a,'_residual_unet_spec')
    assert a.llm_adapter is old.llm_adapter
    assert torch.equal(a.llm_adapter.weight,before)
    assert all(not p.requires_grad for p in a.llm_adapter.parameters())
    assert torch.equal(a.blocks[0].self_attn.q_proj.weight,b.blocks[0].self_attn.q_proj.weight)
    assert not torch.equal(a.blocks[0].self_attn.q_proj.weight,c.blocks[0].self_attn.q_proj.weight)
    assert not torch.equal(a.blocks[0].self_attn.q_proj.weight,old.blocks[0].self_attn.q_proj.weight)


def test_native_random_model_trains_without_codec_bridges():
    model=initialize(source(),7,123).train()
    x=torch.randn(1,7,1,8,12)
    result=model(x,torch.tensor([.25]),torch.randn(1,5,16),padding_mask=torch.zeros(1,1,8,12))
    assert result.shape==x.shape and torch.isfinite(result).all()
    (result-torch.randn_like(result)).square().mean().backward()
    for p in (model.x_embedder.proj[1].weight,model.final_layer.linear.weight,model.blocks[0].self_attn.q_proj.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
