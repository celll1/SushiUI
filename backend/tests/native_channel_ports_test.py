"""Fresh Qwen/Ming setup uses the common native-width calibration port."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('architecture',['qwen_image_21','ming_image_01'])
@pytest.mark.parametrize('channels',[3,20])
@pytest.mark.parametrize('tokens',['target_native','preserve_nd'])
def test_fresh_configure_calibrate_and_train(architecture,channels,tokens,tmp_path):
    from diffusers import AutoencoderKL
    from core.models.components.latent_adapter import PairedSpatialCalibration,SpatialAlignmentPair
    def codec(count,blocks):
        return AutoencoderKL(in_channels=3,out_channels=3,latent_channels=count,
            block_out_channels=(4,)*blocks,down_block_types=('DownEncoderBlock2D',)*blocks,
            up_block_types=('UpDecoderBlock2D',)*blocks,norm_num_groups=1,scaling_factor=.7)
    target=codec(channels,5);target.save_pretrained(tmp_path/'codec')
    if architecture=='qwen_image_21':
        from qwen_vae_alignment_test import model as make_model,forward
        model=make_model();old=8
    else:
        from core.models.ming_image_01.model_definition import create_transformer
        from ming_image_01_rewiring_test import config
        model=create_transformer(config('zero_masked'),device='cpu',dtype=torch.float32);old=16
    trainer=SimpleNamespace(transformer=model,vae=codec(old,5 if old==8 else 4),
        config=dict(training_method='full_finetune',vae_swap_source=f'file:{tmp_path/"codec"}',
            vae_swap_token_policy=tokens,vae_swap_channel_policy='target'),
        weight_dtype=torch.float32,vae_dtype=torch.float32)
    if architecture=='qwen_image_21':
        from core.models.qwen_image_21.vae_alignment import configure_swap
        configure_swap(trainer,{})
    else:
        from core.models.ming_image_01.vae_alignment import configure_swap
        trainer.ming_image_01_components=SimpleNamespace(vae=trainer.vae)
        configure_swap(trainer)
    pair=model.vae_latent_bridge
    assert pair.declaration['channel_io']=='native_channel_basis_v1'
    assert pair.input.target_channels==pair.output.source_channels==channels
    fit=PairedSpatialCalibration(pair,ridge=.01)
    for i in range(2):fit.add(torch.randn(1,old,1,8,12),torch.randn(1,channels,1,8,12))
    fit.finish()
    if getattr(pair,'noise_prior',None) is not None:
        pair.noise_prior.capture([torch.randn(1,channels,8,12) for _ in range(2)])
    assert pair.ready
    restored=SpatialAlignmentPair(pair.declaration);restored.load_state_dict(pair.state_dict(),strict=True)
    assert restored.ready
    if architecture=='qwen_image_21':
        _,output=forward(model,channels)
        output.square().mean().backward()
    else:
        from core.models.ming_image_01.training import flow_loss
        from core.models.ming_image_01.conditioning import MingConditioning
        clean=torch.randn(1,channels,1,8,8)
        conditioning=MingConditioning(torch.randn(1,3,8),torch.randn(1,2,24))
        result=flow_loss(model,clean=clean,noise=torch.randn_like(clean),sigma=torch.tensor([.4]),
            conditioning=conditioning,frame_weights=torch.ones(1,1))
        result.loss.backward()
        output=result.prediction
    assert torch.isfinite(output).all()
    for bridge in (pair.input,pair.output):
        assert bridge.projection.weight.grad is not None
        assert torch.isfinite(bridge.projection.weight.grad).all()
