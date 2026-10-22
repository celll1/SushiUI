"""Independent MOSS flow objective, native timestep units and shared MNT noise."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.training.arch.base_arch import TrainStepContext
from core.training.ops.moss_image_ops import train_step
from moss_image_native_test import CONFIG,inputs


@pytest.mark.parametrize('weight',[0.,.3,1.])
def test_native_training_objective_and_gradients_match_manual_reference(weight):
    torch.manual_seed(18)
    model=MOSSImageTransformer(**CONFIG)
    reference=deepcopy(model)
    clean,_,text=inputs(batch=3)
    noise=torch.randn_like(clean)
    sigma=torch.tensor([0.,.4,1.])
    mask=torch.ones(3,5,dtype=torch.bool)
    mask[1,3:]=False
    trainer=SimpleNamespace(transformer=model,device='cpu',training_dtype=torch.float32,
        mixed_precision=False,reconstruction_loss_weight=weight,_active_mnt_noise=noise,
        _collect_concept_sample_loss=True,config={})
    ctx=TrainStepContext(latents=clean,text_embeddings=text,attention_mask=mask,timesteps=sigma)
    loss,pred,recon=train_step(trainer,ctx)
    fraction=sigma[:,None,None,None]
    noisy=(1-fraction)*clean+fraction*noise
    prediction=reference(noisy,sigma*1000,text,mask).sample
    expected_pred=(prediction-(noise-clean)).square().mean()
    expected_recon=(noisy-fraction*prediction-clean).square().mean()
    expected=(1-weight)*expected_pred+weight*expected_recon
    torch.testing.assert_close(loss,expected,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(pred,expected_pred,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(recon,expected_recon,atol=1e-6,rtol=1e-6)
    loss.backward();expected.backward()
    for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-6)
    assert trainer._pending_concept_sample_loss.shape==(3,)
    torch.testing.assert_close(trainer._pending_concept_sample_loss.mean(),loss.detach())


@pytest.mark.parametrize('sigma',[torch.tensor([float('nan')]),torch.tensor([-0.1]),torch.tensor([1.1]),torch.tensor([[.5]])])
def test_invalid_training_noise_fraction_refused(sigma):
    model=MOSSImageTransformer(**CONFIG)
    x,_,text=inputs()
    trainer=SimpleNamespace(transformer=model,device='cpu')
    with pytest.raises(ValueError,match='timesteps'):
        train_step(trainer,TrainStepContext(latents=x,text_embeddings=text,timesteps=sigma))


def test_training_encoding_seams_match_shared_codec_and_conditioner(tmp_path):
    from moss_image_loader_test import saved_components
    from core.training.ops.moss_image_ops import encode_prompt,vae_encode,vae_decode
    from core.models.moss_image.conditioning import encode_prompts,encode_images
    components=saved_components(tmp_path)
    trainer=SimpleNamespace(**components,config={})
    embeddings,mask=encode_prompt(trainer,'a cat')
    reference,reference_mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],
        device='cpu',max_sequence_length=4096)
    assert torch.equal(embeddings,reference) and torch.equal(mask,reference_mask[0])
    assert embeddings.device.type=='cpu' and not embeddings.requires_grad
    pixels=torch.randn(1,3,32,48)
    torch.manual_seed(8);encoded=vae_encode(trainer,pixels)
    torch.manual_seed(8);reference=encode_images(trainer.vae,pixels)
    assert torch.equal(encoded,reference)
    latent=encoded.detach().requires_grad_(True)
    decoded=vae_decode(trainer,latent)
    assert decoded.shape==pixels.shape and torch.isfinite(decoded).all()
    decoded.square().mean().backward()
    assert latent.grad is not None and torch.isfinite(latent.grad).all() and latent.grad.abs().sum()>0
