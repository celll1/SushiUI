"""CPU copy simulations verify cache-key guards; physical upload remains a GPU gate."""
import gc
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from core.training.encoder_reuse import (
    EncoderReuseCache,_UploadedInputFingerprint,_pixel_digest,reuse_vae_posterior,stage_vae_input,
)


def test_fingerprint_accepts_only_unchanged_copy_and_singleton_views():
    host=torch.arange(48,dtype=torch.float32).reshape(1,3,4,4)
    copied=host.clone();fingerprint=_UploadedInputFingerprint(copied,_pixel_digest(host))
    host.add_(9)
    assert fingerprint.for_pixels(copied)==_pixel_digest(copied)
    assert fingerprint.for_pixels(copied.unsqueeze(2))==_pixel_digest(copied.unsqueeze(2))
    assert fingerprint.for_pixels(copied.clone()) is None
    assert fingerprint.for_pixels(copied.transpose(2,3)) is None
    assert fingerprint.for_pixels(copied[:,:,1:]) is None
    assert fingerprint.for_pixels(copied.view(torch.int32)) is None
    copied.unsqueeze(2).add_(1)
    assert fingerprint.for_pixels(copied) is None
    del copied;gc.collect()
    assert fingerprint.for_pixels(host) is None


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_cpu_stage_uses_existing_copy_and_digest_fallback(dtype):
    pixels=torch.randn(1,3,4,4)
    staged,fingerprint=stage_vae_input(pixels,device='cpu',dtype=dtype,cache_key=True)
    assert fingerprint is None
    torch.testing.assert_close(staged,pixels.to(dtype=dtype),rtol=0,atol=0)


def test_simulated_fp32_upload_binds_before_host_mutation(monkeypatch):
    original=torch.Tensor.to
    def copy(tensor,*args,**kwargs):
        if str(kwargs.get('device','')).startswith('cuda'):return tensor.clone()
        return original(tensor,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'to',copy)
    host=torch.randn(1,3,4,4)
    uploaded,fingerprint=stage_vae_input(host,device='cuda:0',dtype=torch.float32,cache_key=True)
    host.numpy().fill(3)
    assert fingerprint.for_pixels(uploaded)==_pixel_digest(uploaded)
    assert not torch.cuda.is_initialized()


class Codec(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.ones(1),requires_grad=False);self.calls=0;self.eval()
    def encode(self,pixels):
        self.calls+=1
        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(torch.cat([pixels*self.weight,torch.zeros_like(pixels)],1)))


@pytest.mark.parametrize('frame',[False,True])
def test_prepared_and_actual_keys_posterior_samples_and_rng_match(frame):
    codec=Codec();owners=[SimpleNamespace(_latent_encoding_mode='swap_onthefly',_encoder_reuse_cache=EncoderReuseCache(8192)) for _ in range(2)]
    input_tensor=torch.randn(1,3,4,4)
    if frame:input_tensor=input_tensor.unsqueeze(2)
    start=torch.get_rng_state();outputs=[]
    for index,owner in enumerate(owners):
        torch.set_rng_state(start);values=[]
        for _ in range(3):
            copied=input_tensor.clone()
            fingerprint=_UploadedInputFingerprint(copied,_pixel_digest(input_tensor)) if index else None
            with reuse_vae_posterior(owner,codec,input_fingerprint=fingerprint):
                values.append(codec.encode(copied).latent_dist.sample())
        outputs.append((values,torch.get_rng_state(),list(owner._encoder_reuse_cache.entries)))
    for old,new in zip(outputs[0][0],outputs[1][0]):torch.testing.assert_close(old,new,rtol=0,atol=0)
    assert torch.equal(outputs[0][1],outputs[1][1]) and outputs[0][2]==outputs[1][2]
    assert codec.calls==2
    assert not torch.equal(outputs[1][0][0],outputs[1][0][1])


def test_keyword_encode_keeps_native_bypass_without_extra_producer_scan(monkeypatch):
    from core.training import encoder_reuse
    calls=[];original=encoder_reuse.producer_identity
    def identify(module):calls.append(module);return original(module)
    monkeypatch.setattr(encoder_reuse,'producer_identity',identify)
    class Native(Codec):
        def encode(self,pixels,**kwargs):
            assert kwargs=={'native_option':True}
            return super().encode(pixels)
    codec=Native();owner=SimpleNamespace(_latent_encoding_mode='swap_onthefly')
    with reuse_vae_posterior(owner,codec):codec.encode(torch.zeros(1,3,4,4),native_option=True)
    assert len(calls)==1 and codec.calls==1


def test_channels_last_upload_view_uses_the_same_contiguous_digest():
    host=torch.randn(1,7,5,3).permute(0,3,1,2)
    assert not host.is_contiguous()
    copied=host.clone();fingerprint=_UploadedInputFingerprint(copied,_pixel_digest(host))
    assert fingerprint.for_pixels(copied)==_pixel_digest(copied)
    assert fingerprint.for_pixels(copied.unsqueeze(2))==_pixel_digest(copied.unsqueeze(2))
    assert fingerprint.for_pixels(copied.contiguous()) is None
