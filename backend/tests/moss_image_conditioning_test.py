"""MOSS codec ordering and unpadded conditioner contracts against upstream."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import BatchEncoding

from core.models.moss_image.conditioning import pack_latents, unpack_latents, encode_prompts
from core.models.moss_image.vendor.pipeline_moss_image import MOSSImagePipeline


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_codec_normalization_matches_official_packed_order(dtype):
    generator = torch.Generator().manual_seed(444)
    vae = SimpleNamespace(bn=SimpleNamespace(running_mean=torch.randn(12,generator=generator),
                         running_var=torch.rand(12,generator=generator)+.2),
                         config=SimpleNamespace(batch_norm_eps=1e-4))
    raw = torch.randn(2,3,4,6,generator=generator).to(dtype).requires_grad_(True)
    b,c,h,w = raw.shape
    official_pack = raw.reshape(b,c,h//2,2,w//2,2).permute(0,1,3,5,2,4).reshape(b,c*4,h//2,w//2)
    mean = vae.bn.running_mean.to(raw).view(1,-1,1,1)
    std = (vae.bn.running_var+vae.config.batch_norm_eps).sqrt().to(raw).view(1,-1,1,1)
    expected = (official_pack-mean)/std
    packed = pack_latents(raw,vae)
    assert torch.equal(packed,expected)
    restored = unpack_latents(packed,vae)
    official_raw = (packed*std+mean).reshape(b,c,2,2,h//2,w//2).permute(0,1,4,2,5,3).reshape(b,c,h,w)
    assert torch.equal(restored,official_raw)
    torch.testing.assert_close(restored,raw,rtol=0,atol=.02 if dtype==torch.bfloat16 else 5e-7)
    restored.float().square().mean().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.abs().sum()>0


class Tokenizer:
    def __init__(self):self.calls=[]
    def apply_chat_template(self,messages,**kwargs):
        self.calls.append((messages,kwargs))
        return messages[0]['content']
    def __call__(self,value,**kwargs):
        ids=torch.arange(1,min(len(value)+1,kwargs['max_length'])+1).reshape(1,-1)
        return BatchEncoding(dict(input_ids=ids,attention_mask=torch.ones_like(ids)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(32,8)
        self.lengths=[]
    def forward(self,input_ids,attention_mask,**kwargs):
        assert kwargs==dict(use_cache=False,return_dict=True)
        assert attention_mask.all()
        self.lengths.append(input_ids.shape[1])
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_unpadded_thinking_template_matches_upstream_and_retains_gradients():
    encoder,tokenizer=Encoder(),Tokenizer()
    prompts=['a','long prompt']
    reference_owner=SimpleNamespace(text_encoder=encoder,tokenizer=tokenizer,_execution_device='cpu')
    expected,expected_mask=MOSSImagePipeline.encode_prompt(reference_owner,prompts,7)
    encoder.lengths.clear()
    actual,mask=encode_prompts(encoder,tokenizer,prompts,device='cpu',max_sequence_length=7)
    assert encoder.lengths==[2,7]
    assert torch.equal(actual,expected) and torch.equal(mask,expected_mask)
    assert not actual.requires_grad
    for messages,kwargs in tokenizer.calls:
        assert messages[0]['role']=='user'
        assert kwargs==dict(tokenize=False,add_generation_prompt=True,enable_thinking=True)
    learned,_=encode_prompts(encoder,tokenizer,prompts,device='cpu',max_sequence_length=7,requires_grad=True)
    learned.square().mean().backward()
    assert encoder.embedding.weight.grad.abs().sum()>0


@pytest.mark.parametrize('prompts,length',[([],20),([1],20),(['a'],0),(['a'],4097),(['a'],True)])
def test_bad_prompt_contract_refused(prompts,length):
    with pytest.raises(ValueError):
        encode_prompts(Encoder(),Tokenizer(),prompts,device='cpu',max_sequence_length=length)


def test_bad_codec_shapes_refused():
    vae=SimpleNamespace(bn=SimpleNamespace(running_mean=torch.zeros(12)))
    with pytest.raises(ValueError):pack_latents(torch.zeros(1,3,3,4),vae)
    with pytest.raises(ValueError):unpack_latents(torch.zeros(1,8,2,2),vae)


def test_actual_flux2_vae_encode_decode_and_gradient():
    from diffusers import AutoencoderKLFlux2
    from core.models.moss_image.conditioning import encode_images, decode_latents
    torch.manual_seed(145)
    vae=AutoencoderKLFlux2(in_channels=3,out_channels=3,
        down_block_types=('DownEncoderBlock2D',)*4,up_block_types=('UpDecoderBlock2D',)*4,
        block_out_channels=(8,8,8,8),decoder_block_out_channels=(8,8,8,8),
        layers_per_block=1,latent_channels=2,norm_num_groups=8,sample_size=32).eval()
    images=torch.randn(1,3,32,48)
    mode=encode_images(vae,images,sample=False)
    assert mode.shape==(1,8,2,3)
    raw=vae.encode(images).latent_dist.mode()
    assert torch.equal(mode,pack_latents(raw,vae))
    first=encode_images(vae,images,generator=torch.Generator().manual_seed(9))
    second=encode_images(vae,images,generator=torch.Generator().manual_seed(9))
    assert torch.equal(first,second) and not torch.equal(mode,first)
    packed=mode.detach().requires_grad_(True)
    decoded=decode_latents(vae,packed)
    expected=vae.decode(unpack_latents(packed,vae),return_dict=False)[0]
    assert decoded.shape==images.shape and torch.equal(decoded,expected)
    decoded.square().mean().backward()
    assert packed.grad.abs().sum()>0 and torch.isfinite(packed.grad).all()
