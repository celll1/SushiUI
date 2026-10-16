"""Actual local MOSS/Qwen/FLUX.2 assembly and callable generation lifecycle."""
import json

import pytest
import torch
from diffusers import AutoencoderKLFlux2
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3_5Model

from core.models.moss_image.loader import load_components, component_paths
from core.models.moss_image.conditioning import encode_prompts, decode_latents
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.text import text_config
from moss_image_text_test import config as small_text_config


def saved_components(tmp_path):
    root=tmp_path/'base'
    transformer_dir=root/'transformer'
    shared=tmp_path/'shared'
    text_dir=shared/'text_encoder'
    for directory in (transformer_dir,text_dir):directory.mkdir(parents=True)
    config=dict(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,num_heads=2,
                num_layers=2,rope_base=10000.,text_dim=256)
    model=MOSSImageTransformer(**config)
    (transformer_dir/'config.json').write_text(json.dumps({**config,'_class_name':'MOSSImageTransformer'}))
    save_file(model.state_dict(),str(transformer_dir/'diffusion_pytorch_model.safetensors'))
    text_value=small_text_config()
    text_model=Qwen3_5Model(text_config(text_value))
    (text_dir/'config.json').write_text(json.dumps(text_value))
    save_file(text_model.state_dict(),str(text_dir/'model.safetensors'))
    tokenizer=Tokenizer(WordLevel({'[UNK]':0,'user':1,'assistant':2,'a':3,'cat':4},unk_token='[UNK]'))
    tokenizer.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]')
    tokenizer.chat_template="user {{ messages[0]['content'] }} assistant"
    tokenizer.save_pretrained(shared/'tokenizer')
    vae=AutoencoderKLFlux2(in_channels=3,out_channels=3,
        down_block_types=('DownEncoderBlock2D',)*4,up_block_types=('UpDecoderBlock2D',)*4,
        block_out_channels=(8,8,8,8),decoder_block_out_channels=(8,8,8,8),layers_per_block=1,
        latent_channels=2,norm_num_groups=8,sample_size=32)
    vae.save_pretrained(shared/'vae')
    return load_components(root,torch_dtype=torch.float32)


def test_actual_local_component_assembly_and_rgb_generation(tmp_path):
    components=saved_components(tmp_path)
    root=tmp_path/'base'
    transformer_dir=root/'transformer'
    assert components['model_type']=='moss_image'
    assert component_paths(transformer_dir)['root']==root
    positive,mask=encode_prompts(components['text_encoder'],components['tokenizer'],['a cat'],
                                device='cpu',max_sequence_length=32)
    negative,null_mask=encode_prompts(components['text_encoder'],components['tokenizer'],[''],
                                    device='cpu',max_sequence_length=32)
    previews=[]
    latent=sample_latents(components['transformer'],components['scheduler'],positive,mask,
        negative=negative,negative_mask=null_mask,height=32,width=48,steps=2,cfg=3.,
        generator=torch.Generator().manual_seed(14),uncond_skip_layers=[1],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,cancel_check=lambda:None,
        progress=lambda *values:previews.append(values))
    with torch.no_grad():rgb=decode_latents(components['vae'],latent)
    assert rgb.shape==(1,3,32,48) and torch.isfinite(rgb).all()
    assert len(previews)==2
    assert all(parameter.device.type=='cpu' for parameter in components['transformer'].parameters())
    assert not torch.cuda.is_initialized()


def test_container_and_missing_shared_components_refused(tmp_path):
    with pytest.raises(ValueError,match='Base/SFT package'):
        component_paths(tmp_path)
    (tmp_path/'transformer').mkdir()
    (tmp_path/'transformer/config.json').write_text('{}')
    with pytest.raises(ValueError,match='text encoder is missing'):
        component_paths(tmp_path)


def test_shared_asset_fetch_verifies_both_hash_contracts(tmp_path,monkeypatch):
    import hashlib
    import importlib.util
    import io
    import sys
    tools=__import__('pathlib').Path(__file__).resolve().parents[2]/'tools'
    monkeypatch.syspath_prepend(str(tools))
    spec=importlib.util.spec_from_file_location('moss_asset_tool',tools/'fetch_moss_image_components.py')
    tool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    repo,revision=tool.RELEASES['base']
    payloads={name:name.encode() for name in ('tokenizer/tokenizer_config.json','tokenizer/tokenizer.json',
        'tokenizer/chat_template.jinja','vae/config.json','vae/diffusion_pytorch_model.safetensors')}
    entries=[]
    for name,data in payloads.items():
        entry=dict(rfilename=name,size=len(data))
        if name.endswith('.safetensors'):entry['lfs']=dict(sha256=hashlib.sha256(data).hexdigest())
        else:entry['blobId']=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        entries.append(entry)
    api=f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true'
    responses={api:json.dumps(dict(sha=revision,siblings=entries)).encode()}
    responses.update({f'https://huggingface.co/{repo}/resolve/{revision}/{name}':data for name,data in payloads.items()})
    seen=[]
    def opener(url,**kwargs):
        seen.append(url)
        return io.BytesIO(responses[url])
    monkeypatch.setattr(tool.urllib.request,'urlopen',opener)
    monkeypatch.setattr(sys,'argv',['moss_shared_assets','--output-root',str(tmp_path)])
    tool.main()
    root=tmp_path/'shared'
    assert json.loads((root/'assets_manifest.json').read_text())['status']=='shared_assets_verified'
    assert not (root/'.assets.lock').exists()
    seen.clear()
    tool.main()
    assert seen==[api]
    target=root/'vae/diffusion_pytorch_model.safetensors'
    corrupted=b'x'*target.stat().st_size
    target.write_bytes(corrupted)
    with pytest.raises(ValueError,match='SHA256 mismatch'):tool.main()
    assert target.read_bytes()==corrupted
    assert not (root/'.assets.lock').exists()
