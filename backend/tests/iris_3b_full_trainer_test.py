"""Iris through the real shared full trainer, datasets, caches and checkpoints."""

from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
from PIL import Image

_originals=(torch.cuda.get_device_capability,torch.cuda._lazy_init,torch._C._cuda_init)
try:
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.iris_3b.loader import save_model, load_model
    from core.models.iris_3b.vendor.text.base import TextEncoding
    from iris_3b_native_test import fixture_model
finally:
    (torch.cuda.get_device_capability,torch.cuda._lazy_init,torch._C._cuda_init)=_originals


@pytest.fixture(autouse=True)
def cpu_threads():
    original=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


class Encoder:
    def __init__(self,cfg):
        self.cfg=cfg
        self.decoder=torch.nn.Linear(cfg.dim,cfg.dim)
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        self.tokenizer=SimpleNamespace(backend_tokenizer=Tokenizer(WordLevel({'pad':0,'unk':1},unk_token='unk')))
        self.dim=cfg.dim;self.max_length=cfg.max_length;self.hidden_layers=tuple(cfg.hidden_layers)
        self._prefix_ids=torch.tensor([1]);self._suffix_ids=torch.tensor([1])
        self._pad_id=0;self.caption_budget=cfg.max_length-1
        self.device=torch.device('cpu')
    def to(self,device):
        self.device=torch.device(device);self.decoder.to(device)
        return self
    def encode(self,prompts):
        values=[sum(map(ord,prompt))/1000 for prompt in prompts]
        layers=len(self.cfg.hidden_layers)
        states=torch.tensor(values,device=self.device).view(-1,1,1,1).expand(-1,self.cfg.max_length,layers,self.cfg.dim).clone()
        mask=torch.ones(len(prompts),self.cfg.max_length,dtype=torch.long,device=self.device)
        mask[:,-2:]=0;states[:,-2:]=0
        return TextEncoding(states,mask)
    def null(self,prompt):
        return self.encode([prompt])


def setup(tmp_path,monkeypatch,text_mode,*,optimizer_options=None):
    from core.training import latent_cache
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    monkeypatch.setattr('core.models.iris_3b.text_encoder.IrisTextEncoder',lambda cfg,**kwargs:Encoder(cfg))
    (tmp_path/'text_encoder').mkdir()
    (tmp_path/'text_encoder'/'config.json').write_text('{}')
    model,cfg,_,_=fixture_model()
    root=save_model(model,cfg,tmp_path/'base.safetensors')
    owner=FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/'run'),
        device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
        mixed_precision=False,attention_backend='native',
        train_config={'seed':17,'text_encoding_mode':text_mode},**(optimizer_options or {}))
    image=tmp_path/'image.png'
    Image.new('RGB',(32,32),(100,80,60)).save(image)
    dataset=SimpleNamespace(unique_id='iris-tiny',dataset_root=tmp_path,
        items=[{'image_path':str(image),'caption':'red fox','width':32,'height':32}],
        reload_for_epoch=lambda **kwargs:None)
    return owner,dataset,root


@pytest.mark.parametrize('text_mode',['onthefly_gpu','swap_onthefly','pre_encoded_cache','cpu_prefetch'])
def test_real_full_trainer_step_save_and_resume(tmp_path,monkeypatch,text_mode):
    owner,data,root=setup(tmp_path,monkeypatch,text_mode)
    assert owner.arch.name=='iris_3b' and owner.is_iris_3b and owner.vae is None
    assert owner._main_model_module() is owner.transformer
    before=owner.transformer.final_layer.linear.weight.detach().clone()
    opts=dict(num_epochs=1,total_steps=2,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode=text_mode,latent_encoding_mode='swap_onthefly',multi_noise_timesteps=2)
    try:
        owner.train([data],**opts)
        assert not torch.equal(before,owner.transformer.final_layer.linear.weight)
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        assert checkpoint.is_file()
        assert (owner.output_dir/'run_step_000002_optimizer.pt').is_file()
        assert (owner.output_dir/'run_step_000002_state.json').is_file()
        restored,cfg=load_model(checkpoint,dtype=torch.float32)
        for a,b in zip(owner.transformer.parameters(),restored.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        if text_mode=='onthefly_gpu':
            resumed=FullParameterTrainer(model_path=str(root),output_dir=str(owner.output_dir),
                device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
                mixed_precision=False,attention_backend='native',resume_from_checkpoint=str(checkpoint))
            try:
                assert resumed.arch.name=='iris_3b'
                assert resumed.iris_3b_config.text_encoder.pretrained==str(tmp_path/"text_encoder")
                for a,b in zip(owner.transformer.parameters(),resumed.transformer.parameters()):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
                resumed.train([data],**(opts | {"total_steps":4,"num_epochs":2}))
                assert (resumed.output_dir/"run_step_000004.safetensors").is_file()
            finally:
                resumed.cleanup()
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()


def test_batched_cfg_null_shared_mnt_accumulation_and_scheduled_samples(tmp_path,monkeypatch):
    owner,data,_=setup(tmp_path,monkeypatch,'cpu_prefetch')
    owner.config['cfg_uncond_drop_rate']=.5
    owner.config['cfg_uncond_drop_per_mnt']=False
    data.items.append(dict(data.items[0],caption='blue bird'))
    try:
        batched=owner.encode_captions_batched(['red fox','blue bird'])
        assert len(batched)==2 and not torch.equal(batched[0][0],batched[1][0])
        owner.train([data],num_epochs=1,total_steps=2,batch_size=2,save_every_n_steps=1,
            sample_every_n_steps=1,sample_prompts=[{'positive':'red fox','negative':''}],
            sample_width=32,sample_height=32,sample_steps=2,sample_sampler='dpmpp_2m',
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode='cpu_prefetch',
            latent_encoding_mode='onthefly_gpu',multi_noise_timesteps=2,multi_noise_mode='shared',
            gradient_accumulation_steps=2)
        assert (owner.output_dir/'run_step_000002.safetensors').is_file()
        assert list(owner.output_dir.rglob('step_*_sample_*.webp'))
        assert owner.transformer.training and next(owner.text_encoder.parameters()).device.type=='cpu'
    finally:
        owner.cleanup()


def test_text_cache_identity_tracks_encoder_content_and_layer_selection(tmp_path):
    from core.training.ops.iris_3b_ops import text_cache_identity
    _,cfg,_,_=fixture_model()
    cfg=replace(cfg.text_encoder,pretrained=str(tmp_path))
    weights=tmp_path/'model.safetensors';weights.write_bytes(b'first')
    first=text_cache_identity(cfg)
    weights.write_bytes(b'other')
    assert text_cache_identity(cfg)!=first
    other=text_cache_identity(cfg)
    assert text_cache_identity(replace(cfg,hidden_layers=[2,3]))!=other
