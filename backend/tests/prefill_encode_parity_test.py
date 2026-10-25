"""Compare actual encode_image with the committed baseline on synthetic pixels."""
import ast
from functools import lru_cache
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from core.training import base_trainer as bt


@lru_cache(None)
def baseline():
    root=Path(__file__).parents[2]
    text=subprocess.check_output(['git','show','338624748:backend/core/training/base_trainer.py'],cwd=root,text=True,encoding='utf-8')
    cls=next(node for node in ast.parse(text).body if isinstance(node,ast.ClassDef) and node.name=='BaseTrainer')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='encode_image')
    namespace=dict(vars(bt));exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),'baseline-encode-image','exec'),namespace)
    return namespace['encode_image']


class Codec(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.ones(1),requires_grad=False);self.eval()
    def encode(self,pixels):
        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(torch.cat((pixels*self.weight,torch.zeros_like(pixels)),1)))


@pytest.mark.parametrize('mode',['RGB','RGBA','P'])
@pytest.mark.parametrize('strategy',['resize','crop','random_crop','box'])
def test_baseline_pixels_geometry_rng_and_next_adamw_update(mode,strategy):
    pattern=(np.arange(80*60*4).reshape(60,80,4)%251).astype(np.uint8)
    image=Image.fromarray(pattern,'RGBA').convert(mode)
    results=[]
    for function in (baseline(),bt.BaseTrainer.encode_image):
        owner=SimpleNamespace(vae=Codec(),vae_dtype=torch.float32,training_dtype=torch.float32,device='cpu',
            is_minit2i=False,is_sensenova=False,is_iris_3b=False,is_qwen_image_21=False,is_ming_image_01=False,
            is_moss_image=False,log_prefix='[synthetic]',repa_enable=True,repa_target_source='pixel',_latent_encoding_mode='swap_onthefly')
        owner.arch=SimpleNamespace(name='synthetic',vae_encode=lambda self,pixels,**kwargs:self.vae.encode(pixels).latent_dist.sample())
        random.seed(185);torch.manual_seed(185)
        kwargs=dict(target_width=48,target_height=32,bucket_strategy='crop' if strategy=='box' else strategy)
        if strategy=='box':kwargs['crop_box']=(3,7,61,43)
        sample=function(owner,image,**kwargs)
        parameter=torch.nn.Parameter(torch.ones(1));optimizer=torch.optim.AdamW([parameter],lr=.001)
        (parameter*sample).square().mean().backward();optimizer.step()
        results.append(dict(sample=sample,rng=torch.get_rng_state(),python_rng=random.getstate(),
            micro=owner._last_micro_cond,region=owner._last_source_region,bucket=owner._last_bucketed_image.tobytes(),
            weight=parameter.detach().clone(),moments=optimizer.state[parameter]))
    old,new=results
    for name in ('sample','rng','weight'):torch.testing.assert_close(old[name],new[name],rtol=0,atol=0)
    for name in ('python_rng','micro','region','bucket'):assert old[name]==new[name]
    for name in old['moments']:torch.testing.assert_close(old['moments'][name],new['moments'][name],rtol=0,atol=0)
    assert not torch.cuda.is_initialized()
