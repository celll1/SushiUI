"""Iris public loader/pipeline contracts over a real tiny native model."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from omegaconf import OmegaConf
from safetensors.torch import save_file

# Import the pipeline stack without touching an owner's CUDA context.
_cuda_originals = (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init)
try:
    torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
    torch.cuda._lazy_init = lambda *a, **k: None
    torch._C._cuda_init = lambda *a, **k: None
    from api.param_defaults import image_defaults_for_arch
    from api.generation_utils import preview_arch_kwargs, resolve_image_defaults
    from core.model_loader import ModelLoader
    from core.models.iris_3b.loader import configuration, save_model
    from core.models.iris_3b.runtime import IrisCancelled
    from core.pipeline_backends.iris_3b import Iris3BMixin
    from iris_3b_native_test import fixture_model
finally:
    (torch.cuda.get_device_capability, torch.cuda._lazy_init,
     torch._C._cuda_init) = _cuda_originals



class Encoder:
    def __init__(self, positive, negative):
        self.positive = positive
        self.negative = negative
        self.moves=[]
    def to(self,device):
        self.moves.append(device)
        return self
    def encode(self,prompts):
        return type(self.positive)(self.positive.embeddings[:1],self.positive.mask[:1])
    def null(self,prompt):
        return self.negative


def manager():
    model,cfg,positive,negative=fixture_model()
    instance=Iris3BMixin()
    instance.device='cpu'
    instance.cancel_requested=False
    encoder=Encoder(positive,negative)
    instance.iris_3b_components={'transformer':model,'config':cfg,'text_encoder':encoder}
    return instance


def request():
    return {'width':8,'height':12,'steps':3,'seed':14,'prompt':'red fox','mask_blur':0}


def test_detects_native_directory_raw_file_and_export(tmp_path):
    model,cfg,_,_=fixture_model()
    OmegaConf.save(OmegaConf.create(configuration(cfg)),tmp_path/'config.yaml')
    save_file(model.state_dict(),str(tmp_path/'model.safetensors'))
    assert ModelLoader.detect_model_type(str(tmp_path))=='iris_3b'
    assert ModelLoader.detect_model_type(str(tmp_path/'model.safetensors'))=='iris_3b'
    for limit in (None,10000):
        output=save_model(model,cfg,tmp_path/'export.safetensors',max_shard_bytes=limit)
        assert ModelLoader.detect_model_type(output)=='iris_3b'


def test_generation_returns_pil_seed_progress_and_offloads():
    instance=manager();progress=[]
    image,seed,ancestral=instance._generate_txt2img_iris_3b(request(),
        progress_callback=lambda *args:progress.append(args))
    assert isinstance(image,Image.Image) and image.size==(8,12)
    assert (seed,ancestral)==(14,0)
    assert [(row[0],row[1]) for row in progress]==[(0,3),(1,3),(2,3)]
    assert all(row[4].shape==(1,3,12,8) for row in progress)
    assert instance.iris_3b_components['text_encoder'].moves[-1]=='cpu'
    assert next(instance.iris_3b_components['transformer'].parameters()).device.type=='cpu'


def test_img2img_zero_strength_and_binary_mask_preserve_bytes():
    instance=manager();source=Image.fromarray(np.arange(12*8*3,dtype=np.uint8).reshape(12,8,3))
    image,_,_=instance._generate_img2img_iris_3b(request()|{'denoising_strength':0},source)
    assert np.array_equal(np.asarray(image),np.asarray(source))
    mask=Image.new('L',source.size,0)
    image,_,_=instance._generate_inpaint_iris_3b(request(),source,mask)
    assert np.array_equal(np.asarray(image),np.asarray(source))


def test_error_and_cancel_restore_component_devices():
    instance=manager()
    def fail(*args):
        raise RuntimeError('consumer failed')
    with pytest.raises(RuntimeError,match='consumer failed'):
        instance._generate_txt2img_iris_3b(request(),progress_callback=fail)
    assert instance.iris_3b_components['text_encoder'].moves[-1]=='cpu'
    instance.cancel_requested=True
    with pytest.raises(IrisCancelled):
        instance._generate_txt2img_iris_3b(request())


def test_iris_defaults_and_explicit_seed_are_resolved():
    defaults=image_defaults_for_arch('iris_3b')
    assert (defaults['steps'],defaults['cfg_scale'],defaults['sampler'])==(100,3.,'dpmpp_2m')
    instance=manager()
    with pytest.raises(ValueError,match='quantization'):
        instance._generate_txt2img_iris_3b(request()|{'unet_quantization':'nf4'})
    assert not torch.cuda.is_initialized()


def test_public_preview_uses_clean_rgb_without_vae():
    preview = preview_arch_kwargs(SimpleNamespace(current_model_info={"type":"iris_3b"}), None, preview_predicted_x0=True)
    assert preview['is_minit2i'] and preview['preview_predicted_x0']
    assert preview['minit2i_vae_type']=='none'


def test_omitted_sampler_resolves_per_arch_and_explicit_value_survives():
    for arch, expected in (("iris_3b", "dpmpp_2m"), ("sdxl", "euler")):
        params = {"steps": None, "cfg_scale": None, "sampler": None}
        resolve_image_defaults(params, (), arch)
        assert params["sampler"] == expected
        params = {"steps": 7, "cfg_scale": 1.5, "sampler": "heun"}
        resolve_image_defaults(params, params.keys(), arch)
        assert params == {"steps": 7, "cfg_scale": 1.5, "sampler": "heun"}
