"""Direct full-canvas position signals and legacy named-state continuation."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from contextlib import nullcontext

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.set_num_threads(1)

from core.models.anima.partition_global import (
    AnimaPartitionGlobalAdapter, configure_training, metadata, install, NAME,
    POSITION_ENCODING, position_features,
)
from core.training.partition import PartitionBox


def tiny_model():
    from core.models.anima.anima_models import Anima
    model = Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=4, out_channels=4,
        model_channels=24, num_blocks=2, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0, .02)
    config = dict(dit_partition_global_adapter_enabled=True, dit_partition_global_rank=4,
                  dit_partition_global_tokens=2)
    adapter = configure_training(model, config)
    with torch.no_grad():adapter.out.weight.normal_(0, .02)
    return model, config


def write(model, path):
    from core.models.anima.residual_unet import native_config
    save_file({'net.'+key:value.detach().contiguous() for key,value in model.state_dict().items()}, str(path),
        metadata=dict(metadata(model), transformer_config=json.dumps(native_config(model))))


@pytest.mark.parametrize('dtype,autocast', [(torch.float32, False), (torch.bfloat16, False),
                                           (torch.float16, False), (torch.float32, True)])
def test_zero_start_retains_legacy_values_and_gradients(dtype, autocast):
    adapter = AnimaPartitionGlobalAdapter(4,24,rank=4,summary_tokens=2).to(dtype)
    with torch.no_grad():adapter.out.weight.normal_(0,.02)
    before = dict(adapter.named_parameters())
    image = torch.randn(2,4,1,16,20).to(dtype)
    box = PartitionBox(0,0,6,10)
    context = lambda: torch.autocast('cpu',dtype=torch.bfloat16) if autocast else nullcontext()
    with context():expected=adapter(image,box).detach()
    rng = torch.get_rng_state()
    adapter.enable_position()
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(dict(adapter.named_parameters())[k] is p for k,p in before.items())
    with context():
        actual=adapter(image,box)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        (actual.float()*torch.randn_like(actual.float())).sum().backward()
    assert adapter.position.weight.grad is not None
    assert torch.isfinite(adapter.position.weight.grad).all() and adapter.position.weight.grad.abs().sum()>0
    assert adapter.metadata()['schema_version']==3
    assert not torch.cuda.is_initialized()


def test_position_survives_collapsed_summaries_and_noise_changes():
    adapter=AnimaPartitionGlobalAdapter(4,24,rank=4,summary_tokens=2,position_encoding=POSITION_ENCODING)
    with torch.no_grad():
        adapter.position.weight[0,0]=1
        adapter.position.weight[1,1]=1
    image=torch.randn(2,4,1,16,20)
    full=adapter(image)
    top,bottom=PartitionBox(0,0,4,10),PartitionBox(4,0,8,10)
    torch.testing.assert_close(adapter(image,top),full[:,:,:4],rtol=0,atol=0)
    torch.testing.assert_close(adapter(image,bottom),full[:,:,4:],rtol=0,atol=0)
    torch.testing.assert_close(adapter(torch.randn_like(image)*100),full,rtol=0,atol=0)
    assert not torch.equal(adapter(image,top),adapter(image,bottom))
    assert full[0,0,0,0,0]==-1 and full[0,0,-1,0,0]==1
    features=position_features(8,10,PartitionBox(0,0,8,10),device='cpu')
    box=PartitionBox(2,3,7,9)
    torch.testing.assert_close(position_features(8,10,box,device='cpu'),features[2:7,3:9],rtol=0,atol=0)
    assert position_features(1,1,PartitionBox(0,0,1,1),device='cpu').shape==(1,1,18)


def test_old_checkpoint_upgrade_preserves_prediction_and_named_moments(tmp_path):
    from core.models.anima.anima_loader import load_anima_dit
    from core.training.base_trainer import BaseTrainer
    model, config=tiny_model()
    named=list(model.named_parameters());optimizer=torch.optim.AdamW([p for _,p in named],lr=7e-7)
    for _,p in named:p.grad=torch.ones_like(p)
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    saved=copy.deepcopy(optimizer.state_dict())
    path=tmp_path/'legacy.safetensors';write(model,path)
    restored=load_anima_dit(str(path),dtype=torch.float32)
    assert getattr(restored,NAME).position is None
    image=torch.randn(1,4,1,16,20);text=torch.randn(1,3,12);time=torch.tensor([1.])
    box=PartitionBox(0,0,4,10)
    def call(value):return value(image[...,:8,:],time,text,padding_mask=torch.zeros(1,1,8,20),
        partition_box=box,partition_full_latents=image)
    with torch.no_grad():expected=call(restored)
    configure_training(restored,dict(config,anima_partition_position_enabled=True))
    with torch.no_grad():torch.testing.assert_close(call(restored),expected,rtol=0,atol=0)
    live=list(reversed(list(restored.named_parameters())))
    current=torch.optim.AdamW([p for _,p in live],lr=7e-7)
    proxy=SimpleNamespace(log_prefix='[position upgrade]',
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    assert BaseTrainer._load_optimizer_state_by_parameter_name(proxy,current,saved,
        [[name for name,_ in named]],[[name for name,_ in live]],'legacy')
    added=getattr(restored,NAME).position.weight
    assert proxy._optimizer_fresh_param_ids[id(current)]=={id(added)}
    old=dict(named)
    for name,p in live:
        if p is added:assert p not in current.state
        else:
            for key,value in optimizer.state[old[name]].items():
                torch.testing.assert_close(current.state[p][key],value,rtol=0,atol=0)
    call(restored).square().mean().backward();current.step();current.zero_grad(set_to_none=True)
    assert current.state[added]['step']==1
    with torch.no_grad():getattr(restored,NAME).position.weight.normal_(0,.01)
    upgraded=tmp_path/'upgraded.safetensors';write(restored,upgraded)
    reloaded=load_anima_dit(str(upgraded),dtype=torch.float32)
    assert getattr(reloaded,NAME).metadata()['position_encoding']==POSITION_ENCODING
    with torch.no_grad():torch.testing.assert_close(call(reloaded),call(restored),rtol=0,atol=0)
    configure_training(reloaded,dict(config,anima_partition_position_enabled=False))
    assert getattr(reloaded,NAME).position is not None
    broken={k:v for k,v in restored.state_dict().items() if k!=NAME+'.position.weight'}
    from core.models.anima.residual_unet import native_config
    save_file({'net.'+k:v.contiguous() for k,v in broken.items()},str(upgraded),
        metadata=dict(metadata(restored),transformer_config=json.dumps(native_config(restored))))
    with pytest.raises(ValueError,match='missing'):load_anima_dit(str(upgraded),dtype=torch.float32)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('fault', ['architecture','method','partition','summary','train_unet'])
def test_request_gate_and_config_roundtrip(fault):
    from unittest.mock import patch
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import _build_train_section
    params=dict(base_model_path='synthetic-anima.safetensors',training_method='full_finetune',total_steps=1,
        dit_partition_training_enabled=True,dit_partition_global_adapter_enabled=True,
        anima_partition_position_enabled=True,train_unet=True)
    with patch('core.model_loader.ModelLoader.detect_model_type',return_value='anima'):
        request=TrainingRunCreateRequest(**params)
    section=_build_train_section(request.model_dump(),total_steps=1,epochs=None,train_unet=True,train_text_encoder=False,arch='anima')
    assert section['anima_partition_position_enabled'] is True
    bad=request.model_dump();arch='anima'
    if fault=='architecture':arch='sdxl'
    elif fault=='method':bad['training_method']='lora'
    elif fault=='partition':bad['dit_partition_training_enabled']=False
    elif fault=='summary':bad['dit_partition_global_adapter_enabled']=False
    else:bad['train_unet']=False
    with pytest.raises(ValueError,match='Anima|partition|train_unet'):
        _build_train_section(bad,total_steps=1,epochs=None,train_unet=bad['train_unet'],train_text_encoder=False,arch=arch)


def test_metadata_rejects_unknown_or_undeclared_position():
    model,config=tiny_model();adapter=getattr(model,NAME)
    declaration=adapter.metadata()
    with pytest.raises(ValueError,match='Unknown'):
        install(model,dict(declaration,position_encoding='unknown'))
    with pytest.raises(ValueError,match='conflicts'):
        install(model,dict(declaration,position_encoding=POSITION_ENCODING))
