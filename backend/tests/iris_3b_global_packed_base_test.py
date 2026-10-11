"""Packed saved summary bases keep an independent floating additive payload."""
from copy import deepcopy
import pytest
import torch
from safetensors import safe_open
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_rewiring_test import fixture
from iris_3b_global_additive_base_test import prepare
from core.models.iris_3b.partition_global import NAME,DELTA_NAME,BASE_KEY,install,declaration,base_identity
from core.models.iris_3b.quantization import convert_model
from core.models.iris_3b.loader import save_model,load_model
from core.models.iris_3b.lora import generation_adapters
from core.training.lora_trainer import LoRATrainer


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_packed_summary_additive_update_artifact_generation_and_resume(tmp_path,format,algorithm):
    model,cfg,_=fixture()
    original=install(model,declaration(model,rank=256,summary_tokens=2))
    torch.nn.init.normal_(original.out.weight,std=.002)
    report=convert_model(model,format)
    assert report['converted']>0
    assert not isinstance(original.out,torch.nn.Linear)
    identity=base_identity(model)
    path=save_model(model,cfg,tmp_path/'packed.safetensors')
    base,_=load_model(path,dtype=torch.float32)
    assert base_identity(base)==identity
    training,_=load_model(path,dtype=torch.float32)
    trainer=prepare(training,cfg,algorithm)
    saved=getattr(training,NAME);delta=getattr(training,DELTA_NAME)
    before=deepcopy(saved.state_dict())
    assert all(not p.requires_grad for p in saved.parameters())
    assert isinstance(delta.out,torch.nn.Linear)
    params=[p for group in trainer.adapter.arch_param_groups(trainer.lora_layers) for p in group['params']]
    assert len(params)==len(set(map(id,params)))
    assert not set(map(id,saved.parameters())).intersection(map(id,params))
    optimizer=torch.optim.AdamW(params,lr=.001)
    pixels=torch.randn(1,3,16,24);time=torch.tensor([200.]);text=torch.randn(1,8,2,32);mask=torch.ones(1,8,dtype=torch.long)
    forward=lambda module:module(pixels,time,text,y_mask=mask).x
    for _ in range(2):
        optimizer.zero_grad();loss=forward(training).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert delta.out.weight.grad is not None and torch.isfinite(delta.out.weight.grad).all()
        optimizer.step()
    assert delta.out.weight.abs().sum()>0
    assert all(torch.equal(value.view(torch.uint8),saved.state_dict()[name].view(torch.uint8)) for name,value in before.items())
    assert base_identity(training)==identity
    training.eval();expected=forward(training).detach()
    adapter=tmp_path/'adapter.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,2,1,adapter)
    with safe_open(str(adapter),framework='pt',device='cpu') as handle:
        assert handle.metadata()[BASE_KEY]==identity
        assert 'iris_packed_base_training' in handle.metadata()
        assert handle.get_slice(NAME+'.out.weight').get_dtype()=='F32'
    snapshot=deepcopy(base.state_dict());base.eval()
    with generation_adapters(base,[dict(path=str(adapter),strength=1.)],resolve_path=str):
        actual=forward(base)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    assert not hasattr(base,'_iris_global_generation')
    assert all(torch.equal(value.view(torch.uint8),base.state_dict()[name].view(torch.uint8)) for name,value in snapshot.items())
    restored,_=load_model(path,dtype=torch.float32);candidate=prepare(restored,cfg,algorithm)
    assert LoRATrainer.load_checkpoint(candidate,str(adapter))==2
    torch.testing.assert_close(forward(restored),expected,rtol=1e-5,atol=1e-6)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
def test_packed_summary_shared_trainer_continuation(tmp_path,monkeypatch,format,profile):
    import iris_3b_rewiring_test as fixtures
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as run
    actual=fixtures.fixture
    def packed_summary():
        model,cfg,spec=actual()
        module=install(model,declaration(model,rank=256,summary_tokens=2))
        torch.nn.init.normal_(module.out.weight,std=.002)
        convert_model(model,format)
        return model,cfg,spec
    monkeypatch.setattr(fixtures,'fixture',packed_summary)
    run(tmp_path,monkeypatch,'lora',profile,2,global_options=dict(
        dit_partition_global_adapter_enabled=True,dit_partition_global_rank=256,dit_partition_global_tokens=2))


@pytest.mark.parametrize('fp8',['fp8_e4m3fn','fp8_e5m2'])
def test_runtime_fp8_summary_base_shared_trainer_continuation(tmp_path,monkeypatch,fp8):
    import iris_3b_rewiring_test as fixtures
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as run
    actual=fixtures.fixture
    def floating_summary():
        model,cfg,spec=actual()
        module=install(model,declaration(model,rank=256,summary_tokens=2))
        torch.nn.init.normal_(module.out.weight,std=.002)
        return model,cfg,spec
    monkeypatch.setattr(fixtures,'fixture',floating_summary)
    run(tmp_path,monkeypatch,'lora','native',2,fp8=fp8,global_options=dict(
        dit_partition_global_adapter_enabled=True,dit_partition_global_rank=256,dit_partition_global_tokens=2))
