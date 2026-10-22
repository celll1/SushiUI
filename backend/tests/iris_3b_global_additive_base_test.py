"""Additive summary payloads retain and identify saved Full global-summary bases."""
from copy import deepcopy
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_rewiring_test import fixture
from iris_3b_hybrid_lora_test import owner
from core.models.iris_3b.partition_global import (NAME,DELTA_NAME,METADATA_KEY,BASE_KEY,
    install,declaration,configure_training,base_identity)
from core.models.iris_3b.lora import generation_adapters,iter_lora_slots
from core.models.iris_3b.loader import save_model,load_model
from core.training.lora_trainer import LoRATrainer


def prepare(model,cfg,algorithm='lora',decompose=False):
    trainer=owner(model,cfg,algorithm,decompose)
    trainer.weight_dtype=torch.float32
    trainer.config.update(dit_partition_global_adapter_enabled=True,
        dit_partition_global_rank=getattr(model,NAME).rank,dit_partition_global_tokens=getattr(model,NAME).summary_tokens)
    configure_training(trainer,model)
    LoRATrainer._apply_lora(trainer)
    return trainer


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),
    ('lora',True),('loha',True),('lokr',True)])
def test_additive_base_families_generation_resume_and_wrong_base_atomicity(tmp_path,algorithm,decompose):
    model,cfg,_=fixture()
    saved=install(model,declaration(model,rank=3,summary_tokens=2))
    torch.nn.init.normal_(saved.out.weight,std=.02)
    base=deepcopy(model).eval()
    identity=base_identity(model);frozen=deepcopy(saved.state_dict())
    trainer=prepare(model,cfg,algorithm,decompose)
    delta=getattr(model,DELTA_NAME)
    assert not delta.out.weight.any()
    assert trainer.lora_layers[NAME].module is delta
    assert all(not p.requires_grad for p in saved.parameters())
    assert not any(path.startswith((NAME,DELTA_NAME)) for _,_,path in iter_lora_slots(model))
    parameters=[p for group in trainer.adapter.arch_param_groups(trainer.lora_layers) for p in group['params']]
    assert len(parameters)==len(set(map(id,parameters)))
    assert not set(map(id,saved.parameters())).intersection(map(id,parameters))
    optimizer=torch.optim.AdamW(parameters,lr=.001)
    pixels=torch.randn(1,3,16,24);time=torch.tensor([200.]);text=torch.randn(1,8,2,32);mask=torch.ones(1,8,dtype=torch.long)
    forward=lambda value:value(pixels,time,text,y_mask=mask).x
    for _ in range(2):
        optimizer.zero_grad();forward(model).square().mean().backward();optimizer.step()
    assert delta.out.weight.abs().sum()>0
    assert all(torch.equal(value,saved.state_dict()[name]) for name,value in frozen.items())
    assert base_identity(model)==identity
    model.eval();expected=forward(model).detach();original=forward(base).detach()
    path=tmp_path/'adapter.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,2,1,path)
    tensors=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert metadata[BASE_KEY]==identity
    assert all(torch.equal(tensors[NAME+'.'+name],value) for name,value in delta.state_dict().items())
    with generation_adapters(base,[dict(path=str(path),strength=1.,step_range=[500,1000])],resolve_path=str) as session:
        session.set_step(0,4);torch.testing.assert_close(forward(base),original,rtol=0,atol=0)
        session.set_step(2,4);torch.testing.assert_close(forward(base),expected,rtol=1e-5,atol=1e-6)
    assert not hasattr(base,'_iris_global_generation')
    torch.testing.assert_close(forward(base),original,rtol=0,atol=0)
    normal=tmp_path/'branches.safetensors'
    save_file({key:value for key,value in tensors.items() if not key.startswith(NAME+'.')},str(normal),
        metadata={key:value for key,value in metadata.items() if key not in (METADATA_KEY,BASE_KEY)})
    for strength,copies in [(0.,1),(.5,1),(-.5,1),(1.,2)]:
        oracle=deepcopy(base)
        extra=deepcopy(delta);extra.out.weight.data.mul_(strength*copies)
        oracle.add_module(DELTA_NAME,extra)
        with generation_adapters(oracle,[dict(path=str(normal),strength=strength*copies)],resolve_path=str):
            value=forward(oracle).detach()
        with generation_adapters(base,[dict(path=str(path),strength=strength)]*copies,resolve_path=str):
            torch.testing.assert_close(forward(base),value,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(forward(base),original,rtol=0,atol=0)
    resumed_model=deepcopy(base);resumed=prepare(resumed_model,cfg,algorithm,decompose)
    assert LoRATrainer.load_checkpoint(resumed,str(path))==2
    torch.testing.assert_close(forward(resumed_model),expected,rtol=1e-5,atol=1e-6)
    for damage in ('missing_identity','wrong_identity','changed_base'):
        values=dict(metadata);target=deepcopy(base)
        if damage=='missing_identity':values.pop(BASE_KEY)
        elif damage=='wrong_identity':values[BASE_KEY]='0'*64
        else:getattr(target,NAME).out.weight.data.add_(.01)
        broken=tmp_path/(damage+'.safetensors');save_file(tensors,str(broken),metadata=values)
        snapshot=deepcopy(target.state_dict())
        with pytest.raises(ValueError,match='base identity'):
            with generation_adapters(target,[dict(path=str(path)),dict(path=str(broken))],resolve_path=str):pass
        assert not hasattr(target,'_iris_global_generation')
        assert all(torch.equal(value,target.state_dict()[name]) for name,value in snapshot.items())
        candidate=prepare(target,cfg,algorithm,decompose);snapshot=deepcopy(target.state_dict())
        with pytest.raises(ValueError,match='base identity'):LoRATrainer.load_checkpoint(candidate,str(broken))
        assert all(torch.equal(value,target.state_dict()[name]) for name,value in snapshot.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_saved_base_identity_survives_loader_precision(tmp_path,dtype):
    model,cfg,_=fixture();module=install(model,declaration(model,rank=3,summary_tokens=2))
    torch.nn.init.normal_(module.out.weight,std=.02)
    identity=base_identity(model)
    path=save_model(model,cfg,tmp_path/'full.safetensors')
    loaded,_=load_model(path,dtype=dtype)
    assert base_identity(loaded)==identity
    trainer=prepare(model,cfg)
    adapter=tmp_path/'adapter.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,0,0,adapter)
    with generation_adapters(loaded,[dict(path=str(adapter),strength=1.)],resolve_path=str):
        assert loaded._iris_global_generation
    assert not hasattr(loaded,'_iris_global_generation')


@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('count',[2,4])
def test_saved_summary_actual_partition_lora_continuation(tmp_path,monkeypatch,profile,count):
    import iris_3b_rewiring_test as fixtures
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume
    actual=fixtures.fixture
    def saved_summary():
        model,cfg,spec=actual()
        module=install(model,declaration(model,rank=3,summary_tokens=2))
        torch.nn.init.normal_(module.out.weight,std=.02)
        return model,cfg,spec
    monkeypatch.setattr(fixtures,'fixture',saved_summary)
    test_real_iris_partition_updates_checkpoint_and_optimizer_resume(tmp_path,monkeypatch,'lora',profile,count,
        global_options=dict(dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,dit_partition_global_tokens=2))


def test_full_trained_summary_to_lora_partition_lifecycle(tmp_path,monkeypatch):
    import iris_3b_rewiring_test as fixtures
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as run
    options=dict(dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,dit_partition_global_tokens=2)
    full=tmp_path/'full';full.mkdir()
    run(full,monkeypatch,'full_finetune','native',2,global_options=options)
    checkpoint=next((full/'partition').glob('*step_000004.safetensors'))
    model,cfg=load_model(checkpoint,dtype=torch.float32)
    assert getattr(model,NAME).out.weight.abs().sum()>0
    _,_,spec=fixtures.fixture()
    monkeypatch.setattr(fixtures,'fixture',lambda:(deepcopy(model),deepcopy(cfg),spec))
    additive=tmp_path/'additive';additive.mkdir()
    run(additive,monkeypatch,'lora','native',2,global_options=options)
