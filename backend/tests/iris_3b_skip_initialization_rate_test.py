"""Skip-only rates must affect actual Iris updates and preserved lineage."""
from copy import deepcopy
import pytest
import torch
from iris_3b_rewiring_test import cpu_only,cpu_threads
from iris_3b_initialization_test import prepared,fit
from core.rewiring.fitting import FitPhase,fit_teacher_modules
from core.models.iris_3b.loader import save_model,load_model


@pytest.mark.parametrize("multiplier",[1.,.25])
@pytest.mark.parametrize("format",["float","int8_convrot"])
@pytest.mark.parametrize("kind",["data_noising","native_trajectory"])
def test_real_iris_skip_update_independent_sgd_oracle(tmp_path,format,kind,multiplier):
    model,cfg,native,phases,kwargs=prepared(tmp_path,format)
    uniform=deepcopy(model);reduced=deepcopy(model)
    before=deepcopy(model.state_dict());phase=next(p for p in phases if p.kind==kind)
    # A single SGD update isolates LR scaling from later trajectory differences.
    example=phase.examples[0];records=[]
    for network,multiplier in ((uniform,None),(reduced,multiplier)):
        records.append(fit(network,[FitPhase(kind,1,.01,[example],multiplier)],kwargs))
    changed=False
    for name,value in uniform.state_dict().items():
        other=reduced.state_dict()[name]
        if name.startswith("rewiring_modules.skips."):
            delta=value-before[name];changed|=bool(delta.abs().sum())
            torch.testing.assert_close(other-before[name],delta*multiplier,rtol=2e-4,atol=3e-8)
        else:torch.testing.assert_close(other,value,rtol=0,atol=0)
        if not name.startswith("rewiring_modules."):
            torch.testing.assert_close(value,before[name],rtol=0,atol=0)
    assert changed
    assert "skip_learning_rate_multiplier" not in records[0]["phases"][0]
    assert records[1]["phases"][0]["skip_learning_rate_multiplier"]==multiplier
    path=save_model(reduced,cfg,tmp_path/"reduced.safetensors")
    restored,_=load_model(path,dtype=torch.float32)
    assert restored._hybrid_initialization==records[1]
    for name,value in reduced.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name],value,rtol=0,atol=0)


@pytest.mark.parametrize("method",["full_finetune","lora"])
def test_skip_rate_real_mixed_initialization_and_optimizer_resume(tmp_path,monkeypatch,method):
    import iris_3b_multigrid_initialization_test as cases
    prepare=cases.native
    def with_rate(*args,**kwargs):
        components,source,spec,items,options=prepare(*args,**kwargs)
        for phase in options["phases"]:phase["skip_learning_rate_multiplier"]=.25
        return components,source,spec,items,options
    monkeypatch.setattr(cases,"native",with_rate)
    cases.test_mixed_recipe_real_mnt_gas_updates_and_relocated_optimizer_resume(tmp_path,monkeypatch,method)
    fitted=list(tmp_path.rglob("fitted.safetensors"));assert fitted
    for path in fitted:
        model,_=load_model(path,dtype=torch.float32)
        assert all(phase["skip_learning_rate_multiplier"]==.25 for phase in model._hybrid_initialization["phases"])


def test_real_iris_override_optimizer_restores_all_weights(tmp_path):
    model,_,_,phases,kwargs=prepared(tmp_path)
    before=deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    def wrong(parameters,lr):
        optimizer=torch.optim.SGD(parameters,lr=lr)
        for group in optimizer.param_groups:group["lr"]=lr
        return optimizer
    with pytest.raises(ValueError,match="declared parameter learning rates"):
        fit_teacher_modules(model,[FitPhase("data_noising",1,.01,phases[0].examples,.25)],
            lambda network,args,kw:network(*args,**kw).x,wrong,**kwargs)
    assert not hasattr(model,"_hybrid_initialization")
    for name,value in before.items():torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),rng) and all(p.grad is None for p in model.parameters())



def test_real_http_job_forwards_skip_rate_and_publishes_lineage(tmp_path,monkeypatch):
    import iris_3b_initialization_job_test as cases
    from api import hybrid_initialization_job as job
    prepare=cases.native
    def with_rate(*args,**kwargs):
        components,source,spec,items,options=prepare(*args,**kwargs)
        options["additional_resolutions"]=[128]
        for phase in options["phases"]:
            phase.update(updates=2,skip_learning_rate_multiplier=.25)
        return components,source,spec,items,options
    monkeypatch.setattr(cases,"native",with_rate)
    cases.test_http_dataset_job_status_inspection_and_conflict_contract(tmp_path,monkeypatch)
    record=job.status()["result"]["initialization"]
    assert all(phase["skip_learning_rate_multiplier"]==.25 for phase in record["phases"])
    assert record["recipe"]["settings"]["additional_resolutions"]==[128]
