"""Structural Iris checkpoint inputs, pin policy and real trainer continuation."""
from copy import deepcopy
import pytest
import torch
from iris_3b_feature_fusion_test import with_fusion, cpu_threads, cpu_only
from iris_3b_rewiring_test import fixture
from iris_3b_checkpoint_offload_test import options, trace_storage
from core.models.iris_3b.checkpointing import configure
from core.models.iris_3b.residual_unet import restore_topology, stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.rewiring.hybrid_modules import HybridExecution


def hybrid():
    model,cfg,base=fixture()
    restore_topology(model,with_fusion(default_hybrid_spec(base,stream_widths(cfg.model))))
    with torch.no_grad():
        for name,p in model.rewiring_modules.named_parameters():
            if name.endswith('weight'):p.add_(torch.randn_like(p)*.001)
    return model,cfg


@pytest.mark.parametrize('mode',['blocking','pinned','both'])
@pytest.mark.parametrize('policy',['full','selective_layer'])
def test_structural_saved_inputs_all_gradients_rng_and_noop(monkeypatch,mode,policy):
    model,_=hybrid();reference=deepcopy(model)
    for item in (model,reference):
        item.train();item.activation_checkpointing=policy
        configure(item,dict(dit_gradient_checkpointing_blocks=0,**options(mode if item is model else 'off')))
    rows=trace_storage(monkeypatch);scopes=[];call=HybridExecution.call
    def observed(self,function,*values):
        start=len(rows);result=call(self,function,*values)
        if self.checkpoint_offload and self.checkpoint_modules and torch.is_grad_enabled():
            names={id(module):name for name,module in self.modules.named_modules()}
            name=names.get(id(function),getattr(function,'__name__',''))
            scopes.append((name,rows[start:]))
        return result
    monkeypatch.setattr(HybridExecution,'call',observed)
    source=torch.randn(2,3,32,48);time=torch.tensor([400.,600.]);text=torch.randn(2,8,2,32)
    mask=torch.tensor([[1]*6+[0]*2,[1]*8]);a=source.clone().requires_grad_();b=source.clone().requires_grad_()
    rng=torch.get_rng_state().clone()
    left=reference(a,time,text,y_mask=mask).x;left.square().mean().backward()
    end=torch.get_rng_state().clone();torch.set_rng_state(rng)
    right=model(b,time,text,y_mask=mask).x;right.square().mean().backward()
    assert torch.equal(torch.get_rng_state(),end)
    torch.testing.assert_close(right,left,rtol=0,atol=0)
    torch.testing.assert_close(b.grad,a.grad,rtol=0,atol=0)
    for (name,p),(_,q) in zip(reference.named_parameters(),model.named_parameters()):
        if p.grad is None:assert q.grad is None,name
        else:torch.testing.assert_close(q.grad,p.grad,rtol=0,atol=0,msg=name)
    assert scopes and all(any(row[0]=='pack' for row in captured) for _,captured in scopes)
    assert all(row[1]==(mode!='blocking') for row in rows)
    assert any(row[0]=='unpack' for row in rows)
    assert all(row[2].type==row[3].type=='cpu' for row in rows)
    names=[name for name,_ in scopes]
    for group in ('down.','up.','local.','features.'):
        assert any(name.startswith(group) for name in names),names
    assert 'capture_grid' in names and 'restore' in names
    rows.clear();scopes.clear();model.eval()
    with torch.no_grad():model(source,time,text,y_mask=mask)
    assert not rows and not scopes
    model.train();model.activation_checkpointing='none'
    model(source,time,text,y_mask=mask).x.sum().backward()
    assert not rows and not scopes


@pytest.mark.parametrize('mode',['blocking','pinned','both'])
@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_real_hybrid_mnt_gas_updates_and_relocated_optimizer_resume(tmp_path,monkeypatch,method,mode):
    import iris_3b_checkpoint_offload_test as cases
    from core.models.iris_3b.loader import save_model
    setup=cases.setup;baseline={};seen={}
    call=HybridExecution.call
    def observed(self,function,*values):
        if self.checkpoint_offload:seen[id(self.modules)]=self.modules
        return call(self,function,*values)
    monkeypatch.setattr(HybridExecution,'call',observed)
    def prepared(path,patch,text_mode):
        initial,data,_=setup(path,patch,text_mode)
        model,cfg=hybrid()
        baseline.update({name:p.detach().clone() for name,p in model.rewiring_modules.named_parameters()})
        cfg.text_encoder.pretrained=str(path/'text_encoder')
        root=save_model(model,cfg,path/'hybrid.safetensors')
        return initial,data,root
    monkeypatch.setattr(cases,'setup',prepared)
    cases.test_actual_mnt_gas_updates_and_checkpoint_resume(tmp_path,monkeypatch,method,mode,True)
    assert seen
    for modules in seen.values():
        assert any(not torch.equal(p,baseline[name]) for name,p in modules.named_parameters() if name.startswith('features.'))


@pytest.mark.parametrize('mode',['blocking','pinned'])
@pytest.mark.parametrize('policy',['none','full','selective_layer'])
def test_encoder_replay_retains_gradient_and_rng_contract(monkeypatch,mode,policy):
    from iris_3b_feature_fusion_test import learned_case
    cases=learned_case(monkeypatch);restore=cases.restore_topology
    def configured(model,spec):
        restore(model,spec);configure(model,options(mode))
    monkeypatch.setattr(cases,'restore_topology',configured)
    cases.test_encoder_replay_preserves_native_text_pixel_capture_and_all_gradients(policy)


@pytest.mark.parametrize('pin',[None,False,True])
def test_shared_default_pin_policy_remains_compatible(monkeypatch,pin):
    model,_=hybrid();rows=trace_storage(monkeypatch)
    run=HybridExecution(model.rewiring_modules,'main',checkpoint_modules=True,checkpoint_offload=True,
        checkpoint_offload_pin_memory=pin)
    x=torch.randn(2,3,requires_grad=True)
    run.call(lambda value:value.square(),x).sum().backward()
    torch.testing.assert_close(x.grad,2*x,rtol=0,atol=0)
    assert rows and all(row[1]==(False if pin is None else pin) for row in rows)
